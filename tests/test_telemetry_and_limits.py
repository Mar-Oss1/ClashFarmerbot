"""
tests/test_telemetry_and_limits.py
Pruebas unitarias e integración para Bloque 2A:
1. Telemetría SQLite en modo WAL (tablas attacks y sessions, tolerancia a fallos).
2. Límites de sesión ("Modo Misión": max_attacks, max_duration_min, target_gold/elixir/dark).
3. Pausas humanas fuera de combate (solo en MAIN_VILLAGE, nunca en matchmaking/combate).
4. Circuit Breaker para plantillas críticas (Attack, Next, Return Home) y detectores (yolo, wall_seg).
"""
import os
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from core.circuit_breaker import CircuitBreaker
from core.device import Device
from core.state_machine import BotState, ClashStateMachine
from core.telemetry import Telemetry
from core.vision import Vision
from vision.wall_compartments import set_wall_seg_circuit_open


def _make_mock_device() -> MagicMock:
    dev = MagicMock(spec=Device)
    dev.width = 2400
    dev.height = 1080
    dev.screenshot.return_value = np.zeros((1080, 2400, 3), dtype=np.uint8)
    dev.d = MagicMock()
    return dev


def _make_mock_vision() -> MagicMock:
    vis = MagicMock(spec=Vision)
    vis.find_template.return_value = None
    vis.find_any.return_value = None
    vis.find_template_cached.return_value = None
    vis.wait_for_template.return_value = None
    return vis


class TestTelemetrySQLite(unittest.TestCase):
    """Verifica creación WAL, tablas attacks/sessions, lectura y tolerancia a fallos."""

    def test_sqlite_wal_schema_and_writes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "telemetry.db")
            tel = Telemetry(db_path=db_path)

            self.assertEqual(tel.get_journal_mode(), "wal")

            # Verificar columnas requeridas en ambas tablas
            conn = sqlite3.connect(db_path)
            try:
                atk_cols = {
                    row[1] for row in conn.execute("PRAGMA table_info(attacks);").fetchall()
                }
                sess_cols = {
                    row[1] for row in conn.execute("PRAGMA table_info(sessions);").fetchall()
                }
            finally:
                conn.close()

            self.assertTrue(
                {
                    "ts",
                    "strategy",
                    "loot_gold",
                    "loot_elixir",
                    "loot_dark",
                    "duration_s",
                    "destruction_pct",
                    "next_count",
                    "end_reason",
                }.issubset(atk_cols)
            )
            self.assertTrue(
                {
                    "id",
                    "start_ts",
                    "end_ts",
                    "stop_reason",
                    "total_attacks",
                    "total_gold",
                    "total_elixir",
                    "total_dark",
                }.issubset(sess_cols)
            )

            sid = tel.start_session(start_ts=1000.0)
            self.assertIsNotNone(sid)

            ok = tel.record_attack(
                strategy="sneaky_farming",
                loot_gold=650_000,
                loot_elixir=720_000,
                loot_dark=5_400,
                duration_s=24.5,
                destruction_pct=38.0,
                next_count=4,
                end_reason="early_loot_exit",
                session_id=sid,
            )
            self.assertTrue(ok)

            closed = tel.end_session(
                session_id=sid,
                stop_reason="max_attacks_reached",
                total_attacks=1,
                total_gold=650_000,
                total_elixir=720_000,
                total_dark=5_400,
                end_ts=1030.0,
            )
            self.assertTrue(closed)

            attacks = tel.get_attacks()
            sessions = tel.get_sessions()
            self.assertEqual(len(attacks), 1)
            self.assertEqual(attacks[0]["strategy"], "sneaky_farming")
            self.assertEqual(attacks[0]["loot_gold"], 650_000)
            self.assertEqual(attacks[0]["next_count"], 4)
            self.assertEqual(attacks[0]["end_reason"], "early_loot_exit")

            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0]["stop_reason"], "max_attacks_reached")
            self.assertEqual(sessions[0]["total_attacks"], 1)
            self.assertEqual(sessions[0]["total_dark"], 5_400)

    def test_telemetry_write_failure_logs_warning_and_does_not_block(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "telemetry.db")
            tel = Telemetry(db_path=db_path)

            dev = _make_mock_device()
            vis = _make_mock_vision()
            cb = CircuitBreaker(threshold=3, fails_dir=os.path.join(tmpdir, "fails"), safe_pause_sec=0)
            sm = ClashStateMachine(dev, vis, telemetry=tel, circuit_breaker=cb)
            sm.ledger.rss_current = {"gold": 1_000_000, "elixir": 1_000_000, "dark_elixir": 10_000}
            sm.reader.read_own_resources = MagicMock(
                return_value={"gold": 1_500_000, "elixir": 1_400_000, "dark_elixir": 13_000}
            )
            sm.state = BotState.COLLECTING_LOOT
            sm._attack_in_progress = True
            sm._attack_start_mono = time.monotonic() - 10.0

            with patch.object(tel, "_connect", side_effect=sqlite3.OperationalError("disk locked")):
                with self.assertLogs("clashbot.telemetry", level="WARNING") as cm:
                    with patch("time.sleep", return_value=None):
                        sm._tick()
                self.assertTrue(any("Fallo registrando ataque" in m for m in cm.output))

            # La máquina de estados avanza sin bloquearse ni caer
            self.assertEqual(sm.state, BotState.MAIN_VILLAGE)
            self.assertEqual(sm.ledger.attacks_completed, 1)

    def test_record_attack_recovers_if_db_deleted_hot(self):
        """Si se borra el archivo .db en caliente, record_attack recrea el esquema y guarda el registro."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "telemetry.db")
            tel = Telemetry(db_path=db_path)
            self.assertTrue(os.path.exists(db_path))

            # Borrar el .db (y cualquier -wal/-shm) en caliente
            for suffix in ("", "-wal", "-shm"):
                p = db_path + suffix
                if os.path.exists(p):
                    os.remove(p)
            self.assertFalse(os.path.exists(db_path))

            ok = tel.record_attack(
                strategy="edrag_rush",
                loot_gold=450_000,
                loot_elixir=510_000,
                loot_dark=4_200,
                duration_s=31.2,
                destruction_pct=72.0,
                next_count=2,
                end_reason="target_destruction",
            )
            self.assertTrue(ok)
            self.assertTrue(os.path.exists(db_path))
            attacks = tel.get_attacks()
            self.assertEqual(len(attacks), 1)
            self.assertEqual(attacks[0]["strategy"], "edrag_rush")
            self.assertEqual(attacks[0]["end_reason"], "target_destruction")

    def test_aggregated_metrics_empty_and_populated_readonly(self):
        """Valida métricas agregadas (sesión e histórico) y manejo limpio de BD inexistente o vacía."""
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_db = os.path.join(tmpdir, "missing.db")
            ro_missing = Telemetry(db_path=missing_db, read_only=True)
            dash_missing = ro_missing.get_dashboard_metrics()
            self.assertFalse(os.path.exists(missing_db))
            self.assertEqual(dash_missing["session"]["total_attacks"], 0)
            self.assertEqual(dash_missing["historical"]["gold_per_hour"], 0.0)
            self.assertEqual(dash_missing["historical"]["end_reasons"], {})

            db_path = os.path.join(tmpdir, "telemetry.db")
            tel = Telemetry(db_path=db_path)
            # BD recién creada sin ataques
            empty_hist = tel.get_historical_summary()
            self.assertEqual(empty_hist["total_attacks"], 0)
            self.assertEqual(empty_hist["avg_duration_s"], 0.0)

            # Sesión 1 (1 hora exacta): 2 ataques
            s1 = tel.start_session(start_ts=1000.0)
            tel.record_attack("sneaky_farming", 600_000, 400_000, 3_000, 20.0, 40.0, 2, "early_loot_exit", ts=1500.0, session_id=s1)
            tel.record_attack("sneaky_farming", 400_000, 200_000, 1_000, 40.0, 55.0, 6, "low_loot_stalled", ts=3000.0, session_id=s1)
            tel.end_session(s1, stop_reason="max_attacks_reached", total_attacks=2, total_gold=1_000_000, total_elixir=600_000, total_dark=4_000, end_ts=4600.0)

            # Sesión 2 (1 hora exacta): 1 ataque
            s2 = tel.start_session(start_ts=5000.0)
            tel.record_attack("edrag_rush", 800_000, 800_000, 6_000, 60.0, 72.0, 1, "low_loot_stalled", ts=6000.0, session_id=s2)
            tel.end_session(s2, stop_reason="target_gold_reached", total_attacks=1, total_gold=800_000, total_elixir=800_000, total_dark=6_000, end_ts=8600.0)

            ro_tel = Telemetry(db_path=db_path, read_only=True)
            dash = ro_tel.get_dashboard_metrics()

            # Sesión actual = s2 (1 hora)
            sess = dash["session"]
            self.assertEqual(sess["session_id"], s2)
            self.assertEqual(sess["total_attacks"], 1)
            self.assertEqual(sess["total_gold"], 800_000)
            self.assertAlmostEqual(sess["gold_per_hour"], 800_000.0, places=1)
            self.assertEqual(sess["stop_reason"], "target_gold_reached")
            self.assertEqual(sess["end_reasons"], {"low_loot_stalled": 1})

            # Histórico = s1 + s2 (2 horas totales, 3 ataques)
            hist = dash["historical"]
            self.assertEqual(hist["total_attacks"], 3)
            self.assertEqual(hist["total_gold"], 1_800_000)
            self.assertEqual(hist["total_elixir"], 1_400_000)
            self.assertEqual(hist["total_dark"], 10_000)
            self.assertAlmostEqual(hist["gold_per_hour"], 900_000.0, places=1)
            self.assertAlmostEqual(hist["elixir_per_hour"], 700_000.0, places=1)
            self.assertAlmostEqual(hist["dark_per_hour"], 5_000.0, places=1)
            self.assertAlmostEqual(hist["avg_duration_s"], 40.0, places=2)
            self.assertAlmostEqual(hist["avg_next_count"], 3.0, places=2)
            self.assertEqual(hist["end_reasons"], {"low_loot_stalled": 2, "early_loot_exit": 1})


class TestSessionLimitsAndHumanBreaks(unittest.TestCase):
    """Verifica disparo de session_limits y aislamiento estricto de human_breaks."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "telemetry.db")
        self.fails_dir = os.path.join(self.tmpdir.name, "fails")
        self.telemetry = Telemetry(db_path=self.db_path)
        self.cb = CircuitBreaker(threshold=3, fails_dir=self.fails_dir, safe_pause_sec=0)

    def tearDown(self):
        set_wall_seg_circuit_open(False)
        self.tmpdir.cleanup()

    def test_session_limits_disabled_with_zero_or_null(self):
        sm = ClashStateMachine(
            _make_mock_device(),
            _make_mock_vision(),
            telemetry=self.telemetry,
            circuit_breaker=self.cb,
            session_limits={
                "max_attacks": 0,
                "max_duration_min": None,
                "target_gold": 0,
                "target_elixir": None,
                "target_dark": 0,
            },
        )
        sm.ledger.attacks_completed = 50
        sm.ledger.total_profit = {"gold": 50_000_000, "elixir": 50_000_000, "dark_elixir": 500_000}
        sm.ledger.start_time = time.time() - 10_000
        self.assertIsNone(sm.check_session_limits())

    def test_session_limits_triggers_stop_reason_and_records_session(self):
        limits = {
            "max_attacks": 0,
            "max_duration_min": 0,
            "target_gold": 1_000_000,
            "target_elixir": 0,
            "target_dark": 0,
        }
        sm = ClashStateMachine(
            _make_mock_device(),
            _make_mock_vision(),
            telemetry=self.telemetry,
            circuit_breaker=self.cb,
            session_limits=limits,
            human_breaks={"enabled": False},
        )
        sm.state = BotState.MAIN_VILLAGE
        sm.proc_mgr.handle_popup = MagicMock(return_value=False)

        def fake_tick():
            # Simula completar 1 ataque ganando 1.2M de oro y regresando a MAIN_VILLAGE
            sm.ledger.attacks_completed += 1
            sm.ledger.total_profit["gold"] += 1_200_000
            sm.state = BotState.MAIN_VILLAGE

        sm._tick = MagicMock(side_effect=fake_tick)
        sm.run_forever()

        self.assertIsNotNone(sm.last_stop_reason)
        self.assertIn("target_gold_reached", sm.last_stop_reason)
        sessions = self.telemetry.get_sessions()
        self.assertEqual(len(sessions), 1)
        self.assertEqual(sessions[0]["stop_reason"], sm.last_stop_reason)
        self.assertEqual(sessions[0]["total_gold"], 1_200_000)

    def test_session_limits_max_duration_and_targets(self):
        sm = ClashStateMachine(
            _make_mock_device(),
            _make_mock_vision(),
            telemetry=self.telemetry,
            circuit_breaker=self.cb,
            session_limits={
                "max_attacks": 2,
                "max_duration_min": 30,
                "target_gold": 0,
                "target_elixir": 500_000,
                "target_dark": 5_000,
            },
        )
        sm.ledger.start_time = 1000.0
        self.assertIsNone(sm.check_session_limits(now=1000.0 + 10 * 60))

        # Duración alcanzada
        reason_dur = sm.check_session_limits(now=1000.0 + 31 * 60)
        self.assertIn("max_duration_reached", reason_dur)

        # Target elixir
        sm.ledger.total_profit["elixir"] = 500_000
        reason_elix = sm.check_session_limits(now=1000.0 + 60)
        self.assertIn("target_elixir_reached", reason_elix)

        # Target dark
        sm.ledger.total_profit["elixir"] = 0
        sm.ledger.total_profit["dark_elixir"] = 5_000
        reason_dark = sm.check_session_limits(now=1000.0 + 60)
        self.assertIn("target_dark_reached", reason_dark)

        # Max attacks
        sm.ledger.total_profit["dark_elixir"] = 0
        sm.ledger.attacks_completed = 2
        reason_atk = sm.check_session_limits(now=1000.0 + 60)
        self.assertIn("max_attacks_reached", reason_atk)

    def test_human_breaks_never_interrupts_matchmaking_or_combat(self):
        sm = ClashStateMachine(
            _make_mock_device(),
            _make_mock_vision(),
            telemetry=self.telemetry,
            circuit_breaker=self.cb,
            human_breaks={
                "enabled": True,
                "interval_min_range": [35, 50],
                "duration_min_range": [3, 8],
            },
        )
        # Forzar que el temporizador de pausa ya haya vencido
        sm._next_break_ts = 0.0

        forbidden_states = (
            BotState.ENSURE_GAME_READY,
            BotState.SEARCHING_MATCH,
            BotState.EVALUATING_LOOT,
            BotState.ATTACKING,
            BotState.WAITING_BATTLE_END,
            BotState.COLLECTING_LOOT,
            BotState.ERROR_RECOVERY,
        )
        with patch("time.sleep", return_value=None) as mock_sleep:
            for st in forbidden_states:
                sm.state = st
                took_break = sm.maybe_take_human_break(now=999999.0)
                self.assertFalse(took_break, f"No debe pausar en estado {st.name}")
            mock_sleep.assert_not_called()
            self.assertEqual(sm.breaks_taken, 0)

            # Solo en MAIN_VILLAGE debe ejecutarse la pausa humana
            sm.state = BotState.MAIN_VILLAGE
            took_break_main = sm.maybe_take_human_break(now=999999.0)
            self.assertTrue(took_break_main)
            self.assertEqual(sm.breaks_taken, 1)
            self.assertGreaterEqual(mock_sleep.call_count, 180)
            # Reprograma siguiente pausa en el futuro (entre 35 y 50 min)
            self.assertGreater(sm._next_break_ts, 999999.0)

    def test_hourly_break_minutes_configurable_and_optional(self):
        """Verifica descanso tras 1h configurable (0/None no altera, >0 ejecuta duración configurada)."""
        sm = ClashStateMachine(
            _make_mock_device(),
            _make_mock_vision(),
            telemetry=self.telemetry,
            circuit_breaker=self.cb,
            human_breaks={
                "enabled": True,
                "interval_min_range": [35, 50],
                "duration_min_range": [3, 8],
                "hourly_break_minutes": 8,
            },
        )
        sm.state = BotState.MAIN_VILLAGE
        sm._next_break_ts = 9999999.0
        sm._next_hourly_break_ts = 5000.0

        with patch("time.sleep", return_value=None) as mock_sleep:
            # Antes de cumplirse 1h no dispara
            self.assertFalse(sm.maybe_take_human_break(now=4999.0))
            mock_sleep.assert_not_called()

            # Al cumplirse 1h dispara exactamente 8 min (480s -> 480 llamadas de 1s)
            self.assertTrue(sm.maybe_take_human_break(now=5000.0))
            self.assertEqual(sm.breaks_taken, 1)
            self.assertEqual(mock_sleep.call_count, 480)
            self.assertGreaterEqual(sm._next_hourly_break_ts, 5000.0 + 480.0 + 3600.0)


class TestCircuitBreaker(unittest.TestCase):
    """Verifica apertura, captura única en logs/fails/, reset y fallbacks/pausa segura."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.fails_dir = os.path.join(self.tmpdir.name, "fails")
        self.db_path = os.path.join(self.tmpdir.name, "telemetry.db")
        self.telemetry = Telemetry(db_path=self.db_path)

    def tearDown(self):
        set_wall_seg_circuit_open(False)
        self.tmpdir.cleanup()

    def test_circuit_breaker_open_capture_and_reset(self):
        cb = CircuitBreaker(threshold=3, fails_dir=self.fails_dir, safe_pause_sec=0)
        dummy_screen = np.full((120, 200, 3), 42, dtype=np.uint8)

        self.assertFalse(cb.record_failure("next", screen=dummy_screen, reason="miss 1"))
        self.assertFalse(cb.is_open("next"))
        self.assertFalse(cb.record_failure("next", screen=dummy_screen, reason="miss 2"))
        self.assertFalse(cb.is_open("next"))
        self.assertEqual(os.listdir(self.fails_dir) if os.path.exists(self.fails_dir) else [], [])

        # Tercer fallo consecutivo -> abre circuito y guarda exactamente 1 captura
        self.assertTrue(cb.record_failure("next", screen=dummy_screen, reason="miss 3"))
        self.assertTrue(cb.is_open("next"))
        files = os.listdir(self.fails_dir)
        self.assertEqual(len(files), 1)
        self.assertTrue(files[0].startswith("fail_next_"))
        self.assertTrue(files[0].endswith(".png"))

        # Fallo adicional con circuito ya abierto no duplica capturas
        self.assertTrue(cb.record_failure("next", screen=dummy_screen, reason="miss 4"))
        self.assertEqual(len(os.listdir(self.fails_dir)), 1)

        # Reset por éxito vuelve a 0 y cierra circuito
        cb.record_success("next")
        self.assertFalse(cb.is_open("next"))
        self.assertEqual(cb.failure_count("next"), 0)

    def test_state_machine_critical_template_trips_safe_pause(self):
        cb = CircuitBreaker(threshold=3, fails_dir=self.fails_dir, safe_pause_sec=0)
        dev = _make_mock_device()
        vis = _make_mock_vision()
        sm = ClashStateMachine(
            dev,
            vis,
            telemetry=self.telemetry,
            circuit_breaker=cb,
            session_limits={},
            human_breaks={"enabled": False},
        )
        sm.proc_mgr.handle_popup = MagicMock(return_value=False)
        sm.proc_mgr.ensure_game_ready = MagicMock(return_value=True)
        sm.state = BotState.SEARCHING_MATCH

        # Next siempre falla -> tras 3 fallos consecutivos activa pausa segura y detiene run_forever
        with patch("time.sleep", return_value=None):
            # Simular 3 ticks de SEARCHING_MATCH fallando Next (sin pasar por restart completo)
            for _ in range(3):
                sm.state = BotState.SEARCHING_MATCH
                sm._tick()

        self.assertTrue(cb.is_open("next"))
        self.assertTrue(sm._safe_pause_active)
        self.assertTrue(sm._stop_requested)
        self.assertEqual(sm.last_stop_reason, "circuit_breaker_next")
        self.assertEqual(len(os.listdir(self.fails_dir)), 1)

    def test_state_machine_detector_trips_fallback(self):
        cb = CircuitBreaker(threshold=3, fails_dir=self.fails_dir, safe_pause_sec=0)
        dev = _make_mock_device()
        vis = _make_mock_vision()
        sm = ClashStateMachine(
            dev,
            vis,
            telemetry=self.telemetry,
            circuit_breaker=cb,
            session_limits={},
            human_breaks={"enabled": False},
        )
        screen = dev.screenshot()

        # 3 fallos consecutivos de yolo -> abre circuito y activa fallback sin detener bot
        for _ in range(3):
            sm.report_detector_status("yolo", ok=False, screen=screen, reason="onnx empty")

        self.assertTrue(cb.is_open("yolo"))
        self.assertTrue(sm._yolo_fallback_active)
        self.assertTrue(sm.deployer._yolo_circuit_open)
        self.assertFalse(sm._stop_requested)

        # 3 fallos consecutivos de wall_seg -> abre circuito y activa fallback raycast
        for _ in range(3):
            sm.report_detector_status("wall_seg", ok=False, screen=screen, reason="unet fail")

        self.assertTrue(cb.is_open("wall_seg"))
        self.assertTrue(sm._wall_seg_fallback_active)
        self.assertEqual(len(os.listdir(self.fails_dir)), 2)


if __name__ == "__main__":
    unittest.main()
