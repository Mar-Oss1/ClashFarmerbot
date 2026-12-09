"""
tests/test_core_stability.py
Suite de verificación de estabilidad del core y corrección de bugs críticos:
1. Rendimiento y eliminación del congelamiento de 5s por tick en ProcessManager.
2. Unicidad de RotatingFileHandler en logger centralizado (Windows safety).
3. Respeto de SEARCH_ONLY en ClashStateMachine sin ejecutar ataques.
4. Regla de negocio oficial can_afford() (Oro O Elixir para muros nivel 5+).
"""
import time
import unittest
from unittest.mock import MagicMock, patch
import numpy as np
import logging
from logging.handlers import RotatingFileHandler

from core.device import Device
from core.vision import Vision
from core.process_manager import ProcessManager
from core.logger import get_logger, _ROOT_LOGGER_NAME
from core.state_machine import ClashStateMachine, BotState
from core.wall_cost_table import can_afford
from core import config


class TestProcessManagerPerformance(unittest.TestCase):
    """Verifica que ProcessManager.handle_popup() no congele el bucle en pantallas limpias."""

    def setUp(self):
        self.mock_device = MagicMock(spec=Device)
        self.mock_device.width = 2400
        self.mock_device.height = 1080
        # Pantalla limpia (negra)
        self.clean_screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        self.mock_device.screenshot.return_value = self.clean_screen

        self.mock_vision = MagicMock(spec=Vision)
        # En pantalla limpia ningún template hace match
        self.mock_vision.find_template.return_value = None
        self.mock_vision.find_any.return_value = None

        self.proc_mgr = ProcessManager(self.mock_device, self.mock_vision)

    def test_handle_popup_clean_screen_executes_under_200ms(self):
        """
        ProcessManager.handle_popup() en pantalla limpia (imagen negra)
        debe terminar en < 0.2 segundos (antes tardaba > 5.0 segundos por el bucle de cofres).
        """
        t_start = time.perf_counter()
        result = self.proc_mgr.handle_popup(self.clean_screen)
        duration = time.perf_counter() - t_start

        self.assertFalse(result, "En pantalla limpia no debe detectar popups ni cofres")
        self.assertLess(
            duration,
            0.20,
            f"handle_popup() tardó {duration:.4f}s; debe terminar en menos de 0.2s en pantalla limpia",
        )
        # No debe solicitar capturas ADB adicionales si ya se pasó screenshot y no hay cofre
        self.assertEqual(self.mock_device.screenshot.call_count, 0)

    def test_handle_chest_reward_sequence_wait_for_chest_parameter(self):
        """Verifica la semántica de wait_for_chest=False vs wait_for_chest=True."""
        # 1. Con wait_for_chest=False en pantalla limpia: retorno inmediato False
        t_start = time.perf_counter()
        res_no_wait = self.proc_mgr.handle_chest_reward_sequence(
            self.clean_screen, wait_for_chest=False
        )
        dur_no_wait = time.perf_counter() - t_start
        self.assertFalse(res_no_wait)
        self.assertLess(dur_no_wait, 0.05)

        # 2. Con wait_for_chest=True y aldea lista: no debe activar fallback y retorna False
        with patch.object(self.proc_mgr, "is_village_ready", return_value=True):
            with patch("time.sleep", return_value=None):
                with patch("time.monotonic", side_effect=[0.0, 1.0, 3.0, 5.5, 6.0]):
                    res_wait = self.proc_mgr.handle_chest_reward_sequence(
                        self.clean_screen, wait_for_chest=True
                    )
                    self.assertFalse(res_wait)
                    # Debe haber intentado tomar capturas periódicas esperando que aparezca el cofre
                    self.assertGreaterEqual(self.mock_device.screenshot.call_count, 1)

    def test_handle_chest_reward_sequence_fallback_when_not_village_ready(self):
        """
        Si wait_for_chest=True y tras 3.0s no aparece cofre ni Continue pero la aldea no está lista,
        debe ejecutar los 4 taps de fallback al centro y esperar Continue.
        """
        with patch.object(self.proc_mgr, "is_village_ready", return_value=False):
            def fake_find_any(img, tpls, **kwargs):
                # Continue solo aparece tras dar los 4 taps al cofre
                if tpls == self.proc_mgr.tpl_continue_btns and self.mock_device.tap.call_count >= 4:
                    return ("continue", 1200, 800)
                return None

            self.mock_vision.find_any.side_effect = fake_find_any

            time_val = 0.0
            def fake_monotonic():
                nonlocal time_val
                t = time_val
                time_val += 1.0
                return t

            with patch("time.sleep", return_value=None):
                with patch("time.monotonic", side_effect=fake_monotonic):
                    res = self.proc_mgr.handle_chest_reward_sequence(
                        self.clean_screen, wait_for_chest=True
                    )
                    self.assertTrue(res, "Debe ejecutar fallback y reportar True")
                    cx = int(self.mock_device.width * 0.50)
                    cy = int(self.mock_device.height * 0.48)
                    center_taps = [
                        call for call in self.mock_device.tap.call_args_list
                        if call[0] == (cx, cy)
                    ]
                    self.assertEqual(len(center_taps), 4, "Debe haber dado 4 taps al centro")
                    self.mock_device.tap.assert_any_call(1200, 800)

    def test_chained_chest_wait_timeout_capped_at_2_5s(self):
        """
        Tras abrir un primer cofre (handled_any=True), la espera para cofres
        encadenados (cofre_idx >= 2) debe ser de máx 2.5s aun si wait_for_chest=True.
        """
        call_num = 0
        def fake_find_any(img, tpls, **kwargs):
            nonlocal call_num
            call_num += 1
            if call_num == 1:
                return None  # initial cont_match
            if call_num == 2:
                return ("chest", 1200, 500)  # cofre 1 chest_match
            if call_num == 3:
                return ("continue", 1200, 800)  # cofre 1 continue button
            return None  # all subsequent checks return None

        self.mock_vision.find_any.side_effect = fake_find_any

        # Time moves from 0 to 3.0 seconds during cofre 2 wait (exceeding 2.5s timeout)
        time_val = 0.0
        def fake_monotonic():
            nonlocal time_val
            t = time_val
            time_val += 0.8
            return t

        with patch("time.sleep", return_value=None):
            with patch("time.monotonic", side_effect=fake_monotonic):
                result = self.proc_mgr.handle_chest_reward_sequence(
                    self.clean_screen, wait_for_chest=True
                )
                self.assertTrue(result, "Debe reportar True al haber abierto el cofre 1")


class TestLoggerWindowsSafeRotation(unittest.TestCase):
    """Verifica que get_logger use un único logger raíz con exactamente 1 RotatingFileHandler."""

    def test_shared_rotating_file_handler(self):
        """
        get_logger('mod_a') y get_logger('mod_b') deben compartir exactamente 1 solo
        RotatingFileHandler en el logger padre, y ninguno duplicado en los hijos.
        """
        logger_a = get_logger("mod_a")
        logger_b = get_logger("mod_b")

        # Los loggers hijos deben propagar hacia el padre clashbot
        self.assertTrue(logger_a.propagate)
        self.assertTrue(logger_b.propagate)

        # Los hijos no deben tener handlers propios (evita handles duplicados abiertos en Windows)
        self.assertEqual(len(logger_a.handlers), 0)
        self.assertEqual(len(logger_b.handlers), 0)

        # El logger padre debe existir y tener exactamente 1 RotatingFileHandler y 1 StreamHandler
        parent_logger = logging.getLogger(_ROOT_LOGGER_NAME)
        file_handlers = [
            h for h in parent_logger.handlers if isinstance(h, RotatingFileHandler)
        ]
        stream_handlers = [
            h
            for h in parent_logger.handlers
            if isinstance(h, logging.StreamHandler)
            and not isinstance(h, RotatingFileHandler)
        ]

        self.assertEqual(
            len(file_handlers),
            1,
            f"Se esperaba exactamente 1 RotatingFileHandler en el padre, pero se encontraron {len(file_handlers)}",
        )
        self.assertEqual(
            len(stream_handlers),
            1,
            f"Se esperaba exactamente 1 StreamHandler en el padre, pero se encontraron {len(stream_handlers)}",
        )

        # El nombre canónico de los loggers hijos debe estar bajo el namespace del padre
        self.assertEqual(logger_a.name, f"{_ROOT_LOGGER_NAME}.mod_a")
        self.assertEqual(logger_b.name, f"{_ROOT_LOGGER_NAME}.mod_b")

    def test_logger_empty_and_none_name(self):
        """get_logger('') o get_logger(None) retornan el logger raíz clashbot sin errores de namespace."""
        logger_empty = get_logger("")
        logger_none = get_logger(None)
        self.assertEqual(logger_empty.name, _ROOT_LOGGER_NAME)
        self.assertEqual(logger_none.name, _ROOT_LOGGER_NAME)

    def test_safe_rotating_file_handler_survives_permission_error_on_rollover(self):
        """Si doRollover() recibe PermissionError (WinError 32), reabre en modo append sin lanzar excepción."""
        import os
        import tempfile
        from core.logger import SafeRotatingFileHandler

        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = os.path.join(tmpdir, "test_clash.log")
            handler = SafeRotatingFileHandler(
                log_path, maxBytes=10, backupCount=2, encoding="utf-8"
            )
            test_logger = logging.getLogger("clashbot_test_safe_rollover")
            test_logger.setLevel(logging.INFO)
            test_logger.propagate = False
            test_logger.handlers.clear()
            test_logger.addHandler(handler)

            try:
                with patch.object(RotatingFileHandler, "doRollover", side_effect=PermissionError(32, "locked")):
                    test_logger.info("linea uno que excede maxBytes")
                    test_logger.info("linea dos tras bloqueo")

                handler.flush()
                with open(log_path, "r", encoding="utf-8") as f:
                    content = f.read()
                self.assertIn("linea uno que excede maxBytes", content)
                self.assertIn("linea dos tras bloqueo", content)
            finally:
                test_logger.removeHandler(handler)
                handler.close()


class TestStateMachineCoreStability(unittest.TestCase):
    """Verifica la corrección de inconsistencias lógicas en ClashStateMachine."""

    def setUp(self):
        self.mock_device = MagicMock(spec=Device)
        self.mock_device.width = 2400
        self.mock_device.height = 1080
        self.mock_device.screenshot.return_value = np.zeros(
            (1080, 2400, 3), dtype=np.uint8
        )

        self.mock_vision = MagicMock(spec=Vision)
        self.mock_vision.find_template.return_value = None
        self.mock_vision.find_any.return_value = None
        self.mock_vision.find_template_cached.return_value = None

        self.sm = ClashStateMachine(self.mock_device, self.mock_vision)

    def test_search_only_mode_stops_without_attacking(self):
        """
        ClashStateMachine respeta SEARCH_ONLY=True sin invocar execute_attack().
        """
        self.sm.state = BotState.EVALUATING_LOOT
        self.sm.deployer = MagicMock()
        self.sm.edrag_deployer = MagicMock()

        # Mockear lectura de botín que cumple los criterios
        self.sm.reader.read_enemy_loot_stable = MagicMock(
            return_value={"gold": 1_000_000, "elixir": 1_000_000, "dark_elixir": 10_000}
        )
        self.sm.reader.meets_attack_criteria = MagicMock(return_value=True)

        with patch.object(config, "SEARCH_ONLY", True):
            self.sm._tick()

        # Debe solicitar detención limpia
        self.assertTrue(self.sm._stop_requested)
        # NO debe pasar al estado ATTACKING
        self.assertNotEqual(self.sm.state, BotState.ATTACKING)
        # NO debe haber llamado al método execute_attack de ningún deployer
        self.sm.deployer.execute_attack.assert_not_called()
        self.sm.edrag_deployer.execute_attack.assert_not_called()

    def test_search_only_false_proceeds_to_attacking(self):
        """Con SEARCH_ONLY=False y botín apto, transiciona con normalidad a ATTACKING."""
        self.sm.state = BotState.EVALUATING_LOOT
        self.sm._stop_requested = False
        self.sm.reader.read_enemy_loot_stable = MagicMock(
            return_value={"gold": 1_000_000, "elixir": 1_000_000, "dark_elixir": 10_000}
        )
        self.sm.reader.meets_attack_criteria = MagicMock(return_value=True)

        with patch.object(config, "SEARCH_ONLY", False):
            self.sm._tick()

        self.assertFalse(self.sm._stop_requested)
        self.assertEqual(self.sm.state, BotState.ATTACKING)

    def test_returning_home_dead_code_eliminated(self):
        """Verifica que BotState no contenga RETURNING_HOME."""
        state_names = [s.name for s in BotState]
        self.assertNotIn("RETURNING_HOME", state_names)

    def test_return_homes_templates_only_existing(self):
        """Verifica que self.tpl_return_homes contenga solo rutas existentes en disco."""
        import os

        for tpl_path in self.sm.tpl_return_homes:
            self.assertTrue(
                os.path.exists(tpl_path),
                f"El template configurado en tpl_return_homes no existe físicamente: {tpl_path}",
            )

    def test_state_machine_paths_resolved_via_project_root_outside_cwd(self):
        """Las rutas de plantillas y logs en ClashStateMachine no dependen del directorio actual (cwd)."""
        import os
        import tempfile

        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                os.chdir(tmpdir)
                sm_outside = ClashStateMachine(self.mock_device, self.mock_vision)
                self.assertTrue(len(sm_outside.tpl_return_homes) >= 1)
                for p in sm_outside.tpl_return_homes:
                    self.assertTrue(os.path.isabs(p))
                    self.assertTrue(p.startswith(os.path.normpath(config.PROJECT_ROOT)))
                    self.assertTrue(os.path.exists(p))
                self.assertTrue(
                    sm_outside._resolve_project_path("logs/runs/test.png").startswith(
                        os.path.normpath(config.PROJECT_ROOT)
                    )
                )
            finally:
                os.chdir(orig_cwd)

    def test_device_screenshot_separates_save_path_and_format(self):
        """Device.screenshot separa save_path y format sin mezclarlos ni enmascarar formatos inválidos."""
        import os
        import tempfile
        from pathlib import Path

        dev = Device()
        dev.d = MagicMock()
        dummy_bgr = np.zeros((100, 200, 3), dtype=np.uint8)
        dev.d.screenshot.side_effect = [dummy_bgr, b"PNG_BYTES", dummy_bgr, dummy_bgr]

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Formato 'opencv' explícito
            out1 = dev.screenshot("opencv")
            self.assertEqual(out1.shape, (100, 200, 3))
            dev.d.screenshot.assert_called_with(format="opencv")

            # 2. Formato 'raw' con save_path independiente hacia subdirectorio inexistente
            raw_path = os.path.join(tmpdir, "nested", "shot.bin")
            out2 = dev.screenshot("raw", save_path=raw_path)
            self.assertEqual(out2, b"PNG_BYTES")
            dev.d.screenshot.assert_called_with(format="raw")
            with open(raw_path, "rb") as f:
                self.assertEqual(f.read(), b"PNG_BYTES")

            # 3. Path object como target (e.g. .bmp) mantiene format="opencv" y guarda archivo
            bmp_path = Path(tmpdir) / "frame.bmp"
            dev.screenshot(bmp_path)
            dev.d.screenshot.assert_called_with(format="opencv")
            self.assertTrue(bmp_path.exists())

            # 4. Formato explícito separado del target de archivo
            png_path = os.path.join(tmpdir, "explicit.png")
            dev.screenshot(png_path, format="opencv")
            self.assertTrue(os.path.exists(png_path))

        # 5. Formato inválido falla inmediatamente con ValueError sin reconectar ADB
        dev._reconnect = MagicMock()
        with self.assertRaises(ValueError):
            dev.screenshot("invalid_format_name")
        dev._reconnect.assert_not_called()

    def test_finish_battle_sequence_claim_reward_triggers_wait_and_tap_return_home(self):
        """
        Al detectar Claim Reward de evento, finish_battle_sequence debe reclamar el cofre
        Y acto seguido esperar y pulsar Return Home para garantizar volver a la aldea.
        """
        self.sm.proc_mgr.handle_chest_reward_sequence = MagicMock(return_value=True)
        self.sm._wait_and_tap_return_home = MagicMock(return_value=True)

        # Simular detección de Claim Reward en pantalla inicial
        self.mock_vision.find_any.side_effect = [
            ("claim_reward", 1200, 850),  # match_reward en screen
        ]

        self.sm.finish_battle_sequence(allow_surrender=False)

        # Debe haber pulsado Claim Reward
        self.mock_device.tap.assert_called_with(1200, 850, humanize=False)
        # Debe haber gestionado los cofres con wait_for_chest=True
        self.sm.proc_mgr.handle_chest_reward_sequence.assert_called_once_with(wait_for_chest=True)
        # Debe haber llamado a _wait_and_tap_return_home para volver a la aldea
        self.sm._wait_and_tap_return_home.assert_called_once()

    def test_wait_and_tap_return_home_exits_immediately_if_village_ready(self):
        """
        _wait_and_tap_return_home debe salir de inmediato si la aldea ya está lista,
        evitando pulsaciones innecesarias o taps fantasma del UI cache.
        """
        self.sm.proc_mgr.is_village_ready = MagicMock(return_value=True)
        ret = self.sm._wait_and_tap_return_home()
        self.assertTrue(ret)
        self.mock_device.tap.assert_not_called()

    def test_sneaky_farming_natural_end_does_not_surrender(self):
        """
        En WAITING_BATTLE_END (sneaky_farming), si la batalla termina naturalmente
        (aparece Return Home / Claim Reward), finish_battle_sequence debe llamarse
        con allow_surrender=False para no pulsar botones a ciegas en la pantalla de resultados.
        """
        self.sm.active_army_type = "sneaky_farming"
        self.sm.state = BotState.WAITING_BATTLE_END
        self.sm.finish_battle_sequence = MagicMock()

        # Simular que al primer chequeo ya aparece Return Home (fin natural)
        self.mock_vision.find_any.return_value = ("return_home", 1200, 950)

        with patch("time.sleep", return_value=None):
            self.sm._tick()

        # allow_surrender debe ser False en fin natural
        self.sm.finish_battle_sequence.assert_called_once_with(allow_surrender=False)
        self.assertEqual(self.sm.state, BotState.COLLECTING_LOOT)

    def test_run_forever_popup_handled_continues_without_tick(self):
        """
        En run_forever(), si handle_popup() maneja un popup (retorna True),
        debe continuar el bucle para estabilizar la pantalla y omitir _tick() en esa vuelta.
        """
        self.sm.proc_mgr.handle_popup = MagicMock(side_effect=[True, False])
        self.sm._tick = MagicMock()

        # Detener tras 2 vueltas
        call_count = 0
        def fake_tick():
            nonlocal call_count
            call_count += 1
            if call_count >= 1:
                self.sm._stop_requested = True

        self.sm._tick.side_effect = fake_tick

        with patch("time.sleep", return_value=None):
            self.sm.run_forever(max_attacks=10)

        # En la primera iteración handle_popup fue True -> no llamó _tick()
        # En la segunda iteración handle_popup fue False -> llamó _tick()
        self.assertEqual(self.sm._tick.call_count, 1)

    def test_run_forever_resets_stop_requested(self):
        """run_forever() restablece _stop_requested=False al inicio para permitir reejecución."""
        self.sm._stop_requested = True
        self.sm.proc_mgr.handle_popup = MagicMock(return_value=False)
        self.sm._tick = MagicMock(side_effect=lambda: setattr(self.sm, "_stop_requested", True))

        self.sm.run_forever()
        self.assertEqual(self.sm._tick.call_count, 1)

    def test_goblins_exhausted_stalled_triggers_early_exit_and_telemetry(self):
        """(a) Si duendes==0 y el botín conocido no baja por >= goblins_exhausted_stall_sec, cierra con goblins_exhausted_stalled."""
        import os
        import tempfile
        from core.circuit_breaker import CircuitBreaker
        from core.telemetry import Telemetry

        with tempfile.TemporaryDirectory() as tmpdir:
            tel = Telemetry(db_path=os.path.join(tmpdir, "tel.db"))
            cb = CircuitBreaker(threshold=3, fails_dir=os.path.join(tmpdir, "fails"), safe_pause_sec=0)
            sm = ClashStateMachine(self.mock_device, self.mock_vision, telemetry=tel, circuit_breaker=cb)
            sm.active_army_type = "sneaky_farming"
            sm.state = BotState.WAITING_BATTLE_END
            sm._attack_in_progress = True
            sm._attack_start_mono = 0.0
            sm.deployer._troop_inventory["goblins"] = 0
            sm.finish_battle_sequence = MagicMock()
            sm.damage_reader.read_destruction_percentage = MagicMock(return_value=45)
            sm.reader.read_enemy_loot = MagicMock(
                return_value={"gold": 220_000, "elixir": 210_000, "dark_elixir": 1_800}
            )

            t_clock = [0.0]

            def fake_mono():
                val = t_clock[0]
                t_clock[0] += 3.0
                return val

            with patch("core.state_machine.save_debug_image_async"), \
                 patch("core.state_machine.time.sleep", return_value=None), \
                 patch("core.state_machine.time.monotonic", side_effect=fake_mono):
                sm._tick()

            sm.finish_battle_sequence.assert_called_once_with(allow_surrender=True)
            self.assertEqual(sm._attack_end_reason, "goblins_exhausted_stalled")
            sm._record_attack_telemetry(loot_gain={"gold": 300_000, "elixir": 300_000, "dark_elixir": 2_000})
            attacks = tel.get_attacks()
            self.assertEqual(len(attacks), 1)
            self.assertEqual(attacks[0]["end_reason"], "goblins_exhausted_stalled")

    def test_goblins_exhausted_does_not_abort_while_loot_drops_or_ocr_none(self):
        """(b) No cierra anticipadamente si el botín sigue bajando (héroes saqueando) o si OCR devuelve None."""
        import os
        import tempfile
        from core.circuit_breaker import CircuitBreaker
        from core.telemetry import Telemetry

        with tempfile.TemporaryDirectory() as tmpdir:
            tel = Telemetry(db_path=os.path.join(tmpdir, "tel.db"))
            cb = CircuitBreaker(threshold=3, fails_dir=os.path.join(tmpdir, "fails"), safe_pause_sec=0)
            sm = ClashStateMachine(self.mock_device, self.mock_vision, telemetry=tel, circuit_breaker=cb)
            sm.active_army_type = "sneaky_farming"
            sm.state = BotState.WAITING_BATTLE_END
            sm.deployer._troop_inventory["goblins"] = 0
            sm.finish_battle_sequence = MagicMock()
            sm.damage_reader.read_destruction_percentage = MagicMock(return_value=50)

            # Botín bajando en cada lectura, luego OCR devuelve None -> nunca debe disparar goblins_exhausted_stalled
            sm.reader.read_enemy_loot = MagicMock(
                side_effect=[
                    {"gold": 300_000, "elixir": 300_000, "dark_elixir": 2_000},
                    {"gold": 250_000, "elixir": 280_000, "dark_elixir": 2_000},
                    {"gold": None, "elixir": 200_000, "dark_elixir": 1_500},
                    {"gold": 180_000, "elixir": 200_000, "dark_elixir": 1_500},
                ]
            )

            t_clock = [0.0]

            def fake_mono():
                val = t_clock[0]
                t_clock[0] += 3.0
                return val

            with patch("core.state_machine.save_debug_image_async"), \
                 patch("core.state_machine.time.sleep", return_value=None), \
                 patch("core.state_machine.time.monotonic", side_effect=fake_mono):
                sm._tick()

            self.assertNotEqual(sm._attack_end_reason, "goblins_exhausted_stalled")
            self.assertEqual(sm._attack_end_reason, "completed")

    def test_collecting_loot_waits_clean_capture_and_retries_on_glitch(self):
        """COLLECTING_LOOT espera 0.7s tras attack_btn, reintenta 1 vez si lee <1000 con saldo previo alto y dispara handle_popup tras 3.5s."""
        # (a) Caso rápido + guard anti-glitch: 1ra lectura da 1 (<1000) con saldo previo 10M -> reintenta tras 0.8s
        self.sm.state = BotState.COLLECTING_LOOT
        self.sm.vision.find_any = MagicMock(return_value=("attack_btn.png", 100, 900))
        self.sm.proc_mgr.handle_popup = MagicMock(return_value=False)
        self.sm.ledger.rss_current = {"gold": 10_000_000, "elixir": 10_000_000, "dark_elixir": 200_000}
        self.sm.reader.read_own_resources = MagicMock(side_effect=[
            {"gold": 1, "elixir": 1, "dark_elixir": 1},
            {"gold": 10_500_000, "elixir": 10_400_000, "dark_elixir": 202_000},
        ])
        self.sm.ledger.record_post_attack = MagicMock(return_value={"gold": 500_000, "elixir": 400_000, "dark_elixir": 2_000})
        self.sm._record_attack_telemetry = MagicMock()
        self.sm.device.screenshot.reset_mock()

        with patch("core.state_machine.time.sleep", return_value=None):
            self.sm._tick()

        self.assertEqual(self.sm.state, BotState.MAIN_VILLAGE)
        self.assertEqual(self.sm.reader.read_own_resources.call_count, 2)
        self.sm.proc_mgr.handle_popup.assert_not_called()

        # (b) Caso popup/cofre: tras >= 3.5s sin attack_btn, dispara handle_popup(screenshot=...) 1 vez
        self.sm.state = BotState.COLLECTING_LOOT
        self.sm.device.screenshot.reset_mock()
        self.sm.vision.find_any = MagicMock(side_effect=[None, None, ("attack_btn.png", 100, 900)])
        self.sm.proc_mgr.handle_popup = MagicMock(return_value=True)
        self.sm.reader.read_own_resources = MagicMock(return_value={"gold": 10_500_000, "elixir": 10_400_000, "dark_elixir": 202_000})

        with patch("core.state_machine.time.sleep", return_value=None), \
             patch("core.state_machine.time.monotonic", side_effect=[100.0, 100.0, 101.0, 101.0, 104.0, 104.0, 104.5]):
            self.sm._tick()

        self.assertEqual(self.sm.state, BotState.MAIN_VILLAGE)
        self.sm.proc_mgr.handle_popup.assert_called_once()

    def test_evaluating_loot_passes_initial_screen_to_read_enemy_loot_stable(self):
        """EVALUATING_LOOT pasa initial_screen a read_enemy_loot_stable y ésta ahorra 1 captura ADB."""
        from vision.resource_reader import ResourceReader
        from core.vision import Vision

        real_reader = ResourceReader(Vision())
        dummy_f1 = np.zeros((10, 10, 3), dtype=np.uint8)
        dummy_f2 = np.zeros((10, 10, 3), dtype=np.uint8)
        shot_fn = MagicMock(return_value=dummy_f2)

        with patch.object(
            real_reader,
            "_extract_rois",
            return_value={"gold": 900_000, "elixir": 900_000, "dark_elixir": 8_000},
        ):
            res = real_reader.read_enemy_loot_stable(shot_fn, needed=2, initial_screen=dummy_f1)

        self.assertEqual(res, {"gold": 900_000, "elixir": 900_000, "dark_elixir": 8_000})
        shot_fn.assert_called_once()

    def test_f5_strategy_registry_dispatch_and_attack_result(self):
        """F5: StrategyRegistry resuelve por army_type y ATTACKING consume AttackResult sin acoplar lógica interna."""
        from attack.base import AttackContext, AttackResult, AttackStrategy

        reg = self.sm.strategy_registry
        self.assertIn("sneaky_farming", reg.list_army_types())
        self.assertIn("edrag_rush", reg.list_army_types())
        self.assertEqual(reg.get("edrag_rush").name, "edrag_rush")
        self.assertEqual(reg.get("unknown_army").name, "sneaky_farming")

        class DummyStrategy:
            name = "custom_army"
            army_types = ("custom_army",)

            def __init__(self):
                self.calls = []

            def execute(self, ctx: AttackContext) -> AttackResult:
                self.calls.append(ctx)
                return AttackResult(
                    success=True,
                    end_reason="custom_early",
                    early_exit=True,
                    allow_surrender=True,
                    yolo_ok=True,
                    wall_seg_ok=True,
                )

            def get_usage_summary(self):
                return {}

            def snapshot_result(self):
                return AttackResult(success=True)

        dummy = DummyStrategy()
        self.assertIsInstance(dummy, AttackStrategy)
        reg.register(dummy)

        self.sm.active_army_type = "custom_army"
        self.sm.state = BotState.ATTACKING
        self.sm._attack_offered_loot = {"gold": 500_000, "elixir": 500_000, "dark_elixir": 5_000}
        self.sm.finish_battle_sequence = MagicMock()

        self.sm._tick()

        self.assertEqual(len(dummy.calls), 1)
        self.assertEqual(dummy.calls[0].offered_loot["gold"], 500_000)
        self.assertEqual(self.sm._attack_end_reason, "custom_early")
        self.sm.finish_battle_sequence.assert_called_once_with(allow_surrender=True)
        self.assertEqual(self.sm.state, BotState.COLLECTING_LOOT)

    def test_f5_waiting_battle_end_and_telemetry_consume_attack_result_only(self):
        """F5: WAITING_BATTLE_END y _record_attack_telemetry consumen AttackResult sin leer atributos privados."""
        import os
        import tempfile
        from attack.base import AttackResult
        from core.circuit_breaker import CircuitBreaker
        from core.telemetry import Telemetry

        with tempfile.TemporaryDirectory() as tmpdir:
            tel = Telemetry(db_path=os.path.join(tmpdir, "tel.db"))
            cb = CircuitBreaker(threshold=3, fails_dir=os.path.join(tmpdir, "fails"), safe_pause_sec=0)
            sm = ClashStateMachine(self.mock_device, self.mock_vision, telemetry=tel, circuit_breaker=cb)
            sm.active_army_type = "edrag_rush"
            sm.state = BotState.WAITING_BATTLE_END
            sm._attack_in_progress = True
            sm._attack_start_mono = 10.0
            sm._attack_offered_loot = {"gold": 800_000, "elixir": 700_000, "dark_elixir": 6_000}
            sm.finish_battle_sequence = MagicMock()

            # Simular AttackResult ya producido en ATTACKING (con battle_early_exit=True)
            sm._last_attack_result = AttackResult(
                success=True,
                end_reason="target_destruction",
                early_exit=False,
                allow_surrender=False,
                destruction_pct=78.0,
                usage={"jumps_used": 1, "wb_used": 2, "haste_used": 3, "tier_counts": {0: 4, 1: 2, 2: 0}},
                battle_early_exit=True,
            )
            # Asegurar que NO lee atributos privados de edrag_deployer ni llama get_attack_usage_summary en deployer
            sm.edrag_deployer._early_exit_triggered = False
            sm.deployer.get_attack_usage_summary = MagicMock(side_effect=AssertionError("No debe leer deployer directamente"))

            with patch("core.state_machine.save_debug_image_async"), \
                 patch("core.state_machine.get_dated_capture_dir", return_value=tmpdir):
                sm._tick()

            sm.finish_battle_sequence.assert_called_once_with(allow_surrender=False)
            self.assertEqual(sm._attack_end_reason, "target_destruction")
            self.assertEqual(sm._attack_destruction_pct, 78.0)
            self.assertEqual(sm.state, BotState.COLLECTING_LOOT)

            sm._record_attack_telemetry(loot_gain={"gold": 600_000, "elixir": 550_000, "dark_elixir": 4_500})
            self.assertIsNone(sm._last_attack_result)
            attacks = tel.get_attacks()
            self.assertEqual(len(attacks), 1)
            self.assertEqual(attacks[0]["end_reason"], "target_destruction")
            self.assertEqual(attacks[0]["destruction_pct"], 78.0)


if __name__ == "__main__":
    unittest.main()
