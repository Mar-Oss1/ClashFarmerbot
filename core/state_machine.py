import os
import time
from enum import Enum, auto

from core.config import SETTINGS
from core.device import Device
from core.vision import Vision, build_dated_capture_path, get_dated_capture_dir, save_debug_image_async
from core.ledger import Ledger
from core.process_manager import ProcessManager
from vision.resource_reader import ResourceReader
from vision.damage_reader import DamageReader
from vision.army_checker import ArmyChecker
from attack.base import AttackContext, AttackResult
from attack.deployment_strategy import DeploymentStrategy
from attack.edrag_strategy import EDragStrategy
from attack.registry import StrategyRegistry, build_default_registry
from humanizer.behavior import HumanBehavior
from core.logger import get_logger
from core.wall_upgrader import WallUpgrader
from core.ui_cache import UICache
from core.telemetry import Telemetry
from core.circuit_breaker import CircuitBreaker
import random
from core import config

log = get_logger("state_machine")


class BotState(Enum):
    ENSURE_GAME_READY = auto()
    MAIN_VILLAGE = auto()
    SEARCHING_MATCH = auto()
    EVALUATING_LOOT = auto()
    ATTACKING = auto()
    WAITING_BATTLE_END = auto()
    COLLECTING_LOOT = auto()
    ERROR_RECOVERY = auto()


class ClashStateMachine:
    def __init__(
        self,
        device: Device,
        vision: Vision,
        telemetry: Telemetry | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        session_limits: dict | None = None,
        human_breaks: dict | None = None,
    ):
        self.device = device
        self.vision = vision
        self.ledger = Ledger()
        self.proc_mgr = ProcessManager(device, vision)
        self.reader = ResourceReader(vision)
        self.damage_reader = DamageReader()
        self.army = ArmyChecker(vision)
        self.deployer = DeploymentStrategy(device, vision, self.army)
        self.edrag_deployer = EDragStrategy(device, vision, army_checker=self.army)
        self.strategy_registry: StrategyRegistry = build_default_registry(
            device,
            vision,
            self.army,
            sneaky_strategy=self.deployer,
            edrag_strategy=self.edrag_deployer,
        )
        self._last_attack_result: AttackResult | None = None
        self.active_army_type = "sneaky_farming"
        self.wall_upgrader = WallUpgrader(device, vision)
        self.ui_cache = UICache()
        self.telemetry = telemetry if telemetry is not None else Telemetry()
        self.circuit_breaker = circuit_breaker if circuit_breaker is not None else CircuitBreaker()
        self._session_limits_override = session_limits
        self._human_breaks_override = human_breaks

        self._stop_requested = False
        self.last_stop_reason: str | None = None
        self._session_id: int | None = None

        # Estado de telemetría del ataque en curso
        self._attack_in_progress: bool = False
        self._attack_start_mono: float | None = None
        self._attack_strategy: str = self.active_army_type
        self._attack_next_count: int = 0
        self._attack_destruction_pct: float | None = None
        self._attack_end_reason: str = "completed"
        self._attack_offered_loot: dict[str, int] | None = None

        # Pausas humanas entre ataques (solo en MAIN_VILLAGE)
        self.breaks_taken: int = 0
        self._next_break_ts: float = 0.0
        self._next_hourly_break_ts: float = 0.0
        self._schedule_next_break()
        self._schedule_next_hourly_break()

        # Fallbacks / pausa segura de Circuit Breaker
        self._yolo_fallback_active: bool = False
        self._wall_seg_fallback_active: bool = False
        self._safe_pause_active: bool = False

        self.state = BotState.ENSURE_GAME_READY

        # Templates (resueltos uniformemente respecto a PROJECT_ROOT)
        self.tpl_attack_btns = self._filter_existing_templates([
            "assets/buttons/attack_btn.png",
            "assets/buttons/attack_btn_event.png",
            "assets/buttons/battle_text.png",
        ])
        self.tpl_find_match = self._resolve_project_path("assets/buttons/find_match_btn.png")
        self.tpl_attack_confirms = self._filter_existing_templates([
            "assets/buttons/attack_btn_confirm.png",
            "assets/buttons/confirm_attack_btn.png",
        ])
        self.tpl_next = self._resolve_project_path("assets/buttons/next_btn.png")
        self.tpl_end_battle = self._resolve_project_path("assets/buttons/end_battle.png")
        self.tpl_surrender_battle = self._resolve_project_path("assets/buttons/surrender_battle.png")
        self.tpl_confirm_end = self._resolve_project_path("assets/buttons/confirm_end.png")
        self.tpl_okay_surrender = self._resolve_project_path("assets/buttons/okay_btn.png")
        self.tpl_return_home = self._resolve_project_path("assets/buttons/return_home.png")
        raw_return_homes = [
            "assets/buttons/return_home.png",
            "assets/buttons/return_home_event.png",
        ]
        self.tpl_return_homes = self._filter_existing_templates(raw_return_homes)
        self.tpl_claim_rewards = self._filter_existing_templates([
            "assets/buttons/claim_reward_btn.png",
            "assets/buttons/claim_reward_text.png",
        ])

    @staticmethod
    def _resolve_project_path(path: str) -> str:
        """Resuelve una ruta relativa contra `config.PROJECT_ROOT` evitando depender del cwd."""
        if os.path.isabs(path):
            return os.path.normpath(path)
        return os.path.normpath(os.path.join(config.PROJECT_ROOT, path))

    def _filter_existing_templates(self, raw_paths: list[str]) -> list[str]:
        """Resuelve rutas contra `PROJECT_ROOT` y conserva las existentes (con fallback a la primera)."""
        resolved = [self._resolve_project_path(p) for p in raw_paths]
        existing = [p for p in resolved if os.path.exists(p)]
        if existing:
            return existing
        return resolved[:1] if resolved else []

    def ensure_tooltip_cached(self):
        """
        Lee y almacena en caché de sesión la capacidad máxima real de almacenes,
        la producción por hora y los saldos de tesorería (In Treasury) al iniciar
        sesión o arrancar el bot. Si la lectura falla, aplica el fallback oficial TH18.
        """
        if self.ledger.tooltip_cached:
            return

        log.info("🔍 Iniciando lectura de tooltips de capacidad al arranque del bot...")
        try:
            tooltip_data = self.reader.read_all_resource_tooltips(self.device)
            self.ledger.record_tooltip_data(tooltip_data)
        except Exception as e:
            log.warning("⚠️ Error en lectura interactiva de tooltips: %s. Aplicando fallback canónico TH18.", e)
            self.ledger.set_fallback_capacities(th_level=18)

    def _wait_and_tap_return_home(self, timeout: float = 8.0) -> bool:
        """
        Tras interactuar con un modal o cofre de evento al final de la batalla,
        espera y pulsa el botón Return Home para garantizar el regreso a la aldea principal.
        Verifica primero si la aldea ya está lista para salir al instante y evitar taps fantasma.
        """
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            s = self.device.screenshot()
            # Salir al instante si al cerrar el cofre ya volvimos directo a la aldea
            if self.proc_mgr.is_village_ready(s):
                log.info("🏰 Aldea detectada visible y lista tras reclamar cofre. Retorno confirmado al instante.")
                self.circuit_breaker.record_success("return_home")
                return True

            match_ret = self.vision.find_any(s, self.tpl_return_homes, threshold=0.72, zona="MITAD_INFERIOR")
            if match_ret:
                log.info("🎯 Botón Return Home detectado en (%d, %d). Volviendo a la aldea...", match_ret[1], match_ret[2])
                self.circuit_breaker.record_success("return_home")
                self.device.tap(match_ret[1], match_ret[2], humanize=False)
                time.sleep(1.0)
                return True
            time.sleep(0.3)

        s_final = self.device.screenshot()
        if self.proc_mgr.is_village_ready(s_final):
            log.info("🏰 Aldea lista tras timeout. Retorno confirmado sin usar UI Cache.")
            self.circuit_breaker.record_success("return_home")
            return True

        tripped = self.circuit_breaker.record_failure(
            "return_home", screen=s_final, reason="Return Home template missing (fallback UI Cache)"
        )
        cached_ret = self.ui_cache.get_pos("return_home_btn", self.device.width, self.device.height)
        log.info("🎯 Pulsando Return Home usando UI Cache en %s...", cached_ret)
        self.device.tap(cached_ret[0], cached_ret[1], humanize=False)
        time.sleep(1.0)
        if tripped:
            self._activate_safe_pause("circuit_breaker_return_home")
        return True

    def finish_battle_sequence(self, allow_surrender: bool = False):
        """
        Secuencia completa de cierre de batalla:
        1. Comprobar si 'Return Home' ya está en pantalla.
        2. Si allow_surrender=True:
           - Rendición ultrarrápida sin esperas previas: pulsa botón de fin/rendición,
             confirma diálogo si aparece y pulsa Return Home con muestreo instantáneo.
        3. Si allow_surrender=False:
           - Espera pasiva y segura hasta que Return Home aparezca naturalmente.
        """
        log.info("🏁 Finalizando batalla y esperando Return Home (allow_surrender=%s)...", allow_surrender)
        screen = self.device.screenshot()

        # Si ya estamos en la pantalla de resultados con Return Home o Claim Reward de evento
        match_reward = self.vision.find_any(screen, self.tpl_claim_rewards, threshold=0.72, zona="MITAD_INFERIOR")
        if match_reward:
            log.info("🎁 Botón de evento 'Claim Reward' detectado en (%d, %d). Reclamando cofre...", match_reward[1], match_reward[2])
            self.device.tap(match_reward[1], match_reward[2], humanize=False)
            time.sleep(2.0)
            self.proc_mgr.handle_chest_reward_sequence(wait_for_chest=True)
            self._wait_and_tap_return_home()
            return

        match_ret = self.vision.find_any(screen, self.tpl_return_homes, threshold=0.72, zona="MITAD_INFERIOR")
        if match_ret:
            log.info("🎯 Botón Return Home detectado en (%d, %d). Volviendo a la aldea al instante...", match_ret[1], match_ret[2])
            self.circuit_breaker.record_success("return_home")
            self.device.tap(match_ret[1], match_ret[2], humanize=False)
            time.sleep(1.0)
            return

        if not allow_surrender:
            log.info("🛡️ Protección activa: Prohibido pulsar Surrender. Esperando aparición natural de Return Home / Claim Reward...")
            t_nat = time.monotonic()
            while time.monotonic() - t_nat < 15.0:
                s_nat = self.device.screenshot()
                match_reward = self.vision.find_any(s_nat, self.tpl_claim_rewards, threshold=0.72, zona="MITAD_INFERIOR")
                if match_reward:
                    log.info("🎁 Botón de evento 'Claim Reward' detectado en (%d, %d). Reclamando cofre...", match_reward[1], match_reward[2])
                    self.device.tap(match_reward[1], match_reward[2], humanize=False)
                    time.sleep(2.0)
                    self.proc_mgr.handle_chest_reward_sequence(wait_for_chest=True)
                    self._wait_and_tap_return_home()
                    return

                match_ret = self.vision.find_any(s_nat, self.tpl_return_homes, threshold=0.72, zona="MITAD_INFERIOR")
                if match_ret:
                    log.info("🎯 Botón Return Home detectado en (%d, %d). Volviendo a la aldea...", match_ret[1], match_ret[2])
                    self.circuit_breaker.record_success("return_home")
                    HumanBehavior.reaction_delay()
                    self.device.tap(match_ret[1], match_ret[2])
                    time.sleep(1.2)
                    return
                time.sleep(0.30)

            log.warning("⚠️ Return Home / Claim Reward no apareció tras espera; intentando tecla BACK suave...")
            s_nat_fail = self.device.screenshot()
            tripped = self.circuit_breaker.record_failure(
                "return_home", screen=s_nat_fail, reason="Return Home / Claim Reward natural timeout"
            )
            self.device.d.press("back")
            time.sleep(2.0)
            if tripped:
                self._activate_safe_pause("circuit_breaker_return_home")
            return

        # ⚡ MODO RENDICIÓN ULTRARRÁPIDA (allow_surrender=True)
        # Pulsar de inmediato el botón de fin de batalla (End Battle o Surrender) mediante UI Cache
        surrender_pos = self.vision.find_template_cached(
            screen, self.tpl_end_battle, cache_name="surrender_btn", ui_cache=self.ui_cache,
            threshold=0.70, zona="ESQUINA_INF_IZQ"
        )
        if not surrender_pos:
            surrender_pos = self.vision.find_template_cached(
                screen, self.tpl_surrender_battle, cache_name="surrender_btn", ui_cache=self.ui_cache,
                threshold=0.70, zona="ESQUINA_INF_IZQ"
            )
        if not surrender_pos:
            # Coordenada calibrada en UI Cache para botón de rendición
            surrender_pos = self.ui_cache.get_pos("surrender_btn", self.device.width, self.device.height)

        log.info("🎯 Rendición ultrarrápida: Pulsando botón de fin de batalla en %s...", surrender_pos)
        self.device.tap(surrender_pos[0], surrender_pos[1], humanize=False)
        time.sleep(0.30)

        # Confirmar diálogo central si aparece (Okay o Confirm)
        s_dlg = self.device.screenshot()
        confirm_pos = self.vision.find_template_cached(
            s_dlg, self.tpl_okay_surrender, cache_name="confirm_surrender_btn", ui_cache=self.ui_cache,
            threshold=0.70, zona="CENTRO"
        )
        if not confirm_pos:
            confirm_pos = self.vision.find_template_cached(
                s_dlg, self.tpl_confirm_end, cache_name="confirm_surrender_btn", ui_cache=self.ui_cache,
                threshold=0.70, zona="CENTRO"
            )
        if not confirm_pos:
            confirm_pos = self.ui_cache.get_pos("confirm_surrender_btn", self.device.width, self.device.height)

        if confirm_pos:
            log.info("🎯 Confirmando rendición inmediatamente en %s...", confirm_pos)
            self.device.tap(confirm_pos[0], confirm_pos[1], humanize=False)
            time.sleep(0.5)

        # Esperar Return Home o Claim Reward con muestreo rápido y UI Cache
        t_ret = time.monotonic()
        saved_return_event = False
        while time.monotonic() - t_ret < 10.0:
            s_ret = self.device.screenshot()

            # 1. Comprobar botón Claim Reward de cofre de evento
            match_reward = self.vision.find_any(
                s_ret, self.tpl_claim_rewards, threshold=0.72, zona="MITAD_INFERIOR"
            )
            if match_reward:
                log.info("🎁 Botón de evento 'Claim Reward' detectado en (%d, %d). Reclamando cofre...", match_reward[1], match_reward[2])
                save_debug_image_async(
                    build_dated_capture_path("return_home_screen_event.png", base_dir=self._resolve_project_path("logs/runs")),
                    s_ret,
                )
                self.device.tap(match_reward[1], match_reward[2], humanize=False)
                time.sleep(2.0)
                self.proc_mgr.handle_chest_reward_sequence(wait_for_chest=True)
                self._wait_and_tap_return_home()
                return

            # 2. Comprobar botón Return Home estándar o de evento
            match_ret = self.vision.find_any(
                s_ret, self.tpl_return_homes, threshold=0.72, zona="MITAD_INFERIOR"
            )
            if match_ret:
                log.info("🎯 Botón Return Home detectado en (%d, %d). Volviendo a la aldea al instante...", match_ret[1], match_ret[2])
                self.circuit_breaker.record_success("return_home")
                save_debug_image_async(
                    build_dated_capture_path("return_home_screen_event.png", base_dir=self._resolve_project_path("logs/runs")),
                    s_ret,
                )
                self.device.tap(match_ret[1], match_ret[2], humanize=False)
                time.sleep(1.0)
                return

            if (time.monotonic() - t_ret >= 3.0) and not saved_return_event and s_ret is not None:
                save_debug_image_async(
                    build_dated_capture_path("return_home_screen_event.png", base_dir=self._resolve_project_path("logs/runs")),
                    s_ret,
                )
                saved_return_event = True

            time.sleep(0.25)

        log.warning("⚠️ No se encontró botón Return Home tras rendición por template. Guardando captura de evento y usando UI Cache...")
        s_final = self.device.screenshot()
        tripped = self.circuit_breaker.record_failure(
            "return_home", screen=s_final, reason="Return Home template missing post-surrender"
        )
        save_debug_image_async(
            build_dated_capture_path("return_home_screen_event.png", base_dir=self._resolve_project_path("logs/runs")),
            s_final,
        )
        cached_ret = self.ui_cache.get_pos("return_home_btn", self.device.width, self.device.height)
        log.info("🎯 Pulsando Return Home usando UI Cache en %s...", cached_ret)
        self.device.tap(cached_ret[0], cached_ret[1], humanize=False)
        time.sleep(1.0)
        if tripped:
            self._activate_safe_pause("circuit_breaker_return_home")

    def clean_surrender(self):
        """Secuencia controlada de rendicion sin matar la app."""
        self.finish_battle_sequence(allow_surrender=True)

    def _get_session_limits_cfg(self) -> dict:
        if isinstance(self._session_limits_override, dict):
            return self._session_limits_override
        return SETTINGS.get("session_limits", {}) if isinstance(SETTINGS, dict) else {}

    def _get_human_breaks_cfg(self) -> dict:
        if isinstance(self._human_breaks_override, dict):
            return self._human_breaks_override
        return SETTINGS.get("human_breaks", {}) if isinstance(SETTINGS, dict) else {}

    def check_session_limits(
        self, max_attacks_override: int | None = None, now: float | None = None
    ) -> str | None:
        """
        Evalúa límites de sesión ("Modo Misión").
        Cualquier límite en 0 o None se considera desactivado.
        Retorna `stop_reason` si algún límite se cumplió, o None en caso contrario.
        """
        limits = self._get_session_limits_cfg()

        raw_max_atk = (
            max_attacks_override
            if max_attacks_override is not None
            else limits.get("max_attacks")
        )
        if raw_max_atk is not None and int(raw_max_atk) > 0:
            max_atk = int(raw_max_atk)
            if self.ledger.attacks_completed >= max_atk:
                return f"max_attacks_reached ({self.ledger.attacks_completed}/{max_atk})"

        raw_max_dur = limits.get("max_duration_min")
        if raw_max_dur is not None and float(raw_max_dur) > 0:
            cur_time = float(now if now is not None else time.time())
            elapsed_min = max(0.0, (cur_time - self.ledger.start_time) / 60.0)
            if elapsed_min >= float(raw_max_dur):
                return f"max_duration_reached ({elapsed_min:.1f}/{float(raw_max_dur):.1f} min)"

        profit = self.ledger.total_profit
        targets = (
            ("target_gold", "gold", "target_gold_reached"),
            ("target_elixir", "elixir", "target_elixir_reached"),
            ("target_dark", "dark_elixir", "target_dark_reached"),
        )
        for cfg_key, profit_key, reason_prefix in targets:
            raw_target = limits.get(cfg_key)
            if raw_target is not None and int(raw_target) > 0:
                cur_val = int(profit.get(profit_key, 0))
                if cur_val >= int(raw_target):
                    return f"{reason_prefix} ({cur_val}/{int(raw_target)})"

        return None

    def _schedule_next_break(self, now: float | None = None) -> float:
        cfg = self._get_human_breaks_cfg()
        rng = cfg.get("interval_min_range", [35, 50])
        lo_min = float(rng[0]) if isinstance(rng, (list, tuple)) and len(rng) >= 1 else 35.0
        hi_min = float(rng[1]) if isinstance(rng, (list, tuple)) and len(rng) >= 2 else lo_min
        if hi_min < lo_min:
            hi_min = lo_min
        interval_sec = random.uniform(max(0.0, lo_min) * 60.0, max(0.0, hi_min) * 60.0)
        base = float(now if now is not None else time.monotonic())
        self._next_break_ts = base + interval_sec
        return self._next_break_ts

    def _schedule_next_hourly_break(self, now: float | None = None) -> float:
        base = float(now if now is not None else time.monotonic())
        self._next_hourly_break_ts = base + 3600.0
        return self._next_hourly_break_ts

    def _resolve_hourly_break_minutes(self, cfg: dict) -> float | None:
        raw = cfg.get("hourly_break_minutes")
        if raw is None and self._human_breaks_override is None and isinstance(SETTINGS, dict):
            raw = SETTINGS.get("hourly_break_minutes")
        if raw is None:
            return None
        if isinstance(raw, (list, tuple)):
            if not raw:
                return None
            lo = float(raw[0])
            hi = float(raw[1]) if len(raw) >= 2 else lo
            if hi < lo:
                hi = lo
            if hi <= 0:
                return None
            return random.uniform(max(0.0, lo), hi)
        val = float(raw)
        return val if val > 0 else None

    def _sleep_break_seconds(self, dur_sec: float) -> float:
        slept = 0.0
        while slept < dur_sec and not self._stop_requested:
            step = min(1.0, dur_sec - slept)
            time.sleep(step)
            slept += step
        return slept

    def maybe_take_human_break(self, now: float | None = None) -> bool:
        """
        Ejecuta una pausa humana únicamente en aldea principal (MAIN_VILLAGE) entre ataques.
        Nunca se dispara durante matchmaking ni combate.
        """
        cfg = self._get_human_breaks_cfg()
        if not cfg.get("enabled", False):
            return False
        if self.state != BotState.MAIN_VILLAGE:
            return False

        cur_now = float(now if now is not None else time.monotonic())

        hourly_min = self._resolve_hourly_break_minutes(cfg)
        if hourly_min is not None and cur_now >= self._next_hourly_break_ts:
            dur_sec = hourly_min * 60.0
            log.info("☕ Descanso horario programado (%.1f min) tras 1h de farmeo en aldea principal...", dur_sec / 60.0)
            slept = self._sleep_break_seconds(dur_sec)
            self.breaks_taken += 1
            self._schedule_next_hourly_break(now=cur_now + slept)
            self._schedule_next_break(now=cur_now + slept)
            return True

        if cur_now < self._next_break_ts:
            return False

        rng = cfg.get("duration_min_range", [3, 8])
        lo_min = float(rng[0]) if isinstance(rng, (list, tuple)) and len(rng) >= 1 else 3.0
        hi_min = float(rng[1]) if isinstance(rng, (list, tuple)) and len(rng) >= 2 else lo_min
        if hi_min < lo_min:
            hi_min = lo_min
        dur_sec = random.uniform(max(0.0, lo_min) * 60.0, max(0.0, hi_min) * 60.0)

        log.info("☕ Pausa humana programada (%.1f min) en aldea principal...", dur_sec / 60.0)
        slept = self._sleep_break_seconds(dur_sec)

        self.breaks_taken += 1
        self._schedule_next_break(now=cur_now + slept)
        return True

    def _activate_safe_pause(self, reason: str, sleep_sec: float | None = None) -> None:
        """Activa pausa segura y solicita detención ordenada para evitar ciclos infinitos."""
        self._safe_pause_active = True
        self.last_stop_reason = reason
        self._stop_requested = True
        pause = float(sleep_sec if sleep_sec is not None else self.circuit_breaker.safe_pause_sec)
        log.error("🛑 [CIRCUIT BREAKER] Activando pausa segura (%s, espera %.1fs)...", reason, pause)
        if pause > 0:
            time.sleep(pause)

    def report_detector_status(
        self, name: str, ok: bool, screen=None, reason: str = ""
    ) -> bool:
        """Registra resultado de un detector (yolo, wall_seg) y activa fallback si abre circuito."""
        if ok:
            self.circuit_breaker.record_success(name)
            return False

        tripped = self.circuit_breaker.record_failure(name, screen=screen, reason=reason)
        if tripped:
            if name == "yolo":
                self._yolo_fallback_active = True
                if hasattr(self, "deployer"):
                    self.deployer._yolo_circuit_open = True
                if hasattr(self, "edrag_deployer"):
                    self.edrag_deployer._yolo_circuit_open = True
                log.warning("🛡️ [CIRCUIT BREAKER] Fallback YOLO activado (HSV / borde ciego).")
            elif name == "wall_seg":
                self._wall_seg_fallback_active = True
                try:
                    from vision.wall_compartments import set_wall_seg_circuit_open
                    set_wall_seg_circuit_open(True)
                except Exception:
                    pass
                log.warning("🛡️ [CIRCUIT BREAKER] Fallback wall_seg activado (raycast).")
            else:
                self._activate_safe_pause(f"circuit_breaker_{name}")
        return tripped

    def _record_attack_telemetry(
        self,
        loot_gain: dict[str, int] | None = None,
        end_reason: str | None = None,
    ) -> None:
        """Registra el ataque en SQLite sin bloquear ni interrumpir la máquina de estados."""
        try:
            gain = loot_gain or {}
            offered = getattr(self, "_attack_offered_loot", None) or {}
            offered_ge = int(offered.get("gold") or 0) + int(offered.get("elixir") or 0)
            stolen_ge = int(gain.get("gold", 0) or 0) + int(gain.get("elixir", 0) or 0)
            last_res = getattr(self, "_last_attack_result", None)
            if isinstance(last_res, AttackResult) and isinstance(last_res.usage, dict):
                usage = last_res.usage
            elif hasattr(self, "strategy_registry"):
                usage = self.strategy_registry.get(self.active_army_type).get_usage_summary()
            else:
                usage = {}
            log.info(
                "📊 [RESUMEN ATAQUE] ofrecido=%s vs robado=%s | saltos=%d | wb=%d | aceleraciones=%d | tier_counts=%s",
                f"{offered_ge:,}",
                f"{stolen_ge:,}",
                int(usage.get("jumps_used", 0)),
                int(usage.get("wb_used", 0)),
                int(usage.get("haste_used", 0)),
                usage.get("tier_counts", {}),
            )
            duration_s = (
                max(0.0, time.monotonic() - self._attack_start_mono)
                if self._attack_start_mono is not None
                else 0.0
            )
            self.telemetry.record_attack(
                strategy=self._attack_strategy or self.active_army_type,
                loot_gold=int(gain.get("gold", 0) or 0),
                loot_elixir=int(gain.get("elixir", 0) or 0),
                loot_dark=int(gain.get("dark_elixir", 0) or 0),
                duration_s=duration_s,
                destruction_pct=self._attack_destruction_pct,
                next_count=self._attack_next_count,
                end_reason=end_reason or self._attack_end_reason or "completed",
                session_id=self._session_id,
            )
        except Exception as exc:
            log.warning("⚠️ Error inesperado registrando telemetría de ataque: %s", exc)
        finally:
            self._attack_in_progress = False
            self._attack_start_mono = None
            self._attack_next_count = 0
            self._attack_destruction_pct = None
            self._attack_end_reason = "completed"
            self._last_attack_result = None
            self._attack_offered_loot = None

    def run_forever(self, max_attacks: int | None = None):
        log.info("Iniciando bucle de control CLASH_FARMER_BOT_V2 (máx ataques: %s)...", max_attacks or "infinito")
        self._stop_requested = False
        self.last_stop_reason = None
        self._safe_pause_active = False
        self._schedule_next_break()
        self._schedule_next_hourly_break()
        self._session_id = self.telemetry.start_session(start_ts=self.ledger.start_time)

        try:
            while True:
                if self._stop_requested:
                    if not self.last_stop_reason:
                        self.last_stop_reason = "stop_requested"
                    log.info("🛑 Detención solicitada (%s). Saliendo del bucle.", self.last_stop_reason)
                    break

                # Solo detener por límites de sesión fuera de combate/recolección activa
                if self.state not in (
                    BotState.ATTACKING,
                    BotState.WAITING_BATTLE_END,
                    BotState.COLLECTING_LOOT,
                ):
                    limit_reason = self.check_session_limits(max_attacks_override=max_attacks)
                    if limit_reason:
                        self.last_stop_reason = limit_reason
                        log.info("🎯 Límite de sesión alcanzado: %s. Deteniendo bot de forma limpia.", limit_reason)
                        self.ledger.print_summary()
                        break

                try:
                    # Solo procesar popups genéricos en aldea/recuperación (evita capturas redundantes en matchmaking/combate)
                    if self.state in (BotState.ENSURE_GAME_READY, BotState.MAIN_VILLAGE, BotState.ERROR_RECOVERY):
                        if self.proc_mgr.handle_popup():
                            continue
                    self._tick()
                    if self._stop_requested:
                        if not self.last_stop_reason:
                            self.last_stop_reason = "stop_requested"
                        log.info("🛑 Detención solicitada (%s). Saliendo del bucle.", self.last_stop_reason)
                        break
                except KeyboardInterrupt:
                    self.last_stop_reason = "manual_interrupt"
                    log.info("Detencion manual solicitada.")
                    self.ledger.print_summary()
                    break
                except Exception as e:
                    log.error("Excepcion en estado %s: %s", self.state.name, e)
                    # Si falla durante batalla, terminar ordenadamente antes de reiniciar
                    if self.state in (BotState.ATTACKING, BotState.WAITING_BATTLE_END):
                        self.clean_surrender()
                        if self._attack_in_progress:
                            self._record_attack_telemetry(end_reason=f"aborted:{type(e).__name__}")
                    self.state = BotState.ERROR_RECOVERY
        finally:
            self.telemetry.end_session(
                session_id=self._session_id,
                stop_reason=self.last_stop_reason or "stopped",
                total_attacks=self.ledger.attacks_completed,
                total_gold=self.ledger.total_profit.get("gold", 0),
                total_elixir=self.ledger.total_profit.get("elixir", 0),
                total_dark=self.ledger.total_profit.get("dark_elixir", 0),
                start_ts=self.ledger.start_time,
            )

    def _tick(self):
        if self.state == BotState.ENSURE_GAME_READY:
            if self.proc_mgr.ensure_game_ready():
                self.state = BotState.MAIN_VILLAGE
            else:
                self.state = BotState.ERROR_RECOVERY

        elif self.state == BotState.MAIN_VILLAGE:
            # Pausa humana programada (solo en aldea principal entre ataques)
            if self.maybe_take_human_break() and self._stop_requested:
                return

            # Lectura de tooltips única al inicio de sesión / arranque (en caché para evitar latencias en ataques)
            if not self.ledger.tooltip_cached:
                self.ensure_tooltip_cached()

            screen = self.device.screenshot()
            own_rss = self.reader.read_own_resources(screen)
            self.ledger.record_initial_snapshot(own_rss)
            self.ledger.rss_current = own_rss

            # Evaluar trigger del 90% (y doble tanda secuencial si ambos superan umbral)
            econ = SETTINGS.get("economy", {})
            wall_upgrade_enabled = bool(econ.get("wall_upgrade_enabled", econ.get("enable_wall_upgrade", False)))
            if wall_upgrade_enabled:
                res_sequence = self.ledger.get_wall_upgrade_resources_sequence()
                if res_sequence:
                    log.info("🧱 Disparador de mejora de muros activado para secuencia: %s", res_sequence)
                    res_results = self.wall_upgrader.upgrade_walls_sequence(res_sequence)
                    if any(res_results.values()):
                        return
            else:
                log.debug("🧱 Mejora de muros desactivada en configuración (wall_upgrade_enabled=False). Omitiendo.")

            if not self.army.can_start_battle(screen):
                log.info("Campamentos no listos. Pausa de 30s...")
                time.sleep(30)
                return

            attack_pos = None
            matched_attack_tpl = False
            for tpl in self.tpl_attack_btns:
                attack_pos = self.vision.find_template_cached(
                    screen, tpl, cache_name="attack_btn", ui_cache=self.ui_cache,
                    threshold=0.74, zona="ESQUINA_INF_IZQ"
                )
                if attack_pos:
                    matched_attack_tpl = True
                    break
            if not attack_pos and self.ui_cache.enabled:
                attack_pos = self.ui_cache.get_pos("attack_btn", self.device.width, self.device.height)
            if attack_pos:
                HumanBehavior.reaction_delay()
                self.device.tap(*attack_pos)

                find_pos = self.vision.wait_for_template(
                    self.device.screenshot, self.tpl_find_match, timeout=6, zona="COMPLETA",
                    cache_name="find_match_btn", ui_cache=self.ui_cache
                )
                if find_pos:
                    self.circuit_breaker.record_success("attack")
                    self._attack_next_count = 0
                    HumanBehavior.reaction_delay()
                    self.device.tap(*find_pos)
                    time.sleep(0.8)

                    # Esperar y confirmar ataque (botón que inicia la búsqueda de rivales/recursos)
                    confirm_pos = None
                    t_start = time.monotonic()
                    while time.monotonic() - t_start < 4.5:
                        s_confirm = self.device.screenshot()
                        match = self.vision.find_any(
                            s_confirm, self.tpl_attack_confirms, threshold=0.72, zona="MITAD_INFERIOR"
                        )
                        if match:
                            confirm_pos = (match[1], match[2])
                            self.ui_cache.update_pos("confirm_attack_btn", confirm_pos[0], confirm_pos[1], self.device.width, self.device.height)
                            break
                        time.sleep(0.25)

                    if confirm_pos:
                        log.info("🎯 Botón Confirm Attack detectado en %s. Iniciando búsqueda...", confirm_pos)
                        HumanBehavior.reaction_delay()
                        self.device.tap(*confirm_pos)
                    else:
                        # Clic directo de confirmación usando UI Cache
                        cached_conf = self.ui_cache.get_pos("confirm_attack_btn", self.device.width, self.device.height, jitter=4)
                        log.info("🎯 Ejecutando clic de confirmación de ataque usando UI Cache: %s...", cached_conf)
                        HumanBehavior.reaction_delay()
                        self.device.tap(*cached_conf)

                    self.state = BotState.SEARCHING_MATCH
                else:
                    log.warning("⚠️ No se detectó Find Match tras pulsar Attack (matched_tpl=%s).", matched_attack_tpl)
                    tripped = self.circuit_breaker.record_failure(
                        "attack", screen=screen, reason="Attack/FindMatch template missing"
                    )
                    if tripped:
                        self._activate_safe_pause("circuit_breaker_attack")
                        return
                    self.state = BotState.ENSURE_GAME_READY
            else:
                log.warning("⚠️ Botón Attack no detectado en la aldea (umbral 0.74). Revalidando estado del juego...")
                tripped = self.circuit_breaker.record_failure(
                    "attack", screen=screen, reason="Attack template not found"
                )
                if tripped:
                    self._activate_safe_pause("circuit_breaker_attack")
                    return
                self.state = BotState.ENSURE_GAME_READY


        elif self.state == BotState.SEARCHING_MATCH:
            log.info("Buscando rival...")
            next_pos = self.vision.wait_for_template(
                self.device.screenshot, self.tpl_next, timeout=25, zona="ESQUINA_INF_DER",
                cache_name="next_btn", ui_cache=self.ui_cache
            )
            if next_pos:
                self.circuit_breaker.record_success("next")
                # Espera configurable para que disipen nubes y termine el conteo
                wait_post_next = random.uniform(
                    config.LOOT_WAIT_AFTER_NEXT_MIN,
                    config.LOOT_WAIT_AFTER_NEXT_MAX,
                )
                log.info(f"[LOOT] Espera post-Next: {wait_post_next:.2f}s")
                time.sleep(wait_post_next)
                self.state = BotState.EVALUATING_LOOT
            else:
                log.warning("Timeout esperando boton Next.")
                screen_fail = self.device.screenshot()
                tripped = self.circuit_breaker.record_failure(
                    "next", screen=screen_fail, reason="Next template timeout"
                )
                if tripped:
                    self._activate_safe_pause("circuit_breaker_next")
                    return
                self.state = BotState.ERROR_RECOVERY
        elif self.state == BotState.EVALUATING_LOOT:
            # Lectura estable con banco de escalas (reutilizando captura inicial)
            screen = self.device.screenshot()
            self.active_army_type = self.army.detect_active_army_type(screen)
            loot = self.reader.read_enemy_loot_stable(self.device.screenshot, initial_screen=screen)

            # Ambos modos (sneaky_farming y edrag_rush / evento) usan los criterios configurados en loot_criteria (GUI)
            meets = self.reader.meets_attack_criteria(loot)

            if loot is not None and meets:
                if getattr(config, "SEARCH_ONLY", False):
                    log.info("🔎 [SEARCH_ONLY] Aldea apta encontrada — deteniendo ataque por modo solo búsqueda.")
                    self.last_stop_reason = "search_only"
                    self._stop_requested = True
                    return
                self._attack_in_progress = True
                self._attack_start_mono = time.monotonic()
                self._attack_strategy = self.active_army_type
                self._attack_destruction_pct = None
                self._attack_end_reason = "completed"
                self._attack_offered_loot = dict(loot) if isinstance(loot, dict) else None
                self.state = BotState.ATTACKING
            else:
                self.ledger.villages_skipped += 1
                self._attack_next_count += 1
                # Toque de latencia cero usando la posición en UI Cache
                next_pos = self.ui_cache.get_pos("next_btn", self.device.width, self.device.height, jitter=5)
                HumanBehavior.reaction_delay()
                self.device.tap(*next_pos)
                time.sleep(1.0)
                self.state = BotState.SEARCHING_MATCH

        elif self.state == BotState.ATTACKING:
            strategy = self.strategy_registry.get(self.active_army_type)
            ctx = AttackContext(
                device=self.device,
                vision=self.vision,
                army=self.army,
                settings=SETTINGS,
                offered_loot=self._attack_offered_loot,
                yolo_circuit_open=bool(self._yolo_fallback_active),
                attack_num=self.ledger.attacks_completed + 1,
            )
            result = strategy.execute(ctx)
            self._last_attack_result = result
            if result.end_reason and result.end_reason != "completed":
                self._attack_end_reason = result.end_reason

            # Monitoreo de salud de detectores (yolo / wall_seg) para Circuit Breaker
            if isinstance(result.yolo_ok, bool):
                fail_scr = None if result.yolo_ok else self.device.screenshot()
                self.report_detector_status("yolo", ok=result.yolo_ok, screen=fail_scr, reason="YOLO detector failed")

            if isinstance(result.wall_seg_ok, bool):
                fail_scr = None if result.wall_seg_ok else self.device.screenshot()
                self.report_detector_status("wall_seg", ok=result.wall_seg_ok, screen=fail_scr, reason="WallSeg detector failed")

            if result.success:
                if result.early_exit:
                    self.finish_battle_sequence(allow_surrender=result.allow_surrender)
                    self.state = BotState.COLLECTING_LOOT
                else:
                    self.state = BotState.WAITING_BATTLE_END
            else:
                self._attack_end_reason = "aborted_deploy_failed"
                self.clean_surrender()
                self.state = BotState.COLLECTING_LOOT

        elif self.state == BotState.WAITING_BATTLE_END:
            attack_res = getattr(self, "_last_attack_result", None)
            if not isinstance(attack_res, AttackResult):
                reg = getattr(self, "strategy_registry", None)
                if reg is None:
                    reg = build_default_registry(
                        getattr(self, "device", None),
                        getattr(self, "vision", None),
                        getattr(self, "army", None),
                        sneaky_strategy=getattr(self, "deployer", None),
                        edrag_strategy=getattr(self, "edrag_deployer", None),
                    )
                    self.strategy_registry = reg
                attack_res = reg.get(self.active_army_type).snapshot_result()

            if self.active_army_type == "edrag_rush":
                edrag_cfg = SETTINGS.get("attack", {}).get("edrag_rush", {})
                max_sec = edrag_cfg.get("max_battle_duration_sec", 150)
                stagnation_timeout = edrag_cfg.get("damage_stagnation_timeout_sec", 5.0)
                min_combat_sec = edrag_cfg.get("min_combat_duration_before_stagnation_sec", 12.0)
                target_destruction_pct = edrag_cfg.get("target_destruction_percent", 70)

                cur_atk = self.ledger.attacks_completed + 1
                runs_dir = str(get_dated_capture_dir(self._resolve_project_path("logs/runs")))

                # Si la estrategia ya activó salida anticipada (meta cumplida / fin / estancamiento durante oleadas)
                if attack_res.battle_early_exit:
                    allow_early = bool(attack_res.allow_surrender)
                    early_reason = attack_res.end_reason or "early_exit"
                    self._attack_end_reason = str(early_reason)
                    self._attack_destruction_pct = attack_res.destruction_pct
                    log.info(
                        "⚡ Salida ágil heredada de EDragStrategy (%s). Cerrando batalla de inmediato...",
                        early_reason,
                    )
                    s_end = self.device.screenshot()
                    if s_end is not None:
                        save_debug_image_async(os.path.join(runs_dir, f"battle_end_edrag_atk{cur_atk}.png"), s_end)
                    self.finish_battle_sequence(allow_surrender=allow_early)
                    self.state = BotState.COLLECTING_LOOT
                    return

                deploy_start_ts = attack_res.battle_deploy_start_ts
                t0 = float(deploy_start_ts) if isinstance(deploy_start_ts, (int, float)) else time.monotonic()

                log.info(
                    "🐉 Esperando combate E-Drag (máx %ds, meta %d%%, timeout estancamiento %.1fs tras %.1fs o Return Home natural)...",
                    max_sec, target_destruction_pct, stagnation_timeout, min_combat_sec
                )
                last_snap = 0.0

                last_damage: int | None = int(attack_res.destruction_pct) if attack_res.destruction_pct is not None else None
                inc_ts = attack_res.last_damage_increase_ts
                last_damage_increase_time = float(inc_ts) if isinstance(inc_ts, (int, float)) else t0
                early_exit_triggered = False
                edrag_end_reason = "timeout"
                atk_cfg = SETTINGS.get("attack", {})
                event_spam_mode = bool(atk_cfg.get("event_spam_mode", False))
                max_rem_pct = float(atk_cfg.get("event_spam_max_remaining_loot_pct", 0.20))
                initial_ge: int | None = None
                if isinstance(self._attack_offered_loot, dict):
                    g0 = self._attack_offered_loot.get("gold")
                    e0 = self._attack_offered_loot.get("elixir")
                    if g0 is not None and e0 is not None and (int(g0) + int(e0)) > 0:
                        initial_ge = int(g0) + int(e0)
                event_loot_streak = 0
                low_g = int(edrag_cfg.get("early_exit_low_loot_gold", atk_cfg.get("early_exit_low_loot_gold", 50000)))
                low_e = int(edrag_cfg.get("early_exit_low_loot_elixir", atk_cfg.get("early_exit_low_loot_elixir", 50000)))
                low_d = int(edrag_cfg.get("early_exit_low_loot_dark", atk_cfg.get("early_exit_low_loot_dark", 500)))
                low_stall_sec = float(edrag_cfg.get("early_exit_stall_sec", atk_cfg.get("early_exit_stall_sec", 4.0)))

                while time.monotonic() - t0 < max_sec:
                    screen = self.device.screenshot()
                    now = time.monotonic()
                    elapsed = now - t0

                    # Tomar capturas periódicas cada 6s para auditoría visual completa de la batalla
                    if elapsed - last_snap >= 6.0 and screen is not None:
                        last_snap = elapsed
                        save_debug_image_async(os.path.join(runs_dir, f"battle_progress_edrag_atk{cur_atk}_{int(elapsed)}s.png"), screen)

                    # Si la batalla termina sola (100% destrucción, fin de tropas o tiempo agotado)
                    if self.vision.find_any(screen, self.tpl_return_homes + self.tpl_claim_rewards, threshold=0.72, zona="MITAD_INFERIOR"):
                        log.info("🏆 Batalla terminada naturalmente (Return Home / Claim Reward detectado tras %.1fs).", elapsed)
                        edrag_end_reason = "natural_end"
                        break

                    # Watchdog de daño y botín bajo:
                    if screen is not None:
                        pct = self.damage_reader.read_destruction_percentage(screen)
                        if pct is not None:
                            if last_damage is None or pct > last_damage:
                                log.info("💥 Destrucción actualizada: %d%% (tras %.1fs de batalla)", pct, elapsed)
                                last_damage = pct
                                last_damage_increase_time = now

                            # 🎯 CONDICIÓN 1: Meta del 70% de destrucción alcanzada -> Rendición inmediata al toque (desactivada en event_spam_mode)
                            if not event_spam_mode and pct >= target_destruction_pct:
                                log.info(
                                    "⚡ META ALCANZADA: %d%% de destrucción (>= %d%%) tras %.1fs — ejecutando rendición ultrarrápida!",
                                    pct, target_destruction_pct, elapsed
                                )
                                early_exit_triggered = True
                                edrag_end_reason = "target_destruction"
                                break

                        # Caché de lectura OCR de botín por frame para evitar doble llamada en la misma iteración
                        loot_frame = None
                        loot_frame_read = False

                        # 🎯 CONDICIÓN EVENTO: Botín restante <= event_spam_max_remaining_loot_pct del inicial durante 2 lecturas OCR consecutivas
                        if event_spam_mode and initial_ge is not None:
                            try:
                                loot_frame = self.reader.read_enemy_loot(screen)
                                loot_frame_read = True
                                if (
                                    isinstance(loot_frame, dict)
                                    and loot_frame.get("gold") is not None
                                    and loot_frame.get("elixir") is not None
                                ):
                                    rem_ge = int(loot_frame["gold"]) + int(loot_frame["elixir"])
                                    if rem_ge <= initial_ge * max_rem_pct:
                                        event_loot_streak += 1
                                        if event_loot_streak >= 2:
                                            log.info(
                                                "🎄⚡ Botín restante <= %.0f%% (%d/%d) en 2 lecturas consecutivas — cerrando batalla.",
                                                max_rem_pct * 100.0, rem_ge, initial_ge,
                                            )
                                            early_exit_triggered = True
                                            edrag_end_reason = "event_loot_threshold"
                                            break
                                    else:
                                        event_loot_streak = 0
                            except Exception:
                                pass

                        # 🎯 CONDICIÓN 1B: Botín restante bajo + destrucción estancada >= early_exit_stall_sec
                        if (now - last_damage_increase_time) >= low_stall_sec:
                            try:
                                from attack.deployment_strategy import is_loot_below_thresholds
                                loot_now = loot_frame if loot_frame_read else self.reader.read_enemy_loot(screen)
                                if is_loot_below_thresholds(loot_now, low_g, low_e, low_d):
                                    log.info(
                                        "⚡ Botín restante bajo (%s) y destrucción estancada %.1fs — cierre anticipado (low_loot_stalled).",
                                        loot_now, now - last_damage_increase_time,
                                    )
                                    early_exit_triggered = True
                                    edrag_end_reason = "low_loot_stalled"
                                    break
                            except Exception:
                                pass

                    # 🎯 CONDICIÓN 2: Estancamiento de daño por >= stagnation_timeout segundos
                    if elapsed >= min_combat_sec:
                        time_since_increase = now - last_damage_increase_time
                        if time_since_increase >= stagnation_timeout:
                            log.info(
                                "⚡ Destrucción estancada en %s%% durante %.1fs (>= %.1fs) — finalizando batalla anticipadamente.",
                                f"{last_damage}" if last_damage is not None else "0",
                                time_since_increase,
                                stagnation_timeout
                            )
                            early_exit_triggered = True
                            edrag_end_reason = "stagnation"
                            break

                    time.sleep(0.9)

                s_end = self.device.screenshot()
                if s_end is not None:
                    save_debug_image_async(os.path.join(runs_dir, f"battle_end_edrag_atk{cur_atk}.png"), s_end)
                    if last_damage is None:
                        try:
                            last_damage = self.damage_reader.read_destruction_percentage(s_end)
                        except Exception:
                            pass

                self._attack_destruction_pct = last_damage
                self._attack_end_reason = edrag_end_reason

                # Rendición controlada ultrarrápida o retorno inmediato
                self.finish_battle_sequence(allow_surrender=early_exit_triggered)
                self.state = BotState.COLLECTING_LOOT
            else:
                atk_cfg = SETTINGS.get("attack", {})
                wait_sec = atk_cfg.get("post_deploy_wait_sec", 10)
                low_g = int(atk_cfg.get("early_exit_low_loot_gold", 50000))
                low_e = int(atk_cfg.get("early_exit_low_loot_elixir", 50000))
                low_d = int(atk_cfg.get("early_exit_low_loot_dark", 500))
                low_stall_sec = float(atk_cfg.get("early_exit_stall_sec", 4.0))
                goblins_exhausted_stall_sec = float(atk_cfg.get("goblins_exhausted_stall_sec", 5.5))
                enable_dloot_exit = bool(atk_cfg.get("enable_dloot_exit", False))
                min_loot_rate_6s = int(atk_cfg.get("min_loot_rate_6s", 35000))
                dloot_min_elapsed = float(atk_cfg.get("dloot_exit_min_elapsed_sec", 5.0))
                last_snap_sneaky = -6.0
                goblins_exhausted = bool(attack_res.troops_exhausted)

                early_exit = False
                early_exit_reason_sneaky = "early_loot_exit"
                natural_end = False
                log.info("Esperando %ds para limpieza de recolectores por las tropas...", wait_sec)
                t0 = time.monotonic()
                last_loot: tuple[int, int, int] | None = None
                consecutive_same_loot = 0
                last_known_total_loot: int | None = None
                loot_drop_ts = t0
                loot_ge_window: list[tuple[float, int]] = list(
                    getattr(self.deployer, "_loot_ge_window", []) or []
                )
                last_damage: int | None = None
                last_damage_increase_time = t0

                while time.monotonic() - t0 < wait_sec:
                    screen = self.device.screenshot()
                    # Si termina sola (100% destrucción o tropas agotadas)
                    if self.vision.find_any(screen, self.tpl_return_homes + self.tpl_claim_rewards, threshold=0.72, zona="MITAD_INFERIOR"):
                        log.info("Batalla terminada naturalmente (Return Home / Claim Reward detectado).")
                        natural_end = True
                        break

                    now = time.monotonic()
                    elapsed = now - t0
                    if screen is not None:
                        if elapsed - last_snap_sneaky >= 6.0:
                            last_snap_sneaky = elapsed
                            cur_atk = self.ledger.attacks_completed + 1
                            save_debug_image_async(
                                build_dated_capture_path(
                                    f"battle_progress_atk{cur_atk}.png",
                                    base_dir=self._resolve_project_path("logs/runs"),
                                ),
                                screen,
                            )
                        try:
                            pct = self.damage_reader.read_destruction_percentage(screen)
                            if pct is not None and (last_damage is None or pct > last_damage):
                                last_damage = pct
                                last_damage_increase_time = now
                        except Exception:
                            pass
                        try:
                            from attack.deployment_strategy import is_loot_known, is_loot_below_thresholds
                            loot = self.reader.read_enemy_loot(screen)
                            if is_loot_known(loot):
                                g = int(loot["gold"])
                                e = int(loot["elixir"])
                                d = int(loot["dark_elixir"])
                                total_loot = g + e + d
                                if total_loot == 0 and elapsed >= 3.0:
                                    log.info("⚡ Botín rival vaciado al 100% (0 recursos restantes) — ejecutando rendición inmediata!")
                                    early_exit = True
                                    early_exit_reason_sneaky = "early_loot_exit"
                                    break

                                if (
                                    (now - last_damage_increase_time) >= low_stall_sec
                                    and is_loot_below_thresholds(loot, low_g, low_e, low_d)
                                ):
                                    log.info(
                                        "⚡ Botín restante bajo (%s) y destrucción estancada %.1fs — cierre anticipado (low_loot_stalled).",
                                        loot, now - last_damage_increase_time,
                                    )
                                    early_exit = True
                                    early_exit_reason_sneaky = "low_loot_stalled"
                                    break

                                if last_known_total_loot is None or total_loot < last_known_total_loot:
                                    last_known_total_loot = total_loot
                                    loot_drop_ts = now
                                elif goblins_exhausted and (now - loot_drop_ts) >= goblins_exhausted_stall_sec:
                                    log.info(
                                        "⚡ Duendes agotados y botín estancado %.1fs (>= %.1fs) — cierre anticipado (goblins_exhausted_stalled).",
                                        now - loot_drop_ts, goblins_exhausted_stall_sec,
                                    )
                                    early_exit = True
                                    early_exit_reason_sneaky = "goblins_exhausted_stalled"
                                    break

                                if enable_dloot_exit:
                                    combined_ge = g + e
                                    loot_ge_window.append((now, combined_ge))
                                    while len(loot_ge_window) > 1 and (now - loot_ge_window[1][0]) >= 6.0:
                                        loot_ge_window.pop(0)
                                    if elapsed >= dloot_min_elapsed and (now - loot_ge_window[0][0]) >= 5.5:
                                        delta_loot = loot_ge_window[0][1] - combined_ge
                                        if delta_loot < min_loot_rate_6s:
                                            time_saved = max(0.0, float(wait_sec) - elapsed)
                                            log.info(
                                                "⚡ Rendimiento marginal bajo (dLoot/6s=%d < %d) tras %.1fs — rendición anticipada (low_loot_rate_exit), tiempo ahorrado: %.1fs.",
                                                delta_loot, min_loot_rate_6s, elapsed, time_saved,
                                            )
                                            early_exit = True
                                            early_exit_reason_sneaky = "low_loot_rate_exit"
                                            break

                                current_loot = (g, e, d)
                                if elapsed >= 5.0:
                                    if last_loot is not None and current_loot == last_loot:
                                        consecutive_same_loot += 1
                                        if consecutive_same_loot >= 2:
                                            log.info("⚡ Botín estancado tras saqueo — ejecutando rendición anticipada!")
                                            early_exit = True
                                            early_exit_reason_sneaky = "early_loot_exit"
                                            break
                                    else:
                                        consecutive_same_loot = 0
                                    last_loot = current_loot
                        except Exception as e_loot:
                            log.debug("Error leyendo botín en espera post-ataque: %s", e_loot)

                    time.sleep(1.5)

                # Guardar captura final previa a la rendición
                s_end = self.device.screenshot()
                if s_end is not None:
                    cur_atk = self.ledger.attacks_completed + 1
                    save_debug_image_async(
                        build_dated_capture_path(
                            f"battle_end_atk{cur_atk}.png",
                            base_dir=self._resolve_project_path("logs/runs"),
                        ),
                        s_end,
                    )
                    if last_damage is None:
                        try:
                            last_damage = self.damage_reader.read_destruction_percentage(s_end)
                        except Exception:
                            pass
                self._attack_destruction_pct = last_damage

                if natural_end:
                    self._attack_end_reason = "natural_end"
                elif early_exit and early_exit_reason_sneaky in ("low_loot_stalled", "goblins_exhausted_stalled"):
                    self._attack_end_reason = early_exit_reason_sneaky
                elif getattr(self.deployer, "_exterior_only_exit", False):
                    self._attack_end_reason = "exterior_clear_only"
                elif early_exit:
                    self._attack_end_reason = early_exit_reason_sneaky
                else:
                    self._attack_end_reason = "completed"

                # Ejecutar secuencia de cierre ultrarrápida si se vació el botín o allow_surrender está activo
                allow_surrender_cfg = SETTINGS.get("attack", {}).get("allow_surrender", True)
                should_surrender = not natural_end and (early_exit or allow_surrender_cfg)
                self.finish_battle_sequence(allow_surrender=should_surrender)
                self.state = BotState.COLLECTING_LOOT

        elif self.state == BotState.COLLECTING_LOOT:
            log.info("📊 Evaluando recursos tras el ataque en la aldea principal...")
            # Esperar a que la aldea principal esté completamente cargada (aparición del botón Attack)
            # con fallback a handle_popup() tras 3.5s por si aparece un cofre o Star Bonus al volver.
            screen = None
            popup_checked = False
            t_wait = time.monotonic()
            while time.monotonic() - t_wait < 10.0:
                cand = self.device.screenshot()
                if self.vision.find_any(cand, self.tpl_attack_btns, threshold=0.74, zona="ESQUINA_INF_IZQ"):
                    screen = cand
                    break
                if not popup_checked and (time.monotonic() - t_wait) >= 3.5:
                    popup_checked = True
                    if self.proc_mgr.handle_popup(screenshot=cand):
                        log.info("🎁 Popup/cofre cerrado en COLLECTING_LOOT; revalidando aldea principal...")
                        continue
                time.sleep(0.35)

            # Esperar 0.7s tras detectar attack_btn para que termine la animación de la aldea y tomar captura limpia
            if screen is not None:
                time.sleep(0.7)
            screen = self.device.screenshot()
            post_rss = self.reader.read_own_resources(screen)

            # Guard anti-glitch: si lee valores absurdos (< 1000) cuando el saldo previo era alto, reintentar 1 vez tras 0.8s
            prev_rss = getattr(self.ledger, "rss_current", None) or {}
            if (
                (post_rss.get("gold", 0) < 1000 and prev_rss.get("gold", 0) >= 10000)
                or (post_rss.get("elixir", 0) < 1000 and prev_rss.get("elixir", 0) >= 10000)
            ):
                log.warning("⚠️ Lectura anómala en COLLECTING_LOOT (%s vs previo %s); reintentando tras 0.8s...", post_rss, prev_rss)
                time.sleep(0.8)
                screen = self.device.screenshot()
                post_rss = self.reader.read_own_resources(screen)

            gain = self.ledger.record_post_attack(post_rss)
            self._record_attack_telemetry(loot_gain=gain)
            self.state = BotState.MAIN_VILLAGE

        elif self.state == BotState.ERROR_RECOVERY:
            log.warning("Entrando en recuperacion de juego...")
            self.device.restart_app()
            time.sleep(6.0)
            self.state = BotState.ENSURE_GAME_READY

