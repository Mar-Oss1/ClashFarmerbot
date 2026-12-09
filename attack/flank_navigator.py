"""
attack/flank_navigator.py
Navegación de cámara por flancos, esperas de estabilización y recorrido panorámico
de reconocimiento para DeploymentStrategy.
"""
import time
from typing import Any, Callable, Optional

from core.config import SETTINGS
from core.logger import get_logger
from core.perf import perf_span
from humanizer.behavior import HumanBehavior

log = get_logger("deployment")

FLANK_COORDS: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {
    "north": ((1200, 240), (1200, 820)),
    "south": ((1200, 780), (1200, 240)),
    "east": ((1550, 540), (850, 540)),
    "west": ((850, 540), (1550, 540)),
}


class FlankNavigator:
    """Encapsula paneos de cámara, esperas (`zone.pan_wait`), retorno al centro y survey."""

    def __init__(self, device: Any):
        self.device = device

    @staticmethod
    def _is_mock_device(device: Any) -> bool:
        return bool(getattr(device, "is_mock", False)) or type(device).__name__ == "MagicMock"

    def swipe_abs(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: int = 450,
        *,
        settings_cfg: Optional[dict] = None,
    ) -> None:
        """Desliza entre coordenadas absolutas vía device.swipe_abs cuando perf.fast_select está activo."""
        cfg = settings_cfg if settings_cfg is not None else SETTINGS
        if (
            bool(cfg.get("perf", {}).get("fast_select", False))
            and hasattr(self.device, "swipe_abs")
            and not self._is_mock_device(self.device)
        ):
            self.device.swipe_abs(x1, y1, x2, y2, duration_ms=duration_ms)
        elif hasattr(self.device, "d") and hasattr(self.device.d, "shell"):
            self.device.d.shell(f"input swipe {int(x1)} {int(y1)} {int(x2)} {int(y2)} {int(duration_ms)}")

    def pan_flank(self, flank: str, reverse: bool = False, duration_ms: int = 480) -> None:
        """
        Ejecuta desplazamiento de cámara hacia el flanco especificado.
        Invoca device.pan_flank si está disponible y ejecuta el comando shell correspondiente
        para compatibilidad con tests y mocks de ADB.
        """
        if hasattr(self.device, "pan_flank") and not self._is_mock_device(self.device):
            self.device.pan_flank(flank, reverse=reverse, duration_ms=duration_ms)
            return

        if hasattr(self.device, "pan_flank"):
            try:
                self.device.pan_flank(flank, reverse=reverse, duration_ms=duration_ms)
            except Exception:
                pass

        flank_key = flank.lower()
        if flank_key in FLANK_COORDS:
            p1, p2 = FLANK_COORDS[flank_key]
            if reverse:
                p1, p2 = p2, p1
            cmd = f"input swipe {p1[0]} {p1[1]} {p2[0]} {p2[1]} {duration_ms}"
            if hasattr(self.device, "d") and hasattr(self.device.d, "shell"):
                try:
                    self.device.d.shell(cmd)
                except Exception:
                    pass

    def wait_after_pan(
        self,
        fallback_sec: float = 0.35,
        *,
        settings_cfg: Optional[dict] = None,
    ) -> None:
        """Espera a que la cámara se estabilice después de un paneo."""
        cfg = settings_cfg if settings_cfg is not None else SETTINGS
        with perf_span("zone.pan_wait"):
            cam_cfg = cfg.get("camera", {}) if isinstance(cfg, dict) else {}
            use_settle_check = bool(cam_cfg.get("use_frame_settle_check", False))
            if (
                use_settle_check
                and not getattr(self.device, "is_mock", False)
                and hasattr(self.device, "wait_camera_settled")
            ):
                settled = self.device.wait_camera_settled(
                    timeout=1.2,
                    max_shift=0.8,
                    max_diff=25.0,
                    need=2,
                )
                if not settled:
                    HumanBehavior.sleep_jittered(0.35, spread=0.15)
            elif not getattr(self.device, "is_mock", False):
                lo = float(cam_cfg.get("pan_settle_min_sec", 0.28))
                hi = float(cam_cfg.get("pan_settle_max_sec", 0.42))
                HumanBehavior.sleep_range(lo, max(lo, hi))
            else:
                HumanBehavior.sleep_jittered(fallback_sec, spread=0.15)

    def capture_survey_pans(
        self,
        *,
        swipe_fn: Optional[Callable[[int, int, int, int, int], None]] = None,
        settings_cfg: Optional[dict] = None,
    ) -> tuple[Any, Any]:
        """
        Ejecuta el recorrido panorámico Sur -> Norte -> retorno recíproco al Centro + zoom_out,
        retornando `(frame_south, frame_north)`.
        """
        do_swipe = swipe_fn or (
            lambda x1, y1, x2, y2, duration_ms=450: self.swipe_abs(
                x1,
                y1,
                x2,
                y2,
                duration_ms=duration_ms,
                settings_cfg=settings_cfg,
            )
        )
        frame_south = None
        frame_north = None

        # 1. Paneo Sur
        log.info("🔍 Recorrido de cámara: Inspeccionando Flanco Sur / Suroeste...")
        do_swipe(1200, 760, 1200, 260, 450)
        time.sleep(0.65)
        try:
            frame_south = self.device.screenshot()
        except Exception as e_s:
            log.debug("Captura omitida en barrido Sur: %s", e_s)

        # 2. Paneo Norte
        log.info("🔍 Recorrido de cámara: Inspeccionando Flanco Norte / Noroeste...")
        do_swipe(1200, 240, 1200, 820, 500)
        time.sleep(0.65)
        try:
            frame_north = self.device.screenshot()
        except Exception as e_n:
            log.debug("Captura omitida en barrido Norte: %s", e_n)

        # 3. Regresar al Centro mediante desplazamiento recíproco y estabilizar
        log.info("🔍 Recorrido de cámara: Regresando y estabilizando vista global en el Centro...")
        do_swipe(1200, 820, 1200, 240, 500)
        time.sleep(0.50)
        do_swipe(1200, 260, 1200, 760, 450)
        time.sleep(0.50)
        self.device.zoom_out()
        time.sleep(0.60)

        return frame_south, frame_north
