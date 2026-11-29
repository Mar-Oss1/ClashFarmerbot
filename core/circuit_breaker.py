"""
core/circuit_breaker.py
Circuit Breaker simple para plantillas críticas (Attack, Next, Return Home)
y detectores (yolo, wall_seg). Al alcanzar N fallos consecutivos, guarda 1 captura
con timestamp en logs/fails/ y abre el circuito para activar fallback o pausa segura.
"""
from __future__ import annotations

import datetime
import os
import re
from typing import Optional

import cv2
import numpy as np

from core.config import PROJECT_ROOT, SETTINGS
from core.logger import get_logger

log = get_logger("circuit_breaker")

DEFAULT_FAILS_DIR = os.path.join(PROJECT_ROOT, "logs", "fails")


class CircuitBreaker:
    """Rastrea fallos consecutivos por componente y abre el circuito tras N fallos."""

    def __init__(
        self,
        threshold: int | None = None,
        fails_dir: str | None = None,
        safe_pause_sec: float | None = None,
    ):
        cfg = SETTINGS.get("circuit_breaker", {}) if isinstance(SETTINGS, dict) else {}
        raw_thresh = threshold if threshold is not None else cfg.get("max_consecutive_failures", 3)
        self.threshold: int = max(1, int(raw_thresh))
        self.fails_dir: str = fails_dir or DEFAULT_FAILS_DIR
        raw_pause = safe_pause_sec if safe_pause_sec is not None else cfg.get("safe_pause_sec", 5.0)
        self.safe_pause_sec: float = max(0.0, float(raw_pause))

        self._failures: dict[str, int] = {}
        self._open_circuits: set[str] = set()
        self._last_capture_paths: dict[str, str] = {}

    @staticmethod
    def _sanitize_name(name: str) -> str:
        cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(name).strip().lower()).strip("_")
        return cleaned or "component"

    def failure_count(self, name: str) -> int:
        return int(self._failures.get(name, 0))

    def is_open(self, name: str) -> bool:
        return name in self._open_circuits

    def get_last_capture(self, name: str) -> Optional[str]:
        return self._last_capture_paths.get(name)

    def record_success(self, name: str) -> None:
        """Reinicia el contador consecutivo y cierra el circuito para `name`."""
        was_open = name in self._open_circuits
        self._failures[name] = 0
        self._open_circuits.discard(name)
        if was_open:
            log.info("🟢 [CIRCUIT BREAKER] '%s' recuperado y reseteado.", name)

    def reset(self, name: str | None = None) -> None:
        """Resetea un componente específico o todos los componentes."""
        if name is None:
            self._failures.clear()
            self._open_circuits.clear()
        else:
            self._failures[name] = 0
            self._open_circuits.discard(name)

    def save_fail_screenshot(
        self,
        name: str,
        screen: Optional[np.ndarray],
    ) -> Optional[str]:
        """Guarda 1 captura PNG con timestamp en logs/fails/ sin propagar errores de disco."""
        if screen is None or getattr(screen, "size", 0) == 0:
            return None
        try:
            os.makedirs(self.fails_dir, exist_ok=True)
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            safe_name = self._sanitize_name(name)
            filename = f"fail_{safe_name}_{ts}.png"
            out_path = os.path.join(self.fails_dir, filename)
            if cv2.imwrite(out_path, screen):
                self._last_capture_paths[name] = out_path
                log.warning("📸 [CIRCUIT BREAKER] Captura de fallo guardada en: %s", out_path)
                return out_path
        except Exception as exc:
            log.warning("⚠️ [CIRCUIT BREAKER] Error guardando captura de fallo para '%s': %s", name, exc)
        return None

    def record_failure(
        self,
        name: str,
        screen: Optional[np.ndarray] = None,
        reason: str = "",
    ) -> bool:
        """
        Registra un fallo consecutivo para `name`.
        Retorna True si el circuito se abrió (alcanzó >= threshold fallos consecutivos).
        Solo guarda 1 captura automática al dispararse la apertura del circuito.
        """
        was_open = name in self._open_circuits
        count = self._failures.get(name, 0) + 1
        self._failures[name] = count

        if count >= self.threshold:
            self._open_circuits.add(name)
            if not was_open:
                self.save_fail_screenshot(name, screen)
                log.error(
                    "🔴 [CIRCUIT BREAKER] '%s' ABIERTO tras %d/%d fallos consecutivos%s.",
                    name,
                    count,
                    self.threshold,
                    f" ({reason})" if reason else "",
                )
            return True

        log.warning(
            "🟡 [CIRCUIT BREAKER] Fallo en '%s' (%d/%d)%s.",
            name,
            count,
            self.threshold,
            f": {reason}" if reason else "",
        )
        return False
