"""
humanizer/behavior.py
Funciones de aleatorización conductual para mitigar detección por patrones.
"""
import random
import time
from core.config import SETTINGS

_HUM = SETTINGS["humanizer"]


class HumanBehavior:
    @staticmethod
    def sleep_range(min_sec: float, max_sec: float):
        """Pausa con distribución ligeramente sesgada al centro (más natural que uniforme pura)."""
        mean = (min_sec + max_sec) / 2.0
        std = (max_sec - min_sec) / 4.0
        delay = random.gauss(mean, std)
        delay = max(min_sec, min(max_sec, delay))
        time.sleep(delay)

    @classmethod
    def reaction_delay(cls):
        """Tiempo de reacción humano tras aparecer un botón o cargar una aldea."""
        cls.sleep_range(_HUM["reaction_min_sec"], _HUM["reaction_max_sec"])

    @classmethod
    def between_sides_delay(cls):
        """Pausa al cambiar de flanco durante el despliegue."""
        cls.sleep_range(_HUM["between_sides_min_sec"], _HUM["between_sides_max_sec"])

    @classmethod
    def burst_tap_delay(cls):
        """Cadencia humana rápida entre toques consecutivos al soltar múltiples tropas (85ms a 135ms)."""
        cls.sleep_range(
            _HUM.get("burst_tap_min_sec", 0.085),
            _HUM.get("burst_tap_max_sec", 0.135),
        )

    @staticmethod
    def jitter_delay(
        base_sec: float,
        spread: float = 0.15,
        min_sec: float = 0.02,
        max_delta: float = 0.5,
    ) -> float:
        """
        Devuelve un retardo con variación suave alrededor de base_sec sin inflar pausas.
        Para valores muy pequeños (<= 0.05s, p. ej. en tests) preserva el valor exacto.
        """
        if base_sec <= 0.0:
            return 0.0
        if base_sec <= 0.05:
            return float(base_sec)
        delta = min(float(max_delta), float(base_sec) * max(0.0, float(spread)))
        if delta <= 1e-4:
            return float(base_sec)
        lo = max(float(min_sec), float(base_sec) - delta)
        hi = float(base_sec) + delta
        mean = (lo + hi) / 2.0
        std = max(1e-4, (hi - lo) / 4.0)
        val = random.gauss(mean, std)
        return float(max(lo, min(hi, val)))

    @classmethod
    def sleep_jittered(
        cls,
        base_sec: float,
        spread: float = 0.15,
        min_sec: float = 0.02,
        max_delta: float = 0.5,
    ) -> float:
        """Ejecuta una pausa breve con variación gaussiana suave alrededor de base_sec."""
        delay = cls.jitter_delay(base_sec, spread=spread, min_sec=min_sec, max_delta=max_delta)
        if delay > 0.0:
            time.sleep(delay)
        return delay

    @staticmethod
    def jitter_point(x: int, y: int, max_offset: int | None = None) -> tuple[int, int]:
        """Dispersión gaussiana centrada en el objetivo y truncada a +-max_offset."""
        offset = max_offset if max_offset is not None else _HUM["tap_jitter_px"]
        std = max(1.0, offset / 2.2)
        dx = int(round(max(-offset, min(offset, random.gauss(0, std)))))
        dy = int(round(max(-offset, min(offset, random.gauss(0, std)))))
        return max(0, x + dx), max(0, y + dy)

    @classmethod
    def enforce_min_separation(
        cls,
        pt: tuple[int, int],
        previous_points=None,
        min_dist_px: float = 16.0,
        bounds: tuple[int, int, int, int] | None = None,
        jitter_px: int = 4,
        validator=None,
    ) -> tuple[int, int]:
        """
        Aplica jitter leve acotado a `bounds` y garantiza una separación mínima
        respecto a `previous_points` para evitar toques encimados.
        """
        import math

        def _clamp(px: int, py: int) -> tuple[int, int]:
            if bounds is None:
                return max(0, int(px)), max(0, int(py))
            x_min, y_min, x_max, y_max = bounds
            return (
                max(int(x_min), min(int(x_max), int(px))),
                max(int(y_min), min(int(y_max), int(py))),
            )

        def _is_valid(px: int, py: int) -> bool:
            if bounds is not None:
                x_min, y_min, x_max, y_max = bounds
                if not (x_min <= px <= x_max and y_min <= py <= y_max):
                    return False
            if validator is not None:
                try:
                    return bool(validator(px, py))
                except Exception:
                    return False
            return True

        base_x, base_y = _clamp(pt[0], pt[1])
        if previous_points is None:
            prev_list: list[tuple[int, int]] = []
        elif (
            isinstance(previous_points, tuple)
            and len(previous_points) == 2
            and isinstance(previous_points[0], (int, float))
        ):
            prev_list = [(int(previous_points[0]), int(previous_points[1]))]
        else:
            prev_list = [(int(p[0]), int(p[1])) for p in previous_points]

        cand_x, cand_y = (base_x, base_y)
        if jitter_px > 0:
            jx, jy = cls.jitter_point(base_x, base_y, max_offset=jitter_px)
            jx, jy = _clamp(jx, jy)
            if _is_valid(jx, jy):
                cand_x, cand_y = jx, jy

        def _min_dist(px: int, py: int) -> float:
            if not prev_list:
                return float("inf")
            return min(math.hypot(px - qx, py - qy) for qx, qy in prev_list)

        if min_dist_px > 0.0 and prev_list and _min_dist(cand_x, cand_y) < min_dist_px:
            nearest_x, nearest_y = min(
                prev_list, key=lambda q: math.hypot(cand_x - q[0], cand_y - q[1])
            )
            vx = cand_x - nearest_x
            vy = cand_y - nearest_y
            base_angle = (
                math.atan2(vy, vx)
                if math.hypot(vx, vy) > 1e-3
                else random.uniform(0.0, 2.0 * math.pi)
            )

            best_pt: tuple[int, int] | None = None
            best_dist = _min_dist(cand_x, cand_y)
            target_r = max(float(min_dist_px) + 1.0, 2.0)

            for radius in (target_r, target_r * 1.35):
                for step in range(12):
                    sign = 1 if step % 2 == 0 else -1
                    angle = base_angle + sign * ((step + 1) // 2) * (math.pi / 6.0)
                    tx = int(round(nearest_x + radius * math.cos(angle)))
                    ty = int(round(nearest_y + radius * math.sin(angle)))
                    tx, ty = _clamp(tx, ty)
                    if not _is_valid(tx, ty):
                        continue
                    d_min = _min_dist(tx, ty)
                    if d_min >= min_dist_px:
                        return tx, ty
                    if d_min > best_dist:
                        best_dist = d_min
                        best_pt = (tx, ty)

            if best_pt is not None:
                return best_pt

        return cand_x, cand_y

    @staticmethod
    def hold_duration() -> float:
        return random.uniform(_HUM["hold_deploy_min_sec"], _HUM["hold_deploy_max_sec"])