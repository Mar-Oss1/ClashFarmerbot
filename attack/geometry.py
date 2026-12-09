"""
attack/geometry.py
Funciones puras de geometría, polígonos, sanitización/binarización de máscaras
y cálculos de shift/distancias desacoplados del motor de despliegue.
"""
from __future__ import annotations

from collections import OrderedDict
import math
import threading
import zlib
from typing import Any

import cv2
import numpy as np

from core.config import SETTINGS
from core.logger import get_logger
from core.perf import perf_span
from vision.hud import get_battle_hud_mask

log = get_logger("geometry")

_CV_CACHE_LOCK = threading.Lock()
_CAMERA_SHIFT_CACHE: OrderedDict[tuple, tuple[int, int] | None] = OrderedDict()
_SANITIZE_MASK_CACHE: OrderedDict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray] | None] = OrderedDict()
_CACHE_MISSING = object()

# Paneo calibrado físicamente en pantalla de 2400x1080:
PAN_CENTER_TO_SOUTH = (0.50, 0.68, 0.50, 0.30)
PAN_CENTER_TO_NORTH = (0.50, 0.32, 0.50, 0.70)
PAN_SOUTH_TO_NORTH = (0.50, 0.20, 0.50, 0.82)
PAN_NORTH_TO_SOUTH = (0.50, 0.82, 0.50, 0.20)

# Compatibilidad con imports previos
PAN_TO_NORTH = PAN_SOUTH_TO_NORTH
PAN_TO_SOUTH = PAN_NORTH_TO_SOUTH
PAN_DOWN = PAN_SOUTH_TO_NORTH
PAN_BACK = PAN_NORTH_TO_SOUTH

SWEEP_SUR = {
    "izq": [
        (0.458, 0.75463),
        (0.447, 0.72593),
        (0.424, 0.68981),
        (0.403, 0.65278),
        (0.383, 0.61574),
        (0.362, 0.57870),
        (0.339, 0.54167),
        (0.317, 0.50463),
        (0.295, 0.46759),
        (0.274, 0.43056),
        (0.254, 0.39352),
        (0.234, 0.35648),
        (0.20939, 0.31484),
        (0.18512, 0.27206),
    ],
    "der": [
        (0.518, 0.76389),
        (0.534, 0.73519),
        (0.555, 0.69907),
        (0.575, 0.66204),
        (0.597, 0.62500),
        (0.619, 0.58796),
        (0.641, 0.55093),
        (0.663, 0.51389),
        (0.685, 0.47685),
        (0.704, 0.43981),
        (0.725, 0.40278),
        (0.746, 0.36574),
        (0.76956, 0.32396),
        (0.79276, 0.28100),
    ],
}

SWEEP_NORTE = {
    "izq": [
        (0.461, 0.148),
        (0.433, 0.185),
        (0.406, 0.231),
        (0.375, 0.278),
        (0.344, 0.324),
        (0.315, 0.370),
        (0.286, 0.417),
        (0.258, 0.463),
        (0.22538, 0.51357),
        (0.19510, 0.56628),
    ],
    "der": [
        (0.528, 0.13426),
        (0.558, 0.17130),
        (0.586, 0.21667),
        (0.612, 0.26389),
        (0.640, 0.31019),
        (0.669, 0.35648),
        (0.698, 0.40278),
        (0.728, 0.44907),
        (0.75860, 0.50000),
        (0.78785, 0.55209),
    ],
}

CANONICAL_CENTER = (1220.0, 500.0)
CANONICAL_RX_BUILDABLE = 885.0
CANONICAL_RY_BUILDABLE = 664.0
CANONICAL_RX_GRASS = 955.0
CANONICAL_RY_GRASS = 715.0


def _is_cache_cv_ops_enabled(settings_cfg: dict | None = None) -> bool:
    cfg = settings_cfg if settings_cfg is not None else SETTINGS
    return bool(cfg.get("perf", {}).get("cache_cv_ops", False))


def frame_fingerprint(img: np.ndarray | None) -> tuple[tuple[int, ...], str, int] | None:
    """Genera una huella digital rápida por forma, dtype y muestreo adler32."""
    if img is None or not isinstance(img, np.ndarray) or img.size == 0:
        return None
    step = 4 if img.size > 200_000 else 1
    sampled = img[::step, ::step] if (step > 1 and img.ndim >= 2) else img
    return (tuple(img.shape), str(img.dtype), int(zlib.adler32(np.ascontiguousarray(sampled).tobytes())))


def clear_cv_caches() -> None:
    """Limpia las cachés LRU de operaciones CV (útil en tests)."""
    with _CV_CACHE_LOCK:
        _CAMERA_SHIFT_CACHE.clear()
        _SANITIZE_MASK_CACHE.clear()


def binarize_deploy_mask(mask: np.ndarray | None) -> np.ndarray | None:
    """Convierte máscara (0=desplegable, 1/255=no desplegable) a binaria uint8 {0, 1}."""
    if isinstance(mask, np.ndarray) and mask.ndim == 2:
        return np.where(mask == 0, 0, 1).astype(np.uint8)
    return None


def interpolate_catmull_rom(points: list[tuple[int, int]], density: int = 5) -> list[tuple[int, int]]:
    """Genera una trayectoria Catmull-Rom continua y suave sobre la lista de puntos."""
    if len(points) < 3:
        return points
    pts = np.vstack([points[0], points, points[-1]])
    curve = []
    for i in range(len(pts) - 3):
        p0, p1, p2, p3 = pts[i:i + 4]
        for t in np.linspace(0, 1, density, endpoint=False):
            t2 = t * t
            t3 = t2 * t
            q = 0.5 * (
                (2 * p1)
                + (-p0 + p2) * t
                + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
            )
            curve.append((int(round(q[0])), int(round(q[1]))))
    curve.append(points[-1])
    return curve


def init_outer_grass_hull() -> np.ndarray:
    """Precalcula el casco convexo del rombo de césped exterior garantizado."""
    w_ref, h_ref = 2400, 1080
    diamond_pts = []
    diamond_pts.extend([(int(x * w_ref), int(y * h_ref)) for x, y in SWEEP_NORTE["der"]])
    diamond_pts.extend([(int(x * w_ref), int(y * h_ref)) for x, y in SWEEP_SUR["der"]])
    diamond_pts.extend([(int(x * w_ref), int(y * h_ref)) for x, y in SWEEP_SUR["izq"]])
    diamond_pts.extend([(int(x * w_ref), int(y * h_ref)) for x, y in SWEEP_NORTE["izq"]])
    return cv2.convexHull(np.array(diamond_pts, dtype=np.int32))[:, 0, :]


_OUTER_GRASS_HULL = init_outer_grass_hull()


def get_sneaky_border_offset_px(settings_cfg: dict | None = None) -> float:
    """Retorna el margen configurado hacia afuera del borde exterior para duendes."""
    cfg = settings_cfg if settings_cfg is not None else SETTINGS
    raw = cfg.get("attack", {}).get("sneaky_border_offset_px", 16.0)
    try:
        return max(4.0, float(raw))
    except (TypeError, ValueError):
        return 16.0


def sanitize_deploy_mask(
    deploy_mask: np.ndarray | None,
    *,
    settings_cfg: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """
    Valida y sanea una máscara de DeployZoneDetector (1=prohibido, 0=desplegable, 255=desconocido).
    Retorna (sanitized_mask, known_mask, dist_to_red) o None si la máscara no es válida.
    """
    if deploy_mask is None or not isinstance(deploy_mask, np.ndarray) or deploy_mask.ndim != 2 or deploy_mask.size == 0:
        return None

    use_cache = _is_cache_cv_ops_enabled(settings_cfg)
    cache_key = frame_fingerprint(deploy_mask) if use_cache else None
    if use_cache and cache_key is not None:
        with _CV_CACHE_LOCK:
            cached = _SANITIZE_MASK_CACHE.get(cache_key, _CACHE_MISSING)
            if cached is not _CACHE_MISSING:
                _SANITIZE_MASK_CACHE.move_to_end(cache_key)
                return cached

    known_mask = deploy_mask != 255
    raw_binary = np.where(deploy_mask == 0, 0, 1).astype(np.uint8)
    if float(np.mean(raw_binary == 0)) < 0.02 or not np.any(raw_binary == 1):
        if use_cache and cache_key is not None:
            with _CV_CACHE_LOCK:
                _SANITIZE_MASK_CACHE[cache_key] = None
                if len(_SANITIZE_MASK_CACHE) > 4:
                    _SANITIZE_MASK_CACHE.popitem(last=False)
        return None

    try:
        from vision.deploy_zone_detector import DeployZoneDetector
        sanitized = DeployZoneDetector._fill_enclosed_holes(raw_binary)
    except Exception:
        sanitized = raw_binary

    if float(np.mean(sanitized == 0)) < 0.02 or not np.any(sanitized == 1):
        if use_cache and cache_key is not None:
            with _CV_CACHE_LOCK:
                _SANITIZE_MASK_CACHE[cache_key] = None
                if len(_SANITIZE_MASK_CACHE) > 4:
                    _SANITIZE_MASK_CACHE.popitem(last=False)
        return None

    dist_to_red = cv2.distanceTransform((sanitized == 0).astype(np.uint8), cv2.DIST_L2, 5)
    result = (sanitized, known_mask, dist_to_red)
    if use_cache and cache_key is not None:
        with _CV_CACHE_LOCK:
            _SANITIZE_MASK_CACHE[cache_key] = result
            if len(_SANITIZE_MASK_CACHE) > 4:
                _SANITIZE_MASK_CACHE.popitem(last=False)
    return result


def snap_ray_to_deploy_mask_border(
    target_pt: tuple[float, float],
    anchor_pt: tuple[float, float] | None,
    deploy_mask: np.ndarray | None,
    offset_px: float | None = None,
    safe_bounds: tuple[int, int, int, int] | None = None,
    hud_mask: np.ndarray | None = None,
    all_detections: list | None = None,
    zone_name: str = "CENTRO",
    prepared_mask: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    settings_cfg: dict | None = None,
) -> tuple[int, int] | None:
    """
    Proyecta un rayo desde `target_pt` hacia afuera (en dirección `target_pt - anchor_pt`)
    y toma el primer punto legal del borde exterior de `deploy_mask` más `offset_px`.
    """
    cfg = settings_cfg if settings_cfg is not None else SETTINGS
    prep = prepared_mask if prepared_mask is not None else sanitize_deploy_mask(deploy_mask, settings_cfg=cfg)
    if prep is None:
        return None
    sanitized, known_mask, dist_to_red = prep
    h, w = sanitized.shape[:2]

    eff_offset = max(4.0, float(offset_px if offset_px is not None else get_sneaky_border_offset_px(cfg)))
    min_clearance = min(8.0, max(4.0, eff_offset * 0.5))

    if safe_bounds is None:
        safe_y_min = int(cfg.get("attack", {}).get("safe_drop_y_min", 138))
        safe_y_max = int(cfg.get("attack", {}).get("safe_drop_y_max", 750))
        safe_bounds = (120, safe_y_min, max(120, w - 120), min(h - 1, safe_y_max))
    xmin = max(0, int(safe_bounds[0]))
    ymin = max(0, int(safe_bounds[1]))
    xmax = min(w - 1, int(safe_bounds[2]))
    ymax = min(h - 1, int(safe_bounds[3]))
    if xmax <= xmin or ymax <= ymin:
        return None

    active_hud = hud_mask if (hud_mask is not None and hud_mask.shape[:2] == (h, w)) else get_battle_hud_mask(
        h, w, include_drop_safe_strip=True
    )

    norm_zone = (zone_name or "CENTRO").strip().upper()
    if anchor_pt is not None and norm_zone != "CENTRO":
        cx, cy = float(anchor_pt[0]), float(anchor_pt[1])
    elif norm_zone == "CENTRO" and float(np.mean(sanitized == 1)) >= 0.02:
        M = cv2.moments(sanitized)
        if M["m00"] > 0:
            cx, cy = float(M["m10"] / M["m00"]), float(M["m01"] / M["m00"])
        else:
            cx, cy = (float(anchor_pt[0]), float(anchor_pt[1])) if anchor_pt is not None else CANONICAL_CENTER
    elif anchor_pt is not None:
        cx, cy = float(anchor_pt[0]), float(anchor_pt[1])
    else:
        cx, cy = CANONICAL_CENTER

    tx, ty = float(target_pt[0]), float(target_pt[1])
    dx, dy = tx - cx, ty - cy
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        ux, uy = 0.0, 1.0
    else:
        ux, uy = dx / dist, dy / dist

    det_boxes: list[tuple[int, int, int, int]] = []
    if all_detections:
        for det in all_detections:
            if hasattr(det, "bbox_xyxy"):
                bx1, by1, bx2, by2 = det.bbox_xyxy
            else:
                dcx, dcy = det.center
                bx1, by1, bx2, by2 = dcx - 25, dcy - 25, dcx + 25, dcy + 25
            det_boxes.append((int(bx1) - 6, int(by1) - 6, int(bx2) + 6, int(by2) + 6))

    def _in_building(qx: int, qy: int) -> bool:
        for bx1, by1, bx2, by2 in det_boxes:
            if bx1 <= qx <= bx2 and by1 <= qy <= by2:
                return True
        return False

    def _is_legal(qx: int, qy: int, req_clearance: float) -> bool:
        if not (xmin <= qx <= xmax and ymin <= qy <= ymax):
            return False
        if not known_mask[qy, qx]:
            return False
        if active_hud[qy, qx] > 0:
            return False
        if sanitized[qy, qx] != 0:
            return False
        if float(dist_to_red[qy, qx]) < req_clearance:
            return False
        if _in_building(qx, qy):
            return False
        return True

    max_t = int(math.ceil(math.hypot(w, h)))

    def _sample(t_val: float) -> tuple[int, int]:
        return int(round(tx + t_val * ux)), int(round(ty + t_val * uy))

    t = 0.0
    entered_screen = False
    t_last_forbidden: float | None = None

    while t <= max_t:
        px, py = _sample(t)
        in_img = 0 <= px < w and 0 <= py < h
        if in_img:
            entered_screen = True
        elif entered_screen:
            break

        if in_img:
            if not known_mask[py, px]:
                t += 1.0
                continue
            is_forb = (sanitized[py, px] != 0) or _in_building(px, py)
            if is_forb:
                t_last_forbidden = t
                t += 1.0
                continue

            if t_last_forbidden is not None:
                t_cand = t_last_forbidden + eff_offset
            else:
                ahead_forb = False
                for t_chk in range(int(t) + 1, min(max_t + 1, int(t) + 180)):
                    ax, ay = _sample(float(t_chk))
                    if not (0 <= ax < w and 0 <= ay < h):
                        break
                    if known_mask[ay, ax] and (sanitized[ay, ax] != 0 or _in_building(ax, ay)):
                        ahead_forb = True
                        t = float(t_chk)
                        t_last_forbidden = t
                        break
                if ahead_forb:
                    t += 1.0
                    continue
                if float(dist_to_red[py, px]) >= min_clearance:
                    t_cand = t
                else:
                    t_cand = t + eff_offset

            reentered_t: float | None = None
            steps_seg = max(1, int(math.ceil(t_cand - t)))
            for step_i in range(1, steps_seg + 1):
                t_mid = min(t_cand, t + float(step_i))
                mx, my = _sample(t_mid)
                if not (0 <= mx < w and 0 <= my < h) or not known_mask[my, mx]:
                    reentered_t = t_mid
                    break
                if sanitized[my, mx] != 0 or _in_building(mx, my):
                    reentered_t = t_mid
                    break

            if reentered_t is not None:
                t_last_forbidden = reentered_t
                t = reentered_t + 1.0
                continue

            cx_i, cy_i = _sample(t_cand)
            if _is_legal(cx_i, cy_i, min_clearance):
                return (cx_i, cy_i)

            if 0 <= cx_i < w and 0 <= cy_i < h and known_mask[cy_i, cx_i] and sanitized[cy_i, cx_i] == 0:
                if xmin <= cx_i <= xmax and ymin <= cy_i <= ymax and active_hud[cy_i, cx_i] == 0:
                    for extra in range(1, 25):
                        ex_i, ey_i = _sample(t_cand + float(extra))
                        if not (0 <= ex_i < w and 0 <= ey_i < h) or not known_mask[ey_i, ex_i]:
                            break
                        if sanitized[ey_i, ex_i] != 0 or _in_building(ex_i, ey_i):
                            break
                        if _is_legal(ex_i, ey_i, min_clearance):
                            return (ex_i, ey_i)

            if t_last_forbidden is not None:
                back_steps = int(math.floor(t_cand - t))
                for back in range(1, back_steps + 1):
                    bx_i, by_i = _sample(t_cand - float(back))
                    if _is_legal(bx_i, by_i, min_clearance):
                        return (bx_i, by_i)

        t += 1.0

    return None


def find_nearest_legal_drop_in_mask(
    target_pt: tuple[float, float],
    deploy_mask: np.ndarray | None,
    *,
    safe_bounds: tuple[int, int, int, int] | None = None,
    hud_mask: np.ndarray | None = None,
    red_contour: np.ndarray | None = None,
    all_detections: list | None = None,
    min_clearance_px: float | None = None,
    roi_radius_px: int = 320,
    prepared_mask: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    settings_cfg: dict | None = None,
) -> tuple[int, int] | None:
    """
    Busca el píxel legal más cercano a `target_pt` dentro de un ROI sobre la máscara
    binaria de `DeployZone` (`0 == desplegable`, incluyendo huecos internos legales),
    usando `cv2.distanceTransform` para garantizar margen seguro respecto a píxeles prohibidos.
    """
    if deploy_mask is None or not isinstance(deploy_mask, np.ndarray) or deploy_mask.ndim != 2 or deploy_mask.size == 0:
        return None
    cfg = settings_cfg if settings_cfg is not None else SETTINGS
    h, w = deploy_mask.shape[:2]

    eff_offset = max(4.0, float(get_sneaky_border_offset_px(cfg)))
    eff_clearance = float(min_clearance_px) if min_clearance_px is not None else min(8.0, max(4.0, eff_offset * 0.5))

    if safe_bounds is None:
        safe_y_min = int(cfg.get("attack", {}).get("safe_drop_y_min", 138))
        safe_y_max = int(cfg.get("attack", {}).get("safe_drop_y_max", 750))
        safe_bounds = (120, safe_y_min, max(120, w - 120), min(h - 1, safe_y_max))
    xmin = max(0, int(safe_bounds[0]))
    ymin = max(0, int(safe_bounds[1]))
    xmax = min(w - 1, int(safe_bounds[2]))
    ymax = min(h - 1, int(safe_bounds[3]))
    if xmax <= xmin or ymax <= ymin:
        return None

    tx, ty = float(target_pt[0]), float(target_pt[1])
    rad = max(32, int(roi_radius_px))
    x0 = max(xmin, int(math.floor(tx - rad)))
    x1 = min(xmax + 1, int(math.ceil(tx + rad + 1)))
    y0 = max(ymin, int(math.floor(ty - rad)))
    y1 = min(ymax + 1, int(math.ceil(ty + rad + 1)))
    if x1 <= x0 or y1 <= y0:
        return None

    active_hud = (
        hud_mask
        if (hud_mask is not None and hud_mask.shape[:2] == (h, w))
        else get_battle_hud_mask(h, w, include_drop_safe_strip=True)
    )

    pad = max(16, int(math.ceil(eff_clearance)) + 2)
    px0 = max(0, x0 - pad)
    py0 = max(0, y0 - pad)
    px1 = min(w, x1 + pad)
    py1 = min(h, y1 + pad)

    roi_deployable = (deploy_mask[py0:py1, px0:px1] == 0).astype(np.uint8)
    dist_pad = cv2.distanceTransform(roi_deployable, cv2.DIST_L2, 5)
    dist_roi = dist_pad[(y0 - py0):(y1 - py0), (x0 - px0):(x1 - px0)]

    base_legal = (
        (deploy_mask[y0:y1, x0:x1] == 0)
        & (active_hud[y0:y1, x0:x1] == 0)
    )
    if all_detections:
        for det in all_detections:
            if hasattr(det, "bbox_xyxy"):
                bx1, by1, bx2, by2 = det.bbox_xyxy
            else:
                dcx, dcy = det.center
                bx1, by1, bx2, by2 = dcx - 25, dcy - 25, dcx + 25, dcy + 25
            rx1 = max(0, int(bx1) - 8 - x0)
            ry1 = max(0, int(by1) - 8 - y0)
            rx2 = min(x1 - x0, int(bx2) + 8 + 1 - x0)
            ry2 = min(y1 - y0, int(by2) + 8 + 1 - y0)
            if rx2 > rx1 and ry2 > ry1:
                base_legal[ry1:ry2, rx1:rx2] = False

    if not np.any(base_legal):
        return None

    legal_roi = base_legal & (dist_roi >= eff_clearance)
    if not np.any(legal_roi):
        legal_roi = base_legal & (dist_roi >= 1.0)
    if not np.any(legal_roi):
        legal_roi = base_legal

    ys_rel, xs_rel = np.where(legal_roi)
    if xs_rel.size == 0:
        return None

    xs_abs = xs_rel.astype(np.float64) + float(x0)
    ys_abs = ys_rel.astype(np.float64) + float(y0)
    d2 = (xs_abs - tx) ** 2 + (ys_abs - ty) ** 2

    best_idx = int(np.argmin(d2))
    return int(xs_rel[best_idx] + x0), int(ys_rel[best_idx] + y0)


def compute_corridor_drop_geometry(
    center_pt: tuple[float, float],
    jump_pt: tuple[int, int],
    screen_size: tuple[int, int],
    detections: list[Any] | None = None,
    green_hull: np.ndarray | None = None,
    half_width: float = 38.0,
    red_contour: np.ndarray | None = None,
    deploy_mask: np.ndarray | None = None,
    border_offset_px: float | None = None,
    settings_cfg: dict | None = None,
) -> tuple[tuple[int, int], list[tuple[int, int]]]:
    """
    Calcula el punto de drop garantizado sobre el césped legal exterior para un salto dado.
    """
    cfg = settings_cfg if settings_cfg is not None else SETTINGS
    w, h = screen_size
    cx, cy = center_pt
    jx, jy = jump_pt
    dx, dy = float(jx - cx), float(jy - cy)
    dist = float(np.hypot(dx, dy))

    if dist < 18.0:
        ux, uy = 0.0, 1.0
    else:
        ux, uy = dx / dist, dy / dist

    tx, ty = -uy, ux

    if deploy_mask is not None:
        prep = sanitize_deploy_mask(deploy_mask, settings_cfg=cfg)
        if prep is not None:
            sanitized_m, known_m, dist_m = prep
            scale_x_m, scale_y_m = w / 2400.0, h / 1080.0
            safe_y_min_m = int(cfg.get("attack", {}).get("safe_drop_y_min", 138) * scale_y_m)
            safe_y_max_m = int(cfg.get("attack", {}).get("safe_drop_y_max", 750) * scale_y_m)
            safe_bounds_m = (
                int(round(120 * scale_x_m)),
                max(0, safe_y_min_m),
                min(w - 1, int(round(2280 * scale_x_m))),
                min(h - 1, safe_y_max_m),
            )
            hud_m = get_battle_hud_mask(h, w, include_drop_safe_strip=True)
            eff_off = float(border_offset_px if border_offset_px is not None else get_sneaky_border_offset_px(cfg))
            snapped = snap_ray_to_deploy_mask_border(
                target_pt=(jx, jy),
                anchor_pt=(cx, cy),
                deploy_mask=deploy_mask,
                offset_px=eff_off,
                safe_bounds=safe_bounds_m,
                hud_mask=hud_m,
                all_detections=detections,
                zone_name="CENTRO",
                prepared_mask=prep,
                settings_cfg=cfg,
            )
            if snapped is not None:
                drop_x, drop_y = snapped
                min_clr = min(8.0, max(4.0, eff_off * 0.5))

                def _stroke_pt_legal(px_s: int, py_s: int) -> bool:
                    if not (safe_bounds_m[0] <= px_s <= safe_bounds_m[2] and safe_bounds_m[1] <= py_s <= safe_bounds_m[3]):
                        return False
                    if hud_m[py_s, px_s] > 0:
                        return False
                    if not known_m[py_s, px_s] or sanitized_m[py_s, px_s] != 0:
                        return False
                    return float(dist_m[py_s, px_s]) >= min_clr

                def _safe_tangential_endpoint(sign: float) -> tuple[int, int]:
                    for hw in np.linspace(half_width, 0.0, 5):
                        cand_sx = int(round(drop_x + sign * hw * tx))
                        cand_sy = int(round(drop_y + sign * hw * ty))
                        if _stroke_pt_legal(cand_sx, cand_sy):
                            return (cand_sx, cand_sy)
                    return (drop_x, drop_y)

                p1 = _safe_tangential_endpoint(-1.0)
                p2 = _safe_tangential_endpoint(1.0)
                return (drop_x, drop_y), [p1, p2]

    def _finalize_safe_drop(t_candidate: float) -> tuple[tuple[int, int], list[tuple[int, int]]]:
        t_d = t_candidate

        max_bld_t = 0.0
        if detections:
            for d in detections:
                bx, by = d.center
                vx, vy = bx - cx, by - cy
                t_proj = vx * ux + vy * uy
                d_perp = abs(vx * tx + vy * ty)
                if t_proj > 0 and d_perp <= 65.0:
                    if t_proj > max_bld_t:
                        max_bld_t = t_proj

        if max_bld_t > 0:
            t_d = max(t_d, max_bld_t + 55.0)

        if detections:
            for _ in range(15):
                curr_x = cx + t_d * ux
                curr_y = cy + t_d * uy
                too_close = False
                for d in detections:
                    if hasattr(d, "bbox_xyxy"):
                        x1, y1, x2, y2 = d.bbox_xyxy
                    else:
                        bx, by = d.center
                        x1, y1, x2, y2 = bx - 25, by - 25, bx + 25, by + 25
                    dist_center = float(np.hypot(d.center[0] - curr_x, d.center[1] - curr_y))
                    dist_box = max(0, x1 - curr_x, curr_x - x2, y1 - curr_y, curr_y - y2)
                    if dist_center < 42.0 or dist_box < 10.0:
                        too_close = True
                        break
                if too_close:
                    t_d += 15.0
                else:
                    break

        raw_x = cx + t_d * ux
        raw_y = cy + t_d * uy
        scale_x = w / 2400.0
        scale_y = h / 1080.0

        def is_safe(qx: float, qy: float) -> bool:
            if red_contour is not None and len(red_contour) >= 3:
                if cv2.pointPolygonTest(red_contour, (float(qx), float(qy)), True) > 0.0:
                    return False
            elif green_hull is not None and len(green_hull) >= 3:
                proj = (qx - cx) * ux + (qy - cy) * uy
                raw_proj = (raw_x - cx) * ux + (raw_y - cy) * uy
                if proj < raw_proj - 2.0:
                    d_g = cv2.pointPolygonTest(green_hull, (float(qx), float(qy)), True)
                    if qy <= 60 and d_g > 0.0:
                        return False
                    if qx <= 200 and d_g > 0.0:
                        return False
                    if d_g > 44.0:
                        return False
            if detections:
                for d in detections:
                    if hasattr(d, "bbox_xyxy"):
                        bx1, by1, bx2, by2 = d.bbox_xyxy
                    else:
                        bx, by = d.center
                        bx1, by1, bx2, by2 = bx - 25, by - 25, bx + 25, by + 25
                    dist_center = float(np.hypot(d.center[0] - qx, d.center[1] - qy))
                    dist_box = max(0, bx1 - qx, qx - bx2, by1 - qy, qy - by2)
                    if dist_center < 40.0 or dist_box < 8.0:
                        return False
            return True

        tactical_min_x, tactical_max_x = int(0.08 * w), int(0.92 * w)
        tactical_min_y, tactical_max_y = int(0.05 * h), int(0.86 * h)
        cand_x = int(np.clip(raw_x, tactical_min_x, tactical_max_x))
        cand_y = int(np.clip(raw_y, tactical_min_y, tactical_max_y))

        if is_safe(cand_x, cand_y):
            drop_x, drop_y = cand_x, cand_y
        else:
            min_x, max_x = int(30 * scale_x), int(w - 30 * scale_x)
            min_y, max_y = int(30 * scale_y), int(955 * scale_y)
            cand2_x = int(np.clip(raw_x, min_x, max_x))
            cand2_y = int(np.clip(raw_y, min_y, max_y))
            if is_safe(cand2_x, cand2_y):
                drop_x, drop_y = cand2_x, cand2_y
            else:
                drop_x = int(np.clip(raw_x, 0, w - 1))
                drop_y = int(np.clip(raw_y, 0, h - 1))

        eb_y1, eb_y2 = int(730 * scale_y), int(885 * scale_y)
        eb_x2 = int(360 * scale_x)
        if eb_y1 <= drop_y <= eb_y2 and drop_x <= eb_x2:
            if raw_y < eb_y1:
                drop_y = eb_y1 - 5
            else:
                drop_x = eb_x2 + 10

        next_y1, next_y2 = int(850 * scale_y), int(980 * scale_y)
        next_x1 = int(2040 * scale_x)
        if next_y1 <= drop_y <= next_y2 and drop_x >= next_x1:
            if raw_y < next_y1:
                drop_y = next_y1 - 5
            else:
                drop_x = next_x1 - 10

        drop_x = int(np.clip(drop_x, int(0.08 * w), int(0.92 * w)))
        drop_y = int(np.clip(drop_y, int(0.05 * h), int(0.86 * h)))

        p1_x = int(np.clip(drop_x - half_width * tx, int(0.06 * w), int(0.94 * w)))
        p1_y = int(np.clip(drop_y - half_width * ty, int(0.04 * h), int(0.87 * h)))
        p2_x = int(np.clip(drop_x + half_width * tx, int(0.06 * w), int(0.94 * w)))
        p2_y = int(np.clip(drop_y + half_width * ty, int(0.04 * h), int(0.87 * h)))
        return (drop_x, drop_y), [(p1_x, p1_y), (p2_x, p2_y)]

    if green_hull is not None and len(green_hull) >= 3:
        N_g = len(green_hull)
        t_green_hits = []
        for i in range(N_g):
            x1, y1 = green_hull[i]
            x2, y2 = green_hull[(i + 1) % N_g]
            seg_dx, seg_dy = x2 - x1, y2 - y1
            det = ux * seg_dy - uy * seg_dx
            if abs(det) > 1e-5:
                t = ((x1 - cx) * seg_dy - (y1 - cy) * seg_dx) / det
                u_seg = ((x1 - cx) * uy - (y1 - cy) * ux) / det
                if t > 0 and 0.0 <= u_seg <= 1.0:
                    t_green_hits.append(t)

        if t_green_hits:
            t_drop = max(t_green_hits)
            return _finalize_safe_drop(t_drop)

    scale_x, scale_y = w / 2400.0, h / 1080.0
    hull = np.column_stack([
        _OUTER_GRASS_HULL[:, 0] * scale_x,
        _OUTER_GRASS_HULL[:, 1] * scale_y,
    ])
    N = len(hull)

    t_hits = []
    for i in range(N):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % N]
        seg_dx, seg_dy = x2 - x1, y2 - y1
        det = ux * seg_dy - uy * seg_dx
        if abs(det) > 1e-5:
            t = ((x1 - cx) * seg_dy - (y1 - cy) * seg_dx) / det
            u_seg = ((x1 - cx) * uy - (y1 - cy) * ux) / det
            if t > 0 and 0.0 <= u_seg <= 1.0:
                t_hits.append(t)

    t_outer = min(t_hits) if t_hits else 380.0
    t_drop = t_outer * 0.95
    return _finalize_safe_drop(t_drop)


def detect_village_boundary(
    img: np.ndarray,
    detections: list[Any] | None = None,
    mode: str | None = None,
    zone_name: str | None = None,
    settings_cfg: dict | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """
    Detector de frontera de exclusión roja de la aldea y perímetro verde de despliegue legal.
    Retorna: (red_contour, green_contour) de forma (N, 2) int32.
    """
    if img is None or img.size == 0:
        return None, None

    cfg = settings_cfg if settings_cfg is not None else SETTINGS
    h, w = img.shape[:2]
    if mode is None:
        mode = cfg.get("attack", {}).get("boundary_detection_mode", "canonical_diamond")

    if mode in ("deploy_zone_finder", "ai", "ai_deploy_zone"):
        try:
            from vision.deploy_zone_detector import get_deploy_zone_detector
            dz_detector = get_deploy_zone_detector()
            if dz_detector.is_ready():
                pts_bld, pts_grass = dz_detector.get_boundary_polygons(img, margin_px=25)
                if pts_bld is not None and pts_grass is not None:
                    return pts_bld, pts_grass
        except Exception as e:
            log.warning("Fallo en detección IA de zona de despliegue, usando fallback: %s", e)

    if mode == "canonical_diamond" or mode in ("deploy_zone_finder", "ai", "ai_deploy_zone"):
        attack_cfg = cfg.get("attack", {})
        if zone_name == "NORTE":
            cx, cy = w * 0.50, h * 1.25
        elif zone_name == "SUR":
            cx, cy = w * 0.50, -h * 0.25
        elif zone_name == "ESTE":
            cx, cy = -w * 0.25, h * 0.50
        elif zone_name == "OESTE":
            cx, cy = w * 1.25, h * 0.50
        else:
            cx = float(attack_cfg.get("canonical_center_x", CANONICAL_CENTER[0]))
            cy = float(attack_cfg.get("canonical_center_y", CANONICAL_CENTER[1]))
        rx_grass = float(attack_cfg.get("canonical_rx_grass", CANONICAL_RX_GRASS))
        ry_grass = float(attack_cfg.get("canonical_ry_grass", CANONICAL_RY_GRASS))
        rx_bld = CANONICAL_RX_BUILDABLE
        ry_bld = CANONICAL_RY_BUILDABLE

        pts_bld = np.array([
            [int(cx), int(cy - ry_bld)],
            [int(cx + rx_bld), int(cy)],
            [int(cx), int(cy + ry_bld)],
            [int(cx - rx_bld), int(cy)],
        ], dtype=np.int32).reshape((-1, 1, 2))

        pts_grass = np.array([
            [int(cx), int(cy - ry_grass)],
            [int(cx + rx_grass), int(cy)],
            [int(cx), int(cy + ry_grass)],
            [int(cx - rx_grass), int(cy)],
        ], dtype=np.int32).reshape((-1, 1, 2))

        return pts_bld, pts_grass

    scale_x = w / 2400.0
    scale_y = h / 1080.0

    hud_mask = get_battle_hud_mask(h, w)

    b, g, r = cv2.split(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    cond_bgr = (r > 130) & (g < 60) & (b < 60)
    cond_hsv = ((h_ch <= 12) | (h_ch >= 165)) & (s_ch >= 90) & (v_ch >= 90)
    cond_diff = (
        (r.astype(np.float32) - g.astype(np.float32) > 16)
        & (r.astype(np.float32) - b.astype(np.float32) > 35)
        & (r > 120)
        & ((h_ch <= 20) | (h_ch >= 165))
        & (s_ch >= 65)
    )
    red_mask = ((cond_bgr | cond_hsv | cond_diff) & (r > g)).astype(np.uint8) * 255
    red_mask[hud_mask > 0] = 0

    red_mask[int(888 * scale_y):, :] = 0
    red_mask[:int(60 * scale_y), :] = 0
    has_tr_detection = any(
        d.center[0] > int(1450 * scale_x) and d.center[1] < int(280 * scale_y)
        for d in (detections or [])
    )
    if not has_tr_detection:
        red_mask[:int(110 * scale_y), int(1500 * scale_x):] = 0
        red_mask[:int(220 * scale_y), int(1720 * scale_x):] = 0

    k_bridge = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    red_closed = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, k_bridge)
    base_mask = red_closed.copy()

    if detections:
        pad = int(35 * scale_y)
        for d in detections:
            cx, cy = d.center
            if cy < int(80 * scale_y) and (cx < int(0.20 * w) or cx > int(0.75 * w)):
                continue
            bx1, by1, bx2, by2 = getattr(d, "bbox_xyxy", (cx - 30, cy - 30, cx + 30, cy + 30))
            x1 = max(0, int(bx1 - pad))
            y1 = max(0, int(by1 - pad))
            x2 = min(w - 1, int(bx2 + pad))
            y2 = min(h - 1, int(by2 + pad))
            cv2.rectangle(base_mask, (x1, y1), (x2, y2), 255, -1)

    if np.sum(base_mask) == 0:
        return None, None

    max_det_y = max([d.bbox_xyxy[3] for d in (detections or [])] + [0])
    y_south_clamp = max(int(900 * scale_y), max_det_y + 4 if max_det_y > int(890 * scale_y) else 0)

    k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (91, 91))
    legal_mask = cv2.dilate(base_mask, k_dilate)
    k_bridge_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (85, 85))
    legal_mask = cv2.morphologyEx(legal_mask, cv2.MORPH_CLOSE, k_bridge_outer)

    legal_mask[:int(60 * scale_y), :] = 0
    if not has_tr_detection:
        legal_mask[:int(110 * scale_y), int(1500 * scale_x):] = 0
        legal_mask[:int(220 * scale_y), int(1720 * scale_x):] = 0
    legal_mask[y_south_clamp:, :] = 0

    cnts, _ = cv2.findContours(legal_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, None

    main_legal = max(cnts, key=cv2.contourArea)
    solid_legal = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(solid_legal, [main_legal], -1, 255, -1)

    solid_legal[:int(60 * scale_y), :] = 0
    if not has_tr_detection:
        solid_legal[:int(110 * scale_y), int(1500 * scale_x):] = 0
        solid_legal[:int(220 * scale_y), int(1720 * scale_x):] = 0
    solid_legal[y_south_clamp:, :] = 0

    k_close_red = cv2.getStructuringElement(cv2.MORPH_RECT, (45, 45))
    red_fused = cv2.morphologyEx(base_mask, cv2.MORPH_CLOSE, k_close_red)
    cnts_rf, _ = cv2.findContours(red_fused, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid_red = np.zeros((h, w), dtype=np.uint8)
    if cnts_rf:
        valid_rf = [c for c in cnts_rf if cv2.contourArea(c) > 2000]
        if not valid_rf:
            valid_rf = cnts_rf
        for c in valid_rf:
            cv2.drawContours(solid_red, [c], -1, 255, -1)
        if len(valid_rf) > 1:
            all_pts = np.vstack(valid_rf)
            if len(all_pts) >= 3:
                cv2.drawContours(solid_red, [cv2.convexHull(all_pts)], -1, 255, -1)
    else:
        solid_red = cv2.erode(solid_legal, k_dilate)

    solid_red[:int(60 * scale_y), :] = 0
    if not has_tr_detection:
        solid_red[:int(110 * scale_y), int(1500 * scale_x):] = 0
        solid_red[:int(220 * scale_y), int(1720 * scale_x):] = 0
    solid_red[int(888 * scale_y):, :] = 0

    if mode == "high_res_contour":
        cnts_g, _ = cv2.findContours(solid_legal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_KCOS)
        main_g = max(cnts_g, key=cv2.contourArea)
        green_contour = cv2.approxPolyDP(main_g, epsilon=2.5, closed=True)

        cnts_r, _ = cv2.findContours(solid_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_KCOS)
        if cnts_r:
            main_r = max(cnts_r, key=cv2.contourArea)
            red_contour = cv2.approxPolyDP(main_r, epsilon=2.5, closed=True)
        else:
            red_contour = green_contour.copy()
    else:
        M = cv2.moments(solid_legal)
        cx = float(M["m10"] / M["m00"]) if M["m00"] > 0 else w / 2.0
        cy = float(M["m01"] / M["m00"]) if M["m00"] > 0 else h / 2.0

        angles = np.linspace(0, 2 * np.pi, 360, endpoint=False)
        green_pts = []
        red_pts = []
        step = 3
        r_max = int(np.hypot(w, h))

        for theta in angles:
            ux, uy = float(np.cos(theta)), float(np.sin(theta))
            r_candidates = []
            if abs(ux) > 1e-4:
                r_candidates.append((w - 1 - cx) / ux if ux > 0 else (0 - cx) / ux)
            if abs(uy) > 1e-4:
                r_candidates.append((h - 1 - cy) / uy if uy > 0 else (0 - cy) / uy)
            r_border = min([rc for rc in r_candidates if rc > 0], default=r_max)

            r_vals = np.arange(int(r_border), 0, -step)
            xs = np.clip(np.int32(cx + r_vals * ux), 0, w - 1)
            ys = np.clip(np.int32(cy + r_vals * uy), 0, h - 1)

            vals_green = solid_legal[ys, xs]
            idx_green = np.where(vals_green > 0)[0]
            green_pts.append([xs[idx_green[0]], ys[idx_green[0]]] if len(idx_green) > 0 else [int(cx), int(cy)])

            vals_red = solid_red[ys, xs]
            idx_red = np.where(vals_red > 0)[0]
            red_pts.append([xs[idx_red[0]], ys[idx_red[0]]] if len(idx_red) > 0 else [int(cx), int(cy)])

        green_contour = np.array(green_pts, dtype=np.int32)
        red_contour = np.array(red_pts, dtype=np.int32)

    if red_contour is not None and red_contour.ndim == 3:
        red_contour = red_contour.reshape((-1, 2))
    if green_contour is not None and green_contour.ndim == 3:
        green_contour = green_contour.reshape((-1, 2))

    return red_contour, green_contour


def boxes_iou_xyxy(box1: tuple[int, int, int, int], box2: tuple[int, int, int, int]) -> float:
    """Calcula el Intersection over Union (IoU) entre dos bounding boxes en formato (x1, y1, x2, y2)."""
    xA = max(box1[0], box2[0])
    yA = max(box1[1], box2[1])
    xB = min(box1[2], box2[2])
    yB = min(box1[3], box2[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    boxBArea = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    unionArea = float(boxAArea + boxBArea - interArea)
    if unionArea <= 0.0:
        return 0.0
    return interArea / unionArea


def compute_exact_camera_shift(
    center_img: np.ndarray,
    pan_img: np.ndarray,
    *,
    settings_cfg: dict | None = None,
) -> tuple[int, int] | None:
    """
    Calcula la traslación exacta (dx, dy) al píxel entre la captura central y una captura
    paneada usando correlación cruzada normalizada (cv2.TM_CCOEFF_NORMED).
    """
    if center_img is None or pan_img is None:
        return None
    cfg = settings_cfg if settings_cfg is not None else SETTINGS
    with perf_span("cv.camera_shift"):
        use_cache = _is_cache_cv_ops_enabled(cfg)
        fp_center = frame_fingerprint(center_img) if use_cache else None
        fp_pan = frame_fingerprint(pan_img) if use_cache else None
        cache_key = (fp_center, fp_pan) if (use_cache and fp_center is not None and fp_pan is not None) else None
        if cache_key is not None:
            with _CV_CACHE_LOCK:
                cached_shift = _CAMERA_SHIFT_CACHE.get(cache_key, _CACHE_MISSING)
                if cached_shift is not _CACHE_MISSING:
                    _CAMERA_SHIFT_CACHE.move_to_end(cache_key)
                    return cached_shift

        h, w = center_img.shape[:2]
        tx1, ty1, tx2, ty2 = int(w * 0.36), int(h * 0.34), int(w * 0.64), int(h * 0.66)
        tpl = cv2.cvtColor(pan_img[ty1:ty2, tx1:tx2], cv2.COLOR_BGR2GRAY)
        same_frame = (
            (center_img is pan_img or fp_center == fp_pan)
            if cache_key is not None
            else np.array_equal(center_img, pan_img)
        )
        if (
            center_img.shape == pan_img.shape
            and float(np.std(tpl)) > 1.0
            and same_frame
        ):
            shift_res: tuple[int, int] | None = (0, 0)
        else:
            sy1, sy2 = int(h * 0.08), int(h * 0.88)
            search_roi = cv2.cvtColor(center_img[sy1:sy2, :], cv2.COLOR_BGR2GRAY)
            if float(np.std(tpl)) < 2.0 or float(np.std(search_roi)) < 2.0:
                shift_res = None
            else:
                use_pyramid = bool(cfg.get("perf", {}).get("shift_pyramid", False))
                if use_pyramid and tpl.shape[0] >= 16 and tpl.shape[1] >= 16:
                    search_half = cv2.resize(search_roi, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                    tpl_half = cv2.resize(tpl, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                    if (
                        search_half.shape[0] >= tpl_half.shape[0]
                        and search_half.shape[1] >= tpl_half.shape[1]
                        and tpl_half.shape[0] >= 8
                        and tpl_half.shape[1] >= 8
                    ):
                        res_half = cv2.matchTemplate(search_half, tpl_half, cv2.TM_CCOEFF_NORMED)
                        _, _, _, max_loc_half = cv2.minMaxLoc(res_half)
                        cx0 = int(max_loc_half[0]) * 2
                        cy0 = int(max_loc_half[1]) * 2
                        rx1 = max(0, cx0 - 2)
                        ry1 = max(0, cy0 - 2)
                        rx2 = min(search_roi.shape[1], cx0 + tpl.shape[1] + 2)
                        ry2 = min(search_roi.shape[0], cy0 + tpl.shape[0] + 2)
                        refine_roi = search_roi[ry1:ry2, rx1:rx2]
                        res = cv2.matchTemplate(refine_roi, tpl, cv2.TM_CCOEFF_NORMED)
                        _, max_val, _, max_loc = cv2.minMaxLoc(res)
                        matched_x = int(rx1 + max_loc[0])
                        matched_y = int(ry1 + max_loc[1] + sy1)
                    else:
                        res = cv2.matchTemplate(search_roi, tpl, cv2.TM_CCOEFF_NORMED)
                        _, max_val, _, max_loc = cv2.minMaxLoc(res)
                        matched_x = int(max_loc[0])
                        matched_y = int(max_loc[1] + sy1)
                else:
                    res = cv2.matchTemplate(search_roi, tpl, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, max_loc = cv2.minMaxLoc(res)
                    matched_x = int(max_loc[0])
                    matched_y = int(max_loc[1] + sy1)

                if max_val < 0.65:
                    log.warning("⚠️ Costura descartada por baja correlación (score=%.2f < 0.65)", max_val)
                    shift_res = None
                else:
                    dx = matched_x - tx1
                    dy = matched_y - ty1
                    shift_res = (dx, dy)

        if cache_key is not None:
            with _CV_CACHE_LOCK:
                _CAMERA_SHIFT_CACHE[cache_key] = shift_res
                if len(_CAMERA_SHIFT_CACHE) > 8:
                    _CAMERA_SHIFT_CACHE.popitem(last=False)
        return shift_res


def translate_point_by_shift(pt: tuple[float, float], dx: int, dy: int) -> tuple[int, int]:
    """Traslada un punto del encuadre de referencia al nuevo encuadre dado `coord_ref = coord_cur + (dx, dy)`."""
    return int(round(float(pt[0]) - float(dx))), int(round(float(pt[1]) - float(dy)))


def translate_mask_by_shift(
    mask: np.ndarray,
    dx: int,
    dy: int,
    fill_value: int = 255,
    exclude_hud: bool = True,
) -> np.ndarray:
    """
    Traslada una máscara binaria del encuadre de referencia al nuevo encuadre
    usando `coord_ref = coord_cur + (dx, dy)`.
    """
    h, w = mask.shape[:2]
    src = mask.astype(np.uint8, copy=True)
    if exclude_hud:
        ref_hud = get_battle_hud_mask(h, w, include_drop_safe_strip=False)
        src[ref_hud > 0] = int(fill_value)
    if dx == 0 and dy == 0:
        return src
    M = np.float32([[1.0, 0.0, float(-dx)], [0.0, 1.0, float(-dy)]])
    return cv2.warpAffine(
        src,
        M,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=int(fill_value),
    )
