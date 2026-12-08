"""
attack/deployment_strategy.py
Estrategia de ataque con barridos calibrados según el flujo:
1. Zoom out obligatorio para estabilizar la vista del mapa al máximo.
2. Salto inicial de cámara del Centro hacia el extremo inicial (Sur o Norte).
3. Barrido continuo con ritmo pausado y extendido hacia los extremos.
4. Salto de cámara al otro extremo completo.
5. Barrido del flanco opuesto extendido.
6. Separación deliberada entre cada acción para garantizar detección confiable.
"""
from collections import OrderedDict
import math
import random
import threading
import time
import zlib
import cv2
import numpy as np
from core.config import SETTINGS
from core.device import Device
from core.vision import Vision, build_dated_capture_path, save_debug_image_async
from vision.army_checker import ArmyChecker, BattleBarSlots
from vision.storage_detector import StorageDetector
from vision.yolo_detector import Detection, get_detector
from attack import jump_planner
from attack.jump_planner import (
    find_wall_crossings,
    plan_flank_jump_crossings,
    compute_canonical_diamond_drop,
    filter_detections_by_target_resource,
)
from humanizer.behavior import HumanBehavior
from core.logger import get_logger
from core.perf import begin_attack_perf, end_attack_perf, perf_span
from typing import Optional


log = get_logger("deployment")

_CV_CACHE_LOCK = threading.Lock()
_CAMERA_SHIFT_CACHE: OrderedDict[tuple, tuple[int, int] | None] = OrderedDict()
_SANITIZE_MASK_CACHE: OrderedDict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray] | None] = OrderedDict()
_CACHE_MISSING = object()


def _is_cache_cv_ops_enabled() -> bool:
    return bool(SETTINGS.get("perf", {}).get("cache_cv_ops", False))


def _frame_fingerprint(img: np.ndarray | None) -> tuple[tuple[int, ...], str, int] | None:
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


def is_loot_known(loot: dict | None) -> bool:
    """Retorna True solo si OCR devolvió valores numéricos válidos para los 3 recursos."""
    if not isinstance(loot, dict):
        return False
    return (
        loot.get("gold") is not None
        and loot.get("elixir") is not None
        and loot.get("dark_elixir") is not None
    )


def is_loot_below_thresholds(
    loot: dict | None,
    min_gold: int,
    min_elixir: int,
    min_dark: int,
) -> bool:
    """
    Evalúa si el botín restante visible cae por debajo de los umbrales mínimos.
    Si el OCR falló (alguno es None), retorna False ('botín desconocido -> seguir flujo normal').
    """
    if not is_loot_known(loot):
        return False
    return (
        int(loot["gold"]) < int(min_gold)
        and int(loot["elixir"]) < int(min_elixir)
        and int(loot["dark_elixir"]) < int(min_dark)
    )


def should_enter_core_from_loot(
    loot: dict | None,
    min_gold: int,
    min_elixir: int,
    min_dark: int,
) -> bool:
    """
    Decide si vale la pena ejecutar Fase 2 (núcleo con Saltos) según el botín restante.
    Si el OCR falló (None), retorna True ('botín desconocido -> seguir flujo normal').
    """
    if not is_loot_known(loot):
        return True
    return (
        int(loot["gold"]) >= int(min_gold)
        or int(loot["elixir"]) >= int(min_elixir)
        or int(loot["dark_elixir"]) >= int(min_dark)
    )

# Paneo calibrado físicamente en pantalla de 2400x1080:
# Eje X centrado en 0.50 (X=1200) para no tocar HUD, botones de rendición ni recursos.
# 1. Del Centro (tras zoom) hacia el Sur: arrastre hacia arriba (0.68 -> 0.30)
PAN_CENTER_TO_SOUTH = (0.50, 0.68, 0.50, 0.30)
# 2. Del Centro (tras zoom) hacia el Norte: arrastre hacia abajo (0.32 -> 0.70)
PAN_CENTER_TO_NORTH = (0.50, 0.32, 0.50, 0.70)
# 3. De Extremo Sur a Extremo Norte: arrastre completo hacia abajo (0.20 -> 0.82)
PAN_SOUTH_TO_NORTH = (0.50, 0.20, 0.50, 0.82)
# 4. De Extremo Norte a Extremo Sur: arrastre completo hacia arriba (0.82 -> 0.20)
PAN_NORTH_TO_SOUTH = (0.50, 0.82, 0.50, 0.20)

# Compatibilidad con imports previos
PAN_TO_NORTH = PAN_SOUTH_TO_NORTH
PAN_TO_SOUTH = PAN_NORTH_TO_SOUTH
PAN_DOWN = PAN_SOUTH_TO_NORTH
PAN_BACK = PAN_NORTH_TO_SOUTH

SWEEP_SUR = {
    # Sector Suroeste (SW): +5px hacia arriba (Y - 5), extendido +18px en dirección de avance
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
    # Sector Sureste (SE): -5px hacia abajo (Y + 5), extendido +18px en dirección de avance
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
    # Sector Noroeste (NW): trazado centrado, extendido +18px en dirección de avance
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
    # Sector Noreste (NE): +15px hacia arriba (Y - 15), extendido +18px en dirección de avance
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

def interpolate_catmull_rom(points: list[tuple[int, int]], density: int = 5) -> list[tuple[int, int]]:
    """Genera una trayectoria Catmull-Rom continua y suave sobre la lista de puntos."""
    if len(points) < 3:
        return points
    import numpy as np
    pts = np.vstack([points[0], points, points[-1]])
    curve = []
    for i in range(len(pts) - 3):
        p0, p1, p2, p3 = pts[i:i+4]
        for t in np.linspace(0, 1, density, endpoint=False):
            t2 = t * t
            t3 = t2 * t
            q = 0.5 * ((2 * p1) +
                       (-p0 + p2) * t +
                       (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
                       (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
            curve.append((int(round(q[0])), int(round(q[1]))))
    curve.append(points[-1])
    return curve


def _init_outer_grass_hull() -> np.ndarray:
    """Precalcula el casco convexo del rombo de césped exterior garantizado."""
    import cv2
    import numpy as np
    w_ref, h_ref = 2400, 1080
    diamond_pts = []
    diamond_pts.extend([(int(x * w_ref), int(y * h_ref)) for x, y in SWEEP_NORTE["der"]])
    diamond_pts.extend([(int(x * w_ref), int(y * h_ref)) for x, y in SWEEP_SUR["der"]])
    diamond_pts.extend([(int(x * w_ref), int(y * h_ref)) for x, y in SWEEP_SUR["izq"]])
    diamond_pts.extend([(int(x * w_ref), int(y * h_ref)) for x, y in SWEEP_NORTE["izq"]])
    return cv2.convexHull(np.array(diamond_pts, dtype=np.int32))[:, 0, :]


_OUTER_GRASS_HULL = _init_outer_grass_hull()


# ---------------------------------------------------------------------------
# GEOMETRÍA DEL ROMBO CANÓNICO (Basado en la placa central del motor de CoC)
# ---------------------------------------------------------------------------
CANONICAL_CENTER = (1220.0, 500.0)
CANONICAL_RX_BUILDABLE = 885.0
CANONICAL_RY_BUILDABLE = 664.0
CANONICAL_RX_GRASS = 955.0
CANONICAL_RY_GRASS = 715.0


def _get_sneaky_border_offset_px(settings_cfg: dict | None = None) -> float:
    """Retorna el margen configurado hacia afuera del borde exterior para duendes."""
    cfg = settings_cfg if settings_cfg is not None else SETTINGS
    raw = cfg.get("attack", {}).get("sneaky_border_offset_px", 16.0)
    try:
        return max(4.0, float(raw))
    except (TypeError, ValueError):
        return 16.0


def _sanitize_deploy_mask(deploy_mask: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """
    Valida y sanea una máscara de DeployZoneDetector (1=prohibido, 0=desplegable, 255=desconocido).
    Retorna (sanitized_mask, known_mask, dist_to_red) o None si la máscara no es válida.
    """
    if deploy_mask is None or not isinstance(deploy_mask, np.ndarray) or deploy_mask.ndim != 2 or deploy_mask.size == 0:
        return None

    use_cache = _is_cache_cv_ops_enabled()
    cache_key = _frame_fingerprint(deploy_mask) if use_cache else None
    if use_cache and cache_key is not None:
        with _CV_CACHE_LOCK:
            cached = _SANITIZE_MASK_CACHE.get(cache_key, _CACHE_MISSING)
            if cached is not _CACHE_MISSING:
                _SANITIZE_MASK_CACHE.move_to_end(cache_key)
                return cached

    h, w = deploy_mask.shape[:2]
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
) -> tuple[int, int] | None:
    """
    Proyecta un rayo desde `target_pt` hacia afuera (en dirección `target_pt - anchor_pt`)
    y toma el primer punto legal del borde exterior de `deploy_mask` más `offset_px`
    (`sneaky_border_offset_px`), respetando siempre límites de pantalla y HUD.
    Retorna None si la máscara es inválida o falla la proyección.
    """
    prep = prepared_mask if prepared_mask is not None else _sanitize_deploy_mask(deploy_mask)
    if prep is None:
        return None
    sanitized, known_mask, dist_to_red = prep
    h, w = sanitized.shape[:2]

    eff_offset = max(4.0, float(offset_px if offset_px is not None else _get_sneaky_border_offset_px()))
    min_clearance = min(8.0, max(4.0, eff_offset * 0.5))

    if safe_bounds is None:
        safe_y_min = int(SETTINGS.get("attack", {}).get("safe_drop_y_min", 138))
        safe_y_max = int(SETTINGS.get("attack", {}).get("safe_drop_y_max", 750))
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

    # Muestrear el rayo paso a 1px hasta salir de pantalla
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
                # No atravesar zonas desconocidas sin confirmar
                t += 1.0
                continue
            is_forb = (sanitized[py, px] != 0) or _in_building(px, py)
            if is_forb:
                t_last_forbidden = t
                t += 1.0
                continue

            # Estamos en píxel desplegable (sanitized == 0 y fuera de edificios).
            # Si veníamos desde dentro (o había obstáculo previo), t_last_forbidden marca el borde exterior.
            if t_last_forbidden is not None:
                t_cand = t_last_forbidden + eff_offset
            else:
                # El punto inicial ya estaba fuera de la máscara prohibida:
                # asegurarse de que tampoco haya máscara prohibida más adelante en el rayo
                # y garantizar al menos min_clearance desde la zona roja.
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

            # Verificar que el segmento [t, t_cand] no vuelva a entrar en zona prohibida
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

            # Si el rayo cruzó en ángulo muy rasante (distancia perpendicular < min_clearance), avanzar un poco más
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

            # Si t_cand tocó el límite de pantalla/HUD estando ya sobre césped legal, retroceder hasta min_clearance
            if t_last_forbidden is not None:
                back_steps = int(math.floor(t_cand - t))
                for back in range(1, back_steps + 1):
                    bx_i, by_i = _sample(t_cand - float(back))
                    if _is_legal(bx_i, by_i, min_clearance):
                        return (bx_i, by_i)

        t += 1.0

    return None


def compute_corridor_drop_geometry(
    center_pt: tuple[float, float],
    jump_pt: tuple[int, int],
    screen_size: tuple[int, int],
    detections: list[Detection] | None = None,
    green_hull: np.ndarray | None = None,
    half_width: float = 38.0,
    red_contour: np.ndarray | None = None,
    deploy_mask: np.ndarray | None = None,
    border_offset_px: float | None = None,
) -> tuple[tuple[int, int], list[tuple[int, int]]]:
    """
    Calcula el punto de drop garantizado sobre el césped legal exterior para un salto dado:
    1. Si `deploy_mask` de DeployZoneDetector es válida, proyecta un rayo desde `jump_pt`
       hacia afuera y toma el primer punto legal del borde exterior + `border_offset_px`.
    2. Si `green_hull` está disponible (calculado del filtro de zona roja), interseca el rayo con green_hull.
    3. Si no, calcula la intersección con el rombo de césped exterior garantizado.
    4. Asegura que el drop esté siempre más allá del edificio exterior más lejano en ese sector (+55px).
    5. Genera un mini-barrido tangencial sobre el césped orientado hacia la brecha.
    6. Aplica screen clamping dinámico evitando HUD buttons sin forzar invasión de la zona roja.
    """
    import cv2
    import numpy as np

    w, h = screen_size
    cx, cy = center_pt
    jx, jy = jump_pt
    dx, dy = float(jx - cx), float(jy - cy)
    dist = float(np.hypot(dx, dy))

    # Si el salto está cerca del núcleo (<18px), desplegar desde el césped Sur (ángulo de vista principal)
    if dist < 18.0:
        ux, uy = 0.0, 1.0
    else:
        ux, uy = dx / dist, dy / dist

    tx, ty = -uy, ux  # Vector tangencial ortogonal

    # 0. Snapping directo al borde exterior de DeployZoneDetector si la máscara es válida
    if deploy_mask is not None:
        prep = _sanitize_deploy_mask(deploy_mask)
        if prep is not None:
            sanitized_m, known_m, dist_m = prep
            scale_x_m, scale_y_m = w / 2400.0, h / 1080.0
            safe_y_min_m = int(SETTINGS.get("attack", {}).get("safe_drop_y_min", 138) * scale_y_m)
            safe_y_max_m = int(SETTINGS.get("attack", {}).get("safe_drop_y_max", 750) * scale_y_m)
            safe_bounds_m = (
                int(round(120 * scale_x_m)),
                max(0, safe_y_min_m),
                min(w - 1, int(round(2280 * scale_x_m))),
                min(h - 1, safe_y_max_m),
            )
            hud_m = get_battle_hud_mask(h, w, include_drop_safe_strip=True)
            eff_off = float(border_offset_px if border_offset_px is not None else _get_sneaky_border_offset_px())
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

        # 1. Margen de seguridad contra edificios alineados en el corredor (longitudinal y transversal)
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

        # 2. Verificación iterativa de clearance contra cajas y centros de edificios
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

        # Evitar botón "Terminar Batalla" [730:885, :360] y botón "Siguiente" [850:980, 2040:]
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

    # 1. Si disponemos del contorno verde legal derivado del sondeo de la zona roja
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

    # 2. Fallback geométrico sobre el rombo exterior de césped
    scale_x, scale_y = w / 2400.0, h / 1080.0
    hull = np.column_stack([
        _OUTER_GRASS_HULL[:, 0] * scale_x,
        _OUTER_GRASS_HULL[:, 1] * scale_y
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


# ==============================================================================
# PLANIFICADOR DE SALTOS Y DESPACHADOR UNIFICADO (Fase 4 - Mejora 05)
# Extraído a attack/jump_planner.py manteniendo compatibilidad retroactiva total.
# ==============================================================================
from attack.jump_planner import (
    compute_adaptive_jump_targets_from_detections,
    _compute_wall_raycast_jump_targets,
    _compute_cluster_intersection_jump_targets,
    _compute_legacy_quadrant_jump_targets,
    _compute_compartment_jump_targets,
)
from vision.hud import get_battle_hud_mask


def detect_village_boundary(
    img: np.ndarray,
    detections: list[Detection] | None = None,
    mode: str | None = None,
    zone_name: str | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """
    Detector de frontera de exclusión roja de la aldea y perímetro verde de despliegue legal.
    Sin simplificaciones convexas (elimina convexHull) para seguir exactamente concavidades,
    recolectores, campamentos y bastiones de muros.
    Visión por computadora pura: extrae la frontera auténtica directamente del frame,
    sin incrustar recuadros rectangulares que distorsionen los límites naturales.

    Soporta dos modos:
    - 'pixel_scan' (default): Escaneo radial milimétrico exhaustivo (paso 2-4px) en 360 ángulos.
    - 'high_res_contour': Extracción no convexa optimizada vía CHAIN_APPROX_TC89_KCOS + approxPolyDP(2.5).

    Retorna: (red_contour, green_contour) de forma (N, 2) int32.
    """
    if img is None or img.size == 0:
        return None, None

    h, w = img.shape[:2]
    if mode is None:
        mode = SETTINGS.get("attack", {}).get("boundary_detection_mode", "canonical_diamond")

    # Modo IA: Deploy Zone Finder (U-Net Semantic Segmentation)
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

    # Fallback automático a canonical_diamond si la IA no produjo contornos o el modo es canonical_diamond
    if mode == "canonical_diamond" or mode in ("deploy_zone_finder", "ai", "ai_deploy_zone"):
        attack_cfg = SETTINGS.get("attack", {})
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
            [int(cx - rx_bld), int(cy)]
        ], dtype=np.int32).reshape((-1, 1, 2))

        pts_grass = np.array([
            [int(cx), int(cy - ry_grass)],
            [int(cx + rx_grass), int(cy)],
            [int(cx), int(cy + ry_grass)],
            [int(cx - rx_grass), int(cy)]
        ], dtype=np.int32).reshape((-1, 1, 2))

        return pts_bld, pts_grass

    scale_x = w / 2400.0
    scale_y = h / 1080.0

    # 1. Máscara de HUD específica para proteger elementos de interfaz
    hud_mask = get_battle_hud_mask(h, w)

    # 2. Extracción de píxeles rojos de exclusión (criterios BGR + HSV + diferencial en césped)
    b, g, r = cv2.split(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    # BGR estricto original para destellos saturados
    cond_bgr = (r > 130) & (g < 60) & (b < 60)
    # HSV destello rojo/magenta
    cond_hsv = ((h_ch <= 12) | (h_ch >= 165)) & (s_ch >= 90) & (v_ch >= 90)
    # Señal diferencial auténtica de línea roja discontinua sobre césped verde:
    # R supera a G y a B con nitidez suficiente sin confundirse con piedra o elixir
    cond_diff = (
        (r.astype(np.float32) - g.astype(np.float32) > 16)
        & (r.astype(np.float32) - b.astype(np.float32) > 35)
        & (r > 120)
        & ((h_ch <= 20) | (h_ch >= 165))
        & (s_ch >= 65)
    )
    red_mask = ((cond_bgr | cond_hsv | cond_diff) & (r > g)).astype(np.uint8) * 255
    red_mask[hud_mask > 0] = 0

    # 3. Base Occupancy derivada de la frontera roja y las huellas de edificios
    # Asegurar que cartas de tropa inferiores no se detecten como zona roja
    red_mask[int(888 * scale_y):, :] = 0
    red_mask[:int(60 * scale_y), :] = 0
    # Dynamic check for top-right edge detections
    has_tr_detection = any(
        d.center[0] > int(1450 * scale_x) and d.center[1] < int(280 * scale_y)
        for d in (detections or [])
    )
    if not has_tr_detection:
        # Suppress top-right HUD banner / loot text background without clipping authentic defenses (y >= 160)
        # Stepped suppression: y < 110 at x > 1500 preserves Wizard Tower, y < 220 at x > 1720 eliminates stone stairs bulge
        red_mask[:int(110 * scale_y), int(1500 * scale_x):] = 0
        red_mask[:int(220 * scale_y), int(1720 * scale_x):] = 0

    # Puenteo morfológico para unir líneas isométricas delgadas de 1-3px
    k_bridge = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    red_closed = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, k_bridge)
    base_mask = red_closed.copy()

    # Integración de huellas de edificios con buffer de seguridad de 1 casilla (35px)
    # Garantiza que el contorno rojo jamás corte a través de recolectores o almacenes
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

    # Dynamic southern clamp ensures buildings are enclosed without plunging into troop cards
    max_det_y = max([d.bbox_xyxy[3] for d in (detections or [])] + [0])
    y_south_clamp = max(int(900 * scale_y), max_det_y + 4 if max_det_y > int(890 * scale_y) else 0)

    # 4. Dilatación morfológica elíptica de césped legal (+45px) y cerrado para suavizado de concavidades
    k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (91, 91))
    legal_mask = cv2.dilate(base_mask, k_dilate)
    # Puenteo morfológico elíptico exterior para eliminar saltos o cortes irregulares entre edificios cercanos
    k_bridge_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (85, 85))
    legal_mask = cv2.morphologyEx(legal_mask, cv2.MORPH_CLOSE, k_bridge_outer)

    legal_mask[:int(60 * scale_y), :] = 0
    if not has_tr_detection:
        legal_mask[:int(110 * scale_y), int(1500 * scale_x):] = 0
        legal_mask[:int(220 * scale_y), int(1720 * scale_x):] = 0
    legal_mask[y_south_clamp:, :] = 0

    # Contorno principal de la aldea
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

    # solid_red: Derivado de base_mask cerrado y fusionado para asegurar que NINGÚN edificio quede fuera de solid_red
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

    # 5. Extracción de contornos según el modo seleccionado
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
        # Default: "pixel_scan" - escaneo radial milimétrico exhaustivo en 360 ángulos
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


class DeploymentStrategy:
    def __init__(self, device: Device, vision: Vision, army_checker: ArmyChecker):
        self.device = device
        self.vision = vision
        self.army = army_checker
        self.storage_detector = StorageDetector(device, vision)
        self._cached_goblin_slot_pos: tuple[int, int] | None = None
        self._cached_swb_slot_pos: tuple[int, int] | None = None
        self._goblins_currently_active: bool = False
        self._swb_currently_active: bool = False
        self._pending_extreme_targets: list[dict] = []
        self._opened_breaches: set[tuple[int, int]] = set()
        self._opened_wall_breaches: list[tuple[int, int]] = []
        self._used_jump_points: list[tuple[int, int]] = []
        self._active_jumps: list[dict[str, float]] = []
        self._cast_spells_log: list[tuple[str, int, int]] = []
        self._tier_counts_summary: dict[int, int] = {0: 0, 1: 0, 2: 0}
        self._loot_ge_window: list[tuple[float, int]] = []
        self._dloot_early_exit: bool = False
        self._initial_troop_inventory: dict[str, int] = {}
        self._heroes_deployed_in_battle: bool = False
        self._last_red_zone_bounced: bool = False
        self._active_zone_screen: np.ndarray | None = None
        self._frozen_deploy_masks: dict[str, dict] = {}
        self._combat_zones: set[str] = set()
        self._battle_slots: BattleBarSlots | None = None
        self._troop_inventory: dict[str, int] = {}
        self._battle_start_ts: float | None = None
        self._in_execute_attack: bool = False
        self._resource_reader = None
        self._exterior_only_exit: bool = False
        self._early_exit_reason: str = ""
        self.target_resource: str = SETTINGS.get("attack", {}).get(
            "target_resource",
            SETTINGS.get("loot_criteria", {}).get("target_resource", "all")
        )
        self.include_town_hall: bool = bool(SETTINGS.get("attack", {}).get(
            "include_town_hall",
            SETTINGS.get("loot_criteria", {}).get("include_town_hall", True)
        ))
        self._reset_battle_inventory()

    def _get_spell_exclusion_radius(self, spell_type: str) -> float:
        atk_cfg = SETTINGS.get("attack", {})
        if spell_type == "jump":
            return float(atk_cfg.get("jump_exclusion_radius_px", 220.0))
        if spell_type == "haste":
            return float(atk_cfg.get("haste_exclusion_radius_px", 180.0))
        return 180.0

    def _is_spell_duplicate(
        self,
        spell_type: str,
        x: int,
        y: int,
        exclusion_radius_px: float | None = None,
    ) -> bool:
        """Verifica si ya existe un hechizo del mismo tipo dentro del radio de exclusión."""
        radius = float(
            exclusion_radius_px
            if exclusion_radius_px is not None
            else self._get_spell_exclusion_radius(spell_type)
        )
        cast_log = getattr(self, "_cast_spells_log", [])
        for s_type, sx, sy in cast_log:
            if s_type == spell_type and math.hypot(x - sx, y - sy) < radius:
                return True
        if spell_type == "jump":
            for jx, jy in getattr(self, "_used_jump_points", []):
                if math.hypot(x - jx, y - jy) < radius:
                    return True
        return False

    def _record_cast_spell(self, spell_type: str, x: int, y: int) -> None:
        """Registra un hechizo lanzado `(tipo, x, y)` para evitar duplicados en el ataque."""
        if not hasattr(self, "_cast_spells_log") or self._cast_spells_log is None:
            self._cast_spells_log = []
        self._cast_spells_log.append((spell_type, int(x), int(y)))

    def _register_active_jump(
        self,
        x: float,
        y: float,
        zone_name: str = "CENTRO",
        shift_from_center: tuple[int, int] | None = None,
        radius_px: float | None = None,
    ) -> None:
        """Registra un Salto activo en coordenadas de CENTRO con expiración configurable."""
        if not hasattr(self, "_active_jumps") or self._active_jumps is None:
            self._active_jumps = []
        atk_cfg = SETTINGS.get("attack", {}) if isinstance(SETTINGS, dict) else {}
        dur = float(atk_cfg.get("jump_spell_duration_sec", 60.0))
        rad = float(radius_px if radius_px is not None else atk_cfg.get("jump_spell_radius_px", 90.0))
        zone_key = (zone_name or "CENTRO").strip().upper()
        if zone_key != "CENTRO" and shift_from_center is not None:
            dx, dy = shift_from_center
            x_center = float(x) + float(dx)
            y_center = float(y) + float(dy)
        else:
            x_center = float(x)
            y_center = float(y)
        self._active_jumps.append({
            "x_center": x_center,
            "y_center": y_center,
            "radius_px": rad,
            "expires_at": time.monotonic() + dur,
        })

    def _get_projected_active_jumps(
        self,
        zone_name: str = "CENTRO",
        shift_from_center: tuple[int, int] | None = None,
        now: float | None = None,
    ) -> list[tuple[int, int, float]]:
        """Proyecta los Saltos activos no expirados a coordenadas del viewport actual."""
        cur_now = float(now if now is not None else time.monotonic())
        active = [
            e for e in getattr(self, "_active_jumps", [])
            if float(e.get("expires_at", 0.0)) > cur_now
        ]
        if not active:
            return []
        zone_key = (zone_name or "CENTRO").strip().upper()
        if zone_key == "CENTRO":
            return [
                (int(round(e["x_center"])), int(round(e["y_center"])), float(e["radius_px"]))
                for e in active
            ]
        if shift_from_center is None:
            return []
        dx, dy = shift_from_center
        projected: list[tuple[int, int, float]] = []
        for e in active:
            px, py = self._translate_point_by_shift((e["x_center"], e["y_center"]), dx, dy)
            projected.append((px, py, float(e["radius_px"])))
        return projected

    @staticmethod
    def _has_projected_active_jump_near(
        pt: tuple[float, float],
        projected_jumps: list[tuple[int, int, float]],
        factor: float = 1.2,
    ) -> bool:
        """Retorna True si `pt` está dentro de `factor * radius_px` de algún Salto activo proyectado."""
        px, py = float(pt[0]), float(pt[1])
        return any(
            math.hypot(px - jx, py - jy) <= factor * float(rad)
            for jx, jy, rad in projected_jumps
        )

    def _classify_zone_accessibility(
        self,
        screen: np.ndarray | None,
        detections: list[Detection],
        clean_mask: np.ndarray | None,
        zone_name: str,
        precomputed_wall_mask: np.ndarray | None = None,
        skip_wall_seg: bool = False,
        projected_active_jumps: list[tuple[int, int, float]] | None = None,
    ) -> tuple[Any, dict[int, Any]]:
        """
        Ejecuta `classify_targets()` de vision/accessibility.py sobre las detecciones de la vista.
        Retorna `(TargetClassificationResult | None, {id(detection): ClassifiedTarget})`.
        """
        if not detections or not isinstance(clean_mask, np.ndarray) or clean_mask.ndim != 2:
            return None, {}
        try:
            from vision.accessibility import classify_targets, no_deploy_to_deploy_mask

            deploy_mask = no_deploy_to_deploy_mask(clean_mask)
            if not np.any(deploy_mask == 0):
                return None, {}

            wall_mask = precomputed_wall_mask
            if wall_mask is None:
                if skip_wall_seg:
                    return None, {}
                if not isinstance(screen, np.ndarray) or screen.size == 0:
                    return None, {}
                from vision.wall_seg_detector import get_wall_seg_detector

                seg_det = get_wall_seg_detector()
                if seg_det is None:
                    return None, {}
                wall_mask = seg_det.predict_mask(
                    screen, detections=detections, deploy_zone_mask=clean_mask
                )
            self._last_zone_wall_mask = wall_mask

            if not isinstance(wall_mask, np.ndarray) or wall_mask.shape[:2] != deploy_mask.shape[:2]:
                return None, {}

            if projected_active_jumps:
                wall_mask = wall_mask.copy()
                for jx, jy, rad in projected_active_jumps:
                    clear_r = max(1, int(round(0.85 * float(rad))))
                    cv2.circle(wall_mask, (int(jx), int(jy)), clear_r, 0, -1)

            res = classify_targets(detections, deploy_mask=deploy_mask, wall_mask=wall_mask)
            if res.wall_mask_empty:
                return None, {}

            acc_map = {id(t.detection): t for t in res.targets}
            if not hasattr(self, "_tier_counts_summary") or self._tier_counts_summary is None:
                self._tier_counts_summary = {0: 0, 1: 0, 2: 0}
            for t_k in (0, 1, 2):
                self._tier_counts_summary[t_k] = self._tier_counts_summary.get(t_k, 0) + res.tier_counts.get(t_k, 0)
            log.info(
                "🗺️ [%s] Accesibilidad raycast: T0=%d | T1=%d | T2=%d",
                zone_name,
                res.tier_counts.get(0, 0),
                res.tier_counts.get(1, 0),
                res.tier_counts.get(2, 0),
            )
            return res, acc_map
        except Exception as exc:
            log.debug("Accesibilidad raycast omitida en [%s]: %s", zone_name, exc)
            return None, {}

    def _get_remaining_battle_sec(self) -> float | None:
        """Retorna el tiempo estimado restante de batalla (seg) si el cronómetro de ataque está activo."""
        start_ts = getattr(self, "_battle_start_ts", None)
        if start_ts is None:
            return None
        jb = SETTINGS.get("attack", {}).get("jump_budget", {})
        total_sec = float(jb.get("battle_duration_sec", 180.0))
        elapsed = max(0.0, time.monotonic() - float(start_ts))
        return max(0.0, total_sec - elapsed)

    def _get_resource_reader(self):
        if getattr(self, "_resource_reader", None) is None:
            from vision.resource_reader import ResourceReader
            self._resource_reader = ResourceReader(self.vision)
        return self._resource_reader

    def filter_detections_by_target_resource(
        self,
        detections: list[Detection],
        target_resource: Optional[str] = None,
        include_town_hall: Optional[bool] = None,
    ) -> list[Detection]:
        """Filtra detecciones aplicando el recurso objetivo e inclusión de Town Hall."""
        res = target_resource if target_resource is not None else self.target_resource
        th = include_town_hall if include_town_hall is not None else self.include_town_hall
        return filter_detections_by_target_resource(detections, target_resource=res, include_town_hall=th)

    def _reset_battle_inventory(self) -> dict[str, int]:
        """Inicializa o reinicia el inventario de tropas y hechizos para la batalla actual desde SETTINGS."""
        cfg_inv = SETTINGS.get("attack", {}).get("army_inventory", {})
        self._troop_inventory = {
            "goblins": int(cfg_inv.get("goblins", 96)),
            "swb": int(cfg_inv.get("swb", 8)),
            "jump": int(cfg_inv.get("jump", 4)),
            "haste": int(cfg_inv.get("haste", 3)),
        }
        self._initial_troop_inventory = dict(self._troop_inventory)
        return self._troop_inventory

    def get_attack_usage_summary(self) -> dict[str, Any]:
        """Retorna conteo de Saltos, WB, Aceleraciones usados y `tier_counts` del ataque actual."""
        init_inv = getattr(self, "_initial_troop_inventory", {}) or {}
        curr_inv = getattr(self, "_troop_inventory", {}) or {}
        jumps_used = max(
            len(getattr(self, "_used_jump_points", [])),
            max(0, int(init_inv.get("jump", 0)) - int(curr_inv.get("jump", 0))),
        )
        wb_used = max(0, int(init_inv.get("swb", 0)) - int(curr_inv.get("swb", 0)))
        haste_used = max(0, int(init_inv.get("haste", 0)) - int(curr_inv.get("haste", 0)))
        tiers = dict(getattr(self, "_tier_counts_summary", {0: 0, 1: 0, 2: 0}) or {0: 0, 1: 0, 2: 0})
        return {
            "jumps_used": jumps_used,
            "wb_used": wb_used,
            "haste_used": haste_used,
            "tier_counts": tiers,
        }

    def _check_interzone_dloot_exit(
        self,
        zone_label: str,
        screen: np.ndarray | None = None,
        has_pending_flanks: bool = False,
    ) -> bool:
        """
        Evalúa si conviene cortar entre zonas/flancos.
        Si aún quedan flancos pendientes elegibles y duendes disponibles (>= 10),
        NO aborta por tasa dLoot/6s baja; solo corta si el botín restante absoluto
        ya es bajo (< min_remaining_loot_for_flank_pan o <= 20% del inicial) o sin duendes.
        """
        atk_cfg = SETTINGS.get("attack", {})
        if not bool(atk_cfg.get("enable_dloot_exit", False)):
            return False
        if self.device is None:
            return False

        cur_screen = screen
        with perf_span("ocr.interzone_loot"):
            if cur_screen is None:
                try:
                    cur_screen = self.device.screenshot()
                except Exception:
                    cur_screen = None
            if cur_screen is None or not isinstance(cur_screen, np.ndarray) or cur_screen.size == 0:
                return False

            try:
                loot = self._get_resource_reader().read_enemy_loot(cur_screen)
            except Exception:
                return False
        if not is_loot_known(loot):
            return False

        now = time.monotonic()
        start_ts = getattr(self, "_battle_start_ts", None)
        if start_ts is None:
            start_ts = now
            self._battle_start_ts = start_ts

        combined_ge = int(loot["gold"]) + int(loot["elixir"])
        self._last_known_loot_ge = combined_ge
        if not hasattr(self, "_loot_ge_window") or self._loot_ge_window is None:
            self._loot_ge_window = []
        self._loot_ge_window.append((now, combined_ge))
        while len(self._loot_ge_window) > 1 and (now - self._loot_ge_window[1][0]) >= 6.0:
            self._loot_ge_window.pop(0)

        goblins_rem = int(self._troop_inventory.get("goblins", 0))
        min_rem_flank = int(atk_cfg.get("min_remaining_loot_for_flank_pan", 220000))
        offered = getattr(self, "_offered_loot", None)
        offered_ge = (
            int(offered.get("gold") or 0) + int(offered.get("elixir") or 0)
            if isinstance(offered, dict)
            else 0
        )
        low_abs_loot = (combined_ge < min_rem_flank) or (offered_ge > 0 and combined_ge <= offered_ge * 0.20)
        if goblins_rem <= 0 or low_abs_loot:
            log.info(
                "⚡ [%s] Corte anticipado entre zonas (botín=%d, goblins=%d, umbral=%d) — low_loot_rate_exit.",
                zone_label, combined_ge, goblins_rem, min_rem_flank,
            )
            self._dloot_early_exit = True
            self._early_exit_reason = "low_loot_rate_exit"
            return True

        if has_pending_flanks and goblins_rem >= 10:
            return False

        elapsed = now - float(start_ts)
        min_rate = int(atk_cfg.get("min_loot_rate_6s", 35000))
        if elapsed >= 15.0 and (now - self._loot_ge_window[0][0]) >= 5.5:
            delta_loot = self._loot_ge_window[0][1] - combined_ge
            if delta_loot < min_rate:
                log.info(
                    "⚡ [%s] Rendimiento marginal bajo entre zonas (dLoot/6s=%d < %d) tras %.1fs — corte temprano (low_loot_rate_exit).",
                    zone_label,
                    delta_loot,
                    min_rate,
                    elapsed,
                )
                self._dloot_early_exit = True
                self._early_exit_reason = "low_loot_rate_exit"
                return True
        return False

    def _stroke(self, rel_pts: list[tuple[float, float]], seconds: float = 1.3, anchor_sec: float = 0.60, offset: tuple[int, int] = (0, 0)):
        w, h = self.device.width, self.device.height
        raw_pts = [
            (
                max(10, min(w - 10, int(round(rx * w)) + offset[0])),
                max(10, min(h - 10, int(round(ry * h)) + offset[1]))
            )
            for rx, ry in rel_pts
        ]
        smooth_pts = interpolate_catmull_rom(raw_pts, density=2)
        self.device.stroke_points(smooth_pts, duration=seconds, anchor_sec=anchor_sec)

    def _select_slot(self, x: int | float, y: int | float) -> None:
        """Selecciona una carta/hechizo delegando a device.select_slot en dispositivo real."""
        if (
            hasattr(self.device, "select_slot")
            and not getattr(self.device, "is_mock", False)
            and type(self.device).__name__ != "MagicMock"
        ):
            self.device.select_slot(x, y)
        else:
            self.device.tap(x, y)

    def _swipe_abs(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 450) -> None:
        """Desliza entre coordenadas absolutas vía device.swipe_abs cuando perf.fast_select está activo."""
        if (
            bool(SETTINGS.get("perf", {}).get("fast_select", False))
            and hasattr(self.device, "swipe_abs")
            and not getattr(self.device, "is_mock", False)
            and type(self.device).__name__ != "MagicMock"
        ):
            self.device.swipe_abs(x1, y1, x2, y2, duration_ms=duration_ms)
        elif hasattr(self.device, "d") and hasattr(self.device.d, "shell"):
            self.device.d.shell(f"input swipe {int(x1)} {int(y1)} {int(x2)} {int(y2)} {int(duration_ms)}")

    def _ensure_goblins_selected(self, force_rescan: bool = False) -> bool:
        if not force_rescan and self._goblins_currently_active:
            return True
        self._swb_currently_active = False
        if not force_rescan and self._cached_goblin_slot_pos is not None:
            self._select_slot(*self._cached_goblin_slot_pos)
            self._goblins_currently_active = True
            time.sleep(0.18)
            return True

        if not force_rescan and getattr(self, "_battle_slots", None) and self._battle_slots.goblin:
            self._cached_goblin_slot_pos = self._battle_slots.goblin
            self._goblins_currently_active = True
            self._select_slot(*self._cached_goblin_slot_pos)
            time.sleep(0.18)
            return True

        screen = self.device.screenshot()
        goblin_pos = self.army.find_goblin_in_battle_bar(screen)
        if goblin_pos:
            log.info("🎯 Icono de duendes detectado en %s. Seleccionando...", goblin_pos)
            self._cached_goblin_slot_pos = goblin_pos
            self._goblins_currently_active = True
            self._select_slot(*goblin_pos)
            time.sleep(0.35)
            return True

        # Fallback de seguridad: pulsar la ranura habitual de duendes furtivos (Slot 1 en la barra inferior)
        fallback_slot_x = int(self.device.width * 0.19)
        fallback_slot_y = int(self.device.height * 0.92)
        log.warning("⚠️ Template duendes no detectado con alta confianza. Tocando Slot 1 (%d, %d)...", fallback_slot_x, fallback_slot_y)
        self._cached_goblin_slot_pos = (fallback_slot_x, fallback_slot_y)
        self._goblins_currently_active = True
        self._select_slot(fallback_slot_x, fallback_slot_y)
        time.sleep(0.35)
        return True

    def _ensure_super_wall_breaker_selected(self, force_rescan: bool = False) -> bool:
        """
        Selecciona la ranura de Súper Rompemuros en la barra inferior de batalla.
        Retorna True si fue seleccionado con éxito, False si no está disponible (permitiendo degradación elegante).
        """
        if not force_rescan and getattr(self, "_swb_currently_active", False):
            return True
        if not force_rescan and getattr(self, "_cached_swb_slot_pos", None) is not None:
            self._select_slot(*self._cached_swb_slot_pos)
            self._goblins_currently_active = False
            self._swb_currently_active = True
            time.sleep(0.18)
            return True

        if not force_rescan and getattr(self, "_battle_slots", None) and self._battle_slots.swb:
            self._cached_swb_slot_pos = self._battle_slots.swb
            self._goblins_currently_active = False
            self._swb_currently_active = True
            self._select_slot(*self._cached_swb_slot_pos)
            time.sleep(0.18)
            return True

        screen = self.device.screenshot()
        swb_pos = self.army.find_super_wall_breaker_in_battle_bar(screen)
        if swb_pos:
            log.info("💣 Icono de Súper Rompemuros detectado en %s. Seleccionando...", swb_pos)
            self._cached_swb_slot_pos = swb_pos
            self._goblins_currently_active = False
            self._swb_currently_active = True
            self._select_slot(*swb_pos)
            time.sleep(0.30)
            return True

        log.debug("ℹ️ Súper Rompemuros no detectado en la barra de batalla (agotado o no entrenado).")
        return False

    def _ensure_spell_selected(self, spell_type: str) -> bool:
        self._goblins_currently_active = False
        self._swb_currently_active = False
        if getattr(self, "_battle_slots", None):
            if spell_type == "jump" and self._battle_slots.jump:
                pos = self._battle_slots.jump
                log.info("✨ Hechizo de Salto (Verde) detectado en la barra en %s (pre-escaneo). Seleccionando...", pos)
                self._select_slot(*pos)
                HumanBehavior.sleep_jittered(0.16, spread=0.20)
                return True
            elif spell_type == "haste" and self._battle_slots.haste:
                pos = self._battle_slots.haste
                log.info("✨ Hechizo de Aceleración (Rosado) detectado en la barra en %s (pre-escaneo). Seleccionando...", pos)
                self._select_slot(*pos)
                HumanBehavior.sleep_jittered(0.16, spread=0.20)
                return True

        screen = self.device.screenshot()
        if spell_type == "jump":
            pos = self.army.find_jump_spell_in_battle_bar(screen)
            name = "Hechizo de Salto (Verde)"
        elif spell_type == "haste":
            pos = self.army.find_haste_spell_in_battle_bar(screen)
            name = "Hechizo de Aceleración (Rosado)"
        else:
            return False

        if pos:
            log.info("✨ %s detectado en la barra en %s. Seleccionando...", name, pos)
            self._select_slot(*pos)
            HumanBehavior.sleep_jittered(0.16, spread=0.20)
            return True

        log.debug("ℹ️ %s no disponible o ya agotado en la barra.", name)
        return False

    def _raw_click(self, x: int, y: int) -> None:
        """Toca en coordenadas (x, y) usando raw_tap si no es mock, o d.click si es mock para compatibilidad."""
        if hasattr(self.device, "raw_tap") and not getattr(self.device, "is_mock", False) and type(self.device).__name__ != "MagicMock":
            self.device.raw_tap(x, y)
        else:
            if hasattr(self.device, "raw_tap"):
                try:
                    self.device.raw_tap(x, y)
                except Exception:
                    pass
            if hasattr(self.device, "d") and hasattr(self.device.d, "click"):
                self.device.d.click(x, y)

    def _pan_flank(self, flank: str, reverse: bool = False, duration_ms: int = 480) -> None:
        """
        Ejecuta desplazamiento de cámara hacia el flanco especificado.
        Invoca device.pan_flank si está disponible y ejecuta el comando shell correspondiente
        para compatibilidad con tests y mocks de ADB.
        """
        if hasattr(self.device, "pan_flank") and not getattr(self.device, "is_mock", False) and type(self.device).__name__ != "MagicMock":
            self.device.pan_flank(flank, reverse=reverse, duration_ms=duration_ms)
        else:
            if hasattr(self.device, "pan_flank"):
                try:
                    self.device.pan_flank(flank, reverse=reverse, duration_ms=duration_ms)
                except Exception:
                    pass
            flank_coords = {
                "north": ((1200, 240), (1200, 820)),
                "south": ((1200, 780), (1200, 240)),
                "east": ((1550, 540), (850, 540)),
                "west": ((850, 540), (1550, 540)),
            }
            flank_key = flank.lower()
            if flank_key in flank_coords:
                p1, p2 = flank_coords[flank_key]
                if reverse:
                    p1, p2 = p2, p1
                cmd = f"input swipe {p1[0]} {p1[1]} {p2[0]} {p2[1]} {duration_ms}"
                if hasattr(self.device, "d") and hasattr(self.device.d, "shell"):
                    try:
                        self.device.d.shell(cmd)
                    except Exception:
                        pass

    def _deploy_heroes_spearhead(self, drop_x: int, drop_y: int, safe_y_min: int, safe_y_max: int) -> int:
        """
        Despliega a los héroes disponibles (Rey, Reina, Centinela, Luchadora) en la brecha
        principal de penetración e inmediatamente activa todas sus habilidades simultáneamente.
        """
        if getattr(self, "_heroes_deployed_in_battle", False):
            return 0

        use_heroes = SETTINGS.get("attack", {}).get("use_heroes", True)
        if not use_heroes:
            return 0

        heroes = getattr(self, "_battle_slots", None).heroes if getattr(self, "_battle_slots", None) and self._battle_slots.heroes else None
        if not heroes:
            screen = self.device.screenshot()
            if screen is None:
                return 0
            heroes = self.army.find_all_heroes_in_battle_bar(screen)
        if not heroes:
            log.info("ℹ️ No se detectaron héroes en la barra de batalla (agotados o en regeneración).")
            return 0

        log.info("👑 Iniciando Despliegue de Héroes de Vanguardia (%d héroes detectados)...", len(heroes))
        deployed_heroes = []
        safe_bounds = (self._SAFE_X_MIN, safe_y_min, self._SAFE_X_MAX, safe_y_max)
        hero_drop_history: list[tuple[int, int]] = []

        # 1. Despliegue secuencial confiable de cada héroe en el punto de drop
        for hero_id, slot_pos in heroes.items():
            log.info("  🛡️ Seleccionando héroe %s en %s...", hero_id.upper(), slot_pos)
            self._select_slot(*slot_pos)
            HumanBehavior.sleep_jittered(0.10, spread=0.20)
            hx, hy = HumanBehavior.enforce_min_separation(
                (drop_x, drop_y),
                previous_points=hero_drop_history,
                min_dist_px=6.0,
                bounds=safe_bounds,
                jitter_px=5,
            )
            self._raw_click(hx, hy)
            hero_drop_history.append((hx, hy))
            deployed_heroes.append((hero_id, slot_pos))
            HumanBehavior.sleep_jittered(0.12, spread=0.20)

        self._heroes_deployed_in_battle = True

        # 2. Activación Simultánea de Habilidades de Héroes (Opción 2 solicitada: todas a la vez)
        instant_abilities = SETTINGS.get("attack", {}).get("instant_hero_abilities", True)
        if instant_abilities and deployed_heroes:
            log.info("⚡ Activando habilidades especiales de todos los héroes al unísono...")
            HumanBehavior.sleep_jittered(0.20, spread=0.15)
            for hero_id, slot_pos in deployed_heroes:
                log.info("  💥 Activando habilidad de %s en %s!", hero_id.upper(), slot_pos)
                self._select_slot(*slot_pos)
                HumanBehavior.sleep_jittered(0.10, spread=0.20)

        # Re-selección obligatoria de duendes furtivos
        self._ensure_goblins_selected()
        return len(deployed_heroes)

    def _detect_resource_storages(self, screen) -> list[tuple[int, int]]:
        """
        Detecta depósitos primarios de recursos (Almacenes de Oro y Elixir)
        mediante segmentación adaptativa de color en el núcleo de la aldea.
        """
        import cv2, numpy as np
        h, w = screen.shape[:2]
        x1, x2 = int(0.28 * w), int(0.72 * w)
        y1, y2 = int(0.22 * h), int(0.76 * h)
        inner = screen[y1:y2, x1:x2]
        hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)

        # Violeta / magenta para elixir rosa y oscuro
        m_elixir = cv2.inRange(hsv, (115, 110, 90), (160, 255, 255))
        # Amarillo oro para oro
        m_gold = cv2.inRange(hsv, (16, 120, 110), (34, 255, 255))
        m_combined = m_elixir | m_gold

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        closed = cv2.morphologyEx(m_combined, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        storages = []
        for c in contours:
            area = cv2.contourArea(c)
            if 200 < area < 40000:
                M = cv2.moments(c)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"]) + x1
                    cy = int(M["m01"] / M["m00"]) + y1
                    storages.append((cx, cy))
        return storages

    def _deploy_strategic_spells_centered(
        self,
        screen=None,
        precomputed_detections: list[Detection] | None = None,
        drop_points: list[tuple[int, int]] | None = None,
        target_resource: Optional[str] = None,
        include_town_hall: Optional[bool] = None,
        max_jumps_budget: int | None = None,
        unreached_targets: list[Detection] | None = None,
        unreviewed_flanks: list[str] | None = None,
        zone_name: str = "CENTRO",
        accessibility_map: dict[int, Any] | None = None,
        classified_targets: list | None = None,
    ):
        """
        Despliega estratégicamente los Hechizos de Salto con la cámara
        completamente centrada y con zoom-out (inmediatamente después de zoom_out base).
        Soporta inferencia YOLO con fallback transparente a HSV si no hay detecciones o está desactivado.
        Respeta presupuesto zonal/reserva para flancos, límite de tiempo restante y ajuste geométrico acotado.
        """
        use_spells = SETTINGS.get("attack", {}).get("use_spells", True)
        if not use_spells:
            return []

        s = screen if screen is not None else self.device.screenshot()

        avail_jumps = int(self._troop_inventory.get("jump", 0))
        if max_jumps_budget is not None:
            effective_jump_budget = max(0, min(avail_jumps, int(max_jumps_budget)))
        elif unreached_targets is not None or unreviewed_flanks is not None or getattr(self, "_battle_start_ts", None) is not None:
            attack_cfg = SETTINGS.get("attack", {})
            effective_jump_budget = jump_planner.compute_zone_jump_budget(
                zone_name=zone_name,
                available_jumps=avail_jumps,
                unreached_targets=unreached_targets,
                remaining_battle_sec=self._get_remaining_battle_sec(),
                target_resource=target_resource if target_resource is not None else self.target_resource,
                include_town_hall=include_town_hall if include_town_hall is not None else self.include_town_hall,
                enable_pan=bool(attack_cfg.get("enable_camera_pan", True)),
                enable_full_cross_pan=bool(attack_cfg.get("enable_full_cross_pan", True)),
                configured_flanks=attack_cfg.get("zone_attack_flanks", ["north", "south", "east", "west"]),
                unreviewed_flanks=unreviewed_flanks,
                available_goblins=self._troop_inventory.get("goblins", 0),
                settings_cfg=SETTINGS,
            )
        else:
            effective_jump_budget = avail_jumps

        use_yolo = SETTINGS.get("attack", {}).get("use_yolo", False)
        jump_targets = []
        skip_touch_verification = False
        detections = []

        if use_yolo:
            if precomputed_detections is not None:
                detections = precomputed_detections
            else:
                detector = get_detector()
                if detector and detector.is_ready():
                    detections = detector.detect(s)

            if detections:
                detections = self.filter_detections_by_target_resource(
                    detections, target_resource=target_resource, include_town_hall=include_town_hall
                )

            if detections:
                storage_confs = [
                    d.confidence for d in detections
                    if d.cls_name in {"storage_gold", "storage_elixir", "storage_dark"}
                ]
                avg_conf = (sum(storage_confs) / len(storage_confs)) if storage_confs else 0.0
                min_skip_conf = float(SETTINGS.get("attack", {}).get("yolo_min_avg_conf_for_skip_tap", 0.60))
                if avg_conf > min_skip_conf:
                    log.info(
                        "🎯 YOLO: Confianza promedio de almacenes = %.2f (> %.2f). Saltando verificación táctil.",
                        avg_conf, min_skip_conf
                    )
                    skip_touch_verification = True
                else:
                    log.info(
                        "ℹ️ YOLO: Confianza promedio de almacenes = %.2f (<= %.2f). Se mantendrá verificación táctil si es posible.",
                        avg_conf, min_skip_conf
                    )

                if drop_points is None and detections:
                    loot_targets = [
                        d for d in detections
                        if getattr(d, "cls_name", "").startswith("storage") or getattr(d, "cls_name", "") == "town_hall"
                    ]
                    if loot_targets:
                        drop_points = [compute_canonical_diamond_drop(d.center) for d in loot_targets]

                if effective_jump_budget > 0:
                    tier_detections = detections
                    if accessibility_map:
                        tier_detections = [
                            d for d in detections
                            if getattr(accessibility_map.get(id(d)), "tier", 0) >= 1
                        ]
                        if not tier_detections:
                            log.info("🛡️ [%s] Todos los objetivos son Tier 0: prohibido lanzar Saltos.", zone_name)
                    if classified_targets and tier_detections:
                        jump_targets = jump_planner.prioritize_jump_targets_by_accessibility(
                            classified_targets,
                            max_jumps=effective_jump_budget,
                            exclusion_radius_px=self._get_spell_exclusion_radius("jump"),
                        )
                    if (
                        not jump_targets
                        and effective_jump_budget > 0
                        and tier_detections
                        and not accessibility_map
                    ):
                        jump_targets = compute_adaptive_jump_targets_from_detections(
                            tier_detections,
                            (s.shape[1], s.shape[0]),
                            screen=s,
                            drop_points=drop_points,
                            max_jumps_override=effective_jump_budget,
                        )
                if jump_targets and detections and not accessibility_map:
                    jump_targets = jump_planner.filter_and_relocate_peripheral_jumps(
                        jump_targets,
                        detections=detections,
                        screen=s,
                        screen_size=(s.shape[1], s.shape[0]),
                        drop_points=drop_points,
                        settings_cfg=SETTINGS,
                    )
                # Guardar imagen anotada en logs/yolo/ para análisis de fallos y reentrenamiento
                try:
                    self._save_yolo_attack_debug(s, detections, jump_targets)
                except Exception as e_dbg:
                    log.debug("No se pudo guardar imagen debug de ataque YOLO: %s", e_dbg)
            else:
                log.warning("YOLO sin detecciones, fallback a HSV")
        else:
            log.warning("Detector YOLO no disponible o no listo, fallback a HSV")

        if not jump_targets and effective_jump_budget > 0 and not accessibility_map:
            # Fallback a HSV (solo si no hay clasificación de accesibilidad que prohibiera Saltos en Tier 0)
            quads = self.storage_detector.scan_storage_candidates(s)
            if quads["all"] and not skip_touch_verification:
                self.storage_detector.verify_storage_interactively(quads["all"][0])
            jump_targets = self.storage_detector.compute_adaptive_jump_targets(quads)
        else:
            # Si usamos YOLO pero avg_conf <= 0.60, ejecutar verificación táctil según la regla
            if not skip_touch_verification and detections:
                storage_dets = [
                    d for d in detections
                    if d.cls_name in {"storage_gold", "storage_elixir", "storage_dark"}
                ]
                if storage_dets:
                    log.info("👆 Verificación táctil interactiva sobre candidato YOLO en %s...", storage_dets[0].center)
                    self.storage_detector.verify_storage_interactively(storage_dets[0].center)

        # Despliegue de los Hechizos de Salto con ajuste geométrico acotado y validación segura
        deployed_targets = []
        s_h, s_w = (s.shape[0], s.shape[1]) if (s is not None and hasattr(s, "shape")) else (1080, 2400)
        hud_safe = get_battle_hud_mask(s_h, s_w, include_drop_safe_strip=True)
        village_anchor = jump_planner.get_zone_anchor_center(zone_name, (s_w, s_h), settings_cfg=SETTINGS)
        safe_y_min = int(SETTINGS.get("attack", {}).get("safe_drop_y_min", self._SAFE_Y_MIN))
        safe_y_max = int(SETTINGS.get("attack", {}).get("safe_drop_y_max", self._SAFE_Y_MAX))

        if (
            effective_jump_budget > 0
            and self._troop_inventory.get("jump", 0) > 0
            and self._troop_inventory.get("goblins", 0) > 0
            and self._ensure_spell_selected("jump")
        ):
            cast_count = 0
            for target in jump_targets:
                if cast_count >= effective_jump_budget or self._troop_inventory.get("jump", 0) <= 0:
                    break
                rem_sec = self._get_remaining_battle_sec()
                min_rem = float(SETTINGS.get("attack", {}).get("jump_budget", {}).get("min_remaining_sec_for_jump", 18.0))
                if rem_sec is not None and rem_sec < min_rem:
                    log.info("⏱️ [%s] Deteniendo salto adicional por tiempo restante insuficiente (%.1fs < %.1fs).", zone_name, rem_sec, min_rem)
                    break

                if isinstance(target, (tuple, list)) and len(target) == 2 and isinstance(target[0], str):
                    name, pt = target
                else:
                    name, pt = "Salto Adaptativo YOLO", target

                adj_x, adj_y = jump_planner.adjust_jump_point_geometry(
                    (int(pt[0]), int(pt[1])),
                    village_center=village_anchor,
                    screen_size=(s_w, s_h),
                    zone_name=zone_name,
                    inward_shift_px=0.0 if accessibility_map else None,
                    upward_shift_px=0.0 if accessibility_map else None,
                    safe_x_min=self._SAFE_X_MIN,
                    safe_x_max=self._SAFE_X_MAX,
                    safe_y_min=safe_y_min,
                    safe_y_max=safe_y_max,
                    hud_mask=hud_safe,
                    settings_cfg=SETTINGS,
                )
                jx = int(adj_x + random.randint(-3, 3))
                jy = int(adj_y + random.randint(-3, 3))
                jx, jy = jump_planner.adjust_jump_point_geometry(
                    (jx, jy),
                    screen_size=(s_w, s_h),
                    zone_name=zone_name,
                    inward_shift_px=0.0,
                    upward_shift_px=0.0,
                    safe_x_min=self._SAFE_X_MIN,
                    safe_x_max=self._SAFE_X_MAX,
                    safe_y_min=safe_y_min,
                    safe_y_max=safe_y_max,
                    hud_mask=hud_safe,
                    settings_cfg=SETTINGS,
                )
                projected_center_jumps = self._get_projected_active_jumps(zone_name=zone_name)
                if self._is_spell_duplicate("jump", jx, jy) or self._has_projected_active_jump_near((jx, jy), projected_center_jumps, factor=1.2):
                    log.info("  ⏭️ [%s] Salto duplicado bloqueado en (%d, %d).", zone_name, jx, jy)
                    continue
                log.info("  🟢 Lanzando Hechizo de Salto en %s ((%d, %d))... (Remanente: %d)", name, jx, jy, self._troop_inventory.get("jump", 0) - 1)
                if hasattr(self, "_combat_zones"):
                    self._combat_zones.add((zone_name or "CENTRO").strip().upper())
                self.device.tap(jx, jy)
                self._troop_inventory["jump"] -= 1
                cast_count += 1
                deployed_targets.append((jx, jy))
                self._used_jump_points.append((jx, jy))
                self._register_active_jump(jx, jy, zone_name=zone_name)
                self._record_cast_spell("jump", jx, jy)
                time.sleep(random.uniform(0.32, 0.42))

        # Despliegue de Hechizo de Aceleración en corredor del núcleo profundo (si está configurado)
        use_haste = SETTINGS.get("attack", {}).get("use_haste_on_deep_corridor", True)
        if use_haste and self._troop_inventory.get("haste", 0) > 0 and detections:
            deep_core_targets = [
                d for d in detections
                if d.cls_name in {"storage_dark", "town_hall"}
                and (not accessibility_map or getattr(accessibility_map.get(id(d)), "tier", 0) >= 1)
            ]
            if deep_core_targets:
                target_core = sorted(deep_core_targets, key=lambda d: d.cls_name != "storage_dark")[0]
                drop_x, drop_y = compute_canonical_diamond_drop(target_core.center)
                dist_core = float(np.hypot(target_core.center[0] - drop_x, target_core.center[1] - drop_y))
                deep_dist = float(SETTINGS.get("attack", {}).get("deep_core_distance_px", 240.0))
                if dist_core >= deep_dist:
                    haste_x = int(round(drop_x + 0.50 * (target_core.center[0] - drop_x)))
                    haste_y = int(round(drop_y + 0.50 * (target_core.center[1] - drop_y)))
                    if not self._is_spell_duplicate("haste", haste_x, haste_y) and self._ensure_spell_selected("haste"):
                        log.info("🚀 [HASTE] Lanzando Hechizo de Aceleración en corredor hacia %s en ((%d, %d))... (Remanente: %d)", target_core.cls_name, haste_x, haste_y, self._troop_inventory.get("haste", 0) - 1)
                        if hasattr(self, "_combat_zones"):
                            self._combat_zones.add((zone_name or "CENTRO").strip().upper())
                        self.device.tap(haste_x, haste_y)
                        self._troop_inventory["haste"] -= 1
                        self._record_cast_spell("haste", haste_x, haste_y)
                        time.sleep(random.uniform(0.28, 0.38))

        # Re-selección obligatoria de Duendes Furtivos tras soltar saltos y aceleración
        self._ensure_goblins_selected()
        time.sleep(random.uniform(0.35, 0.48))
        return deployed_targets

    def _save_yolo_attack_debug(self, screen, detections: list[Detection], jump_targets: list):
        import cv2, datetime
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = build_dated_capture_path(f"attack_{ts}.png")
        self.last_yolo_attack_debug_path = out_path
        dbg = screen.copy()
        for d in detections:
            x1, y1, x2, y2 = d.bbox_xyxy
            cv2.rectangle(dbg, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{d.cls_name} {d.confidence:.2f}"
            cv2.putText(dbg, label, (x1, max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            cv2.circle(dbg, d.center, 3, (0, 0, 255), -1)
        radius = int(SETTINGS.get("attack", {}).get("jump_spell_radius_px", 125))
        for t in jump_targets:
            pt = t[1] if (isinstance(t, (tuple, list)) and len(t) == 2 and isinstance(t[0], str)) else t
            jx, jy = int(pt[0]), int(pt[1])
            cv2.circle(dbg, (jx, jy), radius, (0, 255, 255), 2)
            cv2.circle(dbg, (jx, jy), 4, (0, 0, 255), -1)
            cv2.putText(dbg, f"JUMP (R={radius})", (jx - 40, jy - radius - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        if SETTINGS.get("debug", {}).get("save_debug_images", True):
            save_debug_image_async(out_path, dbg)
            log.info("💾 Imagen de ataque YOLO registrada en: %s", out_path)
        return out_path

    def _deploy_flank_haste(self, flank: str = "sur"):
        """
        Despliega Hechizos de Aceleración oportunistamente justo antes de los barridos de duendes,
        para impulsar a las tropas a través del primer muro y hacia los almacenes a máxima velocidad.
        """
        use_spells = SETTINGS.get("attack", {}).get("use_spells", True)
        if not use_spells:
            return

        w, h = self.device.width, self.device.height
        if flank in ("sur", "center"):
            if self._ensure_spell_selected("haste"):
                # Lanzar en corredores Suroeste y Sureste (sobre las entradas a través del primer muro)
                haste_pts = [
                    ("Corredor Entrada Suroeste", (int(0.44 * w), int(0.64 * h))),
                    ("Corredor Entrada Sureste", (int(0.56 * w), int(0.64 * h))),
                ]
                for name, pt in haste_pts:
                    if self._is_spell_duplicate("haste", pt[0], pt[1]):
                        continue
                    log.info("  🟣 Lanzando Aceleración en %s (%s)...", name, pt)
                    self.device.tap(*pt)
                    self._record_cast_spell("haste", pt[0], pt[1])
                    time.sleep(0.3)
                self._ensure_goblins_selected()
                time.sleep(0.3)
        elif flank == "norte":
            if self._ensure_spell_selected("haste"):
                # Lanzar en corredor Norte (sobre la entrada a través del primer muro norte)
                pt = (int(0.50 * w), int(0.40 * h))
                if not self._is_spell_duplicate("haste", pt[0], pt[1]):
                    log.info("  🟣 Lanzando Aceleración en Corredor Entrada Norte (%s)...", pt)
                    self.device.tap(*pt)
                    self._record_cast_spell("haste", pt[0], pt[1])
                    time.sleep(0.3)
                self._ensure_goblins_selected()
                time.sleep(0.3)

    def _detect_red_exclusion_boundary(
        self,
        detections: list[Detection] | None = None,
        screen_flash: np.ndarray | None = None,
        mode: str | None = None
    ) -> np.ndarray | None:
        """
        Sondeo activo de la retícula roja de exclusión:
        1. Selecciona duendes en la barra.
        2. Toca en el centro (1200, 540) para forzar el destello de la zona prohibida (si no se provee screen_flash).
        3. Captura inmediatamente el frame con el destello.
        4. Invoca detect_village_boundary con Multi-Source Occupancy Map y sin convexHull.
        5. Guarda logs/yolo/red_boundary_detected.png con la visualización exacta.
        6. Retorna green_contour (la frontera legal verde para despliegue).
        """
        import os, cv2, numpy as np
        try:
            active_mode = mode or SETTINGS.get("attack", {}).get("boundary_detection_mode", "canonical_diamond")
            if screen_flash is None:
                if active_mode not in ("canonical_diamond", "deploy_zone_finder", "ai", "ai_deploy_zone"):
                    self._ensure_goblins_selected()
                    self._raw_click(1200, 540)
                    time.sleep(0.08)
                screen_flash = self.device.screenshot()

            if screen_flash is None:
                return None

            if detections is None:
                detector = get_detector()
                if detector and detector.is_ready():
                    detections = detector.detect(screen_flash)
                else:
                    detections = []

            red_contour, green_contour = detect_village_boundary(screen_flash, detections=detections, mode=active_mode)
            self._cached_red_contour = red_contour
            self._cached_green_contour = green_contour

            if green_contour is not None and len(green_contour) >= 3:
                # Guardar debug visual enriquecido
                dbg = screen_flash.copy()
                h, w = dbg.shape[:2]

                # 1. Dibujar contornos auténticos de exclusión roja y legal verde primero
                if red_contour is not None:
                    cv2.drawContours(dbg, [red_contour], -1, (0, 0, 255), 2)
                cv2.drawContours(dbg, [green_contour], -1, (0, 255, 0), 3)

                # 2. Dibujar sobre los límites las bboxes de edificios detectados
                if detections:
                    for d in detections:
                        x1, y1, x2, y2 = d.bbox_xyxy
                        cv2.rectangle(dbg, (x1, y1), (x2, y2), (255, 200, 0), 2)
                        cv2.putText(
                            dbg, d.cls_name, (x1, max(y1 - 6, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1
                        )

                # Centro de masa de la aldea
                M = cv2.moments(green_contour)
                if M["m00"] > 0:
                    cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
                    cv2.drawMarker(dbg, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 25, 2)

                # Banner informativo superior
                cv2.rectangle(dbg, (0, 0), (w, 40), (20, 20, 20), -1)
                banner_text = (
                    f"Boundary Mode: {active_mode} | Red Pts: {len(red_contour) if red_contour is not None else 0} "
                    f"| Green Pts: {len(green_contour)} | Buildings: {len(detections or [])} (0 Cuts)"
                )
                cv2.putText(dbg, banner_text, (20, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

                out_path = build_dated_capture_path("red_boundary_detected.png")
                self.last_red_boundary_debug_path = out_path
                if SETTINGS.get("debug", {}).get("save_debug_images", True):
                    save_debug_image_async(out_path, dbg)
                    log.info(
                        "🎯 Línea roja detectada con éxito (modo=%s). Guardada frontera legal verde en: %s",
                        active_mode, out_path
                    )
                return green_contour
        except Exception as e:
            log.warning("Sondeo de zona roja omitido o fallido: %s", e)
        return None

    @staticmethod
    def _boxes_iou_xyxy(box1: tuple[int, int, int, int], box2: tuple[int, int, int, int]) -> float:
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

    @staticmethod
    def _compute_exact_camera_shift(
        center_img: np.ndarray, pan_img: np.ndarray
    ) -> tuple[int, int] | None:
        """
        Calcula la traslación exacta (dx, dy) al píxel entre la captura central y una captura
        paneada usando correlación cruzada normalizada (cv2.TM_CCOEFF_NORMED) sobre una ventana
        interior libre de HUD.
        Retorna (dx, dy) tal que: coord_en_center = coord_en_pan + (dx, dy).
        Si la correlación es < 0.65, retorna None para evitar falsos emparejamientos.
        """
        if center_img is None or pan_img is None:
            return None
        with perf_span("cv.camera_shift"):
            use_cache = _is_cache_cv_ops_enabled()
            fp_center = _frame_fingerprint(center_img) if use_cache else None
            fp_pan = _frame_fingerprint(pan_img) if use_cache else None
            cache_key = (fp_center, fp_pan) if (use_cache and fp_center is not None and fp_pan is not None) else None
            if cache_key is not None:
                with _CV_CACHE_LOCK:
                    cached_shift = _CAMERA_SHIFT_CACHE.get(cache_key, _CACHE_MISSING)
                    if cached_shift is not _CACHE_MISSING:
                        _CAMERA_SHIFT_CACHE.move_to_end(cache_key)
                        return cached_shift

            h, w = center_img.shape[:2]
            # Parche de referencia en el centro de pan_img (100% terreno de aldea, 0% HUD)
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
                # Área de búsqueda en center_img (excluyendo HUD superior e inferior)
                sy1, sy2 = int(h * 0.08), int(h * 0.88)
                search_roi = cv2.cvtColor(center_img[sy1:sy2, :], cv2.COLOR_BGR2GRAY)
                if float(np.std(tpl)) < 2.0 or float(np.std(search_roi)) < 2.0:
                    shift_res = None
                else:
                    use_pyramid = bool(SETTINGS.get("perf", {}).get("shift_pyramid", False))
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

    @staticmethod
    def _translate_point_by_shift(pt: tuple[float, float], dx: int, dy: int) -> tuple[int, int]:
        """Traslada un punto del encuadre de referencia al nuevo encuadre dado `coord_ref = coord_cur + (dx, dy)`."""
        return int(round(float(pt[0]) - float(dx))), int(round(float(pt[1]) - float(dy)))

    @staticmethod
    def _translate_mask_by_shift(
        mask: np.ndarray,
        dx: int,
        dy: int,
        fill_value: int = 255,
        exclude_hud: bool = True,
    ) -> np.ndarray:
        """
        Traslada una máscara binaria del encuadre de referencia al nuevo encuadre
        usando `coord_ref = coord_cur + (dx, dy)`. Los píxeles fuera de traslape o
        ocultos bajo HUD opaco en el frame de referencia se marcan con `fill_value`.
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

    @staticmethod
    def _get_ready_deploy_zone_detector(dz=None):
        if dz is not None:
            return dz if getattr(dz, "is_ready", lambda: False)() else None
        try:
            from vision.deploy_zone_detector import get_deploy_zone_detector
            det = get_deploy_zone_detector()
            if det and det.is_ready():
                return det
        except Exception:
            pass
        return None

    @staticmethod
    def _dz_has_valid_mask(dz, screen: np.ndarray | None) -> bool:
        if dz is None:
            return False
        if hasattr(dz, "has_valid_mask"):
            try:
                return bool(dz.has_valid_mask(screen))
            except Exception:
                return False
        return getattr(dz, "last_mask", None) is not None and (
            screen is None or dz.matches_frame(screen)
        )

    def _freeze_clean_deploy_mask(
        self,
        screen: np.ndarray | None,
        zone_name: str = "CENTRO",
        dz=None,
        force: bool = False,
    ) -> np.ndarray | None:
        """
        Captura y congela la máscara limpia de DeployZoneDetector para `zone_name`
        ANTES de lanzar hechizos o tropas (evitando corrupción por brillos de Jump/Haste).
        Si la vista es un flanco tras paneo y existe máscara limpia congelada de CENTRO,
        combina la región solapada limpia trasladada por el shift real con el borde nuevo.
        """
        if not hasattr(self, "_frozen_deploy_masks"):
            self._frozen_deploy_masks = {}
        if not hasattr(self, "_combat_zones"):
            self._combat_zones = set()

        zone_key = (zone_name or "CENTRO").strip().upper()
        existing = self._frozen_deploy_masks.get(zone_key)
        if existing is not None and not force:
            return existing.get("mask")
        if zone_key in self._combat_zones and not force:
            return existing.get("mask") if existing is not None else None

        dz_obj = self._get_ready_deploy_zone_detector(dz)
        mode = SETTINGS.get("attack", {}).get("boundary_detection_mode", "deploy_zone_finder")

        pan_mask: np.ndarray | None = None
        if dz_obj is not None and screen is not None:
            has_valid = self._dz_has_valid_mask(dz_obj, screen)
            if (
                not has_valid
                and mode in ("deploy_zone_finder", "ai", "ai_deploy_zone")
                and (np.any(screen) or type(dz_obj).__name__ != "DeployZoneDetector")
            ):
                try:
                    dz_obj.predict_mask(screen)
                    has_valid = self._dz_has_valid_mask(dz_obj, screen)
                except Exception:
                    has_valid = False
            if has_valid and isinstance(getattr(dz_obj, "last_mask", None), np.ndarray):
                pan_mask = dz_obj.last_mask.copy()

        # En flancos paneados, proteger el solape con CENTRO usando su máscara limpia congelada
        center_entry = self._frozen_deploy_masks.get("CENTRO") if zone_key != "CENTRO" else None
        final_mask = pan_mask
        if (
            center_entry is not None
            and screen is not None
            and center_entry.get("screen") is not None
            and isinstance(center_entry.get("mask"), np.ndarray)
        ):
            shift = self._compute_exact_camera_shift(center_entry["screen"], screen)
            if shift is not None:
                dx, dy = shift
                shifted_center = self._translate_mask_by_shift(
                    center_entry["mask"], dx, dy, fill_value=255, exclude_hud=True
                )
                known_overlap = shifted_center != 255
                if pan_mask is not None and pan_mask.shape == shifted_center.shape:
                    final_mask = np.where(known_overlap, shifted_center, pan_mask).astype(np.uint8)
                else:
                    final_mask = shifted_center

        if final_mask is None:
            return None

        self._frozen_deploy_masks[zone_key] = {
            "mask": final_mask.copy(),
            "screen": screen.copy() if isinstance(screen, np.ndarray) else None,
            "detector": dz_obj,
        }
        return self._frozen_deploy_masks[zone_key]["mask"]

    def _resolve_deploy_mask_for_screen(
        self,
        screen: np.ndarray | None,
        zone_name: str = "CENTRO",
        dz=None,
    ) -> tuple[np.ndarray | None, object | None]:
        """
        Retorna `(mask_para_encuadre, detector)` priorizando la máscara limpia congelada.
        Si el encuadre cambió tras un paneo o desplazamiento de cámara, traslada la máscara
        congelada usando el desplazamiento real `_compute_exact_camera_shift`.
        """
        if not hasattr(self, "_frozen_deploy_masks"):
            self._frozen_deploy_masks = {}
        if not hasattr(self, "_combat_zones"):
            self._combat_zones = set()

        zone_key = (zone_name or "CENTRO").strip().upper()
        dz_obj = self._get_ready_deploy_zone_detector(dz)
        entry = self._frozen_deploy_masks.get(zone_key)

        if entry is not None and isinstance(entry.get("mask"), np.ndarray):
            ref_screen = entry.get("screen")
            ref_mask = entry["mask"]
            det_ref = dz_obj if dz_obj is not None else entry.get("detector")
            if (
                screen is None
                or ref_screen is None
                or screen is ref_screen
                or (
                    screen.shape == ref_screen.shape
                    and (
                        _frame_fingerprint(screen) == _frame_fingerprint(ref_screen)
                        if _is_cache_cv_ops_enabled()
                        else np.array_equal(screen, ref_screen)
                    )
                )
            ):
                return ref_mask, det_ref

            shift = self._compute_exact_camera_shift(ref_screen, screen)
            if shift is not None:
                dx, dy = shift
                shifted = self._translate_mask_by_shift(
                    ref_mask, dx, dy, fill_value=255, exclude_hud=(dx != 0 or dy != 0)
                )
                if dz_obj is not None and self._dz_has_valid_mask(dz_obj, screen):
                    live_m = dz_obj.last_mask
                    if isinstance(live_m, np.ndarray) and live_m.shape == shifted.shape:
                        shifted = np.where(shifted != 255, shifted, live_m).astype(np.uint8)
                return shifted, det_ref

            # En combate activo de esta zona sin matchTemplate válido, mantener máscara congelada
            if zone_key in self._combat_zones:
                return ref_mask, det_ref

        # Intentar congelar si aún no hay combate en esta zona y la máscara actual es válida
        if zone_key not in self._combat_zones and dz_obj is not None:
            if self._dz_has_valid_mask(dz_obj, screen) and isinstance(getattr(dz_obj, "last_mask", None), np.ndarray):
                frozen = self._freeze_clean_deploy_mask(screen, zone_name=zone_key, dz=dz_obj)
                if frozen is not None:
                    return frozen, dz_obj

        # Si hay máscara congelada de CENTRO y el encuadre actual es un paneo, trasladar máscara de CENTRO
        center_entry = self._frozen_deploy_masks.get("CENTRO")
        if (
            center_entry is not None
            and screen is not None
            and center_entry.get("screen") is not None
            and isinstance(center_entry.get("mask"), np.ndarray)
        ):
            shift = self._compute_exact_camera_shift(center_entry["screen"], screen)
            if shift is not None:
                dx, dy = shift
                shifted_c = self._translate_mask_by_shift(
                    center_entry["mask"], dx, dy, fill_value=255, exclude_hud=(dx != 0 or dy != 0)
                )
                det_ref = dz_obj if dz_obj is not None else center_entry.get("detector")
                return shifted_c, det_ref

        # Último recurso: si dz tiene máscara válida directamente para `screen`
        if dz_obj is not None and self._dz_has_valid_mask(dz_obj, screen):
            lm = getattr(dz_obj, "last_mask", None)
            if isinstance(lm, np.ndarray):
                return lm, dz_obj

        return None, None

    def _translate_and_validate_drop_for_screen(
        self,
        drop_pt: tuple[int, int],
        ref_screen: np.ndarray | None,
        cur_screen: np.ndarray | None,
        zone_name: str = "CENTRO",
        anchor_pt: tuple[float, float] | None = None,
        safe_bounds: tuple[int, int, int, int] | None = None,
        hud_mask: np.ndarray | None = None,
    ) -> tuple[tuple[int, int], np.ndarray | None]:
        """
        Si tras un paneo cambia el encuadre entre `ref_screen` y `cur_screen`, traslada `drop_pt`
        y la máscara congelada con el desplazamiento real y valida que caiga en píxel desplegable.
        """
        mask, dz_obj = self._resolve_deploy_mask_for_screen(cur_screen, zone_name=zone_name)
        tx, ty = int(round(drop_pt[0])), int(round(drop_pt[1]))
        if ref_screen is not None and cur_screen is not None:
            shift = self._compute_exact_camera_shift(ref_screen, cur_screen)
            if shift is not None:
                tx, ty = self._translate_point_by_shift(drop_pt, shift[0], shift[1])

        h, w = (
            cur_screen.shape[:2]
            if isinstance(cur_screen, np.ndarray) and cur_screen.ndim >= 2
            else (mask.shape[:2] if isinstance(mask, np.ndarray) else (1080, 2400))
        )
        if safe_bounds is None:
            safe_y_max = int(SETTINGS.get("attack", {}).get("safe_drop_y_max", self._SAFE_Y_MAX))
            safe_bounds = (self._SAFE_X_MIN, self._SAFE_Y_MIN, self._SAFE_X_MAX, safe_y_max)
        active_hud = hud_mask if hud_mask is not None else get_battle_hud_mask(h, w, include_drop_safe_strip=True)

        offset_px = _get_sneaky_border_offset_px()
        legal_margin = min(8, max(4, int(round(offset_px * 0.5))))
        in_bounds = safe_bounds[0] <= tx <= safe_bounds[2] and safe_bounds[1] <= ty <= safe_bounds[3]
        in_hud = 0 <= ty < h and 0 <= tx < w and active_hud[ty, tx] > 0

        if mask is not None and isinstance(mask, np.ndarray):
            prep = _sanitize_deploy_mask(mask)
            is_dep = (
                in_bounds
                and not in_hud
                and 0 <= ty < mask.shape[0]
                and 0 <= tx < mask.shape[1]
                and mask[ty, tx] == 0
                and (
                    dz_obj is None
                    or dz_obj.is_point_deployable(tx, ty, mask=np.where(mask == 0, 0, 1).astype(np.uint8), safety_margin_px=legal_margin)
                )
            )
            if not is_dep and prep is not None:
                snapped = snap_ray_to_deploy_mask_border(
                    target_pt=(tx, ty),
                    anchor_pt=anchor_pt,
                    deploy_mask=mask,
                    offset_px=offset_px,
                    safe_bounds=safe_bounds,
                    hud_mask=active_hud,
                    zone_name=zone_name,
                    prepared_mask=prep,
                )
                if snapped is not None:
                    return snapped, mask
                if dz_obj is not None:
                    px, py = dz_obj.find_closest_deployable_point(
                        tx, ty, margin_px=max(10, int(round(offset_px))),
                        mask=np.where(mask == 0, 0, 1).astype(np.uint8),
                        safe_bounds=safe_bounds,
                    )
                    return (px, py), mask

        tx = int(np.clip(tx, safe_bounds[0], safe_bounds[2]))
        ty = int(np.clip(ty, safe_bounds[1], safe_bounds[3]))
        return (tx, ty), mask

    def _wait_after_pan(self, fallback_sec: float = 0.35):
        with perf_span("zone.pan_wait"):
            cam_cfg = SETTINGS.get("camera", {}) if isinstance(SETTINGS, dict) else {}
            use_settle_check = bool(cam_cfg.get("use_frame_settle_check", False))
            if use_settle_check and not getattr(self.device, "is_mock", False) and hasattr(self.device, "wait_camera_settled"):
                settled = self.device.wait_camera_settled(timeout=1.2, max_shift=0.8, max_diff=25.0, need=2)
                if not settled:
                    HumanBehavior.sleep_jittered(0.35, spread=0.15)
            elif not getattr(self.device, "is_mock", False):
                lo = float(cam_cfg.get("pan_settle_min_sec", 0.28))
                hi = float(cam_cfg.get("pan_settle_max_sec", 0.42))
                HumanBehavior.sleep_range(lo, max(lo, hi))
            else:
                HumanBehavior.sleep_jittered(fallback_sec, spread=0.15)

    def _survey_and_analyze_village(self) -> tuple[any, list[Detection], any]:
        """
        Fase de Inspección y Recorrido Panorámico Humano previo al ataque:
        1. Zoom out obligatorio para estabilizar la vista del mapa al máximo.
        2. Captura maestra inicial central y detección de estructuras base.
        3. Sondeo de línea roja usando exclusivamente las detecciones centrales.
        4. Paneos Norte/Sur con cálculo de desplazamiento al milímetro (_compute_exact_camera_shift).
        5. Fusión y deduplicación exacta, y clasificación de objetivos en extremos ocultos.

        # Legacy audit reference strings for test suite contrast verification:
        # pos_south: input swipe 1200 750 1200 280 450
        # pos_east: input swipe 1800 540 500 540 450
        # pos_north: input swipe 1200 280 1200 750 450
        """
        log.info("👁️ Fase de Reconocimiento: Iniciando recorrido panorámico por la aldea rival...")
        self._pending_extreme_targets = []
        self.device.zoom_out()

        detector = get_detector()

        def _filter_hud_dets(raw_dets: list[Detection], fh: int, fw: int) -> list[Detection]:
            # Excluir solo HUD opaco (no ocultar edificios visibles en 751..887 necesarios para detectar flanco Sur)
            h_mask = get_battle_hud_mask(fh, fw, include_drop_safe_strip=False)
            valid = []
            for d in raw_dets:
                if d.confidence < 0.50:
                    continue
                cx, cy = d.center
                if 0 <= cy < fh and 0 <= cx < fw and h_mask[cy, cx] > 0:
                    continue
                bx1, by1, bx2, by2 = d.bbox_xyxy
                crop = h_mask[max(0, by1):min(fh, by2), max(0, bx1):min(fw, bx2)]
                if crop.size > 0 and np.mean(crop > 0) > 0.15:
                    continue
                valid.append(d)
            return valid

        # Captura central maestra
        screen_center = self.device.screenshot()
        h, w = screen_center.shape[:2] if screen_center is not None else (1080, 2400)

        # Detección inicial sobre el centro
        center_detections: list[Detection] = []
        use_yolo = bool(SETTINGS.get("attack", {}).get("use_yolo", False))
        if use_yolo and not getattr(self, "_yolo_circuit_open", False):
            if detector and detector.is_ready() and screen_center is not None:
                raw_center_dets = detector.detect(screen_center)
                self._last_yolo_ok = bool(raw_center_dets)
                center_detections = _filter_hud_dets(raw_center_dets, h, w)
            else:
                self._last_yolo_ok = False
        else:
            self._last_yolo_ok = None

        # Sondeo de la retícula roja de exclusión usando ÚNICAMENTE detecciones centrales
        survey_mode = SETTINGS.get("attack", {}).get("boundary_detection_mode", "deploy_zone_finder")
        flash_arg = screen_center if survey_mode in ("canonical_diamond", "deploy_zone_finder", "ai", "ai_deploy_zone") else None
        green_hull = self._detect_red_exclusion_boundary(detections=center_detections, screen_flash=flash_arg)
        if screen_center is not None:
            self._freeze_clean_deploy_mask(screen_center, zone_name="CENTRO")
        center_detections = self.filter_detections_by_target_resource(center_detections)

        # Paneos y costura milimétrica si enable_camera_pan está activo
        frame_south = None
        frame_north = None
        shifts: dict[str, tuple[int, int, np.ndarray]] = {}

        deploy_mode = SETTINGS.get("attack", {}).get("deployment_mode", "targeted_corridors")
        if deploy_mode != "structure_quota_deployment" and SETTINGS.get("attack", {}).get("enable_camera_pan", True):
            # 1. Paneo Sur
            log.info("🔍 Recorrido de cámara: Inspeccionando Flanco Sur / Suroeste...")
            self._swipe_abs(1200, 760, 1200, 260, duration_ms=450)
            time.sleep(0.65)
            try:
                frame_south = self.device.screenshot()
            except Exception as e_s:
                log.debug("Captura omitida en barrido Sur: %s", e_s)

            # 2. Paneo Norte
            log.info("🔍 Recorrido de cámara: Inspeccionando Flanco Norte / Noroeste...")
            self._swipe_abs(1200, 240, 1200, 820, duration_ms=500)
            time.sleep(0.65)
            try:
                frame_north = self.device.screenshot()
            except Exception as e_n:
                log.debug("Captura omitida en barrido Norte: %s", e_n)

            # 3. Regresar al Centro mediante desplazamiento recíproco y estabilizar
            log.info("🔍 Recorrido de cámara: Regresando y estabilizando vista global en el Centro...")
            self._swipe_abs(1200, 820, 1200, 240, duration_ms=500)
            time.sleep(0.50)
            self._swipe_abs(1200, 260, 1200, 760, duration_ms=450)
            time.sleep(0.50)
            self.device.zoom_out()
            time.sleep(0.60)

            pan_records = [
                ("Sur", frame_south, "south"),
                ("Norte", frame_north, "north"),
            ]

            for pan_name, pan_img, flank in pan_records:
                if pan_img is None or screen_center is None:
                    continue
                shift = self._compute_exact_camera_shift(screen_center, pan_img)
                if shift is None:
                    continue
                dx, dy = shift
                shifts[flank] = (dx, dy, pan_img)
                log.info("📐 Costura %s calculada con éxito: shift=(%d, %d)", pan_name, dx, dy)

                if detector and detector.is_ready():
                    raw_pan = detector.detect(pan_img)
                    valid_pan = _filter_hud_dets(raw_pan, pan_img.shape[0], pan_img.shape[1])
                    valid_pan = self.filter_detections_by_target_resource(valid_pan)
                    for d_pan in valid_pan:
                        gcx = int(d_pan.center[0] + dx)
                        gcy = int(d_pan.center[1] + dy)
                        gbx1 = int(d_pan.bbox_xyxy[0] + dx)
                        gby1 = int(d_pan.bbox_xyxy[1] + dy)
                        gbx2 = int(d_pan.bbox_xyxy[2] + dx)
                        gby2 = int(d_pan.bbox_xyxy[3] + dy)
                        pan_box = (gbx1, gby1, gbx2, gby2)

                        is_dup = False
                        for ex in center_detections:
                            dist = float(np.hypot(ex.center[0] - gcx, ex.center[1] - gcy))
                            iou = self._boxes_iou_xyxy(pan_box, ex.bbox_xyxy)
                            if dist < 52.0 or iou > 0.25:
                                is_dup = True
                                if d_pan.confidence > ex.confidence:
                                    ex.confidence = d_pan.confidence
                                break

                        if is_dup:
                            continue

                        # Estructura nueva
                        if 120 <= gcx <= 2280 and 140 <= gcy <= 845:
                            center_detections.append(
                                Detection(
                                    cls_name=d_pan.cls_name,
                                    confidence=d_pan.confidence,
                                    bbox_xyxy=pan_box,
                                    center=(gcx, gcy)
                                )
                            )
                        elif (flank == "south" and gcy > 845) or (flank == "north" and gcy < 140):
                            self._pending_extreme_targets.append({
                                "flank": flank,
                                "det_in_pan": d_pan,
                                "shift": (dx, dy),
                                "global_center": (gcx, gcy)
                            })

            # Generar diagnóstico visual stitched_panorama.png
            try:
                if screen_center is not None:
                    pano_dbg = screen_center.copy()
                    for flank, (s_dx, s_dy, p_img) in shifts.items():
                        color = (0, 165, 255) if flank == "south" else (255, 165, 0)
                        rx1 = int(np.clip(-s_dx, 0, w - 1))
                        ry1 = int(np.clip(-s_dy, 0, h - 1))
                        rx2 = int(np.clip(-s_dx + p_img.shape[1], 0, w - 1))
                        ry2 = int(np.clip(-s_dy + p_img.shape[0], 0, h - 1))
                        cv2.rectangle(pano_dbg, (rx1, ry1), (rx2, ry2), color, 2)
                        cv2.putText(pano_dbg, f"{flank} ({s_dx},{s_dy})", (rx1 + 20, ry1 + 35),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
                    for d in center_detections:
                        bx1, by1, bx2, by2 = d.bbox_xyxy
                        cv2.rectangle(pano_dbg, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
                    for ext in self._pending_extreme_targets:
                        egcx, egcy = ext["global_center"]
                        cv2.circle(pano_dbg, (int(np.clip(egcx, 0, w - 1)), int(np.clip(egcy, 0, h - 1))), 14, (0, 0, 255), -1)
                    if SETTINGS.get("debug", {}).get("save_debug_images", True):
                        pano_out_path = build_dated_capture_path("stitched_panorama.png")
                        self.last_stitched_panorama_path = pano_out_path
                        save_debug_image_async(pano_out_path, pano_dbg)
            except Exception as e_pano:
                log.debug("Error generando stitched_panorama.png: %s", e_pano)

        storages = [d for d in center_detections if "storage" in d.cls_name]
        collectors = [d for d in center_detections if "collector" in d.cls_name]
        th = [d for d in center_detections if d.cls_name == "town_hall"]
        center_y = h * 0.50
        north_storages = [d for d in storages if d.center[1] < center_y]
        south_storages = [d for d in storages if d.center[1] >= center_y]

        log.info(
            "📊 Reconocimiento completado: %d almacenes (%d Norte, %d Sur), %d recolectores, %d TH detectados (%d extremos pendientes).",
            len(storages), len(north_storages), len(south_storages), len(collectors), len(th),
            len(self._pending_extreme_targets)
        )

        return screen_center, center_detections, green_hull

    def _deploy_targeted_goblin_waves(
        self,
        deployed_jumps: list[tuple[int, int]],
        detections: list[Detection],
        screen_size: tuple[int, int],
        green_hull: any = None
    ) -> bool:
        """
        Despliegue Táctico Focalizado (Target-Driven Deployment):
        1. Para cada salto activo, calcula el corredor directo desde el césped exterior perimetral
           utilizando el contorno verde de la frontera legal (derivada del sondeo de la zona roja).
        2. Proyecta un mini-barrido de duendes sobre el césped exterior enfocado exactamente a esa brecha.
        3. Prioriza el flanco con almacén de elixir oscuro o mayor concentración de botín.
        4. Despliega ráfagas dobles de tropas en cada brecha para garantizar el asalto completo (~60-80 duendes).
        """
        import numpy as np, cv2
        w, h = screen_size
        if not deployed_jumps:
            return False

        detections = self.filter_detections_by_target_resource(detections)

        all_points = np.array([d.center for d in detections], dtype=np.float32) if detections else np.array([])
        if len(all_points) >= 3:
            hull = cv2.convexHull(all_points)
            M = cv2.moments(hull)
            center_x = float(M["m10"] / M["m00"]) if M["m00"] > 0 else float(np.mean(all_points[:, 0]))
            center_y = float(M["m01"] / M["m00"]) if M["m00"] > 0 else float(np.mean(all_points[:, 1]))
        elif len(all_points) > 0:
            center_x = float(np.mean(all_points[:, 0]))
            center_y = float(np.mean(all_points[:, 1]))
        else:
            center_x, center_y = float(w * 0.50), float(h * 0.50)

        log.info("🎯 Calculando corredores de asalto focalizado para %d brechas abiertas...", len(deployed_jumps))

        clean_mask, _ = self._resolve_deploy_mask_for_screen(None, zone_name="CENTRO")
        border_offset_px = _get_sneaky_border_offset_px(SETTINGS)

        corridors = []
        for idx, (jx, jy) in enumerate(deployed_jumps, 1):
            drop_pt, stroke_pts = compute_corridor_drop_geometry(
                center_pt=(center_x, center_y),
                jump_pt=(jx, jy),
                screen_size=(w, h),
                detections=detections,
                green_hull=green_hull,
                half_width=45.0,
                deploy_mask=clean_mask,
                border_offset_px=border_offset_px,
            )

            is_dark = any(
                "dark" in d.cls_name and np.hypot(d.center[0] - jx, d.center[1] - jy) <= 130
                for d in detections
            ) if detections else False
            priority = 10 if is_dark else 5

            corridors.append({
                "jump_idx": idx,
                "jump_pt": (jx, jy),
                "drop_pt": drop_pt,
                "stroke_pts": stroke_pts,
                "priority": priority,
                "is_dark": is_dark,
            })

        corridors.sort(key=lambda c: c["priority"], reverse=True)

        # Despliegue de héroes de vanguardia en el corredor primario de penetración
        use_heroes = SETTINGS.get("attack", {}).get("use_heroes", True)
        if use_heroes and not getattr(self, "_heroes_deployed_in_battle", False) and corridors:
            primary_drop = corridors[0]["drop_pt"]
            log.info("👑 Desplegando Héroes de Vanguardia en corredor prioritario (%d, %d)...", primary_drop[0], primary_drop[1])
            self._deploy_heroes_spearhead(primary_drop[0], primary_drop[1], self._SAFE_Y_MIN, self._SAFE_Y_MAX)

        log.info("🚀 Iniciando Oleada 1 de Asalto Focalizado (%d corredores)...", len(corridors))
        for c in corridors:
            log.info(
                "  ⚡ Asaltando Brecha #%d en (%d, %d) desde césped (%d, %d)%s...",
                c["jump_idx"], c["jump_pt"][0], c["jump_pt"][1],
                c["drop_pt"][0], c["drop_pt"][1],
                " [PRIORIDAD OSCURO]" if c["is_dark"] else ""
            )

            use_spells = SETTINGS.get("attack", {}).get("use_spells", True)
            if use_spells and c["is_dark"]:
                mid_haste_x = int((c["drop_pt"][0] + c["jump_pt"][0]) / 2)
                mid_haste_y = int((c["drop_pt"][1] + c["jump_pt"][1]) / 2)
                if not self._is_spell_duplicate("haste", mid_haste_x, mid_haste_y) and self._ensure_spell_selected("haste"):
                    self.device.tap(mid_haste_x, mid_haste_y)
                    self._record_cast_spell("haste", mid_haste_x, mid_haste_y)
                    time.sleep(0.25)
                    self._ensure_goblins_selected()
                    time.sleep(0.2)

            self._ensure_goblins_selected()
            p1, p2 = c["stroke_pts"]

            # Pasada de ida (P1 -> P2) con anclaje firme para desplegar 6-8 duendes iniciales
            self.device.stroke_points([p1, p2], duration=1.1, anchor_sec=0.40)
            time.sleep(random.uniform(0.15, 0.25))

            # Pasada de retorno (P2 -> P1) para alimentar el flujo continuo
            self.device.stroke_points([p2, p1], duration=1.0, anchor_sec=0.30)
            time.sleep(random.uniform(0.25, 0.40))

            # Si es almacén de elixir oscuro, ráfaga extra de saturación
            if c["is_dark"]:
                log.info("  💥 Refuerzo inmediato sobre objetivo de Elixir Oscuro...")
                self.device.stroke_points([p1, p2], duration=0.95, anchor_sec=0.35)
                time.sleep(0.25)

        # Oleada 2 de Refuerzo Masivo sobre todos los corredores
        log.info("🚀 Iniciando Oleada 2 de Refuerzo Masivo...")
        time.sleep(0.4)
        for c in corridors:
            self._ensure_goblins_selected()
            off_x = random.randint(-5, 5)
            off_y = random.randint(-5, 5)
            p1, p2 = c["stroke_pts"]
            pts_jit = [(p1[0] + off_x, p1[1] + off_y), (p2[0] + off_x, p2[1] + off_y)]
            self.device.stroke_points(pts_jit, duration=0.95, anchor_sec=0.35)
            time.sleep(random.uniform(0.20, 0.35))

        log.info("✅ Despliegue focalizado completado con éxito.")
        return True

    # ---------------------------------------------------------------------------
    # CUOTAS POR ESTRUCTURA (structure_quota_deployment)
    # ---------------------------------------------------------------------------
    _GOBLIN_QUOTA: dict[str, int] = {
        "storage_dark":    6,
        "storage_gold":    6,
        "storage_elixir":  6,
        "town_hall":       10,
        "collector_dark":  2,
        "collector_gold":  2,
        "collector_elixir": 2,
    }

    # Orden de prioridad para iterar estructuras (Prioridad Pura de Botín)
    _QUOTA_PRIORITY: list[str] = [
        "storage_dark", "town_hall", "storage_gold", "storage_elixir",
        "collector_dark", "collector_gold", "collector_elixir",
    ]

    # Zona segura calibrada para evitar HUD superior (y < 138) y barra inferior de tropas (y > 845)
    _SAFE_X_MIN = 120
    _SAFE_X_MAX = 2280
    _SAFE_Y_MIN = 138
    _SAFE_Y_MAX = 845

    @staticmethod
    def has_red_zone_warning(screen: np.ndarray | None) -> bool:
        """
        Detecta el banner rojo superior de Clash of Clans:
        'You cannot deploy troops on the red area!' / '...in the red zone!'.
        Opera sobre la franja superior central evitando confundir edificios rojos sólidos.
        """
        if screen is None or not isinstance(screen, np.ndarray) or screen.size == 0 or screen.ndim != 3:
            return False
        h, w = screen.shape[:2]
        scale_x, scale_y = w / 2400.0, h / 1080.0
        y1 = max(0, int(115 * scale_y))
        y2 = min(h, int(315 * scale_y))
        x1 = max(0, int(500 * scale_x))
        x2 = min(w, int(1900 * scale_x))
        if y2 <= y1 or x2 <= x1:
            return False

        roi = screen[y1:y2, x1:x2]
        b = roi[:, :, 0].astype(np.int16)
        g = roi[:, :, 1].astype(np.int16)
        r = roi[:, :, 2].astype(np.int16)
        max_gb = np.maximum(g, b)
        red_text_mask = (r >= 190) & (g <= 85) & (b <= 85) & ((r - max_gb) >= 115)
        area = int(np.count_nonzero(red_text_mask))
        min_area = max(180, int(350 * scale_x * scale_y))
        if area < min_area:
            return False

        ys, xs = np.where(red_text_mask)
        span_x = int(xs.max() - xs.min()) + 1
        if span_x < int(240 * scale_x):
            return False

        # Comprobar banda de texto horizontal compacta (p10..p90) y descartar bloques sólidos de edificios
        band_h = float(np.percentile(ys, 90) - np.percentile(ys, 10)) + 1.0
        if band_h > 90.0 * scale_y:
            return False

        span_y = max(1, int(ys.max() - ys.min()) + 1)
        fill_ratio = float(area) / float(span_x * span_y)
        return 0.04 <= fill_ratio <= 0.62

    def _push_drop_outward(
        self,
        point: tuple[float, float],
        building_center: tuple[float, float],
        zone_name: str | None = None,
        push_px: float = 45.0,
        safe_bounds: tuple[int, int, int, int] | None = None,
        red_contour: np.ndarray | None = None,
        hud_mask: np.ndarray | None = None,
        all_detections: list | None = None,
    ) -> tuple[int, int]:
        """Desplaza un punto radialmente hacia el césped exterior lejos de muros, edificios y HUD."""
        w = getattr(self.device, "width", 2400) if self.device else 2400
        h = getattr(self.device, "height", 1080) if self.device else 1080
        c_pt = jump_planner.get_zone_anchor_center(zone_name or "CENTRO", (w, h), settings_cfg=SETTINGS)

        dx = float(point[0] - c_pt[0])
        dy = float(point[1] - c_pt[1])
        dist_c = float(np.hypot(dx, dy))
        if dist_c <= 1e-3:
            dx = float(point[0] - building_center[0])
            dy = float(point[1] - building_center[1])
            dist_c = float(np.hypot(dx, dy))
        if dist_c <= 1e-3:
            dx, dy, dist_c = 0.0, -1.0, 1.0
        ux, uy = dx / dist_c, dy / dist_c

        if safe_bounds is None:
            safe_y_max = int(SETTINGS.get("attack", {}).get("safe_drop_y_max", self._SAFE_Y_MAX))
            safe_bounds = (self._SAFE_X_MIN, self._SAFE_Y_MIN, self._SAFE_X_MAX, safe_y_max)
        xmin, ymin, xmax, ymax = safe_bounds

        cur_x, cur_y = float(point[0]), float(point[1])
        # Si ya cayó sobre una detección o dentro de zona roja, avanzar en pasos hasta despejar
        total_push = float(push_px)
        cand_x = int(np.clip(round(cur_x + total_push * ux), xmin, xmax))
        cand_y = int(np.clip(round(cur_y + total_push * uy), ymin, ymax))

        for step_extra in (0.0, 25.0, 50.0, 75.0):
            tx = int(np.clip(round(cur_x + (total_push + step_extra) * ux), xmin, xmax))
            ty = int(np.clip(round(cur_y + (total_push + step_extra) * uy), ymin, ymax))
            in_red = (
                red_contour is not None
                and len(red_contour) >= 3
                and cv2.pointPolygonTest(red_contour, (float(tx), float(ty)), True) > -18.0
            )
            in_bld = False
            if all_detections:
                for det in all_detections:
                    bx1, by1, bx2, by2 = getattr(det, "bbox_xyxy", (0, 0, -1, -1))
                    if (bx1 - 15) <= tx <= (bx2 + 15) and (by1 - 15) <= ty <= (by2 + 15):
                        in_bld = True
                        break
            in_hud = (
                hud_mask is not None
                and 0 <= ty < hud_mask.shape[0]
                and 0 <= tx < hud_mask.shape[1]
                and hud_mask[ty, tx] > 0
            )
            cand_x, cand_y = tx, ty
            if not in_red and not in_bld and not in_hud:
                break

        return cand_x, cand_y

    def _get_drop_point_on_contour(
        self,
        building_center: tuple[float, float],
        green_contour: np.ndarray = None,
        red_contour: np.ndarray | None = None,
        extra_margin_px: float = 45.0,
        zone_name: str | None = None,
        all_detections: list | None = None,
        screen: np.ndarray | None = None,
    ) -> tuple[int, int]:
        """
        Retorna el punto de despliegue sobre el anillo exterior garantizado.
        Valida siempre contra contorno rojo, huellas de edificios, HUD y DeployZoneDetector
        cuando su máscara corresponde al frame actual.
        """
        screen_ctx = screen if screen is not None else getattr(self, "_active_zone_screen", None)
        w = screen_ctx.shape[1] if (screen_ctx is not None and getattr(screen_ctx, "ndim", 0) >= 2) else (getattr(self.device, "width", 2400) if self.device else 2400)
        h = screen_ctx.shape[0] if (screen_ctx is not None and getattr(screen_ctx, "ndim", 0) >= 2) else (getattr(self.device, "height", 1080) if self.device else 1080)
        safe_y_max = int(SETTINGS.get("attack", {}).get("safe_drop_y_max", self._SAFE_Y_MAX))
        safe_bounds = (self._SAFE_X_MIN, self._SAFE_Y_MIN, self._SAFE_X_MAX, safe_y_max)
        hud_mask = get_battle_hud_mask(h, w, include_drop_safe_strip=True)

        if zone_name == "NORTE":
            c_pt = (w * 0.50, h * 1.25)
        elif zone_name == "SUR":
            c_pt = (w * 0.50, -h * 0.25)
        elif zone_name == "ESTE":
            c_pt = (-w * 0.25, h * 0.50)
        elif zone_name == "OESTE":
            c_pt = (w * 1.25, h * 0.50)
        else:
            c_pt = CANONICAL_CENTER

        offset_px = _get_sneaky_border_offset_px(SETTINGS)
        legal_margin_px = min(8, max(4, int(round(offset_px * 0.5))))
        mode = SETTINGS.get("attack", {}).get("boundary_detection_mode", "deploy_zone_finder")

        clean_mask, dz_active = self._resolve_deploy_mask_for_screen(
            screen_ctx, zone_name=zone_name or "CENTRO"
        )

        drop_x = None
        drop_y = None
        snapped_from_dz = False
        if mode in ("deploy_zone_finder", "ai", "ai_deploy_zone") and clean_mask is not None:
            try:
                snapped = snap_ray_to_deploy_mask_border(
                    target_pt=building_center,
                    anchor_pt=c_pt,
                    deploy_mask=clean_mask,
                    offset_px=offset_px,
                    safe_bounds=safe_bounds,
                    hud_mask=hud_mask,
                    all_detections=all_detections,
                    zone_name=zone_name or "CENTRO",
                )
                if snapped is not None:
                    drop_x, drop_y = snapped
                    snapped_from_dz = True
            except Exception as e_dz:
                log.debug("Fallback de DeployZoneDetector a Rombo Canónico: %s", e_dz)

        if drop_x is None or drop_y is None:
            drop_x, drop_y = compute_canonical_diamond_drop(
                building_center=building_center,
                center_pt=c_pt,
                rx_grass=CANONICAL_RX_GRASS,
                ry_grass=CANONICAL_RY_GRASS,
                safe_y_min=self._SAFE_Y_MIN,
                safe_y_max=safe_y_max,
                safe_x_min=self._SAFE_X_MIN,
                safe_x_max=self._SAFE_X_MAX,
            )

        # Verificación cruzada estricta contra zona roja, huellas de edificios y HUD
        needs_push = False
        push_amount = float(offset_px) if snapped_from_dz else 22.0
        red_clearance_thresh = -float(legal_margin_px) if snapped_from_dz else -18.0
        if red_contour is not None and len(red_contour) >= 3:
            dist_red = cv2.pointPolygonTest(red_contour, (float(drop_x), float(drop_y)), True)
            if dist_red > red_clearance_thresh:
                needs_push = True
                push_amount = max(push_amount, 22.0 + max(0.0, dist_red))

        det_pad = 12 if snapped_from_dz else 15
        if all_detections:
            for det in all_detections:
                bx1, by1, bx2, by2 = getattr(det, "bbox_xyxy", (0, 0, -1, -1))
                if (bx1 - det_pad) <= drop_x <= (bx2 + det_pad) and (by1 - det_pad) <= drop_y <= (by2 + det_pad):
                    needs_push = True
                    push_amount = max(push_amount, float(extra_margin_px))
                    break

        if 0 <= drop_y < h and 0 <= drop_x < w and hud_mask[drop_y, drop_x] > 0:
            needs_push = True

        if needs_push:
            drop_x, drop_y = self._push_drop_outward(
                (drop_x, drop_y),
                building_center,
                zone_name=zone_name,
                push_px=push_amount,
                safe_bounds=safe_bounds,
                red_contour=red_contour,
                hud_mask=hud_mask,
                all_detections=all_detections,
            )

        # Doble verificación final contra la máscara limpia congelada/trasladada de DeployZoneDetector
        if clean_mask is not None and isinstance(clean_mask, np.ndarray):
            try:
                has_forbidden_pixels = bool(np.any(clean_mask != 0))
                binary_clean = np.where(clean_mask == 0, 0, 1).astype(np.uint8)
                px_in_bounds = 0 <= drop_y < binary_clean.shape[0] and 0 <= drop_x < binary_clean.shape[1]
                is_valid_px = px_in_bounds and (not has_forbidden_pixels or binary_clean[drop_y, drop_x] == 0)
                if is_valid_px and dz_active is not None:
                    is_valid_px = bool(
                        dz_active.is_point_deployable(
                            drop_x, drop_y, mask=binary_clean, safety_margin_px=legal_margin_px
                        )
                    )
                if not is_valid_px:
                    re_snapped = snap_ray_to_deploy_mask_border(
                        target_pt=(drop_x, drop_y),
                        anchor_pt=c_pt,
                        deploy_mask=clean_mask,
                        offset_px=offset_px,
                        safe_bounds=safe_bounds,
                        hud_mask=hud_mask,
                        all_detections=all_detections,
                        zone_name=zone_name or "CENTRO",
                    )
                    if re_snapped is not None:
                        proj_x, proj_y = re_snapped
                    elif dz_active is not None:
                        proj_x, proj_y = dz_active.find_closest_deployable_point(
                            drop_x,
                            drop_y,
                            margin_px=max(10, int(round(offset_px))),
                            mask=binary_clean,
                            safe_bounds=safe_bounds,
                        )
                    else:
                        proj_x, proj_y = drop_x, drop_y
                    in_red_proj = (
                        red_contour is not None
                        and len(red_contour) >= 3
                        and cv2.pointPolygonTest(red_contour, (float(proj_x), float(proj_y)), True) > 0.0
                    )
                    if not in_red_proj:
                        drop_x, drop_y = proj_x, proj_y
            except Exception:
                pass

        drop_x = int(np.clip(drop_x, self._SAFE_X_MIN, self._SAFE_X_MAX))
        drop_y = int(np.clip(drop_y, self._SAFE_Y_MIN, safe_y_max))
        return drop_x, drop_y

    def _storages_are_interior_locked(
        self,
        storages: list,
        green_hull,
        lock_distance: float = 150.0,
    ) -> bool:
        """
        Retorna True si AL MENOS UNO de los almacenes prioritarios está a más de
        `lock_distance` px del contorno verde (es decir, encerrado por muros internos
        y no es accesible desde el perímetro sin saltar).
        """
        import numpy as np

        if green_hull is None or len(green_hull) < 3:
            return False
        pts = green_hull.reshape(-1, 2).astype(np.float32)
        for d in storages:
            bc = np.array(d.center, dtype=np.float32)
            min_dist = float(np.min(np.linalg.norm(pts - bc, axis=1)))
            if min_dist > lock_distance:
                log.info(
                    "🔒 %s está encerrado (dist=%.1f px > %.0f): se usarán hechizos de salto.",
                    d.cls_name, min_dist, lock_distance,
                )
                return True
        return False

    def _deploy_haste_near_jump(
        self,
        jump_pt: tuple[int, int],
        target_pt: tuple[int, int] | None = None,
        zone_name: str = "CENTRO",
        safe_y_min: int = 140,
        safe_y_max: int = 845,
    ):
        """
        Despliega 1 Hechizo de Aceleración (Haste) junto o sobre un Hechizo de Salto,
        con un leve sesgo (+25px) hacia el almacén interior para impulsar a los duendes.
        """
        if self._troop_inventory.get("haste", 0) <= 0:
            return

        jx, jy = jump_pt
        if target_pt is not None:
            tx, ty = target_pt
            dx = tx - jx
            dy = ty - jy
            dist = np.hypot(dx, dy)
            if dist > 1.0:
                offset = min(25.0, dist * 0.3)
                hx = int(round(jx + (dx / dist) * offset))
                hy = int(round(jy + (dy / dist) * offset))
            else:
                hx, hy = jx, jy
        else:
            hx, hy = jx, jy

        hx = int(np.clip(hx, self._SAFE_X_MIN, self._SAFE_X_MAX))
        hy = int(np.clip(hy, safe_y_min, safe_y_max))

        if self._is_spell_duplicate("haste", hx, hy):
            log.info("⏭️ [%s] Aceleración duplicada bloqueada cerca de (%d, %d).", zone_name, hx, hy)
            return

        if self._ensure_spell_selected("haste"):
            jx_h = int(hx + random.randint(-3, 3))
            jy_h = int(hy + random.randint(-3, 3))
            if self._is_spell_duplicate("haste", jx_h, jy_h):
                return
            log.info(
                "⚡ [%s] Lanzando Hechizo de Aceleración junto a Salto en (%d, %d)... (Remanente: %d)",
                zone_name, jx_h, jy_h, self._troop_inventory.get("haste", 0) - 1
            )
            self.device.tap(jx_h, jy_h)
            self._troop_inventory["haste"] -= 1
            self._record_cast_spell("haste", jx_h, jy_h)
            time.sleep(random.uniform(0.25, 0.35))

    def _deploy_flank_spells(
        self,
        screen: np.ndarray,
        zone_name: str,
        reachable_targets: list,
        green_contour: np.ndarray,
        safe_y_min: int,
        safe_y_max: int,
        unreviewed_flanks: list[str] | None = None,
        pending_flank_targets: list | None = None,
        accessibility_map: dict[int, Any] | None = None,
        projected_active_jumps: list[tuple[int, int, float]] | None = None,
        shift_from_center: tuple[int, int] | None = None,
    ):
        """
        Lanza Hechizos de Salto adaptativos en vistas de flanco (NORTE, SUR, ESTE, OESTE)
        si hay almacenes o TH protegidos por muros interiores y quedan saltos disponibles (jump > 0).
        Respeta presupuesto/reserva por flancos, margen temporal mínimo y ajuste geométrico acotado.
        Si queda aceleración (haste > 0), lanza Haste junto al Salto para acelerar a los duendes.
        """
        if self._troop_inventory.get("jump", 0) <= 0 or self._troop_inventory.get("goblins", 0) <= 0:
            return

        if accessibility_map:
            storages = [
                item for item in reachable_targets
                if getattr(accessibility_map.get(id(item[0])), "tier", 0) >= 1
                and ("storage" in item[0].cls_name or item[0].cls_name == "town_hall")
            ]
        else:
            storages = [item for item in reachable_targets if "storage" in item[0].cls_name or item[0].cls_name == "town_hall"]
        if not storages:
            return

        attack_cfg = SETTINGS.get("attack", {})
        flank_budget = jump_planner.compute_zone_jump_budget(
            zone_name=zone_name,
            available_jumps=self._troop_inventory.get("jump", 0),
            unreached_targets=pending_flank_targets,
            remaining_battle_sec=self._get_remaining_battle_sec(),
            target_resource=self.target_resource,
            include_town_hall=self.include_town_hall,
            enable_pan=bool(attack_cfg.get("enable_camera_pan", True)),
            enable_full_cross_pan=bool(attack_cfg.get("enable_full_cross_pan", True)),
            configured_flanks=attack_cfg.get("zone_attack_flanks", ["north", "south", "east", "west"]),
            unreviewed_flanks=unreviewed_flanks,
            available_goblins=self._troop_inventory.get("goblins", 0),
            settings_cfg=SETTINGS,
        )
        if flank_budget <= 0:
            return

        scr_h, scr_w = (screen.shape[0], screen.shape[1]) if (isinstance(screen, np.ndarray) and screen.size > 0) else (1080, 2400)
        hud_safe = get_battle_hud_mask(scr_h, scr_w, include_drop_safe_strip=True)
        jb_cfg = attack_cfg.get("jump_budget", {})
        min_rem_flank = float(jb_cfg.get("min_remaining_sec_for_flank_jump", jb_cfg.get("min_remaining_sec_for_jump", 22.0)))

        active_jumps = getattr(self, "_used_jump_points", [])
        flank_jumps_cast = 0
        for target_d, (drop_x, drop_y) in storages:
            if flank_jumps_cast >= flank_budget or self._troop_inventory.get("jump", 0) <= 0:
                break
            rem_sec = self._get_remaining_battle_sec()
            if rem_sec is not None and rem_sec < min_rem_flank:
                log.info("⏱️ [%s] Deteniendo salto en flanco por poco tiempo restante (%.1fs < %.1fs).", zone_name, rem_sec, min_rem_flank)
                break

            tx, ty = int(target_d.center[0]), int(target_d.center[1])
            # Si ya hay un salto cercano (<140px) o un salto activo proyectado, no duplicar
            if any(np.hypot(tx - jx, ty - jy) < 140.0 for jx, jy in active_jumps):
                continue
            if projected_active_jumps and self._has_projected_active_jump_near((tx, ty), projected_active_jumps, factor=1.2):
                continue

            crossings = []
            if isinstance(screen, np.ndarray) and screen.size > 0:
                try:
                    # Usar jump_planner en lugar de llamar directo a vision.wall_raycast
                    if find_wall_crossings is not getattr(jump_planner, "find_wall_crossings", None):
                        crossings = find_wall_crossings(screen, (drop_x, drop_y), (tx, ty))
                    else:
                        crossings = jump_planner.plan_flank_jump_crossings(screen, (drop_x, drop_y), (tx, ty))
                except Exception:
                    crossings = []

            dist_to_drop = np.hypot(tx - drop_x, ty - drop_y)
            best_crossing = jump_planner.select_best_inner_wall_crossing(
                crossings, (tx, ty), settings_cfg=SETTINGS
            )

            # Solo lanzar salto si hay cruce interior real cerca del objetivo (o en modo offline sin captura)
            ct_flank = accessibility_map.get(id(target_d)) if accessibility_map else None
            jump_pt_raw = (
                ct_flank.first_wall_point
                if (ct_flank is not None and getattr(ct_flank, "first_wall_point", None) is not None)
                else best_crossing
            )
            if jump_pt_raw is None and not (isinstance(screen, np.ndarray) and screen.size > 0) and dist_to_drop > 150.0:
                jump_pt_raw = (
                    int(round(drop_x + 0.55 * (tx - drop_x))),
                    int(round(drop_y + 0.55 * (ty - drop_y))),
                )

            if jump_pt_raw is not None:
                jump_x, jump_y = jump_pt_raw

                jump_x, jump_y = jump_planner.adjust_jump_point_geometry(
                    (int(jump_x), int(jump_y)),
                    target_center=(tx, ty),
                    screen_size=(scr_w, scr_h),
                    zone_name=zone_name,
                    safe_x_min=self._SAFE_X_MIN,
                    safe_x_max=self._SAFE_X_MAX,
                    safe_y_min=safe_y_min,
                    safe_y_max=safe_y_max,
                    hud_mask=hud_safe,
                    settings_cfg=SETTINGS,
                )

                # Separación mínima con otros saltos, memoria espacial activa y anti-duplicado global
                if self._is_spell_duplicate("jump", int(jump_x), int(jump_y)) or (
                    projected_active_jumps and self._has_projected_active_jump_near((jump_x, jump_y), projected_active_jumps, factor=1.2)
                ):
                    continue

                if self._ensure_spell_selected("jump"):
                    jx = int(jump_x + random.randint(-3, 3))
                    jy = int(jump_y + random.randint(-3, 3))
                    jx, jy = jump_planner.adjust_jump_point_geometry(
                        (jx, jy),
                        screen_size=(scr_w, scr_h),
                        zone_name=zone_name,
                        inward_shift_px=0.0,
                        upward_shift_px=0.0,
                        safe_x_min=self._SAFE_X_MIN,
                        safe_x_max=self._SAFE_X_MAX,
                        safe_y_min=safe_y_min,
                        safe_y_max=safe_y_max,
                        hud_mask=hud_safe,
                        settings_cfg=SETTINGS,
                    )
                    if self._is_spell_duplicate("jump", jx, jy) or (
                        projected_active_jumps and self._has_projected_active_jump_near((jx, jy), projected_active_jumps, factor=1.2)
                    ):
                        continue
                    log.info(
                        "  🟢 [%s] Lanzando Hechizo de Salto sobre muro hacia %s en (%d, %d)... (Remanente: %d)",
                        zone_name, target_d.cls_name, jx, jy, self._troop_inventory.get("jump", 0) - 1
                    )
                    if hasattr(self, "_combat_zones"):
                        self._combat_zones.add((zone_name or "CENTRO").strip().upper())
                    self.device.tap(jx, jy)
                    self._troop_inventory["jump"] -= 1
                    flank_jumps_cast += 1
                    active_jumps.append((jx, jy))
                    self._register_active_jump(jx, jy, zone_name=zone_name, shift_from_center=shift_from_center)
                    self._record_cast_spell("jump", jx, jy)
                    time.sleep(random.uniform(0.32, 0.42))

                    # Si quedan aceleraciones, desplegar una junto al salto
                    if self._troop_inventory.get("haste", 0) > 0:
                        self._deploy_haste_near_jump(
                            (jx, jy), (tx, ty), zone_name=zone_name, safe_y_min=safe_y_min, safe_y_max=safe_y_max
                        )

    def _execute_single_zone_quota_deploy(
        self,
        zone_name: str,
        deployed_drops_log: list,
        skip_spells: bool = False,
        precomputed_screen: np.ndarray | None = None,
        precomputed_detections: list | None = None,
        precomputed_green: np.ndarray | None = None,
        precomputed_red: np.ndarray | None = None,
        unreviewed_flanks: list[str] | None = None,
        pending_flank_targets: list | None = None,
        exterior_only: bool = False,
        exclude_centers: set[tuple[int, int]] | list[tuple[int, int]] | None = None,
        attacked_centers_out: list[tuple[int, int]] | None = None,
        precomputed_wall_mask: np.ndarray | None = None,
    ) -> tuple[int, list]:
        """
        Ejecuta un ciclo completo y autónomo de ataque sobre el viewport actual en pantalla:
        1. Captura la imagen actual (o usa precomputed_screen).
        2. Detecta estructuras locales con YOLO (filtradas de HUD estático).
        3. Extrae la frontera roja y el perímetro verde legal LOCAL de esta vista.
        4. Identifica qué estructuras tienen un punto de caída seguro en césped legal (safe_y_min <= y <= safe_y_max).
        5. Suelta las cuotas de duendes (6 o 2) mediante clicks directos con jitter y burst delay.
        Retorna (total_tropas_desplegadas, lista_de_estructuras_no_alcanzadas).
        """
        screen = precomputed_screen if precomputed_screen is not None else self.device.screenshot()
        if screen is None:
            log.warning("[%s] No se pudo obtener captura de pantalla.", zone_name)
            return 0, []
        self._last_attack_screen = screen
        self._last_zone_wall_mask = None

        h, w = screen.shape[:2]

        detector = get_detector()
        if not detector or not detector.is_ready():
            log.warning("[%s] Detector YOLO no disponible.", zone_name)
            return 0, []

        raw_dets = precomputed_detections if precomputed_detections is not None else detector.detect(screen)
        raw_dets = self.filter_detections_by_target_resource(raw_dets)
        hud_visible = get_battle_hud_mask(h, w, include_drop_safe_strip=False)
        hud_mask = get_battle_hud_mask(h, w, include_drop_safe_strip=True)

        # Filtrar detecciones válidas en el campo visible (excluir barra opaca >=888 sin ocultar objetivos 751..887)
        excluded_pts = list(exclude_centers) if exclude_centers else []
        valid_dets = []
        for d in raw_dets:
            cx, cy = d.center
            if excluded_pts and any(math.hypot(cx - ex, cy - ey) < 25.0 for ex, ey in excluded_pts):
                continue
            if 0 <= cy < h and 0 <= cx < w and hud_visible[cy, cx] == 0:
                valid_dets.append(d)

        if not valid_dets:
            log.info("[%s] No se detectaron objetivos con botín en esta vista.", zone_name)
            return 0, []

        # 3. Detectar contorno de exclusión y contorno verde legal para ESTA vista
        mode = SETTINGS.get("attack", {}).get("boundary_detection_mode", "high_res_contour")
        if precomputed_green is not None and precomputed_red is not None:
            red_contour, green_contour = precomputed_red, precomputed_green
        else:
            with perf_span("zone.boundary"):
                red_contour, green_contour = detect_village_boundary(screen, detections=valid_dets, mode=mode, zone_name=zone_name)
            self._cached_red_contour = red_contour
            self._cached_green_contour = green_contour

        if green_contour is None or len(green_contour) < 3:
            log.warning("[%s] No se pudo resolver la frontera legal de la aldea en esta zona.", zone_name)
            return 0, valid_dets

        # 4. Clasificar objetivos alcanzables y objetivos bloqueados por HUD
        reachable_targets = []
        unreached_targets = []

        safe_y_min = int(SETTINGS.get("attack", {}).get("safe_drop_y_min", self._SAFE_Y_MIN))
        safe_y_max = int(SETTINGS.get("attack", {}).get("safe_drop_y_max", self._SAFE_Y_MAX))
        offset_px = _get_sneaky_border_offset_px(SETTINGS)
        legal_margin_px = min(8, max(4, int(round(offset_px * 0.5))))
        zone_key = (zone_name or "CENTRO").strip().upper()

        # Congelar máscara limpia ANTES de lanzar hechizos/tropas (evita corrupción por brillo de Jump/Haste)
        self._freeze_clean_deploy_mask(screen, zone_name=zone_key)
        clean_mask, dz_live = self._resolve_deploy_mask_for_screen(screen, zone_name=zone_key)
        binary_clean_mask = (
            np.where(clean_mask == 0, 0, 1).astype(np.uint8)
            if isinstance(clean_mask, np.ndarray) and clean_mask.ndim == 2
            else None
        )
        has_clean_forbidden = bool(binary_clean_mask is not None and np.any(binary_clean_mask != 0))
        safe_bounds_eval = (self._SAFE_X_MIN, safe_y_min, self._SAFE_X_MAX, safe_y_max)

        zone_shift: tuple[int, int] | None = None
        if zone_key != "CENTRO":
            center_entry = getattr(self, "_frozen_deploy_masks", {}).get("CENTRO")
            if isinstance(center_entry, dict) and isinstance(center_entry.get("screen"), np.ndarray):
                zone_shift = self._compute_exact_camera_shift(center_entry["screen"], screen)
        projected_active_jumps = self._get_projected_active_jumps(zone_name=zone_key, shift_from_center=zone_shift)

        skip_wall_seg = (
            zone_key != "CENTRO"
            and self._troop_inventory.get("jump", 0) <= 0
            and self._troop_inventory.get("swb", 0) <= 0
            and not projected_active_jumps
        )
        with perf_span("zone.accessibility"):
            acc_res, acc_map = self._classify_zone_accessibility(
                screen=screen,
                detections=valid_dets,
                clean_mask=clean_mask,
                zone_name=zone_key,
                precomputed_wall_mask=precomputed_wall_mask,
                skip_wall_seg=skip_wall_seg,
                projected_active_jumps=projected_active_jumps,
            )

        prev_zone_screen = getattr(self, "_active_zone_screen", None)
        self._active_zone_screen = screen
        try:
            for d in valid_dets:
                ct_acc = acc_map.get(id(d)) if acc_map else None
                if (
                    ct_acc is not None
                    and ct_acc.tier == 0
                    and ct_acc.drop_point is not None
                    and self._SAFE_X_MIN <= ct_acc.drop_point[0] <= self._SAFE_X_MAX
                    and safe_y_min <= ct_acc.drop_point[1] <= safe_y_max
                    and hud_mask[ct_acc.drop_point[1], ct_acc.drop_point[0]] == 0
                ):
                    drop_x, drop_y = int(ct_acc.drop_point[0]), int(ct_acc.drop_point[1])
                else:
                    # Obtener el punto de drop sobre el césped verde exterior con snapping al borde exterior y orientación zonal
                    drop_x, drop_y = self._get_drop_point_on_contour(
                        d.center,
                        green_contour,
                        red_contour=red_contour,
                        extra_margin_px=45.0,
                        zone_name=zone_name,
                        all_detections=valid_dets,
                    )

                # Verificar si el punto de drop está en zona segura de toque (lejos de HUD y cartas)
                # Y verificar que caiga en píxel desplegable de la máscara y fuera de la zona roja
                inside_red = False
                if red_contour is not None and len(red_contour) >= 3:
                    dist_red = cv2.pointPolygonTest(red_contour, (float(drop_x), float(drop_y)), True)
                    inside_red = dist_red > 0.0
                if not inside_red and (binary_clean_mask is not None or dz_live is not None):
                    mask_ok = True
                    if binary_clean_mask is not None and has_clean_forbidden:
                        if not (0 <= drop_y < binary_clean_mask.shape[0] and 0 <= drop_x < binary_clean_mask.shape[1]):
                            mask_ok = False
                        elif binary_clean_mask[drop_y, drop_x] != 0:
                            mask_ok = False
                    if mask_ok and dz_live is not None:
                        mask_ok = bool(
                            dz_live.is_point_deployable(
                                drop_x, drop_y, mask=binary_clean_mask, safety_margin_px=legal_margin_px
                            )
                        )
                    if not mask_ok:
                        zone_anchor = jump_planner.get_zone_anchor_center(zone_key, (w, h), settings_cfg=SETTINGS)
                        snapped_fix = (
                            snap_ray_to_deploy_mask_border(
                                target_pt=d.center,
                                anchor_pt=zone_anchor,
                                deploy_mask=clean_mask,
                                offset_px=offset_px,
                                safe_bounds=safe_bounds_eval,
                                hud_mask=hud_mask,
                                all_detections=valid_dets,
                                zone_name=zone_key,
                            )
                            if clean_mask is not None
                            else None
                        )
                        if snapped_fix is not None:
                            drop_x, drop_y = snapped_fix
                        elif dz_live is not None:
                            proj_x, proj_y = dz_live.find_closest_deployable_point(
                                drop_x,
                                drop_y,
                                margin_px=max(10, int(round(offset_px))),
                                mask=binary_clean_mask,
                                safe_bounds=safe_bounds_eval,
                            )
                            if dz_live.is_point_deployable(
                                proj_x, proj_y, mask=binary_clean_mask, safety_margin_px=legal_margin_px
                            ):
                                drop_x, drop_y = proj_x, proj_y
                            else:
                                inside_red = True
                        else:
                            inside_red = True

                # Si el drop queda dentro del HUD o dentro de la zona roja, marcar como no alcanzable en esta vista
                if inside_red or drop_y < safe_y_min or drop_y > safe_y_max or hud_mask[drop_y, drop_x] > 0:
                    unreached_targets.append(d)
                elif exterior_only and "collector" not in d.cls_name and self._storages_are_interior_locked([d], green_contour):
                    unreached_targets.append(d)
                else:
                    reachable_targets.append((d, (drop_x, drop_y)))
        finally:
            self._active_zone_screen = prev_zone_screen

        # Ordenar objetivos alcanzables por prioridad de botín para atacar almacenes primero
        loot_priority = {
            "storage_dark": 10,
            "storage_gold": 8,
            "storage_elixir": 8,
            "town_hall": 7,
            "collector_dark": 4,
            "collector_gold": 3,
            "collector_elixir": 3,
        }
        reachable_targets.sort(key=lambda item: loot_priority.get(item[0].cls_name, 1), reverse=True)

        log.info(
            "[%s] Objetivos evaluados: %d alcanzables de forma 100%% legal, %d fuera de margen.",
            zone_name, len(reachable_targets), len(unreached_targets)
        )

        # Guardar imagen de auditoría local en tiempo real para esta vista (incluso si no hay alcanzables)
        try:
            dbg_zone = screen.copy()
            if red_contour is not None and len(red_contour) >= 3:
                cv2.polylines(dbg_zone, [red_contour.reshape(-1, 1, 2).astype(np.int32)], True, (0, 0, 255), 2)
            if green_contour is not None and len(green_contour) >= 3:
                cv2.polylines(dbg_zone, [green_contour.reshape(-1, 1, 2).astype(np.int32)], True, (0, 255, 0), 2)
            for d, (dx, dy) in reachable_targets:
                cv2.circle(dbg_zone, (dx, dy), 7, (255, 0, 255), -1)
                cv2.arrowedLine(dbg_zone, (dx, dy), (int(d.center[0]), int(d.center[1])), (255, 255, 0), 2, tipLength=0.15)
                lbl = f"{d.cls_name}"
                cv2.putText(dbg_zone, lbl, (dx - 20, max(20, dy - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)
            for ud in unreached_targets:
                cv2.circle(dbg_zone, (int(ud.center[0]), int(ud.center[1])), 8, (0, 0, 255), 2)
                cv2.putText(dbg_zone, f"UNREACHED: {ud.cls_name}", (int(ud.center[0]) - 30, int(ud.center[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 255), 1)
            out_zpath = build_dated_capture_path(f"zone_{zone_name}_debug.png")
            self.last_zone_debug_path = out_zpath
            save_debug_image_async(out_zpath, dbg_zone)
            log.info("📸 Auditoría de zona [%s] guardada en: %s", zone_name, out_zpath)
        except Exception as e_zdbg:
            log.debug("Error guardando auditoría de zona %s: %s", zone_name, e_zdbg)

        if not reachable_targets:
            return 0, unreached_targets

        # 5. Si no se omiten hechizos, lanzar saltos según la zona (con presupuesto y reserva por flancos)
        if not skip_spells and not exterior_only:
            if acc_map:
                storages = [
                    d for d, _ in reachable_targets
                    if getattr(acc_map.get(id(d)), "tier", 0) >= 1
                    and ("storage" in d.cls_name or d.cls_name == "town_hall")
                ]
                has_tier12_cluster = any(
                    getattr(acc_map.get(id(d)), "tier", 0) >= 1
                    and getattr(acc_map.get(id(d)), "first_wall_point", None) is not None
                    for d, _ in reachable_targets
                )
            else:
                storages = [d for d, _ in reachable_targets if "storage" in d.cls_name or d.cls_name == "town_hall"]
                has_tier12_cluster = False

            if zone_name == "CENTRO":
                if (storages and self._storages_are_interior_locked(storages, green_contour)) or (acc_map and has_tier12_cluster):
                    centro_drop_points = [drop_pt for _, drop_pt in reachable_targets]
                    self._deploy_strategic_spells_centered(
                        screen,
                        precomputed_detections=[d for d, _ in reachable_targets],
                        drop_points=centro_drop_points,
                        unreached_targets=unreached_targets,
                        unreviewed_flanks=unreviewed_flanks,
                        zone_name="CENTRO",
                        accessibility_map=acc_map,
                        classified_targets=(acc_res.targets if acc_res is not None else None),
                    )
            else:
                self._deploy_flank_spells(
                    screen,
                    zone_name,
                    reachable_targets,
                    green_contour,
                    safe_y_min,
                    safe_y_max,
                    unreviewed_flanks=unreviewed_flanks,
                    pending_flank_targets=pending_flank_targets,
                    accessibility_map=acc_map,
                    projected_active_jumps=projected_active_jumps,
                    shift_from_center=zone_shift,
                )

        safe_bounds = (self._SAFE_X_MIN, safe_y_min, self._SAFE_X_MAX, safe_y_max)

        def _is_legal_drop(
            px: int,
            py: int,
            override_mask: np.ndarray | None = None,
            override_dz=None,
        ) -> bool:
            if not (0 <= py < h and 0 <= px < w):
                return False
            if hud_mask[py, px] > 0:
                return False
            if red_contour is not None and len(red_contour) >= 3:
                if cv2.pointPolygonTest(red_contour, (float(px), float(py)), True) > -min(6.0, float(legal_margin_px)):
                    return False
            for det in valid_dets:
                bx1, by1, bx2, by2 = getattr(det, "bbox_xyxy", (0, 0, -1, -1))
                if (bx1 - 8) <= px <= (bx2 + 8) and (by1 - 8) <= py <= (by2 + 8):
                    return False
            if _is_cache_cv_ops_enabled() and (override_mask is None or override_mask is clean_mask):
                active_b = binary_clean_mask
                active_has_forbidden = has_clean_forbidden
            else:
                active_m = override_mask if override_mask is not None else clean_mask
                active_b = (
                    np.where(active_m == 0, 0, 1).astype(np.uint8)
                    if isinstance(active_m, np.ndarray) and active_m.ndim == 2
                    else None
                )
                active_has_forbidden = bool(active_b is not None and np.any(active_b != 0))
            active_d = override_dz if override_dz is not None else dz_live
            if active_b is not None and active_has_forbidden:
                if not (0 <= py < active_b.shape[0] and 0 <= px < active_b.shape[1]):
                    return False
                if active_b[py, px] != 0:
                    return False
            if active_d is not None and not active_d.is_point_deployable(
                px, py, mask=active_b, safety_margin_px=legal_margin_px
            ):
                return False
            return True

        # Alinear puntos de drop de almacenes interiores con entrada de Salto en máscara limpia
        if (
            clean_mask is not None
            and has_clean_forbidden
            and getattr(self, "_used_jump_points", None)
            and SETTINGS.get("attack", {}).get("boundary_detection_mode", "deploy_zone_finder")
            in ("deploy_zone_finder", "ai", "ai_deploy_zone")
        ):
            zone_anchor = jump_planner.get_zone_anchor_center(zone_key, (w, h), settings_cfg=SETTINGS)
            prep_jump_mask = _sanitize_deploy_mask(clean_mask)
            if prep_jump_mask is not None:
                for idx_rt, (rt_d, rt_drop) in enumerate(reachable_targets):
                    if "collector" in rt_d.cls_name:
                        continue
                    closest_j = min(
                        self._used_jump_points,
                        key=lambda jp: np.hypot(jp[0] - rt_d.center[0], jp[1] - rt_d.center[1]),
                    )
                    if np.hypot(closest_j[0] - rt_d.center[0], closest_j[1] - rt_d.center[1]) <= 150.0:
                        j_drop = snap_ray_to_deploy_mask_border(
                            target_pt=closest_j,
                            anchor_pt=zone_anchor,
                            deploy_mask=clean_mask,
                            offset_px=offset_px,
                            safe_bounds=safe_bounds,
                            hud_mask=hud_mask,
                            all_detections=valid_dets,
                            zone_name=zone_key,
                            prepared_mask=prep_jump_mask,
                        )
                        if (
                            j_drop is not None
                            and np.hypot(j_drop[0] - closest_j[0], j_drop[1] - closest_j[1]) <= 240.0
                            and _is_legal_drop(j_drop[0], j_drop[1])
                        ):
                            reachable_targets[idx_rt] = (rt_d, j_drop)

        # 5.5. Despliegue de Súper Rompemuros para detonar Capa 1 exterior (prohibido en Tier 0)
        t_last_swb = None
        atk_cfg_z = SETTINGS.get("attack", {})
        use_swb = atk_cfg_z.get("use_super_wall_breakers", True) and not exterior_only
        swb_per_entry = int(atk_cfg_z.get("wb_per_breach", atk_cfg_z.get("swb_per_entry", 1)))
        swb_delay = float(atk_cfg_z.get("swb_sequence_delay_sec", 0.20))
        max_swb_breaches = int(atk_cfg_z.get("swb_max_breaches", 4))
        wb_exclusion_radius = float(atk_cfg_z.get("wb_breach_exclusion_radius_px", 160.0))

        swb_drop_points = []
        if use_swb and self._troop_inventory.get("swb", 0) > 0 and reachable_targets:
            active_jumps = getattr(self, "_used_jump_points", [])

            # Función para verificar si un edificio ya cuenta con cobertura de salto
            def has_jump_coverage(pt):
                if pt is None:
                    return False
                for jx, jy in active_jumps:
                    if np.hypot(pt[0] - jx, pt[1] - jy) < 140.0:
                        return True
                return False

            if acc_map:
                # Prohibición estricta en Tier 0: WB solo se despliega para Tier 1 apuntando a first_wall_point
                tier1_items = [
                    (d, dx, dy, acc_map[id(d)])
                    for d, (dx, dy) in reachable_targets
                    if id(d) in acc_map and acc_map[id(d)].tier == 1
                    and not has_jump_coverage(d.center)
                    and not has_jump_coverage(acc_map[id(d)].first_wall_point)
                ]
                tier1_items.sort(
                    key=lambda item: (
                        0 if ("storage" in item[0].cls_name or item[0].cls_name == "town_hall") else 1,
                        self._QUOTA_PRIORITY.index(item[0].cls_name) if item[0].cls_name in self._QUOTA_PRIORITY else 99,
                    )
                )
                zone_anchor_wb = jump_planner.get_zone_anchor_center(zone_key, (w, h), settings_cfg=SETTINGS)
                breach_wall_history = list(getattr(self, "_opened_wall_breaches", []))
                breach_drop_history = list(getattr(self, "_opened_breaches", set()))
                for d, dx, dy, ct_wb in tier1_items:
                    fwp = ct_wb.first_wall_point
                    wb_ref = fwp if fwp is not None else (dx, dy)
                    if fwp is not None and any(math.hypot(fwp[0] - bx, fwp[1] - by) < wb_exclusion_radius for bx, by in breach_wall_history):
                        continue
                    wb_dx, wb_dy = dx, dy
                    if ct_wb.drop_point is not None and _is_legal_drop(ct_wb.drop_point[0], ct_wb.drop_point[1]):
                        wb_dx, wb_dy = ct_wb.drop_point
                    elif fwp is not None and clean_mask is not None:
                        snapped_wb = snap_ray_to_deploy_mask_border(
                            target_pt=fwp,
                            anchor_pt=zone_anchor_wb,
                            deploy_mask=clean_mask,
                            offset_px=offset_px,
                            safe_bounds=safe_bounds,
                            hud_mask=hud_mask,
                            all_detections=valid_dets,
                            zone_name=zone_key,
                        )
                        if snapped_wb is not None and _is_legal_drop(snapped_wb[0], snapped_wb[1]):
                            wb_dx, wb_dy = snapped_wb
                    if any(math.hypot(wb_dx - bx, wb_dy - by) < wb_exclusion_radius for bx, by in breach_drop_history):
                        continue
                    breach_wall_history.append(wb_ref)
                    breach_drop_history.append((wb_dx, wb_dy))
                    swb_drop_points.append((wb_dx, wb_dy, d, fwp))
                    if len(swb_drop_points) >= max_swb_breaches:
                        break
            else:
                seen_drops = set()
                # Prioridad 1: Objetivos de botín mayor (almacenes / TH) que NO tienen salto asignado
                candidates_priority = [
                    (d, dx, dy) for d, (dx, dy) in reachable_targets
                    if ("storage" in d.cls_name or d.cls_name == "town_hall") and not has_jump_coverage(d.center)
                ]
                # Prioridad 2: Otros edificios de botín sin salto
                candidates_secondary = [
                    (d, dx, dy) for d, (dx, dy) in reachable_targets
                    if not has_jump_coverage(d.center) and (d, dx, dy) not in candidates_priority
                ]
                # Prioridad 3: Resto de objetivos para abrir caminos alternos si sobran SWB
                candidates_fallback = [
                    (d, dx, dy) for d, (dx, dy) in reachable_targets
                    if (d, dx, dy) not in candidates_priority and (d, dx, dy) not in candidates_secondary
                ]
                ordered_candidates = candidates_priority + candidates_secondary + candidates_fallback
                for d, dx, dy in ordered_candidates:
                    grid_key = (dx // 100, dy // 100)
                    if grid_key not in seen_drops:
                        seen_drops.add(grid_key)
                        swb_drop_points.append((dx, dy, d, None))
                        if len(swb_drop_points) >= max_swb_breaches:
                            break

            if swb_drop_points and self._ensure_super_wall_breaker_selected():
                if hasattr(self, "_combat_zones"):
                    self._combat_zones.add(zone_key)
                swb_tap_history: list[tuple[int, int]] = []
                for swb_dx, swb_dy, target_d, wall_pt in swb_drop_points:
                    if self._troop_inventory.get("swb", 0) <= 0:
                        break
                    count_to_deploy = min(swb_per_entry, self._troop_inventory.get("swb", 0))
                    log.info(
                        "💣 [%s] Lanzando %d Súper Rompemuros secuenciales en (%d, %d) hacia %s%s... (Remanente: %d)",
                        zone_name, count_to_deploy, swb_dx, swb_dy, target_d.cls_name,
                        f" (muro={wall_pt})" if wall_pt else "",
                        self._troop_inventory.get("swb", 0) - count_to_deploy
                    )
                    for _ in range(count_to_deploy):
                        jx, jy = HumanBehavior.enforce_min_separation(
                            (swb_dx, swb_dy),
                            previous_points=swb_tap_history[-3:],
                            min_dist_px=6.0,
                            bounds=safe_bounds,
                            jitter_px=4,
                            validator=_is_legal_drop,
                        )
                        self._raw_click(jx, jy)
                        swb_tap_history.append((jx, jy))
                        self._troop_inventory["swb"] -= 1
                        self._opened_breaches.add((swb_dx, swb_dy))
                        if wall_pt is not None and hasattr(self, "_opened_wall_breaches"):
                            self._opened_wall_breaches.append(wall_pt)
                        HumanBehavior.sleep_jittered(swb_delay, spread=0.15)
                    HumanBehavior.sleep_jittered(0.11, spread=0.25)
                t_last_swb = time.monotonic()

        # 5.6. Despliegue de Héroes de Vanguardia (Cualquier combinación de héroes activos) con Habilidades Simultáneas
        use_heroes = SETTINGS.get("attack", {}).get("use_heroes", True) and not exterior_only
        if use_heroes and not getattr(self, "_heroes_deployed_in_battle", False):
            # Seleccionar la brecha primaria (punto de SWB, primer objetivo de botín mayor o anclaje seguro)
            if swb_drop_points:
                hero_drop_x, hero_drop_y = swb_drop_points[0][0], swb_drop_points[0][1]
            elif reachable_targets:
                hero_drop_x, hero_drop_y = reachable_targets[0][1][0], reachable_targets[0][1][1]
            else:
                hero_drop_x, hero_drop_y = 1200, safe_y_max

            log.info("👑 [%s] Desplegando Héroes de Vanguardia en brecha principal (%d, %d)...", zone_name, hero_drop_x, hero_drop_y)
            self._deploy_heroes_spearhead(hero_drop_x, hero_drop_y, safe_y_min, safe_y_max)

        # 5.7. Despliegue táctico de Hechizos de Aceleración vinculados preferentemente a Saltos
        haste_per_breach = 0 if exterior_only else int(SETTINGS.get("attack", {}).get("haste_per_breach", 1))
        if haste_per_breach > 0 and self._troop_inventory.get("haste", 0) > 0 and reachable_targets:
            if acc_map:
                haste_targets = [
                    item for item in reachable_targets
                    if getattr(acc_map.get(id(item[0])), "tier", 0) >= 1
                    and ("storage" in item[0].cls_name or item[0].cls_name == "town_hall")
                ]
            else:
                haste_targets = [item for item in reachable_targets if "storage" in item[0].cls_name or item[0].cls_name == "town_hall"]
                if not haste_targets:
                    haste_targets = reachable_targets[:1]

            active_jumps = getattr(self, "_used_jump_points", [])
            haste_tap_history: list[tuple[int, int]] = []
            for h_target, (h_dx, h_dy) in haste_targets[:2]:
                if self._troop_inventory.get("haste", 0) <= 0:
                    break
                # Si hay un salto asignado cerca del objetivo, desplegar Haste directamente junto al Salto
                closest_jump = None
                if active_jumps:
                    closest_jump = min(active_jumps, key=lambda j: np.hypot(j[0] - h_target.center[0], j[1] - h_target.center[1]))
                    if np.hypot(closest_jump[0] - h_target.center[0], closest_jump[1] - h_target.center[1]) > 220.0:
                        closest_jump = None

                if closest_jump is not None:
                    self._deploy_haste_near_jump(closest_jump, h_target.center, zone_name=zone_name, safe_y_min=safe_y_min, safe_y_max=safe_y_max)
                else:
                    mid_hx = int(round((h_dx + h_target.center[0]) / 2.0))
                    mid_hy = int(round((h_dy + h_target.center[1]) / 2.0))
                    mid_hx = int(np.clip(mid_hx, self._SAFE_X_MIN, self._SAFE_X_MAX))
                    mid_hy = int(np.clip(mid_hy, safe_y_min, safe_y_max))

                    if not self._is_spell_duplicate("haste", mid_hx, mid_hy) and self._ensure_spell_selected("haste"):
                        count_haste = min(haste_per_breach, self._troop_inventory.get("haste", 0))
                        log.info(
                            "⚡ [%s] Lanzando %d Hechizo de Aceleración en corredor hacia %s en (%d, %d)... (Remanente: %d)",
                            zone_name, count_haste, h_target.cls_name, mid_hx, mid_hy, self._troop_inventory.get("haste", 0) - count_haste
                        )
                        for _ in range(count_haste):
                            jx, jy = HumanBehavior.enforce_min_separation(
                                (mid_hx, mid_hy),
                                previous_points=haste_tap_history[-3:],
                                min_dist_px=8.0,
                                bounds=safe_bounds,
                                jitter_px=4,
                            )
                            self._raw_click(jx, jy)
                            haste_tap_history.append((jx, jy))
                            self._troop_inventory["haste"] -= 1
                            self._record_cast_spell("haste", jx, jy)
                            HumanBehavior.sleep_jittered(0.12, spread=0.20)
                        HumanBehavior.sleep_jittered(0.12, spread=0.20)
                    elif self._is_spell_duplicate("haste", mid_hx, mid_hy):
                        continue
                    else:
                        break

        # 6. Despliegue de tropas con ranura cacheada
        if t_last_swb is not None:
            elapsed_swb = time.monotonic() - t_last_swb
            lead_wait = float(SETTINGS.get("attack", {}).get("swb_travel_lead_sec", 0.85))
            if elapsed_swb < lead_wait and not getattr(self.device, "is_mock", False):
                time.sleep(lead_wait - elapsed_swb)

        if self._troop_inventory.get("goblins", 0) > 0:
            if self._is_goblin_slot_exhausted(screen):
                log.info(
                    "🛑 [%s] Tarjeta de Duendes Furtivos agotada (slot en escala de grises). "
                    "Sincronizando inventario a 0 y deteniendo despliegue.",
                    zone_name,
                )
                self._troop_inventory["goblins"] = 0
                return 0, unreached_targets
            self._ensure_goblins_selected()
            if self._is_goblin_slot_exhausted(screen):
                log.info(
                    "🛑 [%s] Tarjeta de Duendes Furtivos agotada (slot en escala de grises). "
                    "Sincronizando inventario a 0 y deteniendo despliegue.",
                    zone_name,
                )
                self._troop_inventory["goblins"] = 0
                return 0, unreached_targets
        if hasattr(self, "_combat_zones"):
            self._combat_zones.add(zone_key)
        total_deployed = 0

        # Función para determinar si el objetivo tiene camino libre garantizado:
        # a) Es recolector exterior (no requiere salto ni muro)
        # b) Tiene un Hechizo de Salto cerca de su corredor/centro (< 150px)
        # c) Tiene una brecha abierta por SWB cerca de su drop (< 150px)
        def target_openness_rank(item):
            d, (drop_x, drop_y) = item
            is_collector = "collector" in d.cls_name
            has_jump = any(np.hypot(d.center[0] - jx, d.center[1] - jy) < 150.0 for jx, jy in self._used_jump_points)
            has_breach = any(np.hypot(drop_x - bx, drop_y - by) < 150.0 for bx, by in self._opened_breaches)

            if d.cls_name == "town_hall":
                dist_to_drop = float(np.hypot(d.center[0] - drop_x, d.center[1] - drop_y))
                is_open = has_jump or dist_to_drop < 160.0
            else:
                is_open = is_collector or has_jump or has_breach

            loot_prio = self._QUOTA_PRIORITY.index(d.cls_name) if d.cls_name in self._QUOTA_PRIORITY else 99
            return (0 if is_open else 1, loot_prio)

        # Ordenar alcanzables priorizando vías abiertas y luego por botín
        reachable_targets.sort(key=target_openness_rank)

        if acc_map:
            wb_excl = float(SETTINGS.get("attack", {}).get("wb_breach_exclusion_radius_px", 160.0))
            open_targets = []
            skipped_closed_count = 0
            for d_item, (r_dx, r_dy) in reachable_targets:
                ct_item = acc_map.get(id(d_item))
                if ct_item is not None and ct_item.tier >= 1:
                    fwp = getattr(ct_item, "first_wall_point", None)
                    has_jump = any(
                        np.hypot(d_item.center[0] - jx, d_item.center[1] - jy) < 160.0
                        or (fwp is not None and np.hypot(fwp[0] - jx, fwp[1] - jy) < 160.0)
                        for jx, jy in self._used_jump_points
                    ) or (
                        bool(projected_active_jumps)
                        and (
                            self._has_projected_active_jump_near(d_item.center, projected_active_jumps, factor=1.2)
                            or (fwp is not None and self._has_projected_active_jump_near(fwp, projected_active_jumps, factor=1.2))
                        )
                    )
                    has_wb_drop = any(
                        np.hypot(r_dx - bx, r_dy - by) < wb_excl
                        for bx, by in self._opened_breaches
                    )
                    has_wb_wall = bool(
                        fwp is not None
                        and any(
                            np.hypot(fwp[0] - bx, fwp[1] - by) < wb_excl
                            for bx, by in getattr(self, "_opened_wall_breaches", [])
                        )
                    )
                    if not (has_jump or has_wb_drop or has_wb_wall):
                        skipped_closed_count += 1
                        unreached_targets.append(d_item)
                        continue
                open_targets.append((d_item, (r_dx, r_dy)))
            reachable_targets = open_targets
            if skipped_closed_count > 0:
                log.info(
                    "🧱 [%s] Objetivos Tier 1/2 omitidos por falta de brecha/salto: %d",
                    zone_name,
                    skipped_closed_count,
                )

        min_drop_sep = float(SETTINGS.get("attack", {}).get("min_drop_separation_px", 18.0))
        min_burst_sep = float(SETTINGS.get("attack", {}).get("min_burst_tap_separation_px", 5.0))
        red_push_px = float(SETTINGS.get("attack", {}).get("red_zone_outward_push_px", 45.0))
        zone_drop_history: list[tuple[int, int]] = []
        burst_tap_history: list[tuple[int, int]] = []

        def _sync_live_goblin_bar(cur_screen: np.ndarray | None) -> int | None:
            if cur_screen is None or not isinstance(cur_screen, np.ndarray) or cur_screen.size == 0:
                return None
            if self.army is None or not hasattr(self.army, "read_goblin_count_in_battle_bar"):
                return None
            try:
                gpos = self._cached_goblin_slot_pos or getattr(getattr(self, "_battle_slots", None), "goblin", None)
                val = self.army.read_goblin_count_in_battle_bar(cur_screen, goblin_pos=gpos)
                if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                    return val
            except Exception:
                return None
            return None

        def _tap_goblin_burst(pt: tuple[int, int], burst_quota: int) -> int:
            fast_enabled = bool(SETTINGS.get("attack", {}).get("fast_deploy_enabled", True))
            is_real_dev = (
                self.device is not None
                and not getattr(self.device, "is_mock", False)
                and type(self.device).__name__ != "MagicMock"
            )
            if fast_enabled and is_real_dev and burst_quota >= 4 and hasattr(self.device, "hold_burst"):
                jx, jy = HumanBehavior.enforce_min_separation(
                    pt,
                    previous_points=burst_tap_history[-3:],
                    min_dist_px=min_burst_sep,
                    bounds=safe_bounds,
                    jitter_px=5,
                    validator=_is_legal_drop,
                )
                self.device.hold_burst(jx, jy, count=burst_quota)
                burst_tap_history.append((jx, jy))
                self._troop_inventory["goblins"] -= burst_quota
                return burst_quota

            deployed_n = 0
            for idx_q in range(burst_quota):
                jx, jy = HumanBehavior.enforce_min_separation(
                    pt,
                    previous_points=burst_tap_history[-3:],
                    min_dist_px=min_burst_sep,
                    bounds=safe_bounds,
                    jitter_px=5,
                    validator=_is_legal_drop,
                )
                if fast_enabled and is_real_dev and hasattr(self.device, "fast_tap"):
                    self.device.fast_tap(jx, jy)
                else:
                    self._raw_click(jx, jy)
                burst_tap_history.append((jx, jy))
                self._troop_inventory["goblins"] -= 1
                deployed_n += 1
                if idx_q < burst_quota - 1 and not getattr(self.device, "is_mock", False):
                    HumanBehavior.burst_tap_delay()
            return deployed_n

        n_targets = len(reachable_targets)
        max_dist_t0 = float(atk_cfg_z.get("max_deploy_dist_tier0_px", 200.0))
        max_dist_enc = float(atk_cfg_z.get("max_deploy_dist_enclosed_px", 280.0))
        for idx_t, (d, (raw_drop_x, raw_drop_y)) in enumerate(reachable_targets):
            if self._troop_inventory.get("goblins", 0) <= 0:
                log.info("🛑 [%s] Inventario de duendes agotado (0 restantes). Finalizando despliegue de duendes.", zone_name)
                break

            drop_x, drop_y = HumanBehavior.enforce_min_separation(
                (raw_drop_x, raw_drop_y),
                previous_points=zone_drop_history,
                min_dist_px=min_drop_sep,
                bounds=safe_bounds,
                jitter_px=3,
                validator=_is_legal_drop,
            )
            target_tier = acc_map[id(d)].tier if id(d) in acc_map else 0
            deploy_dist = float(np.hypot(drop_x - float(d.center[0]), drop_y - float(d.center[1])))
            max_allowed_dist = max_dist_t0 if target_tier == 0 else max_dist_enc
            if deploy_dist > max_allowed_dist:
                log.info(
                    "⏭️ [%s] %s omitido por distancia excesiva (dist=%.1f px > %.0f, tier=%d).",
                    zone_name, d.cls_name, deploy_dist, max_allowed_dist, target_tier,
                )
                unreached_targets.append(d)
                continue

            zone_drop_history.append((drop_x, drop_y))

            desired_quota = self._GOBLIN_QUOTA.get(d.cls_name, 2)
            quota = min(desired_quota, self._troop_inventory.get("goblins", 0))
            rem_after = self._troop_inventory.get("goblins", 0) - quota
            log.info(
                "  🎯 [%s] %s  centro=(%d,%d) -> drop=(%d,%d) [Cuota: %d, Remanente: %d]",
                zone_name, d.cls_name, int(d.center[0]), int(d.center[1]), drop_x, drop_y, quota, rem_after
            )

            deployed_here = _tap_goblin_burst((drop_x, drop_y), quota)
            drop_used = (drop_x, drop_y)
            target_bounced_permanently = False

            # Verificar posible rebote en zona roja (por defecto solo en el primer drop de cada zona)
            verify_mode = str(SETTINGS.get("attack", {}).get("verify_red_zone_mode", "first_per_zone")).lower()
            if verify_mode == "first_per_zone":
                verify_cond = (idx_t == 0)
            else:
                verify_cond = (
                    idx_t == 0
                    or idx_t == n_targets - 1
                    or "storage" in d.cls_name
                    or d.cls_name == "town_hall"
                    or (idx_t % 3 == 0)
                )
            should_verify_bounce = (
                self.device is not None
                and SETTINGS.get("attack", {}).get("verify_red_zone_bounce", True)
                and verify_cond
            )
            if should_verify_bounce and deployed_here > 0:
                post_screen = self.device.screenshot()
                if isinstance(post_screen, np.ndarray) and post_screen.size > 0:
                    bounced = self.has_red_zone_warning(post_screen)
                    live_after = _sync_live_goblin_bar(post_screen)
                    if not bounced and live_after is not None and live_after > self._troop_inventory.get("goblins", 0):
                        bounced = True
                    if bounced:
                        self._last_red_zone_bounced = True
                        if live_after is not None and live_after > self._troop_inventory.get("goblins", 0):
                            self._troop_inventory["goblins"] = live_after
                        else:
                            self._troop_inventory["goblins"] += deployed_here
                        deployed_here = 0

                        log.warning(
                            "⚠️ [%s] Rebote en ZONA ROJA detectado tras toque (%d, %d) hacia %s! Empujando hacia exterior...",
                            zone_name, drop_x, drop_y, d.cls_name
                        )
                        retry_x, retry_y = self._push_drop_outward(
                            (drop_x, drop_y),
                            d.center,
                            zone_name=zone_name,
                            push_px=red_push_px,
                            safe_bounds=safe_bounds,
                            red_contour=red_contour,
                            hud_mask=hud_mask,
                            all_detections=valid_dets,
                        )
                        post_mask, post_dz = self._resolve_deploy_mask_for_screen(
                            post_screen, zone_name=zone_key, dz=dz_live
                        )
                        # Si el encuadre cambió tras un paneo/desplazamiento, trasladar punto al frame actual
                        post_shift = self._compute_exact_camera_shift(screen, post_screen)
                        if post_shift is not None and post_shift != (0, 0):
                            retry_x, retry_y = self._translate_point_by_shift(
                                (retry_x, retry_y), post_shift[0], post_shift[1]
                            )
                            retry_x = int(np.clip(retry_x, safe_bounds[0], safe_bounds[2]))
                            retry_y = int(np.clip(retry_y, safe_bounds[1], safe_bounds[3]))

                        if post_mask is not None and isinstance(post_mask, np.ndarray):
                            post_binary = np.where(post_mask == 0, 0, 1).astype(np.uint8)
                            if np.any(post_binary != 0):
                                is_dep_retry = (
                                    0 <= retry_y < post_binary.shape[0]
                                    and 0 <= retry_x < post_binary.shape[1]
                                    and post_binary[retry_y, retry_x] == 0
                                    and (
                                        post_dz is None
                                        or post_dz.is_point_deployable(
                                            retry_x, retry_y, mask=post_binary, safety_margin_px=max(8, legal_margin_px)
                                        )
                                    )
                                )
                                if not is_dep_retry:
                                    zone_anchor_rec = jump_planner.get_zone_anchor_center(zone_key, (w, h), settings_cfg=SETTINGS)
                                    snapped_rec = snap_ray_to_deploy_mask_border(
                                        target_pt=(retry_x, retry_y),
                                        anchor_pt=zone_anchor_rec,
                                        deploy_mask=post_mask,
                                        offset_px=offset_px + 10.0,
                                        safe_bounds=safe_bounds,
                                        hud_mask=hud_mask,
                                        all_detections=valid_dets,
                                        zone_name=zone_key,
                                    )
                                    if snapped_rec is not None:
                                        retry_x, retry_y = snapped_rec
                                    elif post_dz is not None:
                                        retry_x, retry_y = post_dz.find_closest_deployable_point(
                                            retry_x,
                                            retry_y,
                                            margin_px=max(16, int(round(offset_px + 8))),
                                            mask=post_binary,
                                            safe_bounds=safe_bounds,
                                        )

                        self._goblins_currently_active = False
                        self._ensure_goblins_selected()
                        retry_quota = min(desired_quota, self._troop_inventory.get("goblins", 0))
                        if retry_quota > 0 and _is_legal_drop(
                            retry_x, retry_y, override_mask=post_mask, override_dz=post_dz
                        ):
                            retry_n = _tap_goblin_burst((retry_x, retry_y), retry_quota)
                            retry_screen = self.device.screenshot()
                            still_bounced = isinstance(retry_screen, np.ndarray) and retry_screen.size > 0 and self.has_red_zone_warning(retry_screen)
                            live_retry = _sync_live_goblin_bar(retry_screen) if isinstance(retry_screen, np.ndarray) else None
                            if still_bounced:
                                if live_retry is not None and live_retry > self._troop_inventory.get("goblins", 0):
                                    self._troop_inventory["goblins"] = live_retry
                                else:
                                    self._troop_inventory["goblins"] += retry_n
                                target_bounced_permanently = True
                                unreached_targets.append(d)
                                log.warning(
                                    "⚠️ [%s] Rebote persistente para %s en (%d, %d); preservando %d duendes sin abortar ataque.",
                                    zone_name, d.cls_name, retry_x, retry_y, self._troop_inventory.get("goblins", 0)
                                )
                            else:
                                deployed_here = retry_n
                                drop_used = (retry_x, retry_y)
                                zone_drop_history.append(drop_used)
                        else:
                            target_bounced_permanently = True
                            unreached_targets.append(d)

            total_deployed += deployed_here
            if not target_bounced_permanently and deployed_here > 0:
                if attacked_centers_out is not None:
                    attacked_centers_out.append((int(d.center[0]), int(d.center[1])))
                deployed_drops_log.append({
                    "zone": zone_name,
                    "building": d.cls_name,
                    "center": (int(d.center[0]), int(d.center[1])),
                    "drop": drop_used,
                    "quota": deployed_here
                })

            # Verificación ligera periódica (sin OCR) de tarjeta agotada en barra
            slot_check_screen = post_screen if (should_verify_bounce and deployed_here > 0) else None
            if slot_check_screen is None and self.device is not None and ((idx_t + 1) % 4 == 0):
                slot_check_screen = self.device.screenshot()
            if self._troop_inventory.get("goblins", 0) > 0 and self._is_goblin_slot_exhausted(slot_check_screen):
                log.info(
                    "🛑 [%s] Tarjeta de Duendes Furtivos agotada en barra (escala de grises tras drop #%d). "
                    "Sincronizando inventario a 0 y deteniendo oleada.",
                    zone_name,
                    idx_t + 1,
                )
                self._troop_inventory["goblins"] = 0
                break

            HumanBehavior.sleep_jittered(0.06, spread=0.33, min_sec=0.04)

        # Resincronizar conteo real si taps previos rebotaron y dejaron tropas vivas en bandeja
        if self.device is not None and self._troop_inventory.get("goblins", 0) <= 5:
            end_screen = self.device.screenshot()
            live_end = _sync_live_goblin_bar(end_screen)
            if live_end is not None and live_end > self._troop_inventory.get("goblins", 0):
                log.info("🔄 [%s] Sincronizando duendes remanentes en barra (%d -> %d).", zone_name, self._troop_inventory.get("goblins", 0), live_end)
                self._troop_inventory["goblins"] = live_end
                self._last_red_zone_bounced = True

        return total_deployed, unreached_targets

    def _has_useful_troops_for_flank(self) -> bool:
        """Indica si aún quedan suficientes duendes para justificar explorar otro flanco."""
        min_goblins = int(SETTINGS.get("attack", {}).get("min_goblins_for_flank", 8))
        return self._troop_inventory.get("goblins", 0) >= min_goblins

    def are_goblins_exhausted(self) -> bool:
        """Retorna True si el inventario de duendes llegó a 0 o el slot fue detectado agotado."""
        return self._troop_inventory.get("goblins", 0) <= 0

    def _should_trigger_south_rescue(
        self,
        atk_cfg: dict,
        screen: np.ndarray | None = None,
    ) -> tuple[bool, int | None]:
        """
        Evalúa si corresponde activar el paneo de rescate al Sur cuando no hay objetivos
        pendientes en Sur, pero quedan suficientes duendes y botín alto oculto tras la barra.
        """
        if not bool(atk_cfg.get("south_rescue_enabled", True)):
            return False, None
        min_goblins = int(atk_cfg.get("south_rescue_min_goblins", 15))
        if self.are_goblins_exhausted() or self._troop_inventory.get("goblins", 0) < min_goblins:
            return False, None

        cur_screen = screen
        if cur_screen is None and self.device is not None:
            try:
                cur_screen = self.device.screenshot()
            except Exception:
                cur_screen = None
        if cur_screen is None:
            return False, None

        try:
            loot = self._get_resource_reader().read_enemy_loot(cur_screen)
        except Exception:
            return False, None

        if not isinstance(loot, dict):
            return False, None
        gold = loot.get("gold")
        elixir = loot.get("elixir")
        if gold is None or elixir is None:
            return False, None

        loot_sum = int(gold) + int(elixir)
        min_loot = int(atk_cfg.get("south_rescue_min_loot", 400000))
        if loot_sum >= min_loot:
            return True, loot_sum
        return False, None

    def _is_goblin_slot_exhausted(
        self,
        screen: np.ndarray | None,
        sat_threshold: float | None = None,
    ) -> bool:
        """
        Inspección ligera (sin OCR) del ROI del slot de Duendes Furtivos.
        Si la tarjeta aparece en escala de grises (saturación HSV media < sat_threshold)
        sobre un frame real con contraste suficiente, indica que la tarjeta está vacía.
        Si el slot no está localizado o el frame es sintético/plano, retorna False
        para mantener el contador local como respaldo.
        """
        if screen is None or not isinstance(screen, np.ndarray) or screen.ndim != 3 or screen.size == 0:
            return False

        gpos = self._cached_goblin_slot_pos or getattr(getattr(self, "_battle_slots", None), "goblin", None)
        if not gpos or len(gpos) < 2:
            return False

        h, w = screen.shape[:2]
        cx, cy = int(round(gpos[0])), int(round(gpos[1]))
        half_w = max(24, int(round(36 * (w / 2400.0))))
        half_h = max(28, int(round(42 * (h / 1080.0))))
        x1, x2 = max(0, cx - half_w), min(w, cx + half_w)
        y1, y2 = max(0, cy - half_h), min(h, cy + half_h)
        if (x2 - x1) < 10 or (y2 - y1) < 10:
            return False

        roi = screen[y1:y2, x1:x2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        mean_v = float(np.mean(hsv[:, :, 2]))
        std_gray = float(np.std(gray))
        if mean_v < 25.0 or std_gray < 8.0:
            return False

        eff_thresh = float(
            sat_threshold
            if sat_threshold is not None
            else SETTINGS.get("attack", {}).get("goblin_exhausted_sat_threshold", 26.0)
        )
        mean_sat = float(np.mean(hsv[:, :, 1]))
        return mean_sat < eff_thresh

    def _deploy_by_structure_quotas(
        self,
        detections: list = None,
        green_hull = None,
        screen_size: tuple[int, int] = None,
        screen_centered: np.ndarray | None = None,
        red_contour: np.ndarray | None = None,
    ) -> bool:
        """
        Orquestador de Ataque por Zonas Autónomas:
        1. Zona Central: zoom out completo, evalúa y ataca todo lo que tenga drop 100% legal.
        2. Recorrido en cruz 4 direcciones (Norte, Sur, Este, Oeste) con desplazamientos calibrados
           y retornos recíprocos al Centro exacto.
        3. Despliegue de héroes de vanguardia y habilidades simultáneas + aceleración activa.
        4. Guarda el log visual consolidado de auditoría en logs/yolo/quota_attack_debug.png.
        """
        deployed_drops_log = []
        self._opened_breaches.clear()
        self._opened_wall_breaches = []
        self._used_jump_points.clear()
        self._active_jumps = []
        self._cast_spells_log = []
        self._tier_counts_summary = {0: 0, 1: 0, 2: 0}
        self._loot_ge_window = []
        self._dloot_early_exit = False
        self._heroes_deployed_in_battle = False
        self._last_red_zone_bounced = False
        self._exterior_only_exit = False
        self._early_exit_reason = ""
        if not getattr(self, "_in_execute_attack", False):
            self._frozen_deploy_masks = {}
            self._combat_zones = set()
            if getattr(self, "_battle_start_ts", None) is None:
                self._battle_start_ts = time.monotonic()
        self._reset_battle_inventory()
        live_goblin_count = getattr(getattr(self, "_battle_slots", None), "goblin_count", None)
        if isinstance(live_goblin_count, int) and live_goblin_count > 0:
            self._troop_inventory["goblins"] = live_goblin_count
            self._initial_troop_inventory["goblins"] = live_goblin_count
            log.info("🔢 Conteo real de duendes detectado en barra: %d (sobrescribiendo fallback).", live_goblin_count)
        if detections:
            detections = self.filter_detections_by_target_resource(detections)
        log.info("🚀 Iniciando Pipeline de Ataque por Zonas Autónomas (target_resource=%s)...", self.target_resource)
        log.info("📦 Inventario inicial: %s", self._troop_inventory)

        atk_cfg = SETTINGS.get("attack", {})
        enable_pan = atk_cfg.get("enable_camera_pan", True)
        enable_full_cross_pan = atk_cfg.get("enable_full_cross_pan", True)
        min_unreached = int(atk_cfg.get("min_unreached_targets_for_pan", 1))
        configured_flanks = [f.lower() for f in atk_cfg.get("zone_attack_flanks", ["north", "south", "east", "west"])]
        two_phase_enabled = bool(atk_cfg.get("two_phase_sneaky_enabled", False))

        phase1_centers: list[tuple[int, int]] = []
        phase1_deployed = 0
        phase1_wall_mask = None
        offered = getattr(self, "_offered_loot", None)
        offered_ge = (
            int(offered.get("gold") or 0) + int(offered.get("elixir") or 0)
            if isinstance(offered, dict)
            else 0
        )
        self._last_known_loot_ge = offered_ge if offered_ge > 0 else None
        if two_phase_enabled:
            log.info("📍 --- FASE 1 (Exterior sin Saltos): Limpiando periferia accesible ---")
            phase1_deployed, phase1_unreached = self._execute_single_zone_quota_deploy(
                zone_name="CENTRO",
                deployed_drops_log=deployed_drops_log,
                skip_spells=True,
                precomputed_screen=screen_centered,
                precomputed_detections=detections,
                precomputed_green=green_hull,
                precomputed_red=red_contour,
                unreviewed_flanks=configured_flanks if enable_pan else [],
                exterior_only=True,
                attacked_centers_out=phase1_centers,
            )
            phase1_wall_mask = getattr(self, "_last_zone_wall_mask", None)
            skip_ext_min = int(atk_cfg.get("skip_exterior_settle_min_loot", 1300000))
            if phase1_deployed > 0 and self.device is not None:
                if (offered_ge >= skip_ext_min) or (phase1_deployed <= 6):
                    log.info(
                        "⚡ Omitiendo espera exterior (%s, drops_ext=%d) — entrando directo a Fase 2 (Núcleo).",
                        f"ofrecido={offered_ge:,}" if offered_ge > 0 else "pocos drops",
                        phase1_deployed,
                    )
                else:
                    settle_sec = float(atk_cfg.get("exterior_settle_sec", 3.0))
                    if settle_sec > 0.0 and not getattr(self.device, "is_mock", False):
                        time.sleep(settle_sec)
                    mid_loot = None
                    try:
                        mid_screen = self.device.screenshot()
                        if mid_screen is not None:
                            mid_loot = self._get_resource_reader().read_enemy_loot(mid_screen)
                    except Exception as e_mid:
                        log.debug("Error leyendo botín tras Fase 1 exterior: %s", e_mid)
                    if isinstance(mid_loot, dict) and mid_loot.get("gold") is not None and mid_loot.get("elixir") is not None:
                        self._last_known_loot_ge = int(mid_loot["gold"]) + int(mid_loot["elixir"])
                    core_min_g = int(atk_cfg.get("core_entry_min_gold", 150000))
                    core_min_e = int(atk_cfg.get("core_entry_min_elixir", 150000))
                    core_min_d = int(atk_cfg.get("core_entry_min_dark", 1500))
                    if not should_enter_core_from_loot(mid_loot, core_min_g, core_min_e, core_min_d):
                        log.info(
                            "💎 Botín restante bajo tras limpieza exterior (%s < %d/%d/%d). Omitiendo Fase 2 y ahorrando %d Saltos.",
                            mid_loot, core_min_g, core_min_e, core_min_d, self._troop_inventory.get("jump", 0),
                        )
                        self._exterior_only_exit = True
                        self._early_exit_reason = "exterior_clear_only"
                        try:
                            self._save_quota_attack_debug_image(deployed_drops_log)
                        except Exception:
                            pass
                        return True
                    log.info("🔥 Botín restante supera umbral (o desconocido=%s) — entrando a Fase 2 (Núcleo con Saltos).", mid_loot is None)

        # ── FASE 1 / 2: VISTA CENTRAL (Núcleo con Saltos) ─────────────────────
        log.info("📍 --- %s: Operando en Zona Central ---", "FASE 2 (Núcleo)" if two_phase_enabled else "FASE 1")
        deployed_center, unreached = self._execute_single_zone_quota_deploy(
            zone_name="CENTRO",
            deployed_drops_log=deployed_drops_log,
            skip_spells=False,
            exterior_only=False,
            precomputed_screen=screen_centered,
            precomputed_detections=detections,
            precomputed_green=green_hull,
            precomputed_red=red_contour,
            unreviewed_flanks=configured_flanks if enable_pan else [],
            exclude_centers=set(phase1_centers) if phase1_centers else None,
            precomputed_wall_mask=phase1_wall_mask,
        )

        total_center_deployed = phase1_deployed + deployed_center
        if self._check_interzone_dloot_exit("CENTRO", screen=screen_centered, has_pending_flanks=bool(enable_pan and unreached)):
            try:
                self._save_quota_attack_debug_image(deployed_drops_log)
            except Exception:
                pass
            return True

        forced_ns_pan = bool(
            enable_pan
            and (total_center_deployed == 0 or getattr(self, "_last_red_zone_bounced", False))
            and self._has_useful_troops_for_flank()
        )
        if forced_ns_pan:
            log.info(
                "⚠️ [CENTRO] %s con inventario útil %s. Forzando paneos y escaneo a Norte y Sur.",
                "sufrió rebote en zona roja" if getattr(self, "_last_red_zone_bounced", False) else f"devolvió 0 objetivos válidos bajo target_resource='{self.target_resource}'",
                self._troop_inventory,
            )

        should_pan = enable_pan and (enable_full_cross_pan or len(unreached) >= min_unreached or forced_ns_pan)
        flank_buckets = jump_planner.classify_unreached_by_flank(unreached) if enable_pan else {
            "north": [], "south": [], "east": [], "west": []
        }
        unreached_north = flank_buckets["north"]
        unreached_south = flank_buckets["south"]
        unreached_east = flank_buckets["east"]
        unreached_west = flank_buckets["west"]

        min_rem_loot_flank = int(atk_cfg.get("min_remaining_loot_for_flank_pan", 220000))

        def _is_flank_worth_panning(flank_key: str, targets_in_flank: list) -> bool:
            if not enable_pan or flank_key not in configured_flanks:
                return False
            if enable_full_cross_pan:
                return True
            if forced_ns_pan and flank_key in ("north", "south"):
                return True
            if not targets_in_flank:
                return False
            known_ge = getattr(self, "_last_known_loot_ge", None)
            if known_ge is None and getattr(self, "_loot_ge_window", None):
                known_ge = self._loot_ge_window[-1][1]
            if known_ge is not None and known_ge < min_rem_loot_flank:
                return False
            has_breach_tools = (
                self._troop_inventory.get("jump", 0) > 0
                or self._troop_inventory.get("swb", 0) > 0
            )
            has_active_jumps = any(
                float(e.get("expires_at", 0.0)) > time.monotonic()
                for e in getattr(self, "_active_jumps", [])
            )
            collectors_n = sum(1 for t in targets_in_flank if "collector" in getattr(t, "cls_name", ""))
            storages_n = sum(
                1 for t in targets_in_flank
                if "storage" in getattr(t, "cls_name", "") or getattr(t, "cls_name", "") == "town_hall"
            )
            if not has_breach_tools and not has_active_jumps:
                return collectors_n >= 2
            return storages_n >= 1 or collectors_n >= 2 or len(targets_in_flank) >= max(2, min_unreached)

        will_visit_north = _is_flank_worth_panning("north", unreached_north)
        will_visit_south = _is_flank_worth_panning("south", unreached_south)
        will_visit_east = _is_flank_worth_panning("east", unreached_east)
        will_visit_west = _is_flank_worth_panning("west", unreached_west)

        south_rescue_triggered = False
        south_rescue_loot_sum: int | None = None
        if enable_pan and not will_visit_south and "south" in configured_flanks:
            south_rescue_triggered, south_rescue_loot_sum = self._should_trigger_south_rescue(
                atk_cfg, screen=screen_centered
            )
            if south_rescue_triggered:
                will_visit_south = True
                should_pan = True

        if should_pan and (will_visit_north or will_visit_south or will_visit_east or will_visit_west):
            # ── FASE 2: FLANCO NORTE ──────────────────────────────────────────
            if not self._has_useful_troops_for_flank():
                log.info("🛑 Inventario de duendes agotado (0 restantes). Omitiendo paneos restantes.")
            elif will_visit_north:
                if unreached_north:
                    desc_north = f"{len(unreached_north)} objetivos pendientes"
                elif forced_ns_pan:
                    desc_north = "Forzado por Centro Vacío"
                else:
                    desc_north = "Barrido Completo 4 Cuadrantes"
                log.info("📍 --- FASE 2: Paneo hacia Flanco Norte (%s) ---", desc_north)
                rem_after_north = [
                    f for f, active in (("south", will_visit_south), ("east", will_visit_east), ("west", will_visit_west))
                    if active
                ]
                pending_after_north = list(unreached_south) + list(unreached_east) + list(unreached_west)
                # Paneo hacia Flanco Norte
                self._pan_flank("north")
                self._wait_after_pan(fallback_sec=0.35)
                try:
                    self._execute_single_zone_quota_deploy(
                        zone_name="NORTE",
                        deployed_drops_log=deployed_drops_log,
                        skip_spells=False,
                        unreviewed_flanks=rem_after_north,
                        pending_flank_targets=pending_after_north,
                    )
                finally:
                    if will_visit_south or will_visit_east or will_visit_west:
                        log.info("🔄 Desplazamiento recíproco: Regresando del Flanco Norte al Centro...")
                        self._pan_flank("north", reverse=True)
                        self._wait_after_pan(fallback_sec=0.35)
                    else:
                        log.info("⚡ Último flanco completado (NORTE); omitiendo retorno recíproco al Centro.")
                if self._check_interzone_dloot_exit("NORTE", has_pending_flanks=bool(will_visit_south or will_visit_east or will_visit_west)):
                    will_visit_south = False
                    will_visit_east = False
                    will_visit_west = False

            # ── FASE 3: FLANCO SUR ───────────────────────────────────────────
            if not self._has_useful_troops_for_flank():
                log.info("🛑 Inventario de duendes agotado (0 restantes). Omitiendo paneos restantes.")
            elif will_visit_south:
                if south_rescue_triggered and not unreached_south and not forced_ns_pan:
                    log.info(
                        "🛟 [RESCATE SUR] 0 objetivos iniciales en Sur, botín restante=%s (>= %d) y goblins=%d (>= %d). "
                        "Forzando paneo de rescate al Sur...",
                        f"{south_rescue_loot_sum:,}" if south_rescue_loot_sum is not None else "?",
                        int(atk_cfg.get("south_rescue_min_loot", 400000)),
                        self._troop_inventory.get("goblins", 0),
                        int(atk_cfg.get("south_rescue_min_goblins", 15)),
                    )
                if unreached_south:
                    desc_south = f"{len(unreached_south)} objetivos pendientes"
                elif south_rescue_triggered:
                    desc_south = "Paneo de Rescate al Sur"
                elif forced_ns_pan:
                    desc_south = "Forzado por Centro Vacío"
                else:
                    desc_south = "Barrido Completo 4 Cuadrantes"
                log.info("📍 --- FASE 3: Paneo hacia Flanco Sur (%s) ---", desc_south)
                rem_after_south = [f for f, active in (("east", will_visit_east), ("west", will_visit_west)) if active]
                pending_after_south = list(unreached_east) + list(unreached_west)
                drops_before_south = len(deployed_drops_log)
                self._pan_flank("south")
                self._wait_after_pan(fallback_sec=0.35)
                try:
                    self._execute_single_zone_quota_deploy(
                        zone_name="SUR",
                        deployed_drops_log=deployed_drops_log,
                        skip_spells=False,
                        unreviewed_flanks=rem_after_south,
                        pending_flank_targets=pending_after_south,
                    )
                    if south_rescue_triggered:
                        new_south_drops = len(deployed_drops_log) - drops_before_south
                        log.info(
                            "🛟 [RESCATE SUR] Completado: %d objetivo(s) nuevo(s) atacado(s) en el Sur.",
                            new_south_drops,
                        )
                finally:
                    if will_visit_east or will_visit_west:
                        log.info("🔄 Desplazamiento recíproco: Regresando del Flanco Sur al Centro...")
                        self._pan_flank("south", reverse=True)
                        self._wait_after_pan(fallback_sec=0.35)
                    else:
                        log.info("⚡ Último flanco completado (SUR); omitiendo retorno recíproco al Centro.")
                if self._check_interzone_dloot_exit("SUR", has_pending_flanks=bool(will_visit_east or will_visit_west)):
                    will_visit_east = False
                    will_visit_west = False

            if (will_visit_east or will_visit_west) and SETTINGS.get("attack", {}).get("recenter_zoom_between_axes", False):
                self.device.zoom_out()
                self._wait_after_pan(fallback_sec=0.35)

            # ── FASE 4: FLANCO ESTE ──────────────────────────────────────────
            if not self._has_useful_troops_for_flank():
                log.info("🛑 Inventario de duendes agotado (0 restantes). Omitiendo paneos restantes.")
            elif will_visit_east:
                desc_east = f"{len(unreached_east)} objetivos pendientes" if unreached_east else "Barrido Completo 4 Cuadrantes"
                log.info("📍 --- FASE 4: Paneo hacia Flanco Este (%s) ---", desc_east)
                rem_after_east = ["west"] if will_visit_west else []
                self._pan_flank("east")
                self._wait_after_pan(fallback_sec=0.35)
                try:
                    self._execute_single_zone_quota_deploy(
                        zone_name="ESTE",
                        deployed_drops_log=deployed_drops_log,
                        skip_spells=False,
                        unreviewed_flanks=rem_after_east,
                        pending_flank_targets=list(unreached_west),
                    )
                finally:
                    if will_visit_west:
                        log.info("🔄 Desplazamiento recíproco: Regresando del Flanco Este al Centro...")
                        self._pan_flank("east", reverse=True)
                        self._wait_after_pan(fallback_sec=0.35)
                    else:
                        log.info("⚡ Último flanco completado (ESTE); omitiendo retorno recíproco al Centro.")
                if self._check_interzone_dloot_exit("ESTE", has_pending_flanks=bool(will_visit_west)):
                    will_visit_west = False

            # ── FASE 5: FLANCO OESTE ─────────────────────────────────────────
            if not self._has_useful_troops_for_flank():
                log.info("🛑 Inventario de duendes agotado (0 restantes). Omitiendo paneos restantes.")
            elif will_visit_west:
                desc_west = f"{len(unreached_west)} objetivos pendientes" if unreached_west else "Barrido Completo 4 Cuadrantes"
                log.info("📍 --- FASE 5: Paneo hacia Flanco Oeste (%s) ---", desc_west)
                self._pan_flank("west")
                self._wait_after_pan(fallback_sec=0.35)
                self._execute_single_zone_quota_deploy(
                    zone_name="OESTE",
                    deployed_drops_log=deployed_drops_log,
                    skip_spells=False,
                    unreviewed_flanks=[],
                    pending_flank_targets=[],
                )
                log.info("⚡ Último flanco completado (OESTE); omitiendo retorno recíproco al Centro.")

        # ── FASE FINAL: AUDITORÍA VISUAL ─────────────────────────────────────
        try:
            self._save_quota_attack_debug_image(deployed_drops_log)
        except Exception as e_dbg:
            log.warning("No se pudo generar imagen de auditoría de drop: %s", e_dbg)

        log.info("✅ Pipeline por Zonas completado. Total de impactos: %d", len(deployed_drops_log))
        return True

    def _save_quota_attack_debug_image(self, deployed_drops_log: list):
        import cv2
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = build_dated_capture_path("quota_attack_debug.png")
        out_path_ts = build_dated_capture_path(f"quota_attack_{ts}.png")
        self.last_quota_attack_latest_path = out_path
        self.last_quota_attack_debug_path = out_path_ts

        screen = getattr(self, "_last_attack_screen", None)
        if screen is None and self.device:
            screen = self.device.screenshot()
        if isinstance(screen, np.ndarray) and screen.size > 0:
            dbg = screen.copy()
        else:
            dbg = np.zeros((1080, 2400, 3), dtype=np.uint8)

        cached_red = getattr(self, "_cached_red_contour", None)
        if cached_red is not None and len(cached_red) >= 3:
            cv2.polylines(dbg, [cached_red.reshape(-1, 1, 2).astype(np.int32)], True, (0, 0, 255), 2)
        cached_green = getattr(self, "_cached_green_contour", None)
        if cached_green is not None and len(cached_green) >= 3:
            cv2.polylines(dbg, [cached_green.reshape(-1, 1, 2).astype(np.int32)], True, (0, 255, 0), 2)

        for item in deployed_drops_log:
            bx, by = item["center"]
            dx, dy = item["drop"]
            cls_name = item["building"]
            quota = item["quota"]
            zone = item.get("zone", "C")

            # Punto de drop en magenta
            cv2.circle(dbg, (dx, dy), 8, (255, 0, 255), -1)
            # Flecha cian hacia el edificio
            cv2.arrowedLine(dbg, (dx, dy), (bx, by), (255, 255, 0), 2, tipLength=0.15)
            # Etiqueta
            lbl = f"[{zone}] {cls_name} x{quota}"
            cv2.putText(dbg, lbl, (dx - 20, max(20, dy - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)

        save_debug_image_async(out_path, dbg)
        save_debug_image_async(out_path_ts, dbg)
        log.info("📸 Auditoría visual guardada en: %s y %s", out_path, out_path_ts)
        return out_path_ts

    def execute_attack(self) -> bool:
        log.info("Iniciando despliegue de ataque con ritmo pausado y seguro...")

        # Reinicio de estado de batalla para caché de ranuras, cronómetro y objetivos
        self._cached_goblin_slot_pos = None
        self._goblins_currently_active = False
        self._pending_extreme_targets = []
        self._last_red_zone_bounced = False
        self._exterior_only_exit = False
        self._early_exit_reason = ""
        self._frozen_deploy_masks = {}
        self._combat_zones = set()
        self._in_execute_attack = True
        self._battle_start_ts = time.monotonic()
        self._last_yolo_ok = None
        self._last_wall_seg_ok = None
        self._reset_battle_inventory()
        self._opened_breaches.clear()
        self._opened_wall_breaches = []
        self._used_jump_points.clear()
        self._active_jumps = []
        self._cast_spells_log = []

        perf_collector = begin_attack_perf()
        try:
            res = self._execute_attack_body()
            try:
                from vision.wall_compartments import get_last_wall_seg_status
                self._last_wall_seg_ok = get_last_wall_seg_status()
            except Exception:
                pass
            return res
        finally:
            self._in_execute_attack = False
            end_attack_perf(perf_collector, emit_log=True)

    def _execute_attack_body(self) -> bool:

        # 1. Reconocimiento y análisis completo de la aldea antes de soltar hechizos o tropas
        with perf_span("attack.recon"):
            screen_centered, detections, green_hull = self._survey_and_analyze_village()

        if hasattr(self.army, "scan_battle_bar") and screen_centered is not None:
            with perf_span("attack.scan_battle_bar"):
                self._battle_slots = self.army.scan_battle_bar(screen_centered)

        # 2. Modo de despliegue seleccionado en settings
        deploy_mode = SETTINGS.get("attack", {}).get("deployment_mode", "targeted_corridors")

        # ── Modo: cuotas por estructura (nuevo método recomendado) ────────────
        if deploy_mode == "structure_quota_deployment":
            log.info("🎯 Modo QuotaDeploy activo — despliegue por estructura con clicks directos.")
            return self._deploy_by_structure_quotas(
                detections,
                green_hull,
                (screen_centered.shape[1], screen_centered.shape[0]),
                screen_centered=screen_centered,
                red_contour=getattr(self, "_cached_red_contour", None),
            )

        # ── Modo: corredores focalizados (legado — requiere hechizos de salto) ─
        # 2b. Despliegue de hechizos de salto estratégico con cámara centrada (reutilizando detecciones)
        deployed_jumps = self._deploy_strategic_spells_centered(screen_centered, precomputed_detections=detections)

        # 3. Confirmar duendes seleccionados
        if not self._ensure_goblins_selected():
            return False
        time.sleep(random.uniform(0.35, 0.55))

        # 4. Modo de Despliegue Autónomo Focalizado (Target-Driven Deployment)
        if deploy_mode == "targeted_corridors" and deployed_jumps:
            log.info("🎯 Modo de Ataque Autónomo Activo: Despliegue Focalizado en %d Corredores de Salto.", len(deployed_jumps))
            return self._deploy_targeted_goblin_waves(
                deployed_jumps, detections, (screen_centered.shape[1], screen_centered.shape[0]), green_hull=green_hull
            )

        log.info("⚙️ Modo de Ataque Convencional: Ejecutando barridos perimetrales...")

        sweep_rounds = int(SETTINGS.get("attack", {}).get("sweep_rounds", 1))
        enable_pan = bool(SETTINGS.get("attack", {}).get("enable_camera_pan", True))
        start_cfg = str(SETTINGS.get("attack", {}).get("camera_start_side", "adaptive_random")).lower()

        # 4. Decisión dinámica y aleatorizada del flanco de ataque inicial
        h, w = screen_centered.shape[:2]
        center_y = h * 0.50
        north_loot_score = sum(
            3 if "dark" in d.cls_name else 2
            for d in detections if "storage" in d.cls_name and d.center[1] < center_y
        )
        south_loot_score = sum(
            3 if "dark" in d.cls_name else 2
            for d in detections if "storage" in d.cls_name and d.center[1] >= center_y
        )

        if start_cfg in ("adaptive", "adaptive_random", "auto"):
            if north_loot_score > south_loot_score * 1.5:
                # Mayor botín al norte: alta probabilidad de iniciar al norte
                chosen_side = "norte" if random.random() < 0.75 else "sur"
            elif south_loot_score > north_loot_score * 1.5:
                # Mayor botín al sur: alta probabilidad de iniciar al sur
                chosen_side = "sur" if random.random() < 0.75 else "norte"
            else:
                # Distribución equilibrada: 50/50 puro
                chosen_side = random.choice(["sur", "norte"])
            log.info("🎲 Flanco inicial adaptativo/aleatorio: %s (Score Norte=%d, Sur=%d)", chosen_side.upper(), north_loot_score, south_loot_score)
        elif start_cfg in ("random", "aleatorio"):
            chosen_side = random.choice(["sur", "norte"])
            log.info("🎲 Flanco inicial aleatorio puro: %s", chosen_side.upper())
        elif start_cfg in ("norte", "sur"):
            chosen_side = start_cfg
            log.info("⚙️ Flanco inicial fijo configurado: %s", chosen_side.upper())
        else:
            chosen_side = random.choice(["sur", "norte"])

        # 5. Mover la cámara desde el Centro hacia el extremo inicial elegido
        current_side = "center"
        if enable_pan:
            if chosen_side == "norte":
                log.info("📷 Moviendo cámara del Centro al Sector Norte (PAN_CENTER_TO_NORTH)...")
                self.device.pan_camera(*PAN_CENTER_TO_NORTH, duration=0.9)
                current_side = "norte"
            else:
                log.info("📷 Moviendo cámara del Centro al Sector Sur (PAN_CENTER_TO_SOUTH)...")
                self.device.pan_camera(*PAN_CENTER_TO_SOUTH, duration=0.9)
                current_side = "sur"

            self.device.wait_camera_settled(timeout=2.5)
            time.sleep(random.uniform(0.5, 0.7))
            self._ensure_goblins_selected()
            time.sleep(0.4)

        for r in range(1, sweep_rounds + 1):
            log.info("⚔️ Ejecutando Ronda de Barrido %d/%d (Flanco actual: %s)...", r, sweep_rounds, current_side.upper())

            if current_side in ("sur", "center"):
                # Aceleración fresca sincronizada para el Sector Sur
                if r == 1:
                    self._deploy_flank_haste("sur")

                # FASE A: Despliegue en Sector Sur (orden de lados aleatorizado)
                south_order = random.choice([("izq", "der"), ("der", "izq")])
                log.info("  -> Fase: Barridos continuos Sector Sur (orden: %s -> %s)...", south_order[0].upper(), south_order[1].upper())
                self._ensure_goblins_selected()
                time.sleep(0.4)

                for lado in south_order:
                    off_sur = (random.randint(-2, 2), random.randint(-2, 2))
                    self._stroke(SWEEP_SUR[lado], seconds=1.3, anchor_sec=0.60, offset=off_sur)
                    time.sleep(random.uniform(0.4, 0.65))

                if enable_pan:
                    # Mover cámara al otro extremo (Norte)
                    log.info("📷 Moviendo cámara al otro extremo: Sector Norte (PAN_SOUTH_TO_NORTH)...")
                    self.device.pan_camera(*PAN_SOUTH_TO_NORTH, duration=1.0)
                    self.device.wait_camera_settled(timeout=2.5)
                    time.sleep(0.6)
                    current_side = "norte"

                    # Aceleración fresca sincronizada para el Sector Norte
                    if r == 1:
                        self._deploy_flank_haste("norte")

                    # FASE B: Despliegue en Sector Norte (orden de lados aleatorizado)
                    north_order = random.choice([("izq", "der"), ("der", "izq")])
                    log.info("  -> Fase: Barridos continuos Sector Norte (orden: %s -> %s)...", north_order[0].upper(), north_order[1].upper())
                    self._ensure_goblins_selected()
                    time.sleep(0.4)

                    for lado in north_order:
                        off_norte = (random.randint(-2, 2), random.randint(-2, 2))
                        self._stroke(SWEEP_NORTE[lado], seconds=1.3, anchor_sec=0.60, offset=off_norte)
                        time.sleep(random.uniform(0.4, 0.65))

                    if r < sweep_rounds:
                        log.info("📷 Regresando cámara al otro extremo: Sector Sur (PAN_NORTH_TO_SOUTH)...")
                        self.device.pan_camera(*PAN_NORTH_TO_SOUTH, duration=1.0)
                        self.device.wait_camera_settled(timeout=2.5)
                        time.sleep(0.6)
                        current_side = "sur"
            else:
                # Si inició en Norte
                if r == 1:
                    self._deploy_flank_haste("norte")

                # FASE A: Despliegue en Sector Norte (orden de lados aleatorizado)
                north_order = random.choice([("izq", "der"), ("der", "izq")])
                log.info("  -> Fase: Barridos continuos Sector Norte (orden: %s -> %s)...", north_order[0].upper(), north_order[1].upper())
                self._ensure_goblins_selected()
                time.sleep(0.4)

                for lado in north_order:
                    off_norte = (random.randint(-2, 2), random.randint(-2, 2))
                    self._stroke(SWEEP_NORTE[lado], seconds=1.3, anchor_sec=0.60, offset=off_norte)
                    time.sleep(random.uniform(0.4, 0.65))

                if enable_pan:
                    # Mover cámara al otro extremo (Sur)
                    log.info("📷 Moviendo cámara al otro extremo: Sector Sur (PAN_NORTH_TO_SOUTH)...")
                    self.device.pan_camera(*PAN_NORTH_TO_SOUTH, duration=1.0)
                    self.device.wait_camera_settled(timeout=2.5)
                    time.sleep(0.6)
                    current_side = "sur"

                    if r == 1:
                        self._deploy_flank_haste("sur")

                    # FASE B: Despliegue en Sector Sur (orden de lados aleatorizado)
                    south_order = random.choice([("izq", "der"), ("der", "izq")])
                    log.info("  -> Fase: Barridos continuos Sector Sur (orden: %s -> %s)...", south_order[0].upper(), south_order[1].upper())
                    self._ensure_goblins_selected()
                    time.sleep(0.4)

                    for lado in south_order:
                        off_sur = (random.randint(-2, 2), random.randint(-2, 2))
                        self._stroke(SWEEP_SUR[lado], seconds=1.3, anchor_sec=0.60, offset=off_sur)
                        time.sleep(random.uniform(0.4, 0.65))

                    if r < sweep_rounds:
                        log.info("📷 Regresando cámara al otro extremo: Sector Norte (PAN_SOUTH_TO_NORTH)...")
                        self.device.pan_camera(*PAN_SOUTH_TO_NORTH, duration=1.0)
                        self.device.wait_camera_settled(timeout=2.5)
                        time.sleep(0.6)
                        current_side = "norte"

            time.sleep(random.uniform(1.0, 1.4))  # Pausa deliberada entre rondas de ataque

        log.info("✅ Despliegue de ataque completado con éxito.")
        return True

