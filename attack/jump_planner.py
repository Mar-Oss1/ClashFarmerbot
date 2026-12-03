"""
attack/jump_planner.py
Planificador modular de Hechizos de Salto (Fase 4 - Mejora 05).
Despachador unificado que soporta:
  1. 'coverage_optimizer' / 'compartments': U-Net + Beam Search por compartimentos topológicos.
  2. 'wall_raycast': Raycasting físico real de aristas e intersecciones de muros (OpenCV).
  3. 'cluster_intersections': Agrupamiento voraz e intersecciones de edificios de botín.
  4. 'legacy_quadrant': Heurística heredada por cuadrantes.
"""
from __future__ import annotations
import math
import sys
import json
import os
import datetime
import cv2
import numpy as np

from core.logger import get_logger
from core.config import SETTINGS as DEFAULT_SETTINGS
from core.vision import build_dated_capture_path, save_debug_image_async
from vision.hud import get_battle_hud_mask
from vision.yolo_detector import Detection
from vision.wall_raycast import (
    estimate_iso_angles,
    detect_global_wall_segments,
    find_wall_crossings,
    find_wall_crossings_from_segments,
    draw_wall_raycast_debug,
    find_wall_junctions,
    calculate_adaptive_jump_and_breach_placements,
)

log = get_logger("jump_planner")

# Constantes canónicas de referencia 2400x1080
CANONICAL_CENTER = (1220.0, 500.0)
CANONICAL_RX_BUILDABLE = 885.0
CANONICAL_RY_BUILDABLE = 664.0
CANONICAL_RX_GRASS = 955.0
CANONICAL_RY_GRASS = 715.0


def _get_settings() -> dict:
    """Obtiene SETTINGS dinámicamente, respetando mocks aplicados sobre deployment_strategy en tests."""
    if "attack.deployment_strategy" in sys.modules:
        ds = sys.modules["attack.deployment_strategy"]
        if hasattr(ds, "SETTINGS"):
            return ds.SETTINGS
    return DEFAULT_SETTINGS


def filter_detections_by_target_resource(
    detections: list[Detection],
    target_resource: str = "all",
    include_town_hall: bool = True,
) -> list[Detection]:
    """
    Filtra una lista de detecciones YOLO según el recurso objetivo ("all", "gold", "elixir", "dark"):
    - 'all': conserva almacenes y recolectores de oro, elixir y oscuro.
    - 'gold': conserva únicamente storage_gold y collector_gold.
    - 'elixir': conserva únicamente storage_elixir y collector_elixir.
    - 'dark' / 'dark_elixir': conserva únicamente storage_dark y collector_dark.
    - include_town_hall (bool): si True, incluye town_hall junto con el recurso seleccionado.
    """
    if not detections:
        return []

    norm_res = (target_resource or "all").strip().lower()
    if norm_res in ("dark_elixir", "dark"):
        allowed = {"storage_dark", "collector_dark"}
    elif norm_res == "gold":
        allowed = {"storage_gold", "collector_gold"}
    elif norm_res == "elixir":
        allowed = {"storage_elixir", "collector_elixir"}
    else:
        allowed = {
            "storage_gold", "storage_elixir", "storage_dark",
            "collector_gold", "collector_elixir", "collector_dark",
        }

    if include_town_hall:
        allowed.add("town_hall")

    filtered: list[Detection] = []
    for d in detections:
        cls_name = getattr(d, "cls_name", None)
        if cls_name is None and isinstance(d, dict):
            cls_name = d.get("cls_name", "")
        if cls_name in allowed:
            filtered.append(d)

    return filtered


def _det_center(det) -> tuple[float, float] | None:
    center = getattr(det, "center", None)
    if center is None and isinstance(det, dict):
        center = det.get("center")
    if center is None:
        bbox = getattr(det, "bbox_xyxy", None)
        if bbox is None and isinstance(det, dict):
            bbox = det.get("bbox_xyxy") or det.get("bbox")
        if bbox is not None and len(bbox) >= 4:
            center = ((float(bbox[0]) + float(bbox[2])) * 0.5, (float(bbox[1]) + float(bbox[3])) * 0.5)
    if center is None:
        return None
    return float(center[0]), float(center[1])


def classify_unreached_by_flank(unreached_targets: list | None) -> dict[str, list]:
    """Agrupa objetivos pendientes por flanco usando los umbrales de la vista central 2400x1080."""
    buckets: dict[str, list] = {"north": [], "south": [], "east": [], "west": []}
    for d in (unreached_targets or []):
        pt = _det_center(d)
        if pt is None:
            continue
        cx, cy = pt
        if cy < 450.0:
            buckets["north"].append(d)
        else:
            buckets["south"].append(d)
        if cx >= 1350.0:
            buckets["east"].append(d)
        elif cx < 1100.0:
            buckets["west"].append(d)
    return buckets


def get_zone_anchor_center(
    zone_name: str = "CENTRO",
    screen_size: tuple[int, int] = (2400, 1080),
    settings_cfg: dict | None = None,
) -> tuple[float, float]:
    """Retorna el punto ancla interior de la aldea para la zona/vista actual de cámara."""
    w, h = float(screen_size[0]), float(screen_size[1])
    z = (zone_name or "CENTRO").strip().upper()
    if z == "NORTE":
        return (w * 0.50, h * 1.25)
    if z == "SUR":
        return (w * 0.50, -h * 0.25)
    if z == "ESTE":
        return (-w * 0.25, h * 0.50)
    if z == "OESTE":
        return (w * 1.25, h * 0.50)

    cfg = settings_cfg if settings_cfg is not None else _get_settings()
    attack_cfg = cfg.get("attack", {})
    sx = w / 2400.0
    sy = h / 1080.0
    cx = float(attack_cfg.get("canonical_center_x", CANONICAL_CENTER[0])) * sx
    cy = float(attack_cfg.get("canonical_center_y", CANONICAL_CENTER[1])) * sy
    return (cx, cy)


def compute_zone_jump_budget(
    zone_name: str,
    available_jumps: int,
    unreached_targets: list | None = None,
    remaining_battle_sec: float | None = None,
    target_resource: str = "all",
    include_town_hall: bool = True,
    enable_pan: bool = True,
    enable_full_cross_pan: bool = False,
    configured_flanks: list[str] | None = None,
    unreviewed_flanks: list[str] | None = None,
    available_goblins: int | None = None,
    settings_cfg: dict | None = None,
) -> int:
    """
    Calcula el presupuesto de Hechizos de Salto permitido para una zona:
    - Frena saltos tardíos si queda poco margen de tiempo de batalla o sin duendes útiles.
    - Reserva saltos para flancos sin revisar (NORTE / SUR y configurados) que posean objetivos
      válidos filtrados por target_resource (o flancos N/S pendientes en barrido completo).
    """
    avail = int(available_jumps)
    if avail <= 0:
        return 0
    if available_goblins is not None and int(available_goblins) <= 0:
        return 0

    cfg = settings_cfg if settings_cfg is not None else _get_settings()
    attack_cfg = cfg.get("attack", {})
    jb = attack_cfg.get("jump_budget", {})
    norm_zone = (zone_name or "CENTRO").strip().upper()

    min_rem_center = float(jb.get("min_remaining_sec_for_jump", 18.0))
    min_rem_flank = float(jb.get("min_remaining_sec_for_flank_jump", max(min_rem_center, 22.0)))
    req_rem = min_rem_center if norm_zone == "CENTRO" else min_rem_flank
    if remaining_battle_sec is not None and float(remaining_battle_sec) < req_rem:
        log.info(
            "⏱️ [%s] Frenando lanzamiento de saltos: tiempo restante %.1fs < margen mínimo %.1fs.",
            norm_zone, float(remaining_battle_sec), req_rem,
        )
        return 0

    if not enable_pan:
        pending_flanks: list[str] = []
    else:
        base_flanks = configured_flanks if configured_flanks is not None else attack_cfg.get(
            "zone_attack_flanks", ["north", "south", "east", "west"]
        )
        norm_configured = [str(f).strip().lower() for f in base_flanks]
        if unreviewed_flanks is not None:
            pending_flanks = [str(f).strip().lower() for f in unreviewed_flanks]
        elif norm_zone == "CENTRO":
            pending_flanks = norm_configured
        elif norm_zone == "NORTE":
            pending_flanks = [f for f in norm_configured if f in ("south", "east", "west")]
        else:
            pending_flanks = []

    filtered_unreached = filter_detections_by_target_resource(
        unreached_targets or [],
        target_resource=target_resource,
        include_town_hall=include_town_hall,
    )
    flank_buckets = classify_unreached_by_flank(filtered_unreached)

    flanks_needing_reserve: list[str] = [f for f in pending_flanks if flank_buckets.get(f)]
    if enable_pan and enable_full_cross_pan and not unreached_targets:
        for ns in ("north", "south"):
            if ns in pending_flanks and ns not in flanks_needing_reserve:
                flanks_needing_reserve.append(ns)

    reserve_per_flank = max(0, int(jb.get("reserve_per_flank", 1)))
    max_flank_reserve = max(0, int(jb.get("max_flank_reserve", 2)))
    raw_reserve = min(max_flank_reserve, len(flanks_needing_reserve) * reserve_per_flank)
    effective_reserve = min(raw_reserve, max(0, avail - 1)) if (raw_reserve > 0 and avail >= 1) else 0

    if norm_zone == "CENTRO":
        budget = avail - effective_reserve
        if effective_reserve > 0:
            max_center = int(jb.get("max_center_jumps_when_flanks_pending", 2))
            budget = min(budget, max(1, max_center))
    else:
        max_per_flank = int(jb.get("max_jumps_per_flank", 2))
        budget = min(max_per_flank, avail - effective_reserve)

    budget = max(0, min(avail, int(budget)))
    if effective_reserve > 0:
        log.info(
            "🧮 [%s] Presupuesto de saltos=%d/%d (reservados=%d para flancos pendientes=%s).",
            norm_zone, budget, avail, effective_reserve, flanks_needing_reserve,
        )
    return budget


def adjust_jump_point_geometry(
    jump_pt: tuple[int, int],
    target_center: tuple[float, float] | None = None,
    village_center: tuple[float, float] | None = None,
    screen_size: tuple[int, int] = (2400, 1080),
    zone_name: str = "CENTRO",
    inward_shift_px: float | None = None,
    upward_shift_px: float | None = None,
    safe_x_min: int | None = None,
    safe_x_max: int | None = None,
    safe_y_min: int | None = None,
    safe_y_max: int | None = None,
    hud_mask: np.ndarray | None = None,
    settings_cfg: dict | None = None,
) -> tuple[int, int]:
    """
    Ajuste geométrico acotado del punto de salto sin reentrenar modelos:
    1. Desplaza el punto ligeramente hacia el interior de la aldea (inward_shift_px acotado).
    2. Aplica un sesgo leve hacia arriba en pantalla (upward_shift_px acotado) para compensar
       la proyección isométrica 2.5D y alejarse del borde inferior.
    3. Valida y recorta siempre contra los límites seguros y la franja inferior vetada
       (y > 750 en zona central / máscara HUD activa).
    """
    w, h = int(screen_size[0]), int(screen_size[1])
    cfg = settings_cfg if settings_cfg is not None else _get_settings()
    attack_cfg = cfg.get("attack", {})
    jg = attack_cfg.get("jump_geometry", {})

    enabled = bool(jg.get("enabled", True))
    max_inward = max(0.0, float(jg.get("max_inward_shift_px", 24.0)))
    max_upward = max(0.0, float(jg.get("max_upward_shift_px", 16.0)))

    raw_inward = float(inward_shift_px if inward_shift_px is not None else jg.get("inward_shift_px", 10.0))
    raw_upward = float(upward_shift_px if upward_shift_px is not None else jg.get("upward_shift_px", 8.0))
    eff_inward = min(max_inward, max(0.0, raw_inward)) if (enabled or inward_shift_px is not None) else 0.0
    eff_upward = min(max_upward, max(0.0, raw_upward)) if (enabled or upward_shift_px is not None) else 0.0

    sx_min = int(safe_x_min if safe_x_min is not None else 120)
    sx_max = int(safe_x_max if safe_x_max is not None else min(w - 1, 2280))
    sy_min = int(safe_y_min if safe_y_min is not None else int(attack_cfg.get("safe_drop_y_min", 140)))
    cfg_y_max = int(attack_cfg.get("safe_drop_y_max", 750))
    sy_max = int(safe_y_max if safe_y_max is not None else cfg_y_max)

    norm_zone = (zone_name or "CENTRO").strip().upper()
    scale_x = w / 2400.0
    scale_y = h / 1080.0
    center_veto_y = int(round(750 * scale_y))
    if norm_zone == "CENTRO":
        sy_max = min(sy_max, center_veto_y)

    px, py = float(jump_pt[0]), float(jump_pt[1])
    anchor = target_center if target_center is not None else (
        village_center if village_center is not None else get_zone_anchor_center(norm_zone, (w, h), settings_cfg=cfg)
    )

    fx, fy = px, py
    dx = float(anchor[0]) - px
    dy = float(anchor[1]) - py
    dist = math.hypot(dx, dy)
    if eff_inward > 0.0 and dist > 4.0:
        step_in = min(eff_inward, dist * 0.5)
        fx += step_in * (dx / dist)
        fy += step_in * (dy / dist)
    if eff_upward > 0.0:
        fy -= eff_upward

    jx = int(np.clip(round(fx), sx_min, sx_max))
    jy = int(np.clip(round(fy), sy_min, sy_max))

    # Franja inferior central vetada explícitamente sobre tarjetas/boost (340..1960, y > 750)
    veto_x1 = int(round(340 * scale_x))
    veto_x2 = int(round(1960 * scale_x))
    if norm_zone == "CENTRO" and veto_x1 <= jx <= veto_x2 and jy > center_veto_y:
        jy = max(sy_min, min(sy_max, center_veto_y))

    active_hud = hud_mask if hud_mask is not None else get_battle_hud_mask(h, w, include_drop_safe_strip=True)
    if active_hud is not None and active_hud.shape[:2] == (h, w):
        step_x = (dx / dist) * 10.0 if dist > 1.0 else 0.0
        for _ in range(28):
            if active_hud[jy, jx] == 0:
                break
            if jy > sy_min:
                jy = max(sy_min, jy - 8)
            else:
                jx = int(np.clip(round(jx + step_x), sx_min, sx_max))
                if step_x == 0.0:
                    break

    jx = int(np.clip(jx, sx_min, sx_max))
    jy = int(np.clip(jy, sy_min, sy_max))
    return jx, jy


def adjust_jump_targets_geometry(
    jump_targets: list,
    detections: list | None = None,
    screen_size: tuple[int, int] = (2400, 1080),
    zone_name: str = "CENTRO",
    hud_mask: np.ndarray | None = None,
    settings_cfg: dict | None = None,
) -> list:
    """Aplica adjust_jump_point_geometry sobre una lista de puntos o tuplas (etiqueta, punto)."""
    if not jump_targets:
        return []
    anchor = get_zone_anchor_center(zone_name, screen_size, settings_cfg=settings_cfg)
    adjusted = []
    for item in jump_targets:
        if isinstance(item, (tuple, list)) and len(item) == 2 and isinstance(item[0], str):
            label, pt = item
            adj_pt = adjust_jump_point_geometry(
                pt,
                village_center=anchor,
                screen_size=screen_size,
                zone_name=zone_name,
                hud_mask=hud_mask,
                settings_cfg=settings_cfg,
            )
            adjusted.append((label, adj_pt))
        else:
            adj_pt = adjust_jump_point_geometry(
                item,
                village_center=anchor,
                screen_size=screen_size,
                zone_name=zone_name,
                hud_mask=hud_mask,
                settings_cfg=settings_cfg,
            )
            adjusted.append(adj_pt)
    return adjusted


def compute_canonical_diamond_drop(
    building_center: tuple[float, float],
    center_pt: tuple[float, float] = CANONICAL_CENTER,
    rx_grass: float = CANONICAL_RX_GRASS,
    ry_grass: float = CANONICAL_RY_GRASS,
    safe_y_min: int = 138,
    safe_y_max: int = 845,
    safe_x_min: int = 120,
    safe_x_max: int = 2280,
) -> tuple[int, int]:
    """
    Calcula el punto de drop exacto sobre el anillo de césped exterior legal (2-2.5 tiles fuera de la aldea):
    1. Traza el rayo director u desde el centro de la aldea C pasando por el centro del edificio B.
    2. Calcula la intersección analítica exacta con el rombo canónico exterior:
       |x - Cx| / Rx + |y - Cy| / Ry = 1
       t = 1.0 / (|ux| / Rx + |uy| / Ry)
    3. Si la coordenada Y toca el HUD superior o las cartas inferiores,
       desliza el punto sobre el perímetro del rombo hacia los flancos seguros.
    """
    cx, cy = center_pt
    bx, by = building_center
    dx = float(bx - cx)
    dy = float(by - cy)
    dist = float(np.hypot(dx, dy))

    if dist < 1e-3:
        ux, uy = 0.0, 1.0
    else:
        ux, uy = dx / dist, dy / dist

    denom = (abs(ux) / rx_grass) + (abs(uy) / ry_grass)
    t_intersec = 1.0 / max(denom, 1e-5)

    margin = 32.0
    drop_x = cx + (t_intersec + margin) * ux
    drop_y = cy + (t_intersec + margin) * uy

    if drop_y < safe_y_min:
        target_y = float(safe_y_min)
        rem_y = abs(target_y - cy) / ry_grass
        span_x = rx_grass * max(0.0, 1.0 - rem_y)
        sign_x = 1.0 if dx >= 0 else -1.0
        drop_x = cx + sign_x * (span_x + margin)
        drop_y = target_y
    elif drop_y > safe_y_max:
        target_y = float(safe_y_max)
        rem_y = abs(target_y - cy) / ry_grass
        span_x = rx_grass * max(0.0, 1.0 - rem_y)
        sign_x = 1.0 if dx >= 0 else -1.0
        drop_x = cx + sign_x * (span_x + margin)
        drop_y = target_y

    final_x = int(np.clip(drop_x, safe_x_min, safe_x_max))
    final_y = int(np.clip(drop_y, safe_y_min, safe_y_max))
    return final_x, final_y


def _compute_legacy_quadrant_jump_targets(
    detections: list[Detection], screen_size: tuple[int, int]
) -> list[tuple[int, int]]:
    """Heurística heredada de proyección por cuadrantes (jump_placement='legacy_quadrant')."""
    w, h = screen_size
    valid_classes = {"storage_gold", "storage_elixir", "storage_dark", "collector_dark"}
    valid_storages = [d for d in detections if d.cls_name in valid_classes and d.confidence >= 0.50]

    if not valid_storages:
        log.warning("No se encontraron almacenes válidos (conf >= 0.50) para cálculo de Saltos.")
        return []

    all_points = np.array([d.center for d in detections], dtype=np.float32)
    if len(all_points) >= 3:
        hull = cv2.convexHull(all_points)
        M = cv2.moments(hull)
        if M["m00"] > 0:
            center_x = float(M["m10"] / M["m00"])
            center_y = float(M["m01"] / M["m00"])
        else:
            center_x = float(np.mean(all_points[:, 0]))
            center_y = float(np.mean(all_points[:, 1]))
    elif len(all_points) > 0:
        center_x = float(np.mean(all_points[:, 0]))
        center_y = float(np.mean(all_points[:, 1]))
    else:
        center_x = float(w * 0.50)
        center_y = float(h * 0.50)

    log.info("Centroide de base YOLO (legacy): (%.1f, %.1f) a partir de %d detecciones", center_x, center_y, len(all_points))

    core_radius = 160
    quadrants_storages = {"SW": [], "SE": [], "N": [], "CORE": []}
    quadrants_projected = {"SW": [], "SE": [], "N": [], "CORE": []}

    for s in valid_storages:
        sx, sy = s.center
        dist = float(np.hypot(sx - center_x, sy - center_y))
        dx = sx - center_x
        dy = sy - center_y
        proj_x = int(round(sx + 0.40 * dx))
        proj_y = int(round(sy + 0.40 * dy))

        proj_x = int(np.clip(proj_x, int(0.12 * w), int(0.88 * w)))
        proj_y = int(np.clip(proj_y, int(0.12 * h), int(0.88 * h)))

        if dist < core_radius:
            quad = "CORE"
        elif sy >= center_y:
            quad = "SW" if sx < center_x else "SE"
        else:
            quad = "N"

        quadrants_storages[quad].append(s)
        quadrants_projected[quad].append((proj_x, proj_y))

    active_quads = [q for q in ("SW", "SE", "N", "CORE") if len(quadrants_storages[q]) > 0]
    active_quads.sort(key=lambda q: len(quadrants_storages[q]), reverse=True)
    top_quads = active_quads[:2]

    targets: list[tuple[int, int]] = []
    for q in top_quads:
        pts = quadrants_projected[q]
        avg_x = int(round(np.mean([p[0] for p in pts])))
        avg_y = int(round(np.mean([p[1] for p in pts])))
        targets.append((avg_x, avg_y))

    log.info("🎯 Jump targets calculados con YOLO legacy (máx 2): %s (cuadrantes: %s)", targets, top_quads)
    return targets


def _compute_cluster_intersection_jump_targets(
    detections: list[Detection],
    screen_size: tuple[int, int],
    max_jumps_override: int | None = None,
) -> list[tuple[int, int]]:
    """
    Algoritmo de Intersecciones de Muros y Máxima Cobertura para Hechizos de Salto:
    1. Genera candidatos de intersección entre parejas y tríos de almacenes cercanos.
    2. Genera candidatos de muro de entrada para almacenes aislados.
    3. Evalúa el coverage scoring ponderado por loot.
    4. Selecciona secuencialmente hasta max_jumps garantizando separación mínima R.
    """
    w, h = screen_size
    attack_cfg = _get_settings().get("attack", {})

    radius = float(attack_cfg.get("jump_spell_radius_px", 90))
    pair_min_dist = float(attack_cfg.get("pair_min_dist_px", 65))
    pair_max_dist = float(attack_cfg.get("pair_max_dist_px", 210))
    max_jumps = int(attack_cfg.get("max_jumps", 3))
    if max_jumps_override is not None:
        max_jumps = min(max_jumps, max(0, int(max_jumps_override)))
    min_jump_score = float(attack_cfg.get("min_jump_score", 2.0))
    min_sep = float(attack_cfg.get("min_separation_between_jumps_px", 110))
    entry_offset_ratio = float(attack_cfg.get("jump_entry_wall_offset_ratio", 0.28))

    loot_weights = attack_cfg.get("jump_loot_weights", {
        "storage_dark": 3,
        "storage_gold": 2,
        "storage_elixir": 2,
        "collector_dark": 1,
        "collector_gold": 1,
        "collector_elixir": 1,
        "town_hall": 2.5,
    })

    yolo_conf = float(attack_cfg.get("yolo_conf", 0.40))
    valid_loot = [
        d for d in detections
        if loot_weights.get(d.cls_name, 0) > 0 and d.confidence >= yolo_conf
    ]
    storages = [d for d in valid_loot if "storage" in d.cls_name or d.cls_name == "town_hall"]
    if not storages:
        storages = valid_loot

    if not valid_loot:
        log.warning("No hay almacenes ni recolectores detectados con suficiente confianza para saltos.")
        return []

    cx_base = float(attack_cfg.get("canonical_center_x", 1220))
    cy_base = float(attack_cfg.get("canonical_center_y", 500))
    center = (cx_base, cy_base)

    candidates: list[dict] = []

    # A) Candidatos por pareja de almacenes
    for i in range(len(storages)):
        for j in range(i + 1, len(storages)):
            s1, s2 = storages[i], storages[j]
            d_pair = float(np.hypot(s1.center[0] - s2.center[0], s1.center[1] - s2.center[1]))
            if pair_min_dist <= d_pair <= pair_max_dist:
                mid_x = (s1.center[0] + s2.center[0]) / 2.0
                mid_y = (s1.center[1] + s2.center[1]) / 2.0
                candidates.append({"point": (int(round(mid_x)), int(round(mid_y))), "type": "pair"})

    # B) Candidatos por trío de almacenes
    for i in range(len(storages)):
        for j in range(i + 1, len(storages)):
            for k in range(j + 1, len(storages)):
                s1, s2, s3 = storages[i], storages[j], storages[k]
                d12 = np.hypot(s1.center[0] - s2.center[0], s1.center[1] - s2.center[1])
                d23 = np.hypot(s2.center[0] - s3.center[0], s2.center[1] - s3.center[1])
                d31 = np.hypot(s3.center[0] - s1.center[0], s3.center[1] - s1.center[1])
                if max(d12, d23, d31) <= pair_max_dist:
                    t_x = (s1.center[0] + s2.center[0] + s3.center[0]) / 3.0
                    t_y = (s1.center[1] + s2.center[1] + s3.center[1]) / 3.0
                    candidates.append({"point": (int(round(t_x)), int(round(t_y))), "type": "trio"})

    # C) Candidatos de muro de entrada para almacenes aislados
    for s in storages:
        drop_x, drop_y = compute_canonical_diamond_drop(s.center, center_pt=center)
        v_dx = float(drop_x - s.center[0])
        v_dy = float(drop_y - s.center[1])
        v_len = max(float(np.hypot(v_dx, v_dy)), 1e-4)
        c_entry_x = s.center[0] + entry_offset_ratio * radius * (v_dx / v_len)
        c_entry_y = s.center[1] + entry_offset_ratio * radius * (v_dy / v_len)
        candidates.append({"point": (int(round(c_entry_x)), int(round(c_entry_y))), "type": "isolated"})

    min_x, max_x = int(0.12 * w), int(0.88 * w)
    min_y, max_y = int(0.14 * h), int(0.84 * h)
    for c in candidates:
        cx_c = int(np.clip(c["point"][0], min_x, max_x))
        cy_c = int(np.clip(c["point"][1], min_y, max_y))
        c["point"] = (cx_c, cy_c)

    scored_candidates = []
    for c in candidates:
        px, py = c["point"]
        covered = [
            b for b in valid_loot
            if np.hypot(b.center[0] - px, b.center[1] - py) <= radius
        ]
        score = sum(loot_weights.get(b.cls_name, 0) for b in covered)
        scored_candidates.append({
            "point": (px, py),
            "score": float(score),
            "type": c["type"],
            "covered_classes": [b.cls_name for b in covered],
        })

    scored_candidates.sort(key=lambda item: item["score"], reverse=True)

    selected_jumps = []
    for cand in scored_candidates:
        if len(selected_jumps) >= max_jumps:
            break
        if cand["score"] < min_jump_score:
            continue
        pt = cand["point"]
        if any(np.hypot(pt[0] - sj["point"][0], pt[1] - sj["point"][1]) < min_sep for sj in selected_jumps):
            continue
        selected_jumps.append(cand)

    targets = [j["point"] for j in selected_jumps]

    try:
        out_dir = os.path.join("logs", "yolo")
        os.makedirs(out_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        decision_file = os.path.join(out_dir, f"jump_decision_{ts}.json")
        decision_log = {
            "timestamp": ts,
            "algorithm": "cluster_intersections",
            "screen_size": list(screen_size),
            "radius": radius,
            "max_jumps": max_jumps,
            "min_jump_score": min_jump_score,
            "candidates_evaluated": len(scored_candidates),
            "selected_jumps": [
                {
                    "point": j["point"],
                    "type": j["type"],
                    "score": j["score"],
                    "covered_classes": j["covered_classes"],
                }
                for j in selected_jumps
            ],
        }
        with open(decision_file, "w", encoding="utf-8") as f:
            json.dump(decision_log, f, indent=2, ensure_ascii=False)
        log.info("📝 Registro de decisión de saltos guardado en: %s", decision_file)
    except Exception as e_json:
        log.warning("No se pudo guardar registro JSON de decisión de saltos: %s", e_json)

    log.info("🎯 Jump targets calculados con cluster_intersections (total: %d): %s", len(targets), targets)
    return targets


def _compute_wall_raycast_jump_targets(
    screen: np.ndarray,
    detections: list[Detection],
    screen_size: tuple[int, int],
    max_jumps_override: int | None = None,
) -> list[tuple[int, int]]:
    """
    Calcula objetivos de Hechizos de Salto detectando la ubicación física real
    de los muros mediante raycasting de aristas OpenCV (vision/wall_raycast.py).
    """
    if screen is None or getattr(screen, "size", 0) == 0 or not detections:
        log.warning("⚠️ Screen o detecciones no disponibles para Wall Raycast. Usando cluster_intersections.")
        return _compute_cluster_intersection_jump_targets(detections, screen_size, max_jumps_override=max_jumps_override)

    w, h = screen_size
    attack_cfg = _get_settings().get("attack", {})
    max_jumps = int(attack_cfg.get("max_jumps", 4))
    if max_jumps_override is not None:
        max_jumps = min(max_jumps, max(0, int(max_jumps_override)))
    if max_jumps <= 0:
        return []
    min_sep = float(attack_cfg.get("min_separation_between_jumps_px", 110))
    wall_inset = float(attack_cfg.get("wall_inset_px", 20.0))
    tol_deg = float(attack_cfg.get("wall_tol_deg", 10.0))
    canny_low = int(attack_cfg.get("canny_low", 60))
    canny_high = int(attack_cfg.get("canny_high", 160))
    hough_thresh = int(attack_cfg.get("hough_threshold", 30))
    hough_min_len = int(attack_cfg.get("hough_min_len", 70))
    hough_max_gap = int(attack_cfg.get("hough_max_gap", 10))
    min_crossing_angle = float(attack_cfg.get("min_crossing_angle_deg", 25.0))
    min_dist_drop = float(attack_cfg.get("min_dist_from_drop_px", 40.0))
    min_dist_target = float(attack_cfg.get("min_dist_from_target_px", 50.0))
    endpoint_tol = float(attack_cfg.get("wall_endpoint_tol_px", 30.0))

    loot_weights = attack_cfg.get("jump_loot_weights", {
        "storage_dark": 3,
        "storage_gold": 2,
        "storage_elixir": 2,
        "town_hall": 2.5,
        "collector_dark": 1,
    })
    max_conn_dist = float(attack_cfg.get("min_target_connection_dist_px", 155.0))

    iso_angles, wall_segments = detect_global_wall_segments(
        screen,
        min_line_len=hough_min_len,
        max_line_gap=hough_max_gap,
        tol_deg=tol_deg,
        canny_low=canny_low,
        canny_high=canny_high,
        hough_thresh=hough_thresh,
        detections=detections,
    )

    # Filtrar y ordenar almacenes por peso de botín
    primary_targets = [
        d for d in detections
        if d.cls_name in {"storage_dark", "storage_gold", "storage_elixir", "town_hall"}
    ]
    if not primary_targets:
        primary_targets = [
            d for d in detections
            if "storage" in d.cls_name or "collector" in d.cls_name
        ]
    if not primary_targets:
        log.warning("No se encontraron objetivos de botín para Wall Raycast.")
        return _compute_cluster_intersection_jump_targets(detections, screen_size)

    primary_targets.sort(
        key=lambda d: loot_weights.get(d.cls_name, 0),
        reverse=True
    )

    # Centro de la aldea
    all_pts = np.array([d.center for d in detections], dtype=np.float32)
    center = (float(np.mean(all_pts[:, 0])), float(np.mean(all_pts[:, 1])))

    # 1. Intentar cálculo por Uniones Isométricas y Demanda Adaptativa
    if attack_cfg.get("adaptive_spells_by_demand", True):
        targets_with_drops = []
        try:
            from vision.deploy_zone_detector import get_deploy_zone_detector
            dz = get_deploy_zone_detector()
        except Exception:
            dz = None

        for target in primary_targets:
            if dz and dz.is_ready():
                drop_x, drop_y = dz.find_closest_deployable_point(
                    int(round(target.center[0])), int(round(target.center[1])), margin_px=25,
                    safe_bounds=(int(0.12 * w), int(0.14 * h), int(0.88 * w), int(0.84 * h))
                )
            else:
                p_target = (int(round(target.center[0])), int(round(target.center[1])))
                vx = p_target[0] - center[0]
                vy = p_target[1] - center[1]
                dist_c = max(float(np.hypot(vx, vy)), 1e-3)
                drop_x = int(np.clip(p_target[0] + 250.0 * (vx / dist_c), int(0.12 * w), int(0.88 * w)))
                drop_y = int(np.clip(p_target[1] + 250.0 * (vy / dist_c), int(0.14 * h), int(0.84 * h)))
            targets_with_drops.append((target, (drop_x, drop_y)))

        junctions = find_wall_junctions(wall_segments, iso_angles=iso_angles)
        selected_jumps, selected_swb, debug_rays = calculate_adaptive_jump_and_breach_placements(
            targets_with_drops=targets_with_drops,
            wall_segments=wall_segments,
            junctions=junctions,
            max_jumps=max_jumps,
            min_dist_between_jumps=min_sep,
            safe_y_min=int(0.14 * h),
            safe_y_max=int(0.84 * h),
            safe_x_min=int(0.12 * w),
            safe_x_max=int(0.88 * w),
        )

        try:
            draw_wall_raycast_debug(
                screen,
                debug_rays,
                selected_jumps,
                junctions=junctions,
                out_path=build_dated_capture_path("wall_raycast_debug.png")
            )
        except Exception as e_dbg:
            log.warning("No se pudo renderizar wall_raycast_debug.png: %s", e_dbg)

        log.info("🎯 Jump targets calculados por Demanda Adaptativa e Intersecciones (total: %d): %s", len(selected_jumps), selected_jumps)
        if selected_jumps:
            return selected_jumps

    def _get_sector(pt: tuple[int, int], c_pt: tuple[float, float]) -> str:
        dx_s, dy_s = pt[0] - c_pt[0], pt[1] - c_pt[1]
        return ("N" if dy_s < 0 else "S") + ("W" if dx_s < 0 else "E")

    candidates = []
    debug_rays = []

    for target in primary_targets:
        p_target = (int(target.center[0]), int(target.center[1]))
        vx = p_target[0] - center[0]
        vy = p_target[1] - center[1]
        dist_c = max(float(np.hypot(vx, vy)), 1e-3)
        ux, uy = vx / dist_c, vy / dist_c

        p_drop_x = int(np.clip(p_target[0] + 250.0 * ux, int(0.10 * w), int(0.90 * w)))
        p_drop_y = int(np.clip(p_target[1] + 250.0 * uy, int(0.14 * h), int(0.82 * h)))
        p_drop = (p_drop_x, p_drop_y)

        dist_ray = float(np.hypot(p_target[0] - p_drop[0], p_target[1] - p_drop[1]))
        if dist_ray < (min_dist_drop + min_dist_target):
            continue

        debug_entry = {}
        crossings = find_wall_crossings_from_segments(
            p_drop=p_drop,
            p_target=p_target,
            wall_segments=wall_segments,
            min_crossing_angle_deg=min_crossing_angle,
            min_dist_drop=min_dist_drop,
            min_dist_target=min_dist_target,
            endpoint_tol=endpoint_tol,
            debug_collector=debug_entry,
        )
        debug_rays.append(debug_entry)

        if crossings:
            log.info(
                "🧱 [RAYCAST] %s en %s: %d cruce(s) de muro físico detectado(s): %s",
                target.cls_name, p_target, len(crossings), crossings
            )
            # Priorizar el cruce interior más cercano al objetivo dentro de max_conn_dist
            for idx_cr, (cx_w, cy_w) in enumerate(crossings):
                vec_tx = p_target[0] - cx_w
                vec_ty = p_target[1] - cy_w
                dist_t = float(np.hypot(vec_tx, vec_ty))
                if dist_t > max_conn_dist:
                    continue
                dist_safe = max(dist_t, 1e-3)
                t_ux, t_uy = vec_tx / dist_safe, vec_ty / dist_safe

                jx = int(round(cx_w + wall_inset * t_ux))
                jy = int(round(cy_w + wall_inset * t_uy))

                # Premiar el muro interior (idx_cr más cercano al objetivo) sobre muros perimetrales externos
                is_inner = (idx_cr == len(crossings) - 1)
                bonus = 2.5 if (is_inner or len(crossings) == 1) else 1.5
                if target.cls_name in {"storage_dark", "town_hall"} and is_inner:
                    bonus += 1.0

                cand_pt = (jx, jy)
                candidates.append({
                    "pt": cand_pt,
                    "target": target.cls_name,
                    "sector": _get_sector(cand_pt, center),
                    "priority": float(loot_weights.get(target.cls_name, 2)) + bonus,
                    "is_fallback": False,
                })
        else:
            log.debug(
                "⚠️ [RAYCAST] %s en %s: 0 cruces físicos de muro; descartando salto por ratio ciego.",
                target.cls_name, p_target
            )

    min_x, max_x = int(0.12 * w), int(0.88 * w)
    min_y, max_y = int(0.14 * h), int(0.84 * h)
    for c in candidates:
        cx_c = int(np.clip(c["pt"][0], min_x, max_x))
        cy_c = int(np.clip(c["pt"][1], min_y, max_y))
        c["pt"] = (cx_c, cy_c)

    candidates.sort(key=lambda c: c["priority"], reverse=True)

    available_sectors = set(c["sector"] for c in candidates)
    used_sectors = set()
    selected_jumps: list[tuple[int, int]] = []

    for step in range(max_jumps):
        best_cand = None
        best_score = -1.0
        rem_sectors = available_sectors - used_sectors

        for cand in candidates:
            pt = cand["pt"]
            if any(np.hypot(pt[0] - sj[0], pt[1] - sj[1]) < min_sep for sj in selected_jumps):
                continue
            if rem_sectors and cand["sector"] in used_sectors:
                continue
            if cand["priority"] > best_score:
                best_score = cand["priority"]
                best_cand = cand

        if best_cand:
            selected_jumps.append(best_cand["pt"])
            used_sectors.add(best_cand["sector"])

    if len(selected_jumps) < max_jumps:
        for cand in candidates:
            pt = cand["pt"]
            if all(np.hypot(pt[0] - sj[0], pt[1] - sj[1]) >= min_sep for sj in selected_jumps):
                selected_jumps.append(pt)
                if len(selected_jumps) >= max_jumps:
                    break

    if not selected_jumps:
        fallback_targets = _compute_cluster_intersection_jump_targets(detections, screen_size)
        for fb in fallback_targets:
            if all(np.hypot(fb[0] - sj[0], fb[1] - sj[1]) >= min_sep for sj in selected_jumps):
                selected_jumps.append(fb)
                if len(selected_jumps) >= max_jumps:
                    break

    try:
        draw_wall_raycast_debug(
            screen,
            debug_rays,
            selected_jumps,
            out_path=build_dated_capture_path("wall_raycast_debug.png")
        )
    except Exception as e_dbg:
        log.warning("No se pudo renderizar wall_raycast_debug.png: %s", e_dbg)

    log.info("🎯 Jump targets calculados con Wall Raycast (total: %d): %s", len(selected_jumps), selected_jumps)
    return selected_jumps


def select_best_inner_wall_crossing(
    crossings: list[tuple[int, int]] | None,
    target_pt: tuple[float, float],
    max_target_dist_px: float | None = None,
    settings_cfg: dict | None = None,
) -> tuple[int, int] | None:
    """
    Elige el cruce de muro interior más próximo al objetivo dentro de `max_target_dist_px`
    para evitar lanzar saltos sobre murallas exteriores/esquinas sin conexión útil.
    """
    if not crossings:
        return None
    if max_target_dist_px is None:
        cfg = settings_cfg if settings_cfg is not None else _get_settings()
        max_target_dist_px = float(cfg.get("attack", {}).get("min_target_connection_dist_px", 155.0))
    tx, ty = float(target_pt[0]), float(target_pt[1])
    ranked = sorted(
        ((int(round(c[0])), int(round(c[1]))), float(math.hypot(c[0] - tx, c[1] - ty)))
        for c in crossings
    )
    ranked.sort(key=lambda item: item[1])
    best_pt, best_dist = ranked[0]
    if best_dist > float(max_target_dist_px):
        return None
    return best_pt


def filter_and_relocate_peripheral_jumps(
    jump_targets: list,
    detections: list[Detection] | None,
    screen: np.ndarray | None = None,
    screen_size: tuple[int, int] = (2400, 1080),
    drop_points: list[tuple[int, int]] | None = None,
    settings_cfg: dict | None = None,
) -> list:
    """
    Descarta o reubica saltos periféricos que queden lejos (> min_target_connection_dist_px)
    de los almacenes/TH/objetivos válidos restantes, evitando malgastar saltos en esquinas exteriores.
    """
    if not jump_targets or not detections:
        return jump_targets

    cfg = settings_cfg if settings_cfg is not None else _get_settings()
    attack_cfg = cfg.get("attack", {})
    max_conn_dist = float(attack_cfg.get("min_target_connection_dist_px", 155.0))
    min_sep = float(attack_cfg.get("min_separation_between_jumps_px", 95.0))
    safe_y_max = int(attack_cfg.get("safe_drop_y_max", 750))
    loot_weights = attack_cfg.get("jump_loot_weights", {})
    allow_th = float(loot_weights.get("town_hall", 2.5)) > 0.0

    valid_targets = [
        d for d in detections
        if "storage" in getattr(d, "cls_name", "")
        or (allow_th and getattr(d, "cls_name", "") == "town_hall")
    ]
    if not valid_targets:
        valid_targets = list(detections)

    w, h = screen_size
    min_x, max_x = int(0.12 * w), int(0.88 * w)
    min_y, max_y = int(0.14 * h), min(int(0.84 * h), safe_y_max)

    kept: list = []
    reloc_idx = 0

    def _pt_of(item) -> tuple[int, int]:
        if isinstance(item, (tuple, list)) and len(item) == 2 and isinstance(item[0], str):
            return (int(round(item[1][0])), int(round(item[1][1])))
        return (int(round(item[0])), int(round(item[1])))

    def _wrap_like(item, new_pt: tuple[int, int]):
        if isinstance(item, (tuple, list)) and len(item) == 2 and isinstance(item[0], str):
            return (item[0], new_pt)
        return new_pt

    for item in jump_targets:
        jx, jy = _pt_of(item)
        nearest_t_dist = min(
            math.hypot(jx - t.center[0], jy - t.center[1]) for t in valid_targets
        )
        if nearest_t_dist <= max_conn_dist:
            kept.append(item)
            continue

        # Salto periférico sin conexión útil: intentar reubicar a cruce interior hacia objetivo sin cobertura
        uncovered = [
            t for t in valid_targets
            if all(math.hypot(t.center[0] - _pt_of(k)[0], t.center[1] - _pt_of(k)[1]) > max_conn_dist for k in kept)
        ]
        relocated = None
        if uncovered and isinstance(screen, np.ndarray) and screen.size > 0:
            uncovered.sort(
                key=lambda t: float(loot_weights.get(getattr(t, "cls_name", ""), 2.0)),
                reverse=True,
            )
            for cand_t in uncovered:
                tx, ty = int(round(cand_t.center[0])), int(round(cand_t.center[1]))
                if drop_points:
                    p_drop = min(drop_points, key=lambda p: math.hypot(p[0] - tx, p[1] - ty))
                else:
                    p_drop = compute_canonical_diamond_drop((tx, ty), safe_y_max=safe_y_max)
                try:
                    crossings = find_wall_crossings(screen, p_drop, (tx, ty))
                except Exception:
                    crossings = []
                inner = select_best_inner_wall_crossing(
                    crossings, (tx, ty), max_target_dist_px=max_conn_dist, settings_cfg=cfg
                )
                if inner is None:
                    continue
                rx = int(np.clip(inner[0], min_x, max_x))
                ry = int(np.clip(inner[1], min_y, max_y))
                if all(math.hypot(rx - _pt_of(k)[0], ry - _pt_of(k)[1]) >= min_sep for k in kept):
                    relocated = (rx, ry)
                    break

        if relocated is not None:
            reloc_idx += 1
            log.info(
                "🔄 [JUMP RELOCATE] Salto periférico (%d, %d) (dist=%.0f > %.0f px) reubicado a muro interior (%d, %d).",
                jx, jy, nearest_t_dist, max_conn_dist, relocated[0], relocated[1],
            )
            kept.append(_wrap_like(item, relocated))
        else:
            log.info(
                "🗑️ [JUMP PRUNE] Descartando salto periférico (%d, %d) sin conexión a objetivos válidos (dist_min=%.0f > %.0f px).",
                jx, jy, nearest_t_dist, max_conn_dist,
            )

    return kept


def _compute_compartment_jump_targets_with_meta(
    screen: np.ndarray | None,
    detections: list[Detection],
    screen_size: tuple[int, int],
    drop_points: list[tuple[int, int]] | None = None,
    max_jumps_override: int | None = None,
) -> tuple[list[tuple[int, int]], bool]:
    """
    Calcula saltos óptimos mediante segmentación de muros U-Net y optimización de
    cobertura por compartimentos con Beam Search (vision/wall_compartments.py).
    Retorna `(targets, solved_cleanly)`.
    """
    if screen is None or getattr(screen, "size", 0) == 0:
        log.warning("⚠️ Modo 'compartments' / 'coverage_optimizer' activo pero screen es None; delegando a respaldo.")
        return [], False

    from vision.wall_compartments import optimize_jumps

    w, h = screen_size
    cfg = _get_settings()
    save_debug = cfg.get("debug", {}).get("save_debug_images", False)
    loot_weights = cfg.get("attack", {}).get("jump_loot_weights")
    cfg_max_jumps = int(cfg.get("attack", {}).get("max_jumps", 4))
    eff_max_jumps = cfg_max_jumps if max_jumps_override is None else max(0, min(cfg_max_jumps, int(max_jumps_override)))
    if eff_max_jumps <= 0:
        return [], True

    dets_payload = [
        {
            "cls_name": getattr(d, "cls_name", ""),
            "center": getattr(d, "center", (0, 0)),
            "bbox_xyxy": getattr(d, "bbox_xyxy", (0, 0, 0, 0)),
            "confidence": getattr(d, "confidence", 1.0),
        }
        for d in detections
    ]

    res = optimize_jumps(
        img_shape=(h, w),
        base_img=screen,
        detections=dets_payload,
        drop_points=drop_points,
        max_jumps=eff_max_jumps,
        loot_weights=loot_weights,
        generate_debug_overlay=save_debug,
    )

    if res.debug_overlay is not None and save_debug:
        save_debug_image_async(build_dated_capture_path("compartments_debug.png"), res.debug_overlay)

    targets = [(int(round(x)), int(round(y))) for x, y, _ in res.jumps]
    final_cost = getattr(res, "final_cost", None)
    solved_cleanly = isinstance(final_cost, (int, float)) and float(final_cost) <= 0.0
    log.info("🎯 Jump targets calculados con U-Net + Beam Search (total: %d): %s", len(targets), targets)
    return targets, solved_cleanly


def _compute_compartment_jump_targets(
    screen: np.ndarray | None,
    detections: list[Detection],
    screen_size: tuple[int, int],
    drop_points: list[tuple[int, int]] | None = None,
    max_jumps_override: int | None = None,
) -> list[tuple[int, int]]:
    targets, _ = _compute_compartment_jump_targets_with_meta(
        screen,
        detections,
        screen_size,
        drop_points=drop_points,
        max_jumps_override=max_jumps_override,
    )
    return targets


def _supplement_jumps_for_closed_targets(
    screen: np.ndarray,
    selected_jumps: list[tuple[int, int]],
    detections: list[Detection],
    screen_size: tuple[int, int],
    drop_points: list[tuple[int, int]] | None = None,
    max_jumps_override: int | None = None,
    solved_cleanly: bool = False,
) -> list[tuple[int, int]]:
    """
    Si U-Net + Beam Search devolvió pocos saltos respecto al presupuesto (max_jumps)
    y aún quedan objetivos de alto valor cerrados tras muros físicos reales sin cobertura,
    complementa con el cruce interior más cercano al objetivo respetando min_sep y distancia máxima.
    """
    cfg = _get_settings()
    attack_cfg = cfg.get("attack", {})
    max_jumps = int(attack_cfg.get("max_jumps", 4))
    if max_jumps_override is not None:
        max_jumps = min(max_jumps, max(0, int(max_jumps_override)))
    if solved_cleanly or len(selected_jumps) >= max_jumps or screen is None or getattr(screen, "size", 0) == 0:
        return selected_jumps[:max_jumps]

    min_sep = float(attack_cfg.get("min_separation_between_jumps_px", 95.0))
    max_conn_dist = float(attack_cfg.get("min_target_connection_dist_px", 155.0))

    high_value = [
        d for d in detections
        if getattr(d, "cls_name", "") in {"storage_dark", "storage_gold", "storage_elixir", "town_hall"}
    ]
    if not high_value:
        return selected_jumps

    w, h = screen_size
    min_x, max_x = int(0.12 * w), int(0.88 * w)
    safe_y_max = int(attack_cfg.get("safe_drop_y_max", 750))
    min_y, max_y = int(0.14 * h), min(int(0.84 * h), safe_y_max)

    result = list(selected_jumps)
    for d in high_value:
        if len(result) >= max_jumps:
            break
        tx, ty = int(d.center[0]), int(d.center[1])
        if any(math.hypot(tx - jx, ty - jy) < max(160.0, max_conn_dist) for jx, jy in result):
            continue

        if drop_points:
            p_drop = min(drop_points, key=lambda p: math.hypot(p[0] - tx, p[1] - ty))
        else:
            p_drop = compute_canonical_diamond_drop((tx, ty), safe_y_max=safe_y_max)

        if math.hypot(tx - p_drop[0], ty - p_drop[1]) <= 150.0:
            continue

        try:
            crossings = find_wall_crossings(screen, p_drop, (tx, ty))
        except Exception:
            crossings = []

        best_crossing = select_best_inner_wall_crossing(
            crossings, (tx, ty), max_target_dist_px=max_conn_dist, settings_cfg=cfg
        )
        if best_crossing is None:
            continue

        jx, jy = int(np.clip(best_crossing[0], min_x, max_x)), int(np.clip(best_crossing[1], min_y, max_y))
        if all(math.hypot(jx - sx, jy - sy) >= min_sep for sx, sy in result):
            result.append((jx, jy))
            log.info(
                "🧩 [JUMP SUPPLEMENT] Salto interior en (%d, %d) para compartimento cerrado %s.",
                jx, jy, d.cls_name,
            )

    return result


def compute_adaptive_jump_targets_from_detections(
    detections: list[Detection],
    screen_size: tuple[int, int],
    screen: np.ndarray | None = None,
    drop_points: list[tuple[int, int]] | None = None,
    max_jumps_override: int | None = None,
    apply_geometry_adjustment: bool = False,
    zone_name: str = "CENTRO",
) -> list[tuple[int, int]]:
    """
    Punto de entrada unificado para el cálculo de objetivos de Hechizos de Salto.
    Selecciona el algoritmo según config/settings.json -> attack.jump_placement:
    - 'coverage_optimizer' / 'compartments': U-Net + Beam Search por compartimentos.
    - 'wall_raycast' (por defecto): Detección física real de muros mediante OpenCV raycasting de aristas.
    - 'cluster_intersections': Intersección de muros compartidos y máxima cobertura.
    - 'legacy_quadrant': Heurística heredada de proyección por cuadrantes.
    """
    cfg = _get_settings()
    mode = cfg.get("attack", {}).get("jump_placement", "wall_raycast")
    if max_jumps_override is not None and int(max_jumps_override) <= 0:
        return []

    def _finalize(raw_targets: list) -> list:
        filtered = filter_and_relocate_peripheral_jumps(
            raw_targets,
            detections=detections,
            screen=screen,
            screen_size=screen_size,
            drop_points=drop_points,
            settings_cfg=cfg,
        )
        capped = filtered[:int(max_jumps_override)] if max_jumps_override is not None else filtered
        if apply_geometry_adjustment:
            return adjust_jump_targets_geometry(
                capped, detections=detections, screen_size=screen_size, zone_name=zone_name, settings_cfg=cfg
            )
        return capped

    if mode in {"coverage_optimizer", "compartments"}:
        if screen is not None:
            targets, solved_cleanly = _compute_compartment_jump_targets_with_meta(
                screen, detections, screen_size, drop_points=drop_points, max_jumps_override=max_jumps_override
            )
            if targets:
                supp = _supplement_jumps_for_closed_targets(
                    screen,
                    targets,
                    detections,
                    screen_size,
                    drop_points=drop_points,
                    max_jumps_override=max_jumps_override,
                    solved_cleanly=solved_cleanly,
                )
                return _finalize(supp)
            log.warning("⚠️ Modo %s no devolvió saltos; ejecutando respaldo wall_raycast.", mode)
        else:
            log.warning("⚠️ Modo %s activo pero screen es None; usando respaldo wall_raycast.", mode)

        if screen is not None:
            targets = _compute_wall_raycast_jump_targets(
                screen, detections, screen_size, max_jumps_override=max_jumps_override
            )
            if targets:
                return _finalize(targets)
        return _finalize(_compute_cluster_intersection_jump_targets(detections, screen_size, max_jumps_override=max_jumps_override))

    if mode == "wall_raycast":
        if screen is not None:
            targets = _compute_wall_raycast_jump_targets(
                screen, detections, screen_size, max_jumps_override=max_jumps_override
            )
            if targets:
                return _finalize(targets)
            log.warning("⚠️ Wall raycast no devolvió saltos; ejecutando respaldo cluster_intersections.")
        else:
            log.warning("⚠️ Modo wall_raycast activo pero screen es None; usando respaldo cluster_intersections.")
        return _finalize(_compute_cluster_intersection_jump_targets(detections, screen_size, max_jumps_override=max_jumps_override))

    elif mode == "legacy_quadrant":
        return _finalize(_compute_legacy_quadrant_jump_targets(detections, screen_size))

    return _finalize(_compute_cluster_intersection_jump_targets(detections, screen_size, max_jumps_override=max_jumps_override))


def plan_flank_jump_crossings(
    screen: np.ndarray,
    p_drop: tuple[int, int],
    p_target: tuple[int, int],
    **kwargs,
) -> list[tuple[int, int]]:
    """
    Calcula los puntos de cruce de muros para vistas de flanco delegando al planificador.
    """
    return find_wall_crossings(screen, p_drop, p_target, **kwargs)


def prioritize_jump_targets_by_accessibility(
    classified_targets: list,
    max_jumps: int = 4,
    exclusion_radius_px: float = 220.0,
    cover_radius_px: float = 180.0,
    max_storage_dist_px: float = 260.0,
    outer_border_dist_px: float = 130.0,
) -> list[tuple[str, tuple[int, int]]]:
    """
    Prioriza puntos de Salto exclusivamente sobre `first_wall_point` de objetivos Tier 1/2
    con validación estricta de puenteo real:
      1. Requiere `drop_point` válido conectado sin muros previos (`tier in (1, 2)`).
      2. Requiere al menos un almacén/TH a <= `max_storage_dist_px` (260 px) detrás del muro.
      3. Si `tier == 1` y `dist(drop_point, base) <= 130 px`, reserva el Salto solo si cubre
         >= 2 almacenes/TH (de lo contrario se prioriza 1 Rompemuros).
    """
    if max_jumps <= 0 or not classified_targets:
        return []

    high_value_classes = {"storage_dark", "storage_gold", "storage_elixir", "town_hall"}
    tier12_targets = [t for t in classified_targets if getattr(t, "tier", 0) in (1, 2)]
    if not tier12_targets:
        return []

    scored: list[tuple[tuple[int, int, int, int], str, tuple[int, int]]] = []
    for t in tier12_targets:
        fwp = getattr(t, "first_wall_point", None)
        drop_pt = getattr(t, "drop_point", None)
        if fwp is None or drop_pt is None:
            continue
        fx, fy = int(fwp[0]), int(fwp[1])

        high_value_behind = [
            other for other in tier12_targets
            if getattr(other, "cls_name", "") in high_value_classes
            and math.hypot(other.center[0] - fx, other.center[1] - fy) <= max_storage_dist_px
        ]
        if not high_value_behind:
            continue

        base_pt = getattr(t, "base_point", None) or getattr(t, "center", (fx, fy))
        dist_drop_base = math.hypot(drop_pt[0] - base_pt[0], drop_pt[1] - base_pt[1])
        if getattr(t, "tier", 0) == 1 and dist_drop_base <= outer_border_dist_px and len(high_value_behind) < 2:
            continue

        covered_count = len([
            other for other in tier12_targets
            if math.hypot(other.center[0] - fx, other.center[1] - fy) <= cover_radius_px
        ])
        is_priority_core = 1 if getattr(t, "cls_name", "") in {"storage_dark", "town_hall"} else 0
        score = (
            len(high_value_behind),
            max(1, covered_count),
            int(getattr(t, "tier", 1)),
            is_priority_core,
        )
        scored.append((score, f"Salto T{t.tier} {t.cls_name}", (fx, fy)))

    scored.sort(key=lambda item: item[0], reverse=True)

    selected: list[tuple[str, tuple[int, int]]] = []
    for _, label, pt in scored:
        if len(selected) >= max_jumps:
            break
        if any(math.hypot(pt[0] - sx, pt[1] - sy) < exclusion_radius_px for _, (sx, sy) in selected):
            continue
        selected.append((label, pt))

    return selected
