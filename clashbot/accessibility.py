"""
clashbot/accessibility.py
Mapa local de accesibilidad por Tiers (Tier 0 / Tier 1 / Tier 2) mediante raycast.

Para cada detección YOLO, toma su base isométrica y traza un abanico local de 7 rayos
desde los puntos candidatos del borde de `deploy_mask` (±15° / radio local ±140 px),
contando cuántas franjas reales de muro cruza cada rayo (fusionando micro-huecos <= 2 px
e ignorando motas de ruido <= 2 px).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable, Optional, Tuple
import cv2
import numpy as np


TIER_0 = 0
TIER_1 = 1
TIER_2 = 2

# Límites normalizados por defecto para enmascarar zonas de HUD no desplegables (en fracciones de W, H)
DEFAULT_HUD_ZONES: dict[str, tuple[float, float, float, float]] = {
    "bottom_bar": (0.0, 0.79, 1.0, 1.0),          # Barra inferior de tropas/hechizos
    "top_left_loot": (0.0, 0.0, 0.23, 0.25),      # Botín disponible / info rival
    "top_right_resources": (0.78, 0.0, 1.0, 0.22),# Recursos propios
    "end_battle_btn": (0.0, 0.52, 0.14, 0.70),    # Botón End Battle
    "next_btn": (0.82, 0.50, 1.0, 0.70),          # Botón Next
}


@dataclass
class AccessibilityContext:
    """Contexto preprocesado de máscaras para raycast local."""
    deploy_mask: np.ndarray         # uint8 (H, W) >0 = desplegable
    wall_mask: np.ndarray           # uint8 (H, W) >0 = muro original
    closed_wall_mask: np.ndarray    # uint8 (H, W) 0/255 tras MORPH_CLOSE
    closed_wall_scaled: np.ndarray  # uint8 (sh, sw) 0/255 tras MORPH_CLOSE
    deploy_boundary_pts: np.ndarray # int32 (N, 2) coordenadas (x, y) en resolución original
    scale: float
    wall_coverage_ratio: float
    wall_mask_empty: bool


@dataclass
class ClassifiedTarget:
    """Objetivo YOLO enriquecido con su Tier de accesibilidad, drop_point y primer impacto de muro."""
    detection: Any
    cls_name: str
    confidence: float
    bbox_xyxy: Tuple[int, int, int, int]
    center: Tuple[int, int]
    base_point: Tuple[int, int]
    tier: int
    wall_layers: int
    drop_point: Optional[Tuple[int, int]]
    first_wall_point: Optional[Tuple[int, int]]
    distance_px: float


@dataclass
class TargetClassificationResult:
    """Resultado completo de clasificación de objetivos por raycast local."""
    targets: list[ClassifiedTarget]
    context: AccessibilityContext
    tier_counts: dict[int, int]
    wall_mask_empty: bool


def no_deploy_to_deploy_mask(no_deploy_mask: np.ndarray) -> np.ndarray:
    """Convierte una máscara de DeployZoneDetector (1=prohibido, 0=desplegable) a deploy_mask (>0=desplegable)."""
    return (no_deploy_mask == 0).astype(np.uint8) * 255


def _resize_mask_preserve_thin(mask: np.ndarray, size_wh: Tuple[int, int]) -> np.ndarray:
    """Redimensiona una máscara binaria preservando muros delgados mediante INTER_AREA > 0."""
    u8 = (mask > 0).astype(np.uint8) * 255
    if (mask.shape[1], mask.shape[0]) == size_wh:
        return u8
    resized = cv2.resize(u8, size_wh, interpolation=cv2.INTER_AREA)
    return (resized > 0).astype(np.uint8) * 255


def _make_odd_kernel(size_px: int) -> np.ndarray:
    k = max(1, int(size_px))
    if k % 2 == 0:
        k += 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _extract_bbox_and_meta(det: Any) -> tuple[str, float, tuple[int, int, int, int], tuple[int, int]]:
    """Extrae metadatos tanto de objetos Detection como de dicts compatibles."""
    if isinstance(det, dict):
        cls_name = str(det.get("cls_name", det.get("class", "unknown")))
        conf = float(det.get("confidence", det.get("conf", 0.0)))
        x1, y1, x2, y2 = [int(v) for v in det["bbox_xyxy"]]
        cx, cy = det.get("center", ((x1 + x2) // 2, (y1 + y2) // 2))
        return cls_name, conf, (x1, y1, x2, y2), (int(cx), int(cy))

    cls_name = str(getattr(det, "cls_name", "unknown"))
    conf = float(getattr(det, "confidence", 0.0))
    x1, y1, x2, y2 = [int(v) for v in det.bbox_xyxy]
    center = getattr(det, "center", ((x1 + x2) // 2, (y1 + y2) // 2))
    return cls_name, conf, (x1, y1, x2, y2), (int(center[0]), int(center[1]))


def _compute_deploy_boundary_points(deploy_mask: np.ndarray) -> np.ndarray:
    """Extrae coordenadas (x, y) del borde de deploy_mask en resolución original."""
    u8 = (deploy_mask > 0).astype(np.uint8)
    if not np.any(u8):
        return np.empty((0, 2), dtype=np.int32)
    kernel = np.ones((3, 3), dtype=np.uint8)
    eroded = cv2.erode(u8, kernel, iterations=1)
    boundary = (u8 > 0) & (eroded == 0)
    ys, xs = np.nonzero(boundary)
    if ys.size == 0:
        ys, xs = np.nonzero(u8 > 0)
    return np.column_stack((xs, ys)).astype(np.int32)


def apply_hud_mask(
    deploy_mask: np.ndarray,
    hud_zones: Optional[dict[str, tuple[float, float, float, float]]] = None,
) -> np.ndarray:
    """Enmascara a 0 las zonas de HUD de `deploy_mask` usando límites normalizados configurables."""
    masked = (deploy_mask > 0).astype(np.uint8) * 255
    h, w = masked.shape[:2]
    zones = DEFAULT_HUD_ZONES if hud_zones is None else hud_zones
    for x1_f, y1_f, x2_f, y2_f in zones.values():
        x1 = max(0, min(w, int(round(x1_f * w))))
        y1 = max(0, min(h, int(round(y1_f * h))))
        x2 = max(0, min(w, int(round(x2_f * w))))
        y2 = max(0, min(h, int(round(y2_f * h))))
        if x2 > x1 and y2 > y1:
            masked[y1:y2, x1:x2] = 0
    return masked


def prepare_accessibility_context(
    deploy_mask: np.ndarray,
    wall_mask: np.ndarray,
    scale: float = 0.5,
    close_kernel_px: int = 5,
    hud_zones: Optional[dict[str, tuple[float, float, float, float]]] = None,
) -> AccessibilityContext:
    """Preprocesa deploy_mask y wall_mask a `scale=0.5` con MORPH_CLOSE ligero (`close_kernel_px=5`)."""
    if deploy_mask is None or wall_mask is None:
        raise ValueError("deploy_mask y wall_mask no pueden ser None")
    if deploy_mask.shape[:2] != wall_mask.shape[:2]:
        raise ValueError(
            f"Dimensiones incompatibles: deploy_mask={deploy_mask.shape[:2]} vs wall_mask={wall_mask.shape[:2]}"
        )
    if scale <= 0.0 or scale > 1.0:
        raise ValueError(f"scale debe estar en (0, 1], recibido: {scale}")

    orig_h, orig_w = wall_mask.shape[:2]
    sw = max(1, int(round(orig_w * scale)))
    sh = max(1, int(round(orig_h * scale)))

    wall_u8 = (wall_mask > 0).astype(np.uint8) * 255
    wall_coverage_ratio = float(np.count_nonzero(wall_u8) / max(1, wall_u8.size))
    wall_mask_empty = wall_coverage_ratio < 0.003

    wall_small = _resize_mask_preserve_thin(wall_u8, (sw, sh))
    if close_kernel_px > 1:
        close_kernel = _make_odd_kernel(close_kernel_px)
        closed_wall_small = cv2.morphologyEx(wall_small, cv2.MORPH_CLOSE, close_kernel)
    else:
        closed_wall_small = wall_small
    closed_wall_small = (closed_wall_small > 0).astype(np.uint8) * 255

    if (orig_w, orig_h) == (sw, sh):
        closed_wall_full = closed_wall_small.copy()
    else:
        closed_wall_full = cv2.resize(
            closed_wall_small,
            (orig_w, orig_h),
            interpolation=cv2.INTER_NEAREST,
        )

    deploy_u8 = apply_hud_mask(deploy_mask, hud_zones=hud_zones)
    boundary_pts = _compute_deploy_boundary_points(deploy_u8)

    return AccessibilityContext(
        deploy_mask=deploy_u8,
        wall_mask=wall_u8,
        closed_wall_mask=closed_wall_full,
        closed_wall_scaled=closed_wall_small,
        deploy_boundary_pts=boundary_pts,
        scale=float(scale),
        wall_coverage_ratio=wall_coverage_ratio,
        wall_mask_empty=wall_mask_empty,
    )


def _select_local_fan_candidates(
    boundary_pts: np.ndarray,
    base_pt: Tuple[int, int],
    num_candidates: int = 7,
    max_angle_deg: float = 15.0,
    local_radius_px: float = 140.0,
) -> list[Tuple[int, int]]:
    """
    Selecciona el punto más cercano en `boundary_pts` y genera un abanico local de hasta
    `num_candidates` puntos sobre ese borde dentro de ±15° (o radio local ±140 px).
    """
    if boundary_pts.shape[0] == 0:
        return []

    bx, by = base_pt
    dx = boundary_pts[:, 0].astype(np.float64) - bx
    dy = boundary_pts[:, 1].astype(np.float64) - by
    dist2_base = dx * dx + dy * dy
    nearest_idx = int(np.argmin(dist2_base))
    nx, ny = int(boundary_pts[nearest_idx, 0]), int(boundary_pts[nearest_idx, 1])

    base_angle = math.atan2(ny - by, nx - bx)
    angles = np.arctan2(dy, dx)
    ang_diff = (angles - base_angle + math.pi) % (2.0 * math.pi) - math.pi

    dnx = boundary_pts[:, 0].astype(np.float64) - nx
    dny = boundary_pts[:, 1].astype(np.float64) - ny
    dist_nearest = np.hypot(dnx, dny)

    max_rad = math.radians(max_angle_deg)
    local_mask = (dist_nearest <= local_radius_px) & (np.abs(ang_diff) <= max_rad)
    if int(np.count_nonzero(local_mask)) < num_candidates:
        local_mask = dist_nearest <= local_radius_px

    local_indices = np.nonzero(local_mask)[0]
    if local_indices.size == 0:
        return [(nx, ny)]

    # Ordenar por diferencia angular para muestrear uniformemente a lo largo del borde local
    order = np.argsort(ang_diff[local_indices])
    sorted_indices = local_indices[order]

    if sorted_indices.size <= num_candidates:
        chosen = sorted_indices.tolist()
    else:
        picks = np.linspace(0, sorted_indices.size - 1, num_candidates, dtype=int)
        chosen = sorted_indices[picks].tolist()

    if nearest_idx not in chosen:
        if len(chosen) >= num_candidates:
            chosen[len(chosen) // 2] = nearest_idx
        else:
            chosen.append(nearest_idx)

    return [(int(boundary_pts[i, 0]), int(boundary_pts[i, 1])) for i in chosen]


def _count_wall_layers_on_ray(
    closed_wall_scaled: np.ndarray,
    start_orig: Tuple[int, int],
    end_orig: Tuple[int, int],
    scale: float,
    max_gap_px: int = 2,
    min_wall_px: int = 3,
    corridor_offsets: tuple[int, ...] = (-1, 0, 1),
) -> tuple[int, Optional[Tuple[int, int]]]:
    """
    Traza un rayo como corredor de 3 px de ancho (desplazamiento perpendicular [-1, 0, +1] px
    en espacio escalado, tomando ANY/máximo sobre el ancho del corredor) y cuenta las franjas
    reales de muro cruzadas:
      - Fusiona micro-huecos internos de <= `max_gap_px` dentro de una misma franja.
      - Ignora motas de ruido de < `min_wall_px` (<= 2 px) de grosor.
    Retorna `(wall_layers, first_wall_point_orig)`.
    """
    sh, sw = closed_wall_scaled.shape[:2]
    sx = start_orig[0] * scale
    sy = start_orig[1] * scale
    ex = end_orig[0] * scale
    ey = end_orig[1] * scale

    dx = ex - sx
    dy = ey - sy
    ray_len = math.hypot(dx, dy)
    steps = max(2, int(math.ceil(ray_len)) + 1)
    base_xs = np.linspace(sx, ex, steps)
    base_ys = np.linspace(sy, ey, steps)

    # Vector normal unitario perpendicular al rayo
    if ray_len > 1e-6:
        nx = -dy / ray_len
        ny = dx / ray_len
    else:
        nx, ny = 0.0, 0.0

    hits = np.zeros(steps, dtype=np.uint8)
    for off in corridor_offsets:
        xs_o = np.clip(np.rint(base_xs + off * nx).astype(int), 0, sw - 1)
        ys_o = np.clip(np.rint(base_ys + off * ny).astype(int), 0, sh - 1)
        hits |= (closed_wall_scaled[ys_o, xs_o] > 0).astype(np.uint8)

    xs = np.clip(np.rint(base_xs).astype(int), 0, sw - 1)
    ys = np.clip(np.rint(base_ys).astype(int), 0, sh - 1)
    if not np.any(hits):
        return 0, None

    # 1. Fusionar micro-huecos internos de <= max_gap_px entre píxeles de muro
    n = hits.size
    i = 0
    while i < n:
        if hits[i] == 0:
            j = i
            while j < n and hits[j] == 0:
                j += 1
            # Solo es hueco interno si tiene muro antes y después
            if i > 0 and j < n and (j - i) <= max_gap_px:
                hits[i:j] = 1
            i = j
        else:
            i += 1

    # 2. Contar franjas reales de muro (>= min_wall_px) e ignorar motas <= 2 px
    layers = 0
    first_wall_idx: Optional[int] = None
    i = 0
    while i < n:
        if hits[i] == 1:
            j = i
            while j < n and hits[j] == 1:
                j += 1
            if (j - i) >= min_wall_px:
                layers += 1
                if first_wall_idx is None:
                    first_wall_idx = i
            i = j
        else:
            i += 1

    if first_wall_idx is None:
        return 0, None

    fw_x = int(round(xs[first_wall_idx] / scale))
    fw_y = int(round(ys[first_wall_idx] / scale))
    return layers, (fw_x, fw_y)


def classify_targets(
    detections: Iterable[Any],
    deploy_mask: np.ndarray,
    wall_mask: np.ndarray,
    scale: float = 0.5,
    close_kernel_px: int = 5,
    num_fan_rays: int = 7,
    max_angle_deg: float = 15.0,
    local_radius_px: float = 140.0,
    hud_zones: Optional[dict[str, tuple[float, float, float, float]]] = None,
) -> TargetClassificationResult:
    """
    Clasifica detecciones YOLO mediante raycast local desde un abanico de 7 candidatos en
    el borde de `deploy_mask` (enmascarando zonas de HUD) hacia la base isométrica.
    """
    ctx = prepare_accessibility_context(
        deploy_mask=deploy_mask,
        wall_mask=wall_mask,
        scale=scale,
        close_kernel_px=close_kernel_px,
        hud_zones=hud_zones,
    )

    h, w = ctx.deploy_mask.shape[:2]
    targets: list[ClassifiedTarget] = []
    tier_counts = {TIER_0: 0, TIER_1: 0, TIER_2: 0}

    for det in detections:
        cls_name, conf, (x1, y1, x2, y2), (cx, cy) = _extract_bbox_and_meta(det)

        base_x = max(0, min(w - 1, int(cx)))
        base_y = max(0, min(h - 1, int(round(y1 + 0.72 * (y2 - y1)))))
        base_pt = (base_x, base_y)

        if ctx.deploy_mask[base_y, base_x] > 0:
            best_tier = TIER_0
            best_layers = 0
            best_drop: Optional[Tuple[int, int]] = base_pt
            best_first_wall: Optional[Tuple[int, int]] = None
            best_dist = 0.0
        else:
            candidates = _select_local_fan_candidates(
                ctx.deploy_boundary_pts,
                base_pt=base_pt,
                num_candidates=num_fan_rays,
                max_angle_deg=max_angle_deg,
                local_radius_px=local_radius_px,
            )

            if not candidates:
                best_tier = TIER_2
                best_layers = 2
                best_drop = None
                best_first_wall = None
                best_dist = float("inf")
            else:
                best_key: Optional[tuple[int, float]] = None
                best_layers = 0
                best_drop = candidates[0]
                best_first_wall = None
                best_dist = float("inf")

                for cand in candidates:
                    dist_px = float(math.hypot(cand[0] - base_x, cand[1] - base_y))
                    layers, first_wall = _count_wall_layers_on_ray(
                        ctx.closed_wall_scaled,
                        start_orig=cand,
                        end_orig=base_pt,
                        scale=ctx.scale,
                    )
                    key = (layers, dist_px)
                    if best_key is None or key < best_key:
                        best_key = key
                        best_layers = layers
                        best_drop = cand
                        best_first_wall = first_wall
                        best_dist = dist_px

                best_tier = min(best_layers, TIER_2)

        tier_counts[best_tier] = tier_counts.get(best_tier, 0) + 1
        targets.append(
            ClassifiedTarget(
                detection=det,
                cls_name=cls_name,
                confidence=conf,
                bbox_xyxy=(x1, y1, x2, y2),
                center=(cx, cy),
                base_point=base_pt,
                tier=best_tier,
                wall_layers=best_layers,
                drop_point=best_drop,
                first_wall_point=best_first_wall,
                distance_px=best_dist,
            )
        )

    return TargetClassificationResult(
        targets=targets,
        context=ctx,
        tier_counts=tier_counts,
        wall_mask_empty=ctx.wall_mask_empty,
    )
