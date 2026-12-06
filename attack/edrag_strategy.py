"""
attack/edrag_strategy.py
Estrategia de ataque autónoma: Dragones Eléctricos + Aceleraciones (Haste) / Furias escalonadas.
Enfocada en barrido horizontal/diagonal por el mejor borde, empuje rápido con Haste
hacia objetivos vivos sin encimar círculos y salida ágil tras meta o estancamiento.
"""
from __future__ import annotations

import os
import math
import time
import random
import datetime
import cv2
import numpy as np

from core.device import Device
from core.vision import Vision, build_dated_capture_path, save_debug_image_async
from humanizer.behavior import HumanBehavior
from core.logger import get_logger
from core.config import SETTINGS
from vision.army_checker import ArmyChecker
from vision.hud import get_battle_hud_mask

log = get_logger("edrag_strategy")

DIAMOND_EDGES = ("NE", "NO", "SE", "SO")

# Segmentos de referencia de los 4 lados del diamante para cálculo de distancia a objetivos
# En resolución estándar 2400x1080 (centro aproximado ~ 1220, 500)
DIAMOND_EDGE_SEGMENTS: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {
    "NO": ((1020, 145), (680, 360)),   # Noroeste (arriba-izquierda)
    "NE": ((1420, 145), (1760, 360)),  # Noreste (arriba-derecha)
    "SO": ((1080, 830), (680, 620)),   # Suroeste (abajo-izquierda)
    "SE": ((1360, 830), (1760, 620)),  # Sureste (abajo-derecha)
}

# Plantillas de puntos de despliegue para cada borde del diamante
EDGE_DEPLOYMENT_TEMPLATES: dict[str, dict] = {
    "NO": {
        "corners": ((1020, 145), (680, 360)),
        "center_drops": [(945, 155), (860, 200)],
        "hero_anchor": (945, 155),
        "opening_rages": [(1100, 260), (1300, 260), (1200, 200)],
    },
    "NE": {
        "corners": ((1420, 145), (1760, 360)),
        "center_drops": [(1455, 160), (1540, 200)],
        "hero_anchor": (1455, 160),
        "opening_rages": [(1300, 260), (1450, 320), (1200, 200)],
    },
    "SO": {
        "corners": ((1080, 830), (680, 620)),
        "center_drops": [(950, 780), (850, 720)],
        "hero_anchor": (950, 780),
        "opening_rages": [(1100, 720), (950, 660), (1200, 780)],
    },
    "SE": {
        "corners": ((1360, 830), (1760, 620)),
        "center_drops": [(1450, 780), (1550, 720)],
        "hero_anchor": (1450, 780),
        "opening_rages": [(1300, 720), (1450, 660), (1200, 780)],
    },
}


class EDragStrategy:
    """Implementa la secuencia de ataque EDrag Rush con selector de borde inteligente y funnel."""

    def __init__(
        self,
        device: Device,
        vision: Vision,
        human: HumanBehavior | None = None,
        army_checker: ArmyChecker | None = None,
    ):
        self.device = device
        self.vision = vision
        self.human = human or HumanBehavior()
        self.army = army_checker or ArmyChecker(self.vision)
        self.w = device.width
        self.h = device.height

        cfg = SETTINGS.get("attack", {}).get("edrag_rush", {})
        self.zoom_mode = str(cfg.get("zoom_mode", "half")).lower()
        self.use_horizontal_sweep = bool(cfg.get("use_horizontal_sweep", True))
        self.sweep_points_per_side = max(3, int(cfg.get("sweep_points_per_side", 5)))
        self.sweep_stroke_duration_sec = float(cfg.get("sweep_stroke_duration_sec", 1.15))
        self.sweep_anchor_sec = float(cfg.get("sweep_anchor_sec", 0.45))
        self.progressive_pan_enabled = bool(cfg.get("progressive_pan_enabled", True))
        self.progressive_pan_step_rel = float(cfg.get("progressive_pan_step_rel", 0.16))
        self.progressive_pan_max_total_rel = float(cfg.get("progressive_pan_max_total_rel", 0.42))
        self.progressive_pan_duration_sec = float(cfg.get("progressive_pan_duration_sec", 0.42))
        self.initial_edge_follow_pan_enabled = bool(cfg.get("initial_edge_follow_pan_enabled", True))
        self.prefer_haste_over_rage = bool(cfg.get("prefer_haste_over_rage", True))
        raw_waves = cfg.get("haste_wave_counts", [3, 3, 2])
        self.haste_wave_counts = [max(1, int(c)) for c in raw_waves] if raw_waves else [3, 3, 2]
        self.haste_wave_delay_sec = float(cfg.get("haste_wave_delay_sec", 4.2))
        self.min_haste_separation_px = float(cfg.get("min_haste_separation_px", 195.0))
        self.haste_cleared_radius_px = float(cfg.get("haste_cleared_radius_px", 95.0))
        self.haste_advance_step_px = float(cfg.get("haste_advance_step_px", 180.0))
        self.rage_opening_count = int(cfg.get("rage_opening_count", 2))
        self.rage_core_delay_sec = float(cfg.get("rage_core_delay_sec", 10.0))
        self.hero_ability_delay_sec = float(cfg.get("hero_ability_delay_sec", 2.0))
        self.funnel_wait_sec = float(cfg.get("funnel_wait_sec", 2.5))
        self.default_edge = str(cfg.get("default_edge", "NO")).upper()
        if self.default_edge not in DIAMOND_EDGES:
            self.default_edge = "NO"
        self.min_drop_separation_px = float(cfg.get("min_drop_separation_px", 28.0))
        self.tap_jitter_px = int(cfg.get("tap_jitter_px", 6))
        self.delay_jitter_spread = float(cfg.get("delay_jitter_spread", 0.12))

        self._last_detections = []
        self._last_yolo_ok: bool | None = None
        self._yolo_circuit_open: bool = False
        self._last_edge_scores: dict[str, float] = {}
        self.selected_edge = self.default_edge
        self._damage_reader = None
        self._resource_reader = None
        self._early_exit_triggered: bool = False
        self._allow_early_surrender: bool = False
        self._early_exit_reason: str = ""
        self._combat_deploy_start_ts: float | None = None
        self._last_damage_pct: int | None = None
        self._last_damage_increase_ts: float | None = None
        self._cumulative_pan_rel: tuple[float, float] = (0.0, 0.0)
        self._cumulative_view_shift_px: tuple[int, int] = (0, 0)
        self._last_haste_world_points: list[tuple[int, int]] = []

    def _safe_bounds(self) -> tuple[int, int, int, int]:
        x_max = max(120, min(2280, self.w - 120))
        cfg_ymax = int(SETTINGS.get("attack", {}).get("safe_drop_y_max", 750))
        y_max = max(140, min(845, cfg_ymax, self.h - 140))
        return (120, 140, x_max, y_max)

    def _village_center(self) -> tuple[float, float]:
        attack_cfg = SETTINGS.get("attack", {})
        sx = self.w / 2400.0
        sy = self.h / 1080.0
        cx = float(attack_cfg.get("canonical_center_x", 1220)) * sx
        cy = float(attack_cfg.get("canonical_center_y", 500)) * sy
        return (cx, cy)

    def _get_damage_reader(self):
        if self._damage_reader is None:
            try:
                from vision.damage_reader import DamageReader
                self._damage_reader = DamageReader()
            except Exception as e:
                log.debug("No se pudo inicializar DamageReader en EDragStrategy: %s", e)
        return self._damage_reader

    def _get_resource_reader(self):
        if getattr(self, "_resource_reader", None) is None:
            try:
                from vision.resource_reader import ResourceReader
                self._resource_reader = ResourceReader(self.vision)
            except Exception as e:
                log.debug("No se pudo inicializar ResourceReader en EDragStrategy: %s", e)
        return self._resource_reader

    def _scale_pt(self, pt: tuple[float, float]) -> tuple[int, int]:
        sx = self.w / 2400.0
        sy = self.h / 1080.0
        return (int(round(pt[0] * sx)), int(round(pt[1] * sy)))

    def _validate_battle_point(
        self,
        pt: tuple[int, int],
        hud_mask: np.ndarray,
        safe_bounds: tuple[int, int, int, int],
        dz=None,
        dz_mask: np.ndarray | None = None,
        previous_points: list[tuple[int, int]] | None = None,
        min_sep_px: float = 0.0,
        jitter_px: int = 0,
    ) -> tuple[int, int]:
        """Valida un punto contra bounds seguros, HUD (incl. franja inferior central) y DeployZoneDetector."""
        xmin, ymin, xmax, ymax = safe_bounds
        cx = int(np.clip(int(round(pt[0])), xmin, xmax))
        cy = int(np.clip(int(round(pt[1])), ymin, ymax))

        def _is_legal(px: int, py: int) -> bool:
            if not (xmin <= px <= xmax and ymin <= py <= ymax):
                return False
            if hud_mask is not None and 0 <= py < hud_mask.shape[0] and 0 <= px < hud_mask.shape[1]:
                if hud_mask[py, px] > 0:
                    return False
            if dz is not None and dz_mask is not None:
                if not dz.is_point_deployable(px, py, mask=dz_mask, safety_margin_px=15):
                    return False
            return True

        if dz is not None and dz_mask is not None and not dz.is_point_deployable(cx, cy, mask=dz_mask, safety_margin_px=15):
            cx, cy = dz.find_closest_deployable_point(cx, cy, margin_px=25, mask=dz_mask, safe_bounds=safe_bounds)
            cx = int(np.clip(cx, xmin, xmax))
            cy = int(np.clip(cy, ymin, ymax))

        # Si sigue dentro de HUD, empujar hacia el interior/arriba seguro
        if hud_mask is not None and 0 <= cy < hud_mask.shape[0] and 0 <= cx < hud_mask.shape[1]:
            if hud_mask[cy, cx] > 0:
                while cy > ymin and hud_mask[cy, cx] > 0:
                    cy = max(ymin, cy - 12)

        return HumanBehavior.enforce_min_separation(
            (cx, cy),
            previous_points=previous_points,
            min_dist_px=min_sep_px,
            bounds=safe_bounds,
            jitter_px=jitter_px,
            validator=_is_legal,
        )

    @staticmethod
    def _point_to_segment_distance(
        px: float, py: float,
        ax: float, ay: float,
        bx: float, by: float,
    ) -> float:
        """Calcula la distancia euclidiana mínima entre un punto P y un segmento de línea AB."""
        dx = bx - ax
        dy = by - ay
        seg_len_sq = dx * dx + dy * dy
        if seg_len_sq < 1e-6:
            return float(np.hypot(px - ax, py - ay))
        t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len_sq))
        proj_x = ax + t * dx
        proj_y = ay + t * dy
        return float(np.hypot(px - proj_x, py - proj_y))

    @staticmethod
    def _get_target_weight(cls_name: str) -> float:
        """
        Asigna peso ponderado según el tipo de objetivo:
        - town_hall: mayor peso (4.0)
        - almacenes (storage_*): peso alto (3.0)
        - otros (recolectores, etc.): peso base (1.0)
        """
        cls_lower = (cls_name or "").lower()
        if "town_hall" in cls_lower:
            return 4.0
        if "storage" in cls_lower:
            return 3.0
        return 1.0

    def filter_detections_by_config(
        self,
        detections: list,
        target_resource: str | None = None,
        include_town_hall: bool | None = None,
    ) -> list:
        """
        Filtra las detecciones según target_resource e include_town_hall leídos de la configuración.
        """
        if not detections:
            return []

        if target_resource is None:
            target_resource = (
                SETTINGS.get("attack", {}).get("target_resource")
                or SETTINGS.get("loot_criteria", {}).get("target_resource", "all")
            )
        if include_town_hall is None:
            include_town_hall = (
                SETTINGS.get("attack", {}).get("include_town_hall")
                if SETTINGS.get("attack", {}).get("include_town_hall") is not None
                else SETTINGS.get("loot_criteria", {}).get("include_town_hall", True)
            )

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

        filtered = []
        for d in detections:
            cls_name = getattr(d, "cls_name", None)
            if cls_name is None and isinstance(d, dict):
                cls_name = d.get("cls_name", "")
            if cls_name in allowed:
                filtered.append(d)

        return filtered

    def score_diamond_edges(
        self,
        detections: list,
    ) -> dict[str, float]:
        """
        Puntúa los 4 lados del diamante (NE, NO, SE, SO) según cercanía y densidad de objetivos detectados.
        Mayor peso a almacenes (3.0) y town_hall (4.0).
        """
        scores = {edge: 0.0 for edge in DIAMOND_EDGES}
        if not detections:
            return scores

        for d in detections:
            center = getattr(d, "center", None)
            if center is None:
                bbox = getattr(d, "bbox_xyxy", None)
                if bbox is not None and len(bbox) == 4:
                    center = ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)
                elif isinstance(d, dict) and "center" in d:
                    center = d["center"]
                elif isinstance(d, dict) and "bbox_xyxy" in d:
                    bx = d["bbox_xyxy"]
                    center = ((bx[0] + bx[2]) / 2.0, (bx[1] + bx[3]) / 2.0)

            if center is None:
                continue

            cls_name = getattr(d, "cls_name", "")
            if not cls_name and isinstance(d, dict):
                cls_name = d.get("cls_name", "")

            weight = self._get_target_weight(cls_name)

            for edge, (pt_a, pt_b) in DIAMOND_EDGE_SEGMENTS.items():
                dist = self._point_to_segment_distance(
                    center[0], center[1],
                    pt_a[0], pt_a[1],
                    pt_b[0], pt_b[1],
                )
                proximity = max(0.0, 1.0 - (dist / 1000.0))
                scores[edge] += weight * proximity

        return scores

    def select_best_edge(
        self,
        screen=None,
        detections: list | None = None,
        target_resource: str | None = None,
        include_town_hall: bool | None = None,
    ) -> tuple[str, dict[str, float]]:
        """
        Evalúa y selecciona el mejor borde del diamante con YOLO:
        1. Ejecuta YOLO sobre 'screen' o toma las detecciones provistas.
        2. Filtra detecciones según target_resource e include_town_hall.
        3. Puntúa los 4 lados (NE, NO, SE, SO) por cercanía, densidad y peso de objetivo.
        4. Elige el lado con mayor puntaje.
        5. Respaldo ciego (Fallback): Si YOLO devuelve 0 detecciones o falla,
           usa automáticamente el borde fijo por defecto (default_edge) sin detener el ataque.
        """
        default_edge = self.default_edge
        active_dets = detections

        if getattr(self, "_yolo_circuit_open", False):
            log.info("🛡️ Circuit Breaker YOLO activo: usando respaldo ciego en '%s'.", default_edge)
            self._last_yolo_ok = None
        elif active_dets is None and screen is not None:
            try:
                from vision.yolo_detector import get_detector
                detector = get_detector()
                if detector and detector.is_ready():
                    raw_dets = detector.detect(screen)
                    active_dets = raw_dets
                    self._last_yolo_ok = bool(raw_dets)
                else:
                    self._last_yolo_ok = False
                    log.warning("⚠️ YOLO no disponible o no inicializado. Activando respaldo ciego en %s.", default_edge)
            except Exception as e:
                self._last_yolo_ok = False
                log.warning("⚠️ Error al ejecutar detector YOLO (%s). Activando respaldo ciego en %s.", e, default_edge)
                active_dets = None

        if active_dets is not None:
            try:
                filtered_dets = self.filter_detections_by_config(
                    active_dets,
                    target_resource=target_resource,
                    include_town_hall=include_town_hall,
                )
                if filtered_dets:
                    self._last_detections = filtered_dets
                    scores = self.score_diamond_edges(filtered_dets)
                    self._last_edge_scores = scores
                    # Elige el borde con mayor puntaje
                    best_edge = max(scores, key=lambda k: scores[k])
                    if scores[best_edge] > 0.0:
                        log.info("🎯 Selector inteligente YOLO eligió borde '%s' (Scores: %s)", best_edge, scores)
                        self.selected_edge = best_edge
                        return best_edge, scores
                    else:
                        log.warning("⚠️ Puntuación nula en todos los bordes. Respaldo ciego en %s.", default_edge)
                else:
                    log.warning("⚠️ YOLO devolvió 0 detecciones válidas tras filtrar. Respaldo ciego en %s.", default_edge)
            except Exception as e:
                log.warning("⚠️ Fallo en evaluación de bordes (%s). Respaldo ciego en %s.", e, default_edge)

        # Respaldo ciego (Fallback)
        log.info("🛡️ Activando respaldo ciego (Fallback): borde fijado por defecto en '%s'.", default_edge)
        self.selected_edge = default_edge
        scores = {edge: 0.0 for edge in DIAMOND_EDGES}
        self._last_edge_scores = scores
        return default_edge, scores

    def get_edge_deployment_points(
        self,
        edge: str | None = None,
        screen=None,
    ) -> dict:
        """
        Devuelve los puntos de despliegue para el borde seleccionado:
        - corners: (corner_1, corner_2) para el funnel inicial.
        - center_drops: puntos en el centro del borde para la línea principal de dragones.
        - hero_anchor: punto ancla protegido para soltar los héroes.
        - opening_rages: puntos de furia de apertura orientados a ese borde.
        Valida y ajusta puntos con DeployZoneDetector (IA) si está disponible.
        """
        target_edge = str(edge or self.selected_edge).upper()
        if target_edge not in EDGE_DEPLOYMENT_TEMPLATES:
            target_edge = self.default_edge

        template = EDGE_DEPLOYMENT_TEMPLATES[target_edge]
        corner_1, corner_2 = template["corners"]
        center_1, center_2 = template["center_drops"]
        hero_anchor = template["hero_anchor"]
        opening_rages = list(template["opening_rages"])

        # Validación y ajuste fino vía DeployZoneDetector si la pantalla está disponible
        safe_bounds = self._safe_bounds()
        dz_validator = None
        dz_validator = None
        dz_obj = None
        dz_mask = None
        if screen is not None:
            try:
                from vision.deploy_zone_detector import get_deploy_zone_detector
                dz = get_deploy_zone_detector()
                if dz and dz.is_ready():
                    mask = dz.predict_mask(screen)
                    use_dz = (
                        dz.has_valid_mask(screen)
                        if hasattr(dz, "has_valid_mask")
                        else (mask is not None and float(np.mean(mask == 0)) >= 0.02)
                    )
                    if use_dz and mask is not None:
                        dz_obj, dz_mask = dz, mask
                        dz_validator = lambda px, py, _dz=dz, _m=mask: _dz.is_point_deployable(px, py, mask=_m, safety_margin_px=15)
                        if not dz.is_point_deployable(corner_1[0], corner_1[1], mask=mask, safety_margin_px=15):
                            corner_1 = dz.find_closest_deployable_point(corner_1[0], corner_1[1], margin_px=25, mask=mask, safe_bounds=safe_bounds)
                        if not dz.is_point_deployable(corner_2[0], corner_2[1], mask=mask, safety_margin_px=15):
                            corner_2 = dz.find_closest_deployable_point(corner_2[0], corner_2[1], margin_px=25, mask=mask, safe_bounds=safe_bounds)
                        if not dz.is_point_deployable(center_1[0], center_1[1], mask=mask, safety_margin_px=15):
                            center_1 = dz.find_closest_deployable_point(center_1[0], center_1[1], margin_px=25, mask=mask, safe_bounds=safe_bounds)
                        if not dz.is_point_deployable(center_2[0], center_2[1], mask=mask, safety_margin_px=15):
                            center_2 = dz.find_closest_deployable_point(center_2[0], center_2[1], margin_px=25, mask=mask, safe_bounds=safe_bounds)
                        hero_anchor = center_1
                        log.info("🛡️ DeployZoneDetector validó puntos para el borde %s (IA activa)", target_edge)
            except Exception as e:
                log.debug("DeployZoneDetector en get_edge_deployment_points omitido: %s", e)

        # Garantizar separación mínima entre pares de funnel y de empuje central
        corner_2 = HumanBehavior.enforce_min_separation(
            corner_2,
            previous_points=[corner_1],
            min_dist_px=self.min_drop_separation_px,
            bounds=safe_bounds,
            jitter_px=0,
            validator=dz_validator,
        )
        center_2 = HumanBehavior.enforce_min_separation(
            center_2,
            previous_points=[center_1],
            min_dist_px=self.min_drop_separation_px,
            bounds=safe_bounds,
            jitter_px=0,
            validator=dz_validator,
        )

        sweep_points = self.get_edge_sweep_points(
            edge=target_edge,
            screen=screen,
            detections=getattr(self, "_last_detections", None),
            dz=dz_obj,
            dz_mask=dz_mask,
        )
        if sweep_points:
            hero_anchor = sweep_points[len(sweep_points) // 2]

        def _clamp(pt: tuple[int, int]) -> tuple[int, int]:
            return (
                int(np.clip(pt[0], safe_bounds[0], safe_bounds[2])),
                int(np.clip(pt[1], safe_bounds[1], safe_bounds[3])),
            )

        return {
            "edge": target_edge,
            "corners": (_clamp(corner_1), _clamp(corner_2)),
            "center_drops": [_clamp(center_1), _clamp(center_2)],
            "sweep_points": sweep_points,
            "hero_anchor": _clamp(hero_anchor),
            "opening_rages": [_clamp(p) for p in opening_rages],
        }

    def get_edge_sweep_points(
        self,
        edge: str | None = None,
        screen: np.ndarray | None = None,
        detections: list | None = None,
        dz=None,
        dz_mask: np.ndarray | None = None,
    ) -> list[tuple[int, int]]:
        """
        Construye una línea distribuida (sweep horizontal/diagonal acotado) sobre el borde
        seleccionado, sesgada suavemente hacia la mayor densidad de objetivos sin amontonar
        puntos y validada contra HUD inferior, safe_bounds y DeployZoneDetector.
        """
        target_edge = str(edge or self.selected_edge or self.default_edge).upper()
        if target_edge not in DIAMOND_EDGE_SEGMENTS:
            target_edge = self.default_edge

        seg_a, seg_b = DIAMOND_EDGE_SEGMENTS[target_edge]
        p_a = self._scale_pt(seg_a)
        p_b = self._scale_pt(seg_b)
        # Ordenar de izquierda a derecha para ejecutar un barrido horizontal natural
        if p_a[0] > p_b[0]:
            p_a, p_b = p_b, p_a

        n_pts = max(3, int(self.sweep_points_per_side))
        safe_bounds = self._safe_bounds()
        hud_mask = get_battle_hud_mask(self.h, self.w, include_drop_safe_strip=True)

        if dz is None and dz_mask is None and screen is not None:
            try:
                from vision.deploy_zone_detector import get_deploy_zone_detector
                _dz = get_deploy_zone_detector()
                if _dz and _dz.is_ready():
                    _m = _dz.predict_mask(screen)
                    use_dz = (
                        _dz.has_valid_mask(screen)
                        if hasattr(_dz, "has_valid_mask")
                        else (_m is not None and float(np.mean(_m == 0)) >= 0.02)
                    )
                    if use_dz and _m is not None:
                        dz, dz_mask = _dz, _m
            except Exception:
                pass

        # Calcular sesgo leve hacia la zona con mayor densidad/peso de objetivos en ese frente
        shift_t = 0.0
        active_dets = detections if detections is not None else getattr(self, "_last_detections", None)
        if active_dets:
            vx = float(p_b[0] - p_a[0])
            vy = float(p_b[1] - p_a[1])
            seg_sq = max(1e-3, vx * vx + vy * vy)
            weighted_ts = []
            for d in active_dets:
                center = getattr(d, "center", None)
                if center is None and isinstance(d, dict):
                    center = d.get("center")
                if center is None:
                    continue
                cls_name = getattr(d, "cls_name", "") if hasattr(d, "cls_name") else (d.get("cls_name", "") if isinstance(d, dict) else "")
                w_t = self._get_target_weight(cls_name)
                dist = self._point_to_segment_distance(center[0], center[1], p_a[0], p_a[1], p_b[0], p_b[1])
                if dist <= 650.0:
                    t_proj = max(0.0, min(1.0, ((center[0] - p_a[0]) * vx + (center[1] - p_a[1]) * vy) / seg_sq))
                    weighted_ts.append((t_proj, w_t * max(0.2, 1.0 - dist / 700.0)))
            if weighted_ts:
                tot_w = sum(w for _, w in weighted_ts)
                if tot_w > 0:
                    mean_t = sum(tp * w for tp, w in weighted_ts) / tot_w
                    shift_t = float(np.clip((mean_t - 0.5) * 0.25, -0.12, 0.12))

        sweep_pts: list[tuple[int, int]] = []
        min_sweep_sep = max(self.min_drop_separation_px, 45.0)
        for idx in range(n_pts):
            base_t = idx / float(max(1, n_pts - 1))
            t = max(0.0, min(1.0, base_t + shift_t * (1.0 - abs(base_t - 0.5))))
            rx = int(round(p_a[0] + t * (p_b[0] - p_a[0])))
            ry = int(round(p_a[1] + t * (p_b[1] - p_a[1])))
            val_pt = self._validate_battle_point(
                (rx, ry),
                hud_mask=hud_mask,
                safe_bounds=safe_bounds,
                dz=dz,
                dz_mask=dz_mask,
                previous_points=sweep_pts,
                min_sep_px=min_sweep_sep,
                jitter_px=0,
            )
            sweep_pts.append(val_pt)

        return sweep_pts

    def _edge_advance_unit_vector(self, edge: str, detections: list | None = None) -> tuple[float, float]:
        """Vector unitario de avance desde el borde seleccionado hacia el núcleo / objetivos vivos."""
        vc_x, vc_y = self._village_center()
        target_x, target_y = vc_x, vc_y
        if detections:
            th_pts = [
                getattr(d, "center", None)
                for d in detections
                if "town_hall" in (getattr(d, "cls_name", "") or "")
            ]
            th_pts = [p for p in th_pts if p is not None]
            if th_pts:
                target_x, target_y = float(th_pts[0][0]), float(th_pts[0][1])
            else:
                pts = [getattr(d, "center", None) for d in detections]
                pts = [p for p in pts if p is not None]
                if pts:
                    target_x = float(sum(p[0] for p in pts) / len(pts))
                    target_y = float(sum(p[1] for p in pts) / len(pts))

        tgt = str(edge or self.selected_edge or self.default_edge).upper()
        seg_a, seg_b = DIAMOND_EDGE_SEGMENTS.get(tgt, DIAMOND_EDGE_SEGMENTS["NO"])
        mid_x = ((seg_a[0] + seg_b[0]) * 0.5) * (self.w / 2400.0)
        mid_y = ((seg_a[1] + seg_b[1]) * 0.5) * (self.h / 1080.0)
        dx, dy = target_x - mid_x, target_y - mid_y
        norm = math.hypot(dx, dy)
        if norm < 1e-3:
            return (0.85, 0.52) if tgt == "NO" else (-0.85, 0.52)
        return (dx / norm, dy / norm)

    def plan_haste_wave_points(
        self,
        edge: str | None = None,
        sweep_points: list[tuple[int, int]] | None = None,
        detections: list | None = None,
        used_haste_history: list[tuple[int, int]] | None = None,
        wave_index: int = 0,
        spell_count: int = 3,
        hud_mask: np.ndarray | None = None,
        require_live_targets: bool = False,
    ) -> list[tuple[int, int]]:
        """
        Planifica los puntos de Aceleración (Haste) para una oleada escalonada:
        - Avanza hacia el frente según `wave_index` (oleada 0 frente del barrido, oleadas posteriores más profundas).
        - Prioriza zonas con objetivos vivos (`town_hall`, almacenes, edificios densos).
        - Respeta separación mínima `min_haste_separation_px` contra historial previo y dentro de la misma oleada.
        - Omite zonas ya limpias (sin estructuras vivas cercanas cuando `require_live_targets=True` o dentro de `haste_cleared_radius_px`).
        """
        target_edge = str(edge or self.selected_edge or self.default_edge).upper()
        if target_edge not in DIAMOND_EDGE_SEGMENTS:
            target_edge = self.default_edge

        count = max(0, int(spell_count))
        if count == 0:
            return []

        history = list(used_haste_history or [])
        safe_bounds = self._safe_bounds()
        active_hud = hud_mask if hud_mask is not None else get_battle_hud_mask(self.h, self.w, include_drop_safe_strip=True)

        active_sweep = sweep_points or self.get_edge_sweep_points(edge=target_edge, detections=detections)
        if not active_sweep:
            return []

        adv_x, adv_y = self._edge_advance_unit_vector(target_edge, detections=detections)
        advance_dist = 135.0 + float(wave_index) * float(self.haste_advance_step_px)

        valid_dets = []
        if detections:
            for d in detections:
                c = getattr(d, "center", None)
                if c is None and isinstance(d, dict):
                    c = d.get("center")
                if c is None:
                    continue
                cls_name = getattr(d, "cls_name", "") if hasattr(d, "cls_name") else (d.get("cls_name", "") if isinstance(d, dict) else "")
                valid_dets.append((c, self._get_target_weight(cls_name)))

        if require_live_targets and not valid_dets:
            return []

        min_sep = float(self.min_haste_separation_px)
        cleared_r = float(self.haste_cleared_radius_px)
        cover_r = max(145.0, min_sep * 0.90)

        # Generar malla candidata: proyecciones hacia adelante desde el sweep + centros sobre objetivos vivos
        candidate_pts: list[tuple[int, int, float]] = []
        n_anchors = min(max(3, count + 1), len(active_sweep))
        sample_indices = np.linspace(0, len(active_sweep) - 1, n_anchors, dtype=int)
        for s_idx in sample_indices:
            sx, sy = active_sweep[int(s_idx)]
            px = int(round(sx + adv_x * advance_dist))
            py = int(round(sy + adv_y * advance_dist))
            px = int(np.clip(px, safe_bounds[0], safe_bounds[2]))
            py = int(np.clip(py, safe_bounds[1], safe_bounds[3]))
            if active_hud[py, px] > 0:
                while py > safe_bounds[1] and active_hud[py, px] > 0:
                    py = max(safe_bounds[1], py - 12)
            # Puntuar según objetivos vivos cercanos al círculo (para evitar zonas ya limpias)
            score = 0.5 if (valid_dets or not require_live_targets) else 0.0
            if valid_dets:
                live_score = sum(
                    w_t for c, w_t in valid_dets if math.hypot(c[0] - px, c[1] - py) <= cover_r
                )
                if require_live_targets and live_score <= 0.0:
                    continue
                score += live_score
            candidate_pts.append((px, py, float(score)))

        # Añadir candidatos directos delante de estructuras vivas prioritarias (TH, almacenes, etc.)
        if valid_dets:
            sweep_mid = active_sweep[len(active_sweep) // 2]
            for (dx, dy), w_t in valid_dets:
                if require_live_targets or wave_index > 0:
                    # Sesgar suavemente delante del objetivo respecto al avance
                    tx = int(np.clip(round(dx + adv_x * 20.0), safe_bounds[0], safe_bounds[2]))
                    ty = int(np.clip(round(dy + adv_y * 20.0), safe_bounds[1], safe_bounds[3]))
                    if active_hud[ty, tx] > 0:
                        continue
                    forward_proj = (tx - sweep_mid[0]) * adv_x + (ty - sweep_mid[1]) * adv_y
                    if wave_index > 0 and forward_proj < (advance_dist - 140.0):
                        continue
                    live_score = sum(
                        w2 for c2, w2 in valid_dets if math.hypot(c2[0] - tx, c2[1] - ty) <= cover_r
                    )
                    candidate_pts.append((tx, ty, float(live_score + w_t * 0.5)))

        # Complementar con abanico lateral espaciado en modo sin filtro estricto de detección viva
        if not require_live_targets:
            sweep_mid = active_sweep[len(active_sweep) // 2]
            fan_step = max(min_sep + 15.0, 215.0)
            for mult in (-1.0, 0.0, 1.0, -2.0, 2.0):
                lat_off = mult * fan_step
                px = int(np.clip(round(sweep_mid[0] + adv_x * advance_dist - adv_y * lat_off), safe_bounds[0], safe_bounds[2]))
                py = int(np.clip(round(sweep_mid[1] + adv_y * advance_dist + adv_x * lat_off), safe_bounds[1], safe_bounds[3]))
                if active_hud[py, px] == 0:
                    candidate_pts.append((px, py, 0.25))

        # Ordenar por mayor densidad/prioridad de objetivos vivos y luego cercanía al frente actual
        candidate_pts.sort(key=lambda item: item[2], reverse=True)

        selected: list[tuple[int, int]] = []
        for cx, cy, _ in candidate_pts:
            if len(selected) >= count:
                break
            if any(math.hypot(cx - hx, cy - hy) < max(min_sep, cleared_r) for hx, hy in history):
                continue
            if any(math.hypot(cx - sx, cy - sy) < min_sep for sx, sy in selected):
                continue
            if not (safe_bounds[0] <= cx <= safe_bounds[2] and safe_bounds[1] <= cy <= safe_bounds[3]):
                continue
            if active_hud[cy, cx] > 0:
                continue
            selected.append((cx, cy))

        return selected

    def should_abort_attack(self, screen: np.ndarray | None, elapsed_sec: float) -> tuple[bool, str]:
        """
        Evalúa salida anticipada ágil durante el ataque E-Drag:
        1. Pantalla de fin natural ('Return Home' / 'Claim Reward') detectada.
        2. Meta de destrucción (`target_destruction_percent`) alcanzada.
        3. Botín restante bajo + destrucción estancada >= `early_exit_stall_sec` (`low_loot_stalled`).
        4. Estancamiento de destrucción (`damage_stagnation_timeout_sec`) tras `min_combat_duration_before_stagnation_sec`.
        """
        atk_cfg = SETTINGS.get("attack", {})
        cfg = atk_cfg.get("edrag_rush", {})
        event_spam_mode = bool(atk_cfg.get("event_spam_mode", False))
        target_pct = int(cfg.get("target_destruction_percent", 70))
        stagnation_sec = float(cfg.get("damage_stagnation_timeout_sec", 5.0))
        min_combat_sec = float(cfg.get("min_combat_duration_before_stagnation_sec", 12.0))
        low_g = int(cfg.get("early_exit_low_loot_gold", atk_cfg.get("early_exit_low_loot_gold", 50000)))
        low_e = int(cfg.get("early_exit_low_loot_elixir", atk_cfg.get("early_exit_low_loot_elixir", 50000)))
        low_d = int(cfg.get("early_exit_low_loot_dark", atk_cfg.get("early_exit_low_loot_dark", 500)))
        low_stall_sec = float(cfg.get("early_exit_stall_sec", atk_cfg.get("early_exit_stall_sec", 4.0)))

        now = time.monotonic()
        if self._last_damage_increase_ts is None:
            self._last_damage_increase_ts = now

        if screen is not None and isinstance(screen, np.ndarray) and screen.size > 0:
            # 1. ¿Terminó la batalla sola? (Comprobación ligera por template si existen assets)
            try:
                from core.config import PROJECT_ROOT
                for rel in ("assets/buttons/return_home.png", "assets/buttons/claim_reward.png"):
                    tpl_p = os.path.join(PROJECT_ROOT, rel)
                    if os.path.exists(tpl_p) and self.vision.find_template(screen, tpl_p, threshold=0.72, zona="MITAD_INFERIOR"):
                        return True, "natural_end"
            except Exception:
                pass

            # 2. Lectura de % de destrucción
            dr = self._get_damage_reader()
            if dr is not None:
                try:
                    pct = dr.read_destruction_percentage(screen)
                except Exception:
                    pct = None
                if isinstance(pct, int):
                    if self._last_damage_pct is None or pct > self._last_damage_pct:
                        self._last_damage_pct = pct
                        self._last_damage_increase_ts = now
                    if not event_spam_mode and pct >= target_pct:
                        return True, f"target_reached_{pct}pct"

            # 3. Cierre inteligente por botín restante bajo + destrucción estancada
            stall_elapsed = now - self._last_damage_increase_ts
            if stall_elapsed >= low_stall_sec:
                try:
                    from attack.deployment_strategy import is_loot_below_thresholds
                    rr = self._get_resource_reader()
                    loot = rr.read_enemy_loot(screen) if rr is not None else None
                    if is_loot_below_thresholds(loot, low_g, low_e, low_d):
                        return True, "low_loot_stalled"
                except Exception:
                    pass

        if elapsed_sec >= min_combat_sec and (now - self._last_damage_increase_ts) >= stagnation_sec:
            return True, f"stagnated_{self._last_damage_pct or 0}pct"

        return False, ""

    @staticmethod
    def _shift_points(pts: list[tuple[int, int]], shift_px: tuple[int, int]) -> list[tuple[int, int]]:
        dx, dy = int(shift_px[0]), int(shift_px[1])
        return [(int(x + dx), int(y + dy)) for x, y in pts]

    @staticmethod
    def _shift_detections(dets: list | None, shift_px: tuple[int, int]) -> list:
        """Devuelve copias ligeras de detecciones desplazadas al encuadre actual tras paneo."""
        if not dets:
            return []
        from types import SimpleNamespace
        dx, dy = int(shift_px[0]), int(shift_px[1])
        shifted = []
        for d in dets:
            center = getattr(d, "center", None)
            if center is None and isinstance(d, dict):
                center = d.get("center")
            if center is None:
                continue
            cls_name = getattr(d, "cls_name", "") if hasattr(d, "cls_name") else (d.get("cls_name", "") if isinstance(d, dict) else "")
            bbox = getattr(d, "bbox_xyxy", None) if hasattr(d, "bbox_xyxy") else (d.get("bbox_xyxy") if isinstance(d, dict) else None)
            new_bbox = (bbox[0] + dx, bbox[1] + dy, bbox[2] + dx, bbox[3] + dy) if (bbox and len(bbox) == 4) else None
            shifted.append(SimpleNamespace(cls_name=cls_name, center=(int(center[0] + dx), int(center[1] + dy)), bbox_xyxy=new_bbox))
        return shifted

    def compute_progressive_pan_step(
        self,
        adv_vec: tuple[float, float],
        chosen_edge: str,
        wave_index: int = 1,
        live_detections: list | None = None,
    ) -> tuple[float, float] | None:
        """
        Calcula un paso acotado de paneo (cam_dx_rel, cam_dy_rel) para seguir el frente
        del ejército entre oleadas sin salir de los límites de la aldea (`progressive_pan_max_total_rel`).
        cam_dy_rel > 0 desplaza la cámara hacia abajo (SUR); cam_dx_rel > 0 hacia la derecha (ESTE).
        """
        if not self.progressive_pan_enabled:
            return None

        ax, ay = float(adv_vec[0]), float(adv_vec[1])
        step_mag = max(0.0, float(self.progressive_pan_step_rel))
        max_total = max(step_mag, float(self.progressive_pan_max_total_rel))
        if step_mag < 0.04:
            return None

        # Si avanzamos desde flancos superiores o centro hacia abajo y quedan objetivos bajos, reforzar seguimiento hacia abajo
        if ay >= -0.05 and live_detections:
            live_ys = [
                getattr(d, "center", (0, 0))[1]
                for d in live_detections
                if getattr(d, "center", None) is not None
            ]
            if live_ys:
                mean_y_rel = float(sum(live_ys) / len(live_ys)) / max(1.0, float(self.h))
                if mean_y_rel >= 0.52 or max(live_ys) >= int(0.64 * self.h):
                    ay = max(ay, 0.72)

        if str(chosen_edge).upper() in ("NO", "NE") and ay > 0.10:
            ay = max(ay, 0.70)

        norm = math.hypot(ax, ay)
        if norm < 1e-3:
            return None
        ux, uy = ax / norm, ay / norm

        cum_x, cum_y = getattr(self, "_cumulative_pan_rel", (0.0, 0.0))
        rem_x = max(0.0, max_total - abs(cum_x)) if abs(cum_x + ux * step_mag) > abs(cum_x) else max_total
        rem_y = max(0.0, max_total - abs(cum_y)) if abs(cum_y + uy * step_mag) > abs(cum_y) else max_total

        cand_dx = ux * step_mag
        cand_dy = uy * step_mag
        if cand_dx > 0:
            cand_dx = min(cand_dx, rem_x)
        else:
            cand_dx = max(cand_dx, -rem_x)
        if cand_dy > 0:
            cand_dy = min(cand_dy, rem_y)
        else:
            cand_dy = max(cand_dy, -rem_y)

        if math.hypot(cand_dx, cand_dy) < 0.04:
            return None
        return (round(cand_dx, 4), round(cand_dy, 4))

    def _estimate_camera_view_shift(
        self,
        prev_screen: np.ndarray | None,
        new_screen: np.ndarray | None,
        cam_dx_rel: float,
        cam_dy_rel: float,
    ) -> tuple[int, int]:
        """
        Estima cuántas coordenadas en pantalla se desplazó la aldea tras un paneo
        (`coord_nueva = coord_previa + (view_dx, view_dy)`).
        Usa correlación normalizada en ROI central sin HUD, con respaldo geométrico acotado.
        """
        exp_dx = -int(round(cam_dx_rel * self.w * 0.78))
        exp_dy = -int(round(cam_dy_rel * self.h * 0.78))

        if (
            prev_screen is None
            or new_screen is None
            or not isinstance(prev_screen, np.ndarray)
            or not isinstance(new_screen, np.ndarray)
            or prev_screen.size == 0
            or new_screen.shape[:2] != prev_screen.shape[:2]
            or float(np.std(prev_screen)) <= 2.0
            or float(np.std(new_screen)) <= 2.0
        ):
            return (exp_dx, exp_dy)

        try:
            ph, pw = prev_screen.shape[:2]
            tx1, ty1 = int(pw * 0.30), int(ph * 0.24)
            tx2, ty2 = int(pw * 0.70), int(ph * 0.58)
            sx1, sy1 = int(pw * 0.12), int(ph * 0.10)
            sx2, sy2 = int(pw * 0.88), int(ph * 0.70)

            prev_g = cv2.cvtColor(prev_screen[ty1:ty2, tx1:tx2], cv2.COLOR_BGR2GRAY) if prev_screen.ndim == 3 else prev_screen[ty1:ty2, tx1:tx2]
            new_g = cv2.cvtColor(new_screen[sy1:sy2, sx1:sx2], cv2.COLOR_BGR2GRAY) if new_screen.ndim == 3 else new_screen[sy1:sy2, sx1:sx2]
            if new_g.shape[0] <= prev_g.shape[0] or new_g.shape[1] <= prev_g.shape[1]:
                return (exp_dx, exp_dy)

            res = cv2.matchTemplate(new_g, prev_g, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val < 0.55:
                return (exp_dx, exp_dy)

            matched_x = int(max_loc[0] + sx1)
            matched_y = int(max_loc[1] + sy1)
            dx = int(np.clip(matched_x - tx1, -int(0.55 * pw), int(0.55 * pw)))
            dy = int(np.clip(matched_y - ty1, -int(0.55 * ph), int(0.55 * ph)))
            return (dx, dy)
        except Exception:
            return (exp_dx, exp_dy)

    def pan_to_follow_front(
        self,
        cam_dx_rel: float,
        cam_dy_rel: float,
        prev_screen: np.ndarray | None = None,
    ) -> tuple[np.ndarray | None, tuple[int, int]]:
        """
        Ejecuta un paneo seguro y acotado en dirección al avance del ejército (`cam_dx_rel`, `cam_dy_rel`),
        espera breve estabilización, captura la vista actualizada y calcula el desplazamiento en píxeles.
        """
        # Deslizar el dedo en dirección opuesta al movimiento deseado de cámara dentro de zona central libre de HUD
        sx1 = float(np.clip(0.50 + cam_dx_rel * 0.50, 0.22, 0.78))
        sy1 = float(np.clip(0.46 + cam_dy_rel * 0.50, 0.22, 0.68))
        sx2 = float(np.clip(0.50 - cam_dx_rel * 0.50, 0.22, 0.78))
        sy2 = float(np.clip(0.46 - cam_dy_rel * 0.50, 0.22, 0.68))

        log.info(
            "🎥 [PAN PROGRESIVO] Siguiendo avance del frente (dx=%.2f, dy=%.2f | swipe=(%.2f,%.2f)->(%.2f,%.2f))",
            cam_dx_rel, cam_dy_rel, sx1, sy1, sx2, sy2,
        )
        self.device.pan_camera(sx1, sy1, sx2, sy2, duration=self.progressive_pan_duration_sec)
        if hasattr(self.device, "wait_camera_settled"):
            self.device.wait_camera_settled(timeout=0.9)

        cum_x, cum_y = getattr(self, "_cumulative_pan_rel", (0.0, 0.0))
        self._cumulative_pan_rel = (round(cum_x + cam_dx_rel, 4), round(cum_y + cam_dy_rel, 4))

        new_screen = self.device.screenshot()
        view_shift = self._estimate_camera_view_shift(prev_screen, new_screen, cam_dx_rel, cam_dy_rel)
        prev_vx, prev_vy = getattr(self, "_cumulative_view_shift_px", (0, 0))
        self._cumulative_view_shift_px = (int(prev_vx + view_shift[0]), int(prev_vy + view_shift[1]))
        log.debug("📐 Despliegue/historial ajustado por paneo: view_shift=%s", view_shift)
        return new_screen, view_shift

    def compute_north_triangle_drops(
        self,
        screen=None,
        only_anchors: bool = False,
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """
        Calcula puntos de despliegue legal en el césped exterior norte,
        altos y alejados de la línea roja construible a ambos lados del vértice norte.
        Mantenido para compatibilidad con llamadas y pruebas previas.
        """
        safe_top_y = 145
        if screen is not None:
            try:
                from vision.yolo_detector import get_detector
                detector = get_detector()
                if detector and detector.is_ready():
                    dets = detector.detect(screen)
                    if dets:
                        self._last_detections = dets
                        min_b_y = min(d.bbox_xyxy[1] for d in dets)
                        safe_top_y = max(140, min(175, min_b_y - 80))
            except Exception as e:
                log.debug("YOLO safe drop check omitido: %s", e)

        nw_drops = [
            (1020, safe_top_y - 5),
            (945, safe_top_y + 10),
            (880, safe_top_y + 35),
            (810, safe_top_y + 65),
            (740, safe_top_y + 95),
        ]
        ne_drops = [
            (1380, safe_top_y),
            (1455, safe_top_y + 15),
            (1520, safe_top_y + 45),
            (1590, safe_top_y + 75),
            (1660, safe_top_y + 105),
        ]

        if screen is not None:
            try:
                from vision.deploy_zone_detector import get_deploy_zone_detector
                dz = get_deploy_zone_detector()
                if dz and dz.is_ready():
                    mask = dz.predict_mask(screen)
                    if mask is not None:
                        if only_anchors:
                            pt_nw = nw_drops[1]
                            if not dz.is_point_deployable(pt_nw[0], pt_nw[1], mask=mask, safety_margin_px=15):
                                nw_drops[1] = dz.find_closest_deployable_point(pt_nw[0], pt_nw[1], margin_px=25, mask=mask)
                            pt_ne = ne_drops[1]
                            if not dz.is_point_deployable(pt_ne[0], pt_ne[1], mask=mask, safety_margin_px=15):
                                ne_drops[1] = dz.find_closest_deployable_point(pt_ne[0], pt_ne[1], margin_px=25, mask=mask)
                        else:
                            nw_drops = [
                                dz.find_closest_deployable_point(pt[0], pt[1], margin_px=25, mask=mask)
                                if not dz.is_point_deployable(pt[0], pt[1], mask=mask, safety_margin_px=15)
                                else pt
                                for pt in nw_drops
                            ]
                            ne_drops = [
                                dz.find_closest_deployable_point(pt[0], pt[1], margin_px=25, mask=mask)
                                if not dz.is_point_deployable(pt[0], pt[1], mask=mask, safety_margin_px=15)
                                else pt
                                for pt in ne_drops
                            ]
                        log.info("🛡️ DeployZoneDetector validó puntos del Triángulo Norte (IA activa)")
            except Exception as e:
                log.debug("DeployZoneDetector en EDrag check omitido: %s", e)

        nw_drops = [(int(np.clip(pt[0], 120, 2280)), int(np.clip(pt[1], 140, 845))) for pt in nw_drops]
        ne_drops = [(int(np.clip(pt[0], 120, 2280)), int(np.clip(pt[1], 140, 845))) for pt in ne_drops]

        return nw_drops, ne_drops

    def get_opening_rage_points(self, edge: str | None = None) -> list[tuple[int, int]]:
        """
        Puntos de impacto para los Hechizos de Furia de apertura según el borde seleccionado.
        """
        tgt = str(edge or self.selected_edge or "NO").upper()
        if tgt in EDGE_DEPLOYMENT_TEMPLATES:
            return list(EDGE_DEPLOYMENT_TEMPLATES[tgt]["opening_rages"])
        return [
            (1100, 260),
            (1300, 260),
            (1200, 200),
        ]

    def get_core_rage_points(
        self,
        detections: list | None = None,
        edge: str | None = None,
    ) -> list[tuple[int, int]]:
        """
        Puntos de impacto para las Furias escalonadas hacia el núcleo / Ayuntamiento
        tras el avance de los dragones y héroes.
        """
        target_center = None
        if detections:
            # 1. Buscar town_hall en la zona central
            th_candidates = [
                d for d in detections
                if getattr(d, "cls_name", "") == "town_hall" and 250 < getattr(d, "center", (0, 0))[1] < 750
            ]
            if th_candidates:
                target_center = th_candidates[0].center
            else:
                # 2. Buscar centroide de almacenes centrales
                storage_candidates = [
                    d for d in detections
                    if "storage" in getattr(d, "cls_name", "") and 250 < getattr(d, "center", (0, 0))[1] < 750
                ]
                if storage_candidates:
                    avg_x = sum(d.center[0] for d in storage_candidates) / len(storage_candidates)
                    avg_y = sum(d.center[1] for d in storage_candidates) / len(storage_candidates)
                    target_center = (avg_x, avg_y)

        if target_center is not None:
            c_x = int(np.clip(target_center[0], 950, 1450))
            c_y = int(np.clip(target_center[1], 320, 620))
            left_x = int(np.clip(c_x - 110, 120, self.w - 120))
            left_y = int(np.clip(c_y - 50, 310, 640))
            right_x = int(np.clip(c_x + 110, 120, self.w - 120))
            right_y = int(np.clip(c_y - 50, 310, 640))
            return [
                (c_x, c_y),
                (left_x, left_y),
                (right_x, right_y),
            ]

        tgt = str(edge or self.selected_edge or "NO").upper()
        if tgt in ("SO", "SE"):
            return [
                (1200, 520),  # Ayuntamiento / Núcleo central desde el Sur
                (1100, 580),  # Compartimento inferior izquierdo
                (1300, 580),  # Compartimento inferior derecho
            ]

        return [
            (1200, 420),  # Ayuntamiento / Núcleo central desde el Norte
            (1100, 360),  # Compartimento interior izquierdo
            (1300, 360),  # Compartimento interior derecho
        ]

    def _tap_jitter(
        self,
        x: int,
        y: int,
        previous_points=None,
        min_dist_px: float = 0.0,
    ) -> tuple[int, int]:
        jx, jy = HumanBehavior.enforce_min_separation(
            (x, y),
            previous_points=previous_points,
            min_dist_px=min_dist_px,
            bounds=self._safe_bounds(),
            jitter_px=self.tap_jitter_px,
        )
        self.device.tap(jx, jy)
        return jx, jy

    @staticmethod
    def _is_battle_slot_colored(
        screen: np.ndarray | None,
        slot_pos: tuple[int, int],
        sat_threshold: float = 26.0,
    ) -> bool:
        """Retorna True si la viñeta de la tropa en `slot_pos` sigue con color (no gris/agotada)."""
        if screen is None or getattr(screen, "size", 0) == 0 or float(np.std(screen)) <= 2.0:
            return False
        h, w = screen.shape[:2]
        cx, cy = int(slot_pos[0]), int(slot_pos[1])
        x1, x2 = max(0, cx - 22), min(w, cx + 22)
        y1, y2 = max(0, cy - 22), min(h, cy + 22)
        if x2 <= x1 or y2 <= y1:
            return False
        roi = screen[y1:y2, x1:x2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        return float(hsv[:, :, 1].mean()) >= sat_threshold

    def _deploy_edrag_sweep(
        self,
        edrag_pos: tuple[int, int],
        sweep_pts: list[tuple[int, int]],
        safe_bounds: tuple[int, int, int, int],
        duration_multiplier: float = 1.0,
    ) -> list[tuple[int, int]]:
        """
        Despliega los Dragones Eléctricos en un barrido horizontal/diagonal continuo (`stroke_points`)
        sin esperar funnel previo, o con toques espaciados en línea como respaldo.
        """
        log.info("🐉 Seleccionando Dragones Eléctricos en %s para barrido en línea (%d puntos)...", edrag_pos, len(sweep_pts))
        self.device.tap(*edrag_pos)
        HumanBehavior.reaction_delay()

        hud_mask = get_battle_hud_mask(self.h, self.w, include_drop_safe_strip=True)
        jittered_pts: list[tuple[int, int]] = []
        for idx_s, raw_pt in enumerate(sweep_pts):
            pt = self._validate_battle_point(
                raw_pt,
                hud_mask=hud_mask,
                safe_bounds=safe_bounds,
                previous_points=jittered_pts,
                min_sep_px=self.min_drop_separation_px,
                jitter_px=min(4, self.tap_jitter_px),
            )
            jittered_pts.append(pt)

        has_stroke = hasattr(self.device, "stroke_points") and callable(getattr(self.device, "stroke_points"))
        if has_stroke and len(jittered_pts) >= 2:
            mult = max(1.0, float(duration_multiplier))
            dur = round(HumanBehavior.jitter_delay(self.sweep_stroke_duration_sec * mult, spread=self.delay_jitter_spread, min_sec=0.05), 3)
            anch = round(HumanBehavior.jitter_delay(self.sweep_anchor_sec * mult, spread=self.delay_jitter_spread, min_sec=0.05), 3)
            log.info("🌊 [SWEEP] Barrido continuo de E-Drags por %s (dur=%.2fs, anchor=%.2fs)", jittered_pts, dur, anch)
            self.device.stroke_points(jittered_pts, duration=dur, anchor_sec=anch)
            HumanBehavior.sleep_jittered(0.18, spread=self.delay_jitter_spread)
            return jittered_pts

        # Respaldo: toques espaciados a lo largo de la línea de barrido
        for idx_s, pt in enumerate(jittered_pts, 1):
            log.info("🌊 [SWEEP-TAP %d/%d] Soltando E-Drag en %s", idx_s, len(jittered_pts), pt)
            if hasattr(self.device, "hold_tap") and callable(getattr(self.device, "hold_tap")) and len(jittered_pts) <= 2:
                hold_d = round(HumanBehavior.jitter_delay(0.85, spread=0.08, min_sec=0.05), 3)
                self.device.hold_tap(pt[0], pt[1], duration=hold_d)
            else:
                self.device.tap(pt[0], pt[1])
            HumanBehavior.sleep_jittered(0.09, spread=self.delay_jitter_spread)
        return jittered_pts

    def _deploy_haste_wave(
        self,
        spell_pos: tuple[int, int],
        spell_label: str,
        wave_points: list[tuple[int, int]],
        wave_num: int,
        used_history: list[tuple[int, int]],
    ) -> list[tuple[int, int]]:
        """Selecciona el hechizo y lanza los círculos de esta oleada respetando separación mínima."""
        if not wave_points:
            return []
        log.info("✨ [%s] Seleccionando ranura %s para oleada #%d (%d círculos)...", spell_label, spell_pos, wave_num, len(wave_points))
        self.device.tap(*spell_pos)
        HumanBehavior.sleep_jittered(0.14, spread=self.delay_jitter_spread)

        hud_mask = get_battle_hud_mask(self.h, self.w, include_drop_safe_strip=True)
        safe_bounds = self._safe_bounds()
        casted: list[tuple[int, int]] = []
        for idx_c, pt in enumerate(wave_points, 1):
            tapped = self._validate_battle_point(
                pt,
                hud_mask=hud_mask,
                safe_bounds=safe_bounds,
                previous_points=used_history + casted,
                min_sep_px=self.min_haste_separation_px,
                jitter_px=min(4, self.tap_jitter_px),
            )
            if any(math.hypot(tapped[0] - hx, tapped[1] - hy) < self.min_haste_separation_px for hx, hy in (used_history + casted)):
                continue
            log.info("⚡ [%s OLEADA #%d - %d/%d] Lanzando en %s", spell_label, wave_num, idx_c, len(wave_points), tapped)
            self.device.tap(tapped[0], tapped[1])
            casted.append(tapped)
            HumanBehavior.sleep_jittered(0.14, spread=self.delay_jitter_spread)

        used_history.extend(casted)
        return casted

    def _execute_legacy_funnel_push(
        self,
        edrag_pos: tuple[int, int],
        rage_pos: tuple[int, int] | None,
        heroes: dict[str, tuple[int, int]],
        chosen_edge: str,
        edge_pts: dict,
    ) -> None:
        """Flujo clásico heredado cuando `use_horizontal_sweep=False` explícitamente."""
        corner_1, corner_2 = edge_pts["corners"]
        center_1, center_2 = edge_pts["center_drops"]
        hero_anchor = edge_pts["hero_anchor"]

        self.device.tap(*edrag_pos)
        HumanBehavior.reaction_delay()
        f1_pt = self._tap_jitter(corner_1[0], corner_1[1])
        HumanBehavior.sleep_jittered(0.20, spread=self.delay_jitter_spread)
        self._tap_jitter(corner_2[0], corner_2[1], previous_points=[f1_pt], min_dist_px=self.min_drop_separation_px)
        HumanBehavior.sleep_jittered(self.funnel_wait_sec, spread=self.delay_jitter_spread)

        if rage_pos:
            self.device.tap(*rage_pos)
            HumanBehavior.reaction_delay()
            opening_rages = edge_pts.get("opening_rages", self.get_opening_rage_points(chosen_edge))[:self.rage_opening_count]
            hist: list[tuple[int, int]] = []
            for r_pt in opening_rages:
                hist.append(self._tap_jitter(r_pt[0], r_pt[1], previous_points=hist, min_dist_px=self.min_drop_separation_px))
                HumanBehavior.sleep_jittered(0.18, spread=self.delay_jitter_spread)

        self.device.tap(*edrag_pos)
        HumanBehavior.reaction_delay()
        safe_bounds = self._safe_bounds()
        c1_jit = HumanBehavior.enforce_min_separation(center_1, bounds=safe_bounds, jitter_px=min(4, self.tap_jitter_px))
        c2_jit = HumanBehavior.enforce_min_separation(center_2, previous_points=[c1_jit], min_dist_px=self.min_drop_separation_px, bounds=safe_bounds, jitter_px=min(4, self.tap_jitter_px))
        if hasattr(self.device, "hold_tap"):
            self.device.hold_tap(c1_jit[0], c1_jit[1], duration=round(HumanBehavior.jitter_delay(0.90, spread=0.08), 3))
            HumanBehavior.sleep_jittered(0.12, spread=self.delay_jitter_spread)
            self.device.hold_tap(c2_jit[0], c2_jit[1], duration=round(HumanBehavior.jitter_delay(0.90, spread=0.08), 3))
        else:
            self._tap_jitter(c1_jit[0], c1_jit[1])
            self._tap_jitter(c2_jit[0], c2_jit[1], previous_points=[c1_jit], min_dist_px=self.min_drop_separation_px)

        deployed_heroes = self._deploy_heroes_behind_line(heroes, hero_anchor)
        self._activate_hero_abilities(deployed_heroes)

        HumanBehavior.sleep_jittered(self.rage_core_delay_sec, spread=self.delay_jitter_spread)
        if rage_pos:
            self.device.tap(*rage_pos)
            HumanBehavior.reaction_delay()
            core_rages = self.get_core_rage_points(getattr(self, "_last_detections", None), edge=chosen_edge)
            c_hist: list[tuple[int, int]] = []
            for c_pt in core_rages:
                c_hist.append(self._tap_jitter(c_pt[0], c_pt[1], previous_points=c_hist, min_dist_px=self.min_drop_separation_px))
                HumanBehavior.sleep_jittered(0.20, spread=self.delay_jitter_spread)

    def _deploy_heroes_behind_line(self, heroes: dict, hero_anchor: tuple[int, int]) -> list[tuple[str, tuple[int, int]]]:
        deployed_heroes = []
        if heroes:
            log.info("👑 Desplegando %d Héroes detectados detrás del barrido en %s:", len(heroes), hero_anchor)
            for idx_h, (h_id, h_slot) in enumerate(heroes.items(), 1):
                log.info("   • [%d/%d] Seleccionando héroe %s en %s...", idx_h, len(heroes), h_id.upper(), h_slot)
                self.device.tap(*h_slot, humanize=False)
                HumanBehavior.sleep_jittered(0.08, spread=self.delay_jitter_spread)
                self.device.tap(hero_anchor[0], hero_anchor[1], humanize=False)
                deployed_heroes.append((h_id, h_slot))
                HumanBehavior.sleep_jittered(0.09, spread=self.delay_jitter_spread)
        else:
            log.info("ℹ️ No se detectaron héroes disponibles en la barra de batalla (agotados o no llevados).")
        return deployed_heroes

    def _activate_hero_abilities(self, deployed_heroes: list[tuple[str, tuple[int, int]]]) -> None:
        if deployed_heroes:
            log.info("⏳ Esperando %.1fs para activar habilidades de héroes...", self.hero_ability_delay_sec)
            HumanBehavior.sleep_jittered(self.hero_ability_delay_sec, spread=self.delay_jitter_spread)
            for h_id, h_slot in deployed_heroes:
                log.info("   💥 Disparando habilidad especial de %s en %s!", h_id.upper(), h_slot)
                self.device.tap(*h_slot)
                HumanBehavior.sleep_jittered(0.10, spread=self.delay_jitter_spread)

    def execute_attack(self) -> bool:
        """
        Ejecuta la secuencia E-Drag Sweep + Haste escalonadas:
        1. Zoom y Paneo óptimo.
        2. Selección inteligente de frente con YOLO (NE, NO, SE, SO) o respaldo.
        3. Barrido horizontal/diagonal continuo de Dragones Eléctricos (sin espera de funnel).
        4. Acompañamiento con Héroes detrás del frente y activación oportuna de habilidades.
        5. Aceleraciones (Haste, respaldo Rage si no hay Haste) en oleadas hacia objetivos vivos
           respetando `min_haste_separation_px`, omitiendo zonas limpias y cerrando al cumplir meta o estancarse.
        """
        self._early_exit_triggered = False
        self._allow_early_surrender = False
        self._early_exit_reason = ""
        self._last_damage_pct = None
        self._last_damage_increase_ts = time.monotonic()
        self._cumulative_pan_rel = (0.0, 0.0)
        self._cumulative_view_shift_px = (0, 0)
        self._last_haste_world_points = []

        log.info("🐉 ════════════════════════════════════════════════════════════")
        log.info("🐉 INICIANDO ESTRATEGIA E-DRAG: BARRIDO HORIZONTAL + HASTE ESCALONADO")
        log.info("🐉 ════════════════════════════════════════════════════════════")

        # 1. Asegurar encuadre de combate óptimo según zoom_mode
        if self.zoom_mode == "half":
            log.info("🔍 Aplicando Zoom Moderado ('mitad disponible') para mayor superficie de césped...")
            if hasattr(self.device, "zoom_half"):
                self.device.zoom_half()
            else:
                self.device.zoom_out()
            self.device.pan_camera(0.50, 0.35, 0.50, 0.70, duration=0.65)
        elif self.zoom_mode == "none":
            log.info("🔍 Manteniendo zoom nativo de batalla...")
            self.device.wait_camera_settled(timeout=1.0)
            self.device.pan_camera(0.50, 0.30, 0.50, 0.60, duration=0.55)
        else:
            log.info("🔍 Ejecutando Zoom Out completo...")
            self.device.zoom_out()
            self.device.pan_camera(0.50, 0.20, 0.50, 0.82, duration=0.85)

        self.device.wait_camera_settled()

        screen = self.device.screenshot()
        if screen is None:
            log.error("❌ No se pudo capturar la pantalla para el ataque.")
            return False

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        start_dbg_path = build_dated_capture_path(f"edrag_attack_start_{ts}.png")
        self.last_attack_start_debug_path = start_dbg_path
        save_debug_image_async(start_dbg_path, screen)

        # 2. Evaluación de bordes con YOLO y generación de puntos de barrido
        self._last_detections = []
        chosen_edge, _ = self.select_best_edge(screen)

        # Si el mejor borde quedó abajo (SO / SE) bajo zoom moderado, bajar el encuadre antes del barrido
        if (
            self.use_horizontal_sweep
            and self.progressive_pan_enabled
            and self.initial_edge_follow_pan_enabled
            and chosen_edge in ("SO", "SE")
            and self.zoom_mode != "out"
        ):
            init_dx = -0.06 if chosen_edge == "SO" else 0.06
            init_dy = min(0.24, self.progressive_pan_max_total_rel * 0.65)
            panned_init, _ = self.pan_to_follow_front(init_dx, init_dy, prev_screen=screen)
            if panned_init is not None:
                screen = panned_init
                self.select_best_edge(screen)
                self.selected_edge = chosen_edge

        edge_pts = self.get_edge_deployment_points(chosen_edge, screen=screen)
        sweep_pts = edge_pts.get("sweep_points") or self.get_edge_sweep_points(chosen_edge, screen=screen)
        hero_anchor = edge_pts["hero_anchor"]

        # 3. Localizar tropas, hechizos (Haste prioritario, Rage respaldo) y héroes en barra
        slots = self.army.scan_battle_bar(screen)
        atk_cfg = SETTINGS.get("attack", {}) if isinstance(SETTINGS, dict) else {}
        event_spam_mode = bool(atk_cfg.get("event_spam_mode", False))
        event_tpl = atk_cfg.get("event_troop_template", "templates/events/christmas/yeti_nevado.png")

        if event_spam_mode:
            event_pos = None
            if hasattr(self.army, "find_event_troop_in_battle_bar"):
                event_pos = self.army.find_event_troop_in_battle_bar(screen, template_path=event_tpl)
            extra_edrag_pos = getattr(slots, "edrag", None)
            if extra_edrag_pos is None and hasattr(self.army, "find_edrag_in_battle_bar"):
                extra_edrag_pos = self.army.find_edrag_in_battle_bar(screen)
            edrag_pos = event_pos or extra_edrag_pos
        else:
            event_pos = None
            extra_edrag_pos = None
            edrag_pos = getattr(slots, "edrag", None)
            if edrag_pos is None and hasattr(self.army, "find_edrag_in_battle_bar"):
                edrag_pos = self.army.find_edrag_in_battle_bar(screen)

        haste_pos = getattr(slots, "haste", None)
        if haste_pos is None and hasattr(self.army, "find_haste_spell_in_battle_bar"):
            haste_pos = self.army.find_haste_spell_in_battle_bar(screen)

        rage_pos = getattr(slots, "rage", None)
        if rage_pos is None and hasattr(self.army, "find_rage_spell_in_battle_bar"):
            rage_pos = self.army.find_rage_spell_in_battle_bar(screen)

        heroes = getattr(slots, "heroes", None) or {}
        if not heroes and hasattr(self.army, "find_all_heroes_in_battle_bar"):
            heroes = self.army.find_all_heroes_in_battle_bar(screen)

        spell_pos = haste_pos if (self.prefer_haste_over_rage and haste_pos is not None) else (rage_pos or haste_pos)
        spell_label = "HASTE" if (spell_pos is not None and spell_pos == haste_pos) else "RAGE"

        log.info("📦 Reconocimiento de barra de batalla:")
        if event_spam_mode:
            log.info("   • Tropa de Evento (%s) : %s", event_tpl, edrag_pos)
        else:
            log.info("   • Dragones Eléctricos : %s", edrag_pos)
        log.info("   • Hechizo de Avance   : %s (%s)", spell_pos, spell_label)
        log.info("   • Héroes detectados   : %s", list(heroes.keys()))

        if not edrag_pos:
            troop_label = "tropa de evento" if event_spam_mode else "E-Drag"
            log.warning("⚠️ No se detectó ranura dinámica de %s. Usando ranura estándar en (407, 955)...", troop_label)
            edrag_pos = (407, 955)

        if not self.use_horizontal_sweep:
            self._execute_legacy_funnel_push(edrag_pos, spell_pos or rage_pos, heroes, chosen_edge, edge_pts)
            return True

        self._combat_deploy_start_ts = time.monotonic()
        self._last_damage_increase_ts = self._combat_deploy_start_ts
        safe_bounds = self._safe_bounds()
        hud_mask = get_battle_hud_mask(self.h, self.w, include_drop_safe_strip=True)

        # FASE 1: Barrido horizontal/diagonal distribuido de Dragones Eléctricos / Tropa de Evento (sin espera de funnel)
        sweep_mult = 2.0 if (event_spam_mode and event_pos is not None) else 1.0
        deployed_sweep = self._deploy_edrag_sweep(edrag_pos, sweep_pts, safe_bounds, duration_multiplier=sweep_mult)
        if event_spam_mode and event_pos is not None:
            for extra_idx in range(2):
                chk_screen = self.device.screenshot()
                if not self._is_battle_slot_colored(chk_screen, event_pos):
                    break
                log.info("🎄 Tropa de evento aún visible con color (ronda extra #%d) — continuando despliegue...", extra_idx + 1)
                self._deploy_edrag_sweep(event_pos, sweep_pts, safe_bounds, duration_multiplier=1.5)
        if event_spam_mode and event_pos is not None and extra_edrag_pos is not None and extra_edrag_pos != event_pos:
            log.info("🐉 Desplegando también E-Drags detectados en %s junto al barrido de evento...", extra_edrag_pos)
            self._deploy_edrag_sweep(extra_edrag_pos, sweep_pts, safe_bounds)
        if deployed_sweep:
            hero_anchor = deployed_sweep[len(deployed_sweep) // 2]

        # FASE 2A: Oleada 1 de Aceleración justo delante del barrido en apertura
        used_haste_history: list[tuple[int, int]] = []
        wave_counts = self.haste_wave_counts if spell_label == "HASTE" else [min(2, self.haste_wave_counts[0]), 2]
        if spell_pos:
            wave1_pts = self.plan_haste_wave_points(
                edge=chosen_edge,
                sweep_points=deployed_sweep,
                detections=self._last_detections,
                used_haste_history=used_haste_history,
                wave_index=0,
                spell_count=wave_counts[0],
                hud_mask=hud_mask,
                require_live_targets=False,
            )
            casted1 = self._deploy_haste_wave(spell_pos, spell_label, wave1_pts, wave_num=1, used_history=used_haste_history)
            cvx, cvy = self._cumulative_view_shift_px
            self._last_haste_world_points.extend([(pt[0] - cvx, pt[1] - cvy) for pt in casted1])
        else:
            log.warning("⚠️ No se detectó Hechizo de Aceleración ni Furia en la barra.")

        # FASE 3A: Héroes detrás del frente y activación de habilidades
        deployed_heroes = self._deploy_heroes_behind_line(heroes, hero_anchor)
        self._activate_hero_abilities(deployed_heroes)

        # FASE 2B + 3B: Oleadas posteriores de Aceleración escalonadas hacia el frente vivo y verificación de cierre ágil
        detector = None
        try:
            from vision.yolo_detector import get_detector
            det_candidate = get_detector()
            if det_candidate and det_candidate.is_ready():
                detector = det_candidate
        except Exception:
            detector = None

        last_live_dets = list(self._last_detections or [])
        for w_idx in range(1, len(wave_counts)):
            elapsed = time.monotonic() - self._combat_deploy_start_ts
            pre_screen = self.device.screenshot()
            abort, reason = self.should_abort_attack(pre_screen, elapsed)
            if abort:
                self._early_exit_triggered = True
                self._allow_early_surrender = (reason != "natural_end")
                self._early_exit_reason = reason
                log.info("⚡ Salida ágil antes de oleada #%d (%s).", w_idx + 1, reason)
                break

            log.info("⏳ Esperando %.1fs de avance antes de oleada #%d...", self.haste_wave_delay_sec, w_idx + 1)
            HumanBehavior.sleep_jittered(self.haste_wave_delay_sec, spread=self.delay_jitter_spread)

            wave_screen = self.device.screenshot()
            elapsed = time.monotonic() - self._combat_deploy_start_ts
            abort, reason = self.should_abort_attack(wave_screen, elapsed)
            if abort:
                self._early_exit_triggered = True
                self._allow_early_surrender = (reason != "natural_end")
                self._early_exit_reason = reason
                log.info("⚡ Salida ágil activada tras espera de oleada #%d (%s).", w_idx + 1, reason)
                break

            # Ajustar encuadre progresivamente siguiendo el frente vivo antes de planificar la oleada
            if self.progressive_pan_enabled:
                adv_vec = self._edge_advance_unit_vector(chosen_edge, detections=last_live_dets)
                pan_step = self.compute_progressive_pan_step(
                    adv_vec,
                    chosen_edge,
                    wave_index=w_idx,
                    live_detections=last_live_dets,
                )
                if pan_step is not None:
                    panned_screen, view_shift = self.pan_to_follow_front(
                        pan_step[0],
                        pan_step[1],
                        prev_screen=wave_screen,
                    )
                    if view_shift != (0, 0):
                        deployed_sweep = self._shift_points(deployed_sweep, view_shift)
                        used_haste_history = self._shift_points(used_haste_history, view_shift)
                        last_live_dets = self._shift_detections(last_live_dets, view_shift)
                    if panned_screen is not None:
                        wave_screen = panned_screen
                        elapsed = time.monotonic() - self._combat_deploy_start_ts
                        abort, reason = self.should_abort_attack(wave_screen, elapsed)
                        if abort:
                            self._early_exit_triggered = True
                            self._allow_early_surrender = (reason != "natural_end")
                            self._early_exit_reason = reason
                            log.info("⚡ Salida ágil tras paneo de oleada #%d (%s).", w_idx + 1, reason)
                            break

            if not spell_pos:
                continue

            live_dets = last_live_dets
            require_live = False
            if detector is not None and wave_screen is not None and isinstance(wave_screen, np.ndarray) and float(np.std(wave_screen)) > 2.0:
                try:
                    raw_live = detector.detect(wave_screen)
                    live_dets = self.filter_detections_by_config(raw_live)
                    last_live_dets = list(live_dets)
                    require_live = True
                except Exception as e_det:
                    log.debug("Re-detección YOLO en oleada #%d omitida: %s", w_idx + 1, e_det)

            wave_pts = self.plan_haste_wave_points(
                edge=chosen_edge,
                sweep_points=deployed_sweep,
                detections=live_dets,
                used_haste_history=used_haste_history,
                wave_index=w_idx,
                spell_count=wave_counts[w_idx],
                hud_mask=hud_mask,
                require_live_targets=require_live,
            )
            if not wave_pts:
                log.info("🧹 [OLEADA #%d] Sin objetivos vivos nuevos fuera de zonas limpias/cubiertas; omitiendo lanzamiento.", w_idx + 1)
                continue

            casted_w = self._deploy_haste_wave(spell_pos, spell_label, wave_pts, wave_num=w_idx + 1, used_history=used_haste_history)
            cvx, cvy = self._cumulative_view_shift_px
            self._last_haste_world_points.extend([(pt[0] - cvx, pt[1] - cvy) for pt in casted_w])

        s_deployed = self.device.screenshot()
        if s_deployed is not None:
            deployed_dbg_path = build_dated_capture_path(f"edrag_attack_deployed_{ts}.png")
            self.last_attack_deployed_debug_path = deployed_dbg_path
            save_debug_image_async(deployed_dbg_path, s_deployed)

        log.info("🚀 Despliegue E-Drag Sweep + Haste (%d círculos) + Héroes completado.", len(used_haste_history))
        return True
