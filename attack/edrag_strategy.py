"""
attack/edrag_strategy.py
Estrategia de ataque autónoma: Dragones Eléctricos + Furias (EDrag 50% Rush).
Enfocada en victorias rápidas del 50%+ para farmeo constante del Bonus de Liga.
Incluye:
  1. Selector inteligente de borde con YOLO (evalúa NE, NO, SE, SO) y Respaldo ciego (Fallback).
  2. Funnel táctico previo: 1 E-Drag en cada extremo, espera de ~2.5s para limpiar esquinas.
  3. Despliegue de línea principal en el centro del borde + héroes y hechizos escalonados.
"""
from __future__ import annotations

import os
import time
import random
import datetime
import cv2
import numpy as np

from core.device import Device
from core.vision import Vision, save_debug_image_async
from humanizer.behavior import HumanBehavior
from core.logger import get_logger
from core.config import SETTINGS
from vision.army_checker import ArmyChecker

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
        self._last_edge_scores: dict[str, float] = {}
        self.selected_edge = self.default_edge

    def _safe_bounds(self) -> tuple[int, int, int, int]:
        x_max = max(120, min(2280, self.w - 120))
        y_max = max(140, min(845, self.h - 140))
        return (120, 140, x_max, y_max)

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

        if active_dets is None and screen is not None:
            try:
                from vision.yolo_detector import get_detector
                detector = get_detector()
                if detector and detector.is_ready():
                    raw_dets = detector.detect(screen)
                    active_dets = raw_dets
                else:
                    log.warning("⚠️ YOLO no disponible o no inicializado. Activando respaldo ciego en %s.", default_edge)
            except Exception as e:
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
        if screen is not None:
            try:
                from vision.deploy_zone_detector import get_deploy_zone_detector
                dz = get_deploy_zone_detector()
                if dz and dz.is_ready():
                    mask = dz.predict_mask(screen)
                    if mask is not None:
                        dz_validator = lambda px, py, _dz=dz, _m=mask: _dz.is_point_deployable(px, py, mask=_m, safety_margin_px=15)
                        if not dz.is_point_deployable(corner_1[0], corner_1[1], mask=mask, safety_margin_px=15):
                            corner_1 = dz.find_closest_deployable_point(corner_1[0], corner_1[1], margin_px=25, mask=mask)
                        if not dz.is_point_deployable(corner_2[0], corner_2[1], mask=mask, safety_margin_px=15):
                            corner_2 = dz.find_closest_deployable_point(corner_2[0], corner_2[1], margin_px=25, mask=mask)
                        if not dz.is_point_deployable(center_1[0], center_1[1], mask=mask, safety_margin_px=15):
                            center_1 = dz.find_closest_deployable_point(center_1[0], center_1[1], margin_px=25, mask=mask)
                        if not dz.is_point_deployable(center_2[0], center_2[1], mask=mask, safety_margin_px=15):
                            center_2 = dz.find_closest_deployable_point(center_2[0], center_2[1], margin_px=25, mask=mask)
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

        def _clamp(pt: tuple[int, int]) -> tuple[int, int]:
            return (
                int(np.clip(pt[0], safe_bounds[0], safe_bounds[2])),
                int(np.clip(pt[1], safe_bounds[1], safe_bounds[3])),
            )

        return {
            "edge": target_edge,
            "corners": (_clamp(corner_1), _clamp(corner_2)),
            "center_drops": [_clamp(center_1), _clamp(center_2)],
            "hero_anchor": _clamp(hero_anchor),
            "opening_rages": [_clamp(p) for p in opening_rages],
        }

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

    def execute_attack(self) -> bool:
        """
        Ejecuta la secuencia de ataque EDrag Rush con evaluación de borde y funnel:
        1. Zoom out y Paneo de cámara óptimo.
        2. Evaluación de bordes con YOLO (NE, NO, SE, SO) y Respaldo ciego (Fallback).
        3. Funnel previo: 1 E-Drag en cada extremo del borde elegido + espera de ~2.5s.
        4. Furias de apertura en el sector de entrada.
        5. Línea principal de Dragones Eléctricos en el centro del borde.
        6. Despliegue de Héroes juntos en el punto ancla.
        7. Activación rápida de habilidades de héroes tras delay.
        8. Furias de avance al núcleo tras delay.
        """
        log.info("🐉 ════════════════════════════════════════════════════════════")
        log.info("🐉 INICIANDO ESTRATEGIA DE ATAQUE: DRAGONES ELÉCTRICOS + FURIAS")
        log.info("🐉 Objetivo: 50%+ de Destrucción y Captura del Bonus de Liga")
        log.info("🐉 ════════════════════════════════════════════════════════════")

        # 1. Asegurar encuadre de combate óptimo según zoom_mode
        if self.zoom_mode == "half":
            log.info("🔍 Aplicando Zoom Moderado ('mitad disponible') para mayor superficie de césped...")
            if hasattr(self.device, "zoom_half"):
                self.device.zoom_half()
            else:
                self.device.zoom_out()
            log.info("🔍 Paneo de cámara hacia el sector Norte para encuadrar césped exterior amplio...")
            self.device.pan_camera(0.50, 0.35, 0.50, 0.70, duration=0.65)
        elif self.zoom_mode == "none":
            log.info("🔍 Manteniendo zoom nativo de batalla...")
            self.device.wait_camera_settled(timeout=1.0)
            log.info("🔍 Paneo de cámara suave hacia el sector Norte...")
            self.device.pan_camera(0.50, 0.30, 0.50, 0.60, duration=0.55)
        else:
            log.info("🔍 Ejecutando Zoom Out completo...")
            self.device.zoom_out()
            log.info("🔍 Paneo de cámara hacia el sector Norte...")
            self.device.pan_camera(0.50, 0.20, 0.50, 0.82, duration=0.85)

        self.device.wait_camera_settled()

        screen = self.device.screenshot()
        if screen is None:
            log.error("❌ No se pudo capturar la pantalla para el ataque.")
            return False

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        save_debug_image_async(f"logs/yolo/edrag_attack_start_{ts}.png", screen)

        # 2. Evaluación de bordes con YOLO (Selector inteligente con Respaldo ciego)
        chosen_edge, edge_scores = self.select_best_edge(screen)
        edge_pts = self.get_edge_deployment_points(chosen_edge, screen=screen)
        corner_1, corner_2 = edge_pts["corners"]
        center_1, center_2 = edge_pts["center_drops"]
        hero_anchor = edge_pts["hero_anchor"]

        # 3. Localizar tropas, hechizos y héroes en la barra de batalla (escaneo único)
        slots = self.army.scan_battle_bar(screen)
        edrag_pos = slots.edrag
        if edrag_pos is None and hasattr(self.army, "find_edrag_in_battle_bar"):
            edrag_pos = self.army.find_edrag_in_battle_bar(screen)

        rage_pos = slots.rage
        if rage_pos is None and hasattr(self.army, "find_rage_spell_in_battle_bar"):
            rage_pos = self.army.find_rage_spell_in_battle_bar(screen)

        heroes = slots.heroes
        if not heroes and hasattr(self.army, "find_all_heroes_in_battle_bar"):
            heroes = self.army.find_all_heroes_in_battle_bar(screen)

        log.info("📦 Reconocimiento de barra de batalla:")
        log.info("   • Dragones Eléctricos : %s", edrag_pos)
        log.info("   • Hechizo de Furia    : %s", rage_pos)
        log.info("   • Héroes detectados   : %s", list(heroes.keys()))

        if not edrag_pos:
            log.warning("⚠️ No se detectó ranura dinámica de E-Drag. Usando ranura estándar en (407, 955)...")
            edrag_pos = (407, 955)

        if not rage_pos:
            log.warning("⚠️ No se detectó ranura dinámica de Furia. Usando ranura estándar en (1345, 960)...")
            rage_pos = (1345, 960)

        # ─────────────────────────────────────────────────────────────
        # FASE 1: FUNNEL ANTES DEL PUSH (1 EDrag en cada extremo del borde)
        # ─────────────────────────────────────────────────────────────
        log.info("🐉 Seleccionando Dragones Eléctricos en %s para inicio de Funnel...", edrag_pos)
        self.device.tap(*edrag_pos)
        HumanBehavior.reaction_delay()

        log.info("🐉 [FUNNEL 1/2] Desplegando 1 Dragón Eléctrico en extremo 1: %s", corner_1)
        f1_pt = self._tap_jitter(corner_1[0], corner_1[1])
        HumanBehavior.sleep_jittered(0.20, spread=self.delay_jitter_spread)

        log.info("🐉 [FUNNEL 2/2] Desplegando 1 Dragón Eléctrico en extremo 2: %s", corner_2)
        self._tap_jitter(
            corner_2[0],
            corner_2[1],
            previous_points=[f1_pt],
            min_dist_px=self.min_drop_separation_px,
        )

        log.info("⏳ Esperando %.1fs para que el funnel limpie esquinas exteriores...", self.funnel_wait_sec)
        HumanBehavior.sleep_jittered(self.funnel_wait_sec, spread=self.delay_jitter_spread)

        # ─────────────────────────────────────────────────────────────
        # FASE 2: HECHIZOS DE FURIA DE APERTURA (Escalonado Táctico)
        # ─────────────────────────────────────────────────────────────
        if rage_pos:
            log.info("✨ Seleccionando Hechizo de Furia en %s...", rage_pos)
            self.device.tap(*rage_pos)
            HumanBehavior.reaction_delay()

            opening_rages = edge_pts.get("opening_rages", self.get_opening_rage_points(chosen_edge))[:self.rage_opening_count]
            opening_rage_history: list[tuple[int, int]] = []
            for idx_r, r_pt in enumerate(opening_rages, 1):
                log.info("⚡ [APERTURA] Lanzando Furia #%d en el borde %s: %s", idx_r, chosen_edge, r_pt)
                tapped_r = self._tap_jitter(
                    r_pt[0],
                    r_pt[1],
                    previous_points=opening_rage_history,
                    min_dist_px=self.min_drop_separation_px,
                )
                opening_rage_history.append(tapped_r)
                HumanBehavior.sleep_jittered(0.18, spread=self.delay_jitter_spread)
        else:
            log.warning("⚠️ No se detectó Hechizo de Furia en la barra.")

        # ─────────────────────────────────────────────────────────────
        # FASE 3: LÍNEA PRINCIPAL EN EL CENTRO DEL BORDE (DRAGONES ELÉCTRICOS)
        # ─────────────────────────────────────────────────────────────
        log.info("🐉 Re-seleccionando Dragones Eléctricos en %s para la línea principal...", edrag_pos)
        self.device.tap(*edrag_pos)
        HumanBehavior.reaction_delay()

        safe_bounds = self._safe_bounds()
        c1_jit = HumanBehavior.enforce_min_separation(
            center_1,
            bounds=safe_bounds,
            jitter_px=min(4, self.tap_jitter_px),
        )
        c2_jit = HumanBehavior.enforce_min_separation(
            center_2,
            previous_points=[c1_jit],
            min_dist_px=self.min_drop_separation_px,
            bounds=safe_bounds,
            jitter_px=min(4, self.tap_jitter_px),
        )

        log.info("🌊 [1/2] Despliegue sostenido de Dragones Eléctricos en centro 1: %s (sosteniendo ~0.9s)...", c1_jit)
        if hasattr(self.device, "hold_tap"):
            hold_1 = round(HumanBehavior.jitter_delay(0.90, spread=0.08), 3)
            self.device.hold_tap(c1_jit[0], c1_jit[1], duration=hold_1)
        else:
            self._tap_jitter(c1_jit[0], c1_jit[1])
        HumanBehavior.sleep_jittered(0.12, spread=self.delay_jitter_spread)

        log.info("🌊 [2/2] Despliegue sostenido de Dragones Eléctricos en centro 2: %s (sosteniendo ~0.9s)...", c2_jit)
        if hasattr(self.device, "hold_tap"):
            hold_2 = round(HumanBehavior.jitter_delay(0.90, spread=0.08), 3)
            self.device.hold_tap(c2_jit[0], c2_jit[1], duration=hold_2)
        else:
            self._tap_jitter(c2_jit[0], c2_jit[1], previous_points=[c1_jit], min_dist_px=self.min_drop_separation_px)
        HumanBehavior.sleep_jittered(0.12, spread=self.delay_jitter_spread)

        log.info("✅ Desplegados Dragones Eléctricos en centro del borde %s con éxito.", chosen_edge)

        # ─────────────────────────────────────────────────────────────
        # FASE 4: DESPLIEGUE UNIVERSAL DE HÉROES EN EL PUNTO ANCLA
        # ─────────────────────────────────────────────────────────────
        deployed_heroes = []
        if heroes:
            log.info("👑 Desplegando %d Héroes detectados secuencialmente en el punto ancla %s:", len(heroes), hero_anchor)
            for idx_h, (h_id, h_slot) in enumerate(heroes.items(), 1):
                log.info("   • [%d/%d] Seleccionando héroe %s en %s...", idx_h, len(heroes), h_id.upper(), h_slot)
                self.device.tap(*h_slot, humanize=False)
                HumanBehavior.sleep_jittered(0.08, spread=self.delay_jitter_spread)
                log.info("     -> Soltando %s en punto ancla de dragones: %s", h_id.upper(), hero_anchor)
                self.device.tap(hero_anchor[0], hero_anchor[1], humanize=False)
                deployed_heroes.append((h_id, h_slot))
                HumanBehavior.sleep_jittered(0.10, spread=self.delay_jitter_spread)
        else:
            log.info("ℹ️ No se detectaron héroes disponibles en la barra de batalla (agotados o no llevados).")

        # ─────────────────────────────────────────────────────────────
        # FASE 5: ACTIVACIÓN RÁPIDA DE HABILIDADES DE HÉROES
        # ─────────────────────────────────────────────────────────────
        if deployed_heroes:
            log.info("⏳ Esperando %.1fs para que los héroes tomen agro y penetren defensas...", self.hero_ability_delay_sec)
            HumanBehavior.sleep_jittered(self.hero_ability_delay_sec, spread=self.delay_jitter_spread)

            log.info("⚡ Activando habilidades especiales de todos los héroes desplegados mediante toques en la barra...")
            for h_id, h_slot in deployed_heroes:
                log.info("   💥 Disparando habilidad especial de %s en %s!", h_id.upper(), h_slot)
                self.device.tap(*h_slot)
                HumanBehavior.sleep_jittered(0.10, spread=self.delay_jitter_spread)

        # ─────────────────────────────────────────────────────────────
        # FASE 6: FURIAS DE AVANCE AL NÚCLEO / AYUNTAMIENTO (tras delay)
        # ─────────────────────────────────────────────────────────────
        log.info("⏳ Esperando %.1fs de combate antes de soltar las Furias de avance al núcleo...", self.rage_core_delay_sec)
        HumanBehavior.sleep_jittered(self.rage_core_delay_sec, spread=self.delay_jitter_spread)

        if rage_pos:
            log.info("✨ Re-seleccionando Hechizo de Furia para el avance central...")
            self.device.tap(*rage_pos)
            HumanBehavior.reaction_delay()

            core_rages = self.get_core_rage_points(getattr(self, "_last_detections", None), edge=chosen_edge)
            core_rage_history: list[tuple[int, int]] = []
            for idx_c, c_pt in enumerate(core_rages, 1):
                log.info("⚡ [NÚCLEO] Lanzando Furia de Avance #%d en: %s", idx_c, c_pt)
                tapped_c = self._tap_jitter(
                    c_pt[0],
                    c_pt[1],
                    previous_points=core_rage_history,
                    min_dist_px=self.min_drop_separation_px,
                )
                core_rage_history.append(tapped_c)
                HumanBehavior.sleep_jittered(0.20, spread=self.delay_jitter_spread)

        s_deployed = self.device.screenshot()
        if s_deployed is not None:
            save_debug_image_async(f"logs/yolo/edrag_attack_deployed_{ts}.png", s_deployed)

        log.info("🚀 Despliegue de Dragones Eléctricos, Funnel, Furias y Héroes completado con éxito.")
        return True
