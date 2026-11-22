"""
vision/global_village_map.py
Lienzo y Modelo Perceptual Global de la Aldea para ClashFarmerbot.

Unifica múltiples vistas de cámara (por ejemplo, Vista A Norte y Vista B Sur) en un único
sistema de coordenadas global coherente. Proyecta y deduplica detecciones de YOLO,
fusiona máscaras binarias de muros (U-Net) con cierre morfológico direccional a 36°/144°,
y consolida la retícula de no-despliegue (DeployZoneFinder) para que los planificadores
puedan operar sin restricciones de encuadre ni coordenadas fijas.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
import cv2
import numpy as np

from core.logger import get_logger
from vision.yolo_detector import Detection

log = get_logger("global_village_map")


def _get_line_kernel(length: int, angle_deg: float) -> np.ndarray:
    """Genera un kernel lineal orientado para morfología direccional en el plano isométrico."""
    rad = math.radians(angle_deg)
    dx = math.cos(rad)
    dy = math.sin(rad)
    k = np.zeros((length, length), dtype=np.uint8)
    cx, cy = (length - 1) / 2.0, (length - 1) / 2.0
    for step in range(-length // 2, length // 2 + 1):
        x = int(round(cx + step * dx))
        y = int(round(cy - step * dy))
        if 0 <= x < length and 0 <= y < length:
            k[y, x] = 1
    return k


def _boxes_iou_xyxy(box1: tuple[int, int, int, int], box2: tuple[int, int, int, int]) -> float:
    """Calcula el Intersection over Union (IoU) entre dos bounding boxes (x1, y1, x2, y2)."""
    xA = max(box1[0], box2[0])
    yA = max(box1[1], box2[1])
    xB = min(box1[2], box2[2])
    yB = min(box1[3], box2[3])
    inter_area = max(0, xB - xA) * max(0, yB - yA)
    box_a_area = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    box_b_area = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    union_area = float(box_a_area + box_b_area - inter_area)
    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


@dataclass
class ViewportRecord:
    """Registro de encuadre capturado por la cámara."""
    name: str
    offset: tuple[int, int]
    screen_size: tuple[int, int]
    detections_count: int


class GlobalVillageMap:
    """
    Lienzo virtual global de la aldea.
    Mapea coordenadas de pantalla de múltiples capturas a un espacio unificado (gx, gy),
    mantiene las detecciones deduplicadas y las máscaras continuas de muros y césped.
    """

    def __init__(
        self,
        initial_screen_size: tuple[int, int] = (2400, 1080),
        proximity_threshold: float = 48.0,
        iou_threshold: float = 0.25,
    ):
        self.base_w, self.base_h = initial_screen_size
        self.canvas_w: int = self.base_w
        self.canvas_h: int = self.base_h
        self.origin_shift_x: int = 0
        self.origin_shift_y: int = 0

        self.proximity_threshold: float = proximity_threshold
        self.iou_threshold: float = iou_threshold

        self.viewports: dict[str, ViewportRecord] = {}
        self.buildings: list[Detection] = []
        self.wall_mask: np.ndarray | None = None
        self.deploy_mask: np.ndarray | None = None  # 1 = zona prohibida (roja), 0 = césped legal

        self.is_single_view: bool = True
        self.shift_b: tuple[int, int] | None = None
        self.shift_score: float = 1.0

        # Lienzo compuesto opcional para auditoría visual
        self._composite_image: np.ndarray | None = None

    def _recalculate_canvas_bounds(self, all_offsets: list[tuple[int, int]], view_w: int, view_h: int):
        """Calcula el tamaño del lienzo y el desplazamiento de origen para mantener coordenadas positivas."""
        min_x = min(0, min(ox for ox, oy in all_offsets))
        min_y = min(0, min(oy for ox, oy in all_offsets))
        max_x = max(view_w, max(ox + view_w for ox, oy in all_offsets))
        max_y = max(view_h, max(oy + view_h for ox, oy in all_offsets))

        new_w = max_x - min_x
        new_h = max_y - min_y
        new_origin_x = -min_x
        new_origin_y = -min_y

        # Si el origen cambia, desplazar edificios y máscaras existentes
        dx_shift = new_origin_x - self.origin_shift_x
        dy_shift = new_origin_y - self.origin_shift_y

        if (dx_shift != 0 or dy_shift != 0) and self.buildings:
            shifted_buildings = []
            for b in self.buildings:
                gx1 = b.bbox_xyxy[0] + dx_shift
                gy1 = b.bbox_xyxy[1] + dy_shift
                gx2 = b.bbox_xyxy[2] + dx_shift
                gy2 = b.bbox_xyxy[3] + dy_shift
                gcx = b.center[0] + dx_shift
                gcy = b.center[1] + dy_shift
                shifted_buildings.append(
                    Detection(
                        cls_name=b.cls_name,
                        confidence=b.confidence,
                        bbox_xyxy=(gx1, gy1, gx2, gy2),
                        center=(gcx, gcy),
                    )
                )
            self.buildings = shifted_buildings

        # Redimensionar máscaras si existen
        if (new_w != self.canvas_w or new_h != self.canvas_h) and (self.wall_mask is not None or self.deploy_mask is not None or self._composite_image is not None):
            if self.wall_mask is not None:
                new_wall = np.zeros((new_h, new_w), dtype=np.uint8)
                h_old, w_old = self.wall_mask.shape[:2]
                new_wall[dy_shift:dy_shift + h_old, dx_shift:dx_shift + w_old] = self.wall_mask
                self.wall_mask = new_wall

            if self.deploy_mask is not None:
                new_deploy = np.zeros((new_h, new_w), dtype=np.uint8)
                h_old, w_old = self.deploy_mask.shape[:2]
                new_deploy[dy_shift:dy_shift + h_old, dx_shift:dx_shift + w_old] = self.deploy_mask
                self.deploy_mask = new_deploy

            if self._composite_image is not None:
                new_comp = np.zeros((new_h, new_w, 3), dtype=np.uint8)
                h_old, w_old = self._composite_image.shape[:2]
                new_comp[dy_shift:dy_shift + h_old, dx_shift:dx_shift + w_old] = self._composite_image
                self._composite_image = new_comp

        self.canvas_w = new_w
        self.canvas_h = new_h
        self.origin_shift_x = new_origin_x
        self.origin_shift_y = new_origin_y

    def add_viewport(
        self,
        name: str,
        offset: tuple[int, int],
        screen_img: np.ndarray | None,
        detections: list[Detection] | None = None,
        wall_mask: np.ndarray | None = None,
        deploy_mask: np.ndarray | None = None,
    ) -> None:
        """
        Agrega una vista (viewport) al mapa global.
        offset: (dx, dy) relativo a Vista A (donde Vista A tiene offset (0, 0)).
        """
        h = screen_img.shape[0] if screen_img is not None else self.base_h
        w = screen_img.shape[1] if screen_img is not None else self.base_w
        raw_dets = list(detections) if detections is not None else []

        if name != "vista_a":
            self.is_single_view = False
            self.shift_b = offset

        # 1. Ajustar límites del lienzo global si este offset excede el tamaño actual
        all_offsets = [v.offset for v in self.viewports.values()] + [offset]
        self._recalculate_canvas_bounds(all_offsets, w, h)

        # Desplazamiento global del nuevo viewport
        gx_off = offset[0] + self.origin_shift_x
        gy_off = offset[1] + self.origin_shift_y

        # 2. Fusión de imagen compuesta para debug
        if screen_img is not None:
            if self._composite_image is None:
                self._composite_image = np.zeros((self.canvas_h, self.canvas_w, 3), dtype=np.uint8)
            dest_roi = self._composite_image[gy_off:gy_off + h, gx_off:gx_off + w]
            # Si dest_roi está vacío en su mayoría, asignar directamente
            has_existing = (dest_roi.max() > 0)
            if not has_existing:
                dest_roi[:] = screen_img
            else:
                # Mezclar suavemente al 50% en zonas con contenido previo
                blended = (dest_roi.astype(np.uint16) + screen_img.astype(np.uint16)) // 2
                dest_roi[:] = blended.astype(np.uint8)

        # 3. Fusión y deduplicación de detecciones YOLO
        for d in raw_dets:
            gcx = int(round(d.center[0] + gx_off))
            gcy = int(round(d.center[1] + gy_off))
            gbx1 = int(round(d.bbox_xyxy[0] + gx_off))
            gby1 = int(round(d.bbox_xyxy[1] + gy_off))
            gbx2 = int(round(d.bbox_xyxy[2] + gx_off))
            gby2 = int(round(d.bbox_xyxy[3] + gy_off))
            global_box = (gbx1, gby1, gbx2, gby2)

            is_dup = False
            for existing in self.buildings:
                dist = float(np.hypot(existing.center[0] - gcx, existing.center[1] - gcy))
                iou = _boxes_iou_xyxy(global_box, existing.bbox_xyxy)
                if dist < self.proximity_threshold or iou > self.iou_threshold:
                    is_dup = True
                    # Si la nueva detección tiene mayor confianza, actualizar
                    if d.confidence > existing.confidence:
                        existing.confidence = d.confidence
                        existing.bbox_xyxy = global_box
                        existing.center = (gcx, gcy)
                        existing.cls_name = d.cls_name
                    break

            if not is_dup:
                self.buildings.append(
                    Detection(
                        cls_name=d.cls_name,
                        confidence=d.confidence,
                        bbox_xyxy=global_box,
                        center=(gcx, gcy),
                    )
                )

        # 4. Fusión de máscara de muros con cierre morfológico direccional
        if wall_mask is not None:
            if self.wall_mask is None:
                self.wall_mask = np.zeros((self.canvas_h, self.canvas_w), dtype=np.uint8)
            local_h, local_w = wall_mask.shape[:2]
            target_slice = self.wall_mask[gy_off:gy_off + local_h, gx_off:gx_off + local_w]
            np.maximum(target_slice, wall_mask, out=target_slice)

            # Soldadura de costura: cierre morfológico direccional a 36° y 144°
            k1 = _get_line_kernel(9, 36.0)
            k2 = _get_line_kernel(9, 144.0)
            closed_1 = cv2.morphologyEx(self.wall_mask, cv2.MORPH_CLOSE, k1)
            closed_2 = cv2.morphologyEx(self.wall_mask, cv2.MORPH_CLOSE, k2)
            self.wall_mask = np.maximum(closed_1, closed_2)

        # 5. Fusión de zona de no-despliegue (DeployZoneFinder)
        if deploy_mask is not None:
            if self.deploy_mask is None:
                self.deploy_mask = np.zeros((self.canvas_h, self.canvas_w), dtype=np.uint8)
            local_h, local_w = deploy_mask.shape[:2]
            target_slice = self.deploy_mask[gy_off:gy_off + local_h, gx_off:gx_off + local_w]
            np.maximum(target_slice, deploy_mask, out=target_slice)

        self.viewports[name] = ViewportRecord(
            name=name,
            offset=offset,
            screen_size=(w, h),
            detections_count=len(raw_dets),
        )

    def screen_to_global(self, pt: tuple[int | float, int | float], offset: tuple[int, int] = (0, 0)) -> tuple[int, int]:
        """Convierte una coordenada local de pantalla (sx, sy) en coordenada global (gx, gy)."""
        gx = int(round(pt[0] + offset[0] + self.origin_shift_x))
        gy = int(round(pt[1] + offset[1] + self.origin_shift_y))
        return gx, gy

    def global_to_screen(self, pt: tuple[int | float, int | float], offset: tuple[int, int] = (0, 0)) -> tuple[int, int]:
        """Convierte una coordenada global (gx, gy) a coordenada local de pantalla (sx, sy)."""
        sx = int(round(pt[0] - offset[0] - self.origin_shift_x))
        sy = int(round(pt[1] - offset[1] - self.origin_shift_y))
        return sx, sy

    def is_point_on_screen(
        self,
        pt_global: tuple[int | float, int | float],
        offset: tuple[int, int] = (0, 0),
        screen_w: int = 2400,
        screen_h: int = 1080,
        safe_margins: tuple[int, int, int, int] = (120, 140, 2280, 845),
    ) -> bool:
        """
        Verifica si un punto global cae dentro de la zona operativa segura de la pantalla actual.
        safe_margins: (x_min, y_min, x_max, y_max).
        """
        sx, sy = self.global_to_screen(pt_global, offset)
        xmin, ymin, xmax, ymax = safe_margins
        return xmin <= sx <= xmax and ymin <= sy <= ymax

    def get_best_attack_flank(self, custom_weights: dict[str, int] | None = None) -> str:
        """
        Calcula el mejor flanco de ataque ('norte', 'sur', 'este', 'oeste') evaluando
        la densidad ponderada de botín (almacenes de oscuro, oro, elixir) en el mapa global.
        """
        weights = custom_weights or {
            "storage_dark": 5,
            "storage_gold": 3,
            "storage_elixir": 3,
            "town_hall": 4,
            "collector_dark": 2,
            "collector_gold": 1,
            "collector_elixir": 1,
        }

        center_x = self.canvas_w / 2.0
        center_y = self.canvas_h / 2.0

        scores = {"norte": 0, "sur": 0, "este": 0, "oeste": 0}

        for b in self.buildings:
            w = weights.get(b.cls_name, 0)
            if w <= 0:
                continue

            bx, by = b.center
            dx = bx - center_x
            dy = by - center_y

            # Asignar al flanco correspondiente por sector de 90 grados
            if abs(dy) >= abs(dx):
                if dy < 0:
                    scores["norte"] += w
                else:
                    scores["sur"] += w
            else:
                if dx < 0:
                    scores["oeste"] += w
                else:
                    scores["este"] += w

        best_flank = max(scores, key=lambda f: scores[f])
        log.info(
            "🧭 Evaluación global de flancos: Norte=%d, Sur=%d, Este=%d, Oeste=%d -> Flanco óptimo: %s",
            scores["norte"], scores["sur"], scores["este"], scores["oeste"], best_flank.upper()
        )
        return best_flank

    def render_debug_overlay(self) -> np.ndarray:
        """Genera una imagen consolidada de auditoría visual con muros, zona roja y bboxes."""
        if self._composite_image is not None:
            canvas = self._composite_image.copy()
        else:
            canvas = np.zeros((self.canvas_h, self.canvas_w, 3), dtype=np.uint8)

        # 1. Overlay cian de muros
        if self.wall_mask is not None:
            wall_bgr = np.zeros_like(canvas)
            wall_bgr[self.wall_mask > 0] = (255, 255, 0)  # Cian
            canvas = cv2.addWeighted(canvas, 0.75, wall_bgr, 0.55, 0)

        # 2. Contorno rojo de no-despliegue
        if self.deploy_mask is not None:
            red_edges = cv2.Canny(self.deploy_mask * 255, 50, 150)
            canvas[red_edges > 0] = (0, 0, 255)

        # 3. Delimitación de viewports
        colors = {"vista_a": (255, 128, 0), "vista_b": (0, 165, 255)}
        for name, vp in self.viewports.items():
            col = colors.get(name, (200, 200, 200))
            vx = vp.offset[0] + self.origin_shift_x
            vy = vp.offset[1] + self.origin_shift_y
            vw, vh = vp.screen_size
            cv2.rectangle(canvas, (vx, vy), (vx + vw, vy + vh), col, 2)
            cv2.putText(
                canvas,
                f"{name} (off={vp.offset})",
                (vx + 30, vy + 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                col,
                2,
            )

        # 4. Edificios detectados deduplicados
        for b in self.buildings:
            x1, y1, x2, y2 = b.bbox_xyxy
            col = (0, 255, 0) if "storage" in b.cls_name else (255, 200, 0)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2)
            cv2.circle(canvas, b.center, 4, (0, 0, 255), -1)
            cv2.putText(
                canvas,
                f"{b.cls_name[:7]} {b.confidence:.2f}",
                (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                col,
                1,
            )

        return canvas
