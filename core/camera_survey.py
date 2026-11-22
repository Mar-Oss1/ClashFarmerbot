"""
core/camera_survey.py
Controlador de Escaneo y Mapeo Panorámico Ligero para ClashFarmerbot.

Ejecuta la inspección de 2 tomas (Vista A Norte y Vista B Sur), calcula el desplazamiento
exacto (dx, dy) mediante Template Matching Normalizado en una ROI central libre de HUD,
aplica la regla estricta de fallback (descartar Vista B si score < 0.65) y construye
el GlobalVillageMap unificado en ~2.2 segundos de movimiento de cámara.
"""
from __future__ import annotations
import time
from typing import Any
import cv2
import numpy as np

from core.logger import get_logger
from core.config import SETTINGS
from vision.yolo_detector import Detection, get_detector
from vision.wall_seg_detector import get_wall_seg_detector
from vision.deploy_zone_detector import get_deploy_zone_detector
from vision.hud import get_battle_hud_mask
from vision.global_village_map import GlobalVillageMap

log = get_logger("camera_survey")


def _filter_hud_detections(raw_dets: list[Detection], h: int, w: int) -> list[Detection]:
    """Descarta detecciones que caen sobre la interfaz de usuario de batalla."""
    h_mask = get_battle_hud_mask(h, w)
    valid = []
    for d in raw_dets:
        if d.confidence < 0.40:
            continue
        cx, cy = int(round(d.center[0])), int(round(d.center[1]))
        if 0 <= cy < h and 0 <= cx < w and h_mask[cy, cx] > 0:
            continue
        bx1, by1, bx2, by2 = [int(round(v)) for v in d.bbox_xyxy]
        crop = h_mask[max(0, by1):min(h, by2), max(0, bx1):min(w, bx2)]
        if crop.size > 0 and np.mean(crop > 0) > 0.15:
            continue
        valid.append(d)
    return valid


class CameraSurveyController:
    """Orquestador del barrido rápido de 2 tomas y registro milimétrico de cámara."""

    def __init__(self, device: Any):
        self.device = device
        cfg = SETTINGS.get("camera_survey", {})
        self.swipe_north_coords = cfg.get("swipe_north_coords", (1200, 300, 1200, 780))
        self.swipe_south_coords = cfg.get("swipe_south_coords", (1200, 780, 1200, 300))
        self.north_duration_ms = cfg.get("north_duration_ms", 350)
        self.south_duration_ms = cfg.get("south_duration_ms", 420)
        self.settle_wait_sec = cfg.get("settle_wait_sec", 0.35)
        self.min_correlation_score = cfg.get("min_correlation_score", 0.65)
        self.last_img_a: np.ndarray | None = None
        self.last_img_b: np.ndarray | None = None
        self.current_flank: str = "sur"

    @staticmethod
    def compute_camera_shift(
        ref_img: np.ndarray,
        target_img: np.ndarray,
        min_score: float = 0.65,
    ) -> tuple[int, int, float] | None:
        """
        Calcula la traslación exacta (dx, dy) al píxel entre dos capturas consecutivas
        usando correlación cruzada normalizada (cv2.TM_CCOEFF_NORMED) sobre un parche central.
        Retorna (dx, dy, score) tal que: coord_en_ref = coord_en_target + (dx, dy).
        Si el score < min_score, retorna None o una tupla con el score para que el caller
        aplique la política de descarte.
        """
        if ref_img is None or target_img is None or ref_img.size == 0 or target_img.size == 0:
            return None

        h, w = ref_img.shape[:2]

        # Parche de referencia en el centro de target_img (100% terreno de aldea, 0% HUD)
        tx1, ty1 = int(w * 0.36), int(h * 0.34)
        tx2, ty2 = int(w * 0.64), int(h * 0.66)
        patch = cv2.cvtColor(target_img[ty1:ty2, tx1:tx2], cv2.COLOR_BGR2GRAY)

        # Área de búsqueda en ref_img (excluyendo márgenes extremos de HUD)
        sy1, sy2 = int(h * 0.08), int(h * 0.92)
        search_roi = cv2.cvtColor(ref_img[sy1:sy2, :], cv2.COLOR_BGR2GRAY)

        # Verificación de dimensiones mínimas
        if patch.shape[0] >= search_roi.shape[0] or patch.shape[1] >= search_roi.shape[1]:
            log.warning("Dimensiones de búsqueda insuficientes para correlación cruzada.")
            return None

        # Si el parche o la zona de búsqueda tienen varianza casi nula (ej. pantalla uniforme o vacía),
        # cv2.matchTemplate devuelve divisiones por cero / NaNs / 1.0 espurios.
        std_patch = float(np.std(patch))
        std_search = float(np.std(search_roi))
        if std_patch < 2.0 or std_search < 2.0:
            log.warning("Varianza insuficiente en parche (std=%.2f) o búsqueda (std=%.2f). Descartando coincidencia.", std_patch, std_search)
            return 0, 0, 0.0

        res = cv2.matchTemplate(search_roi, patch, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)

        score = float(max_val) if not np.isnan(max_val) and not np.isinf(max_val) else 0.0
        matched_x = int(max_loc[0])
        matched_y = int(max_loc[1] + sy1)

        dx = matched_x - tx1
        dy = matched_y - ty1

        if score < min_score:
            log.warning("⚠️ Correlación insuficiente entre vistas (score=%.2f < %.2f)", score, min_score)
            return dx, dy, score

        return dx, dy, score

    def _wait_settled(self, fallback_sec: float | None = None) -> None:
        """Pausa breve para amortiguar la inercia tras un swipe."""
        wait_s = fallback_sec if fallback_sec is not None else self.settle_wait_sec
        if not getattr(self.device, "is_mock", False) and hasattr(self.device, "wait_camera_settled"):
            settled = self.device.wait_camera_settled(timeout=1.2, max_shift=0.8, max_diff=25.0, need=2)
            if not settled:
                time.sleep(wait_s)
        else:
            time.sleep(wait_s)

    def execute_two_shot_survey(
        self,
        yolo_detector: Any | None = None,
        wall_detector: Any | None = None,
        deploy_detector: Any | None = None,
        min_score: float | None = None,
    ) -> GlobalVillageMap:
        """
        Ejecuta el protocolo de escaneo rápido en 2 tomas:
        1. Zoom-out para alejar la cámara.
        2. Swipe rápido al Norte -> Captura Vista A.
        3. Swipe controlado al Sur -> Captura Vista B.
        4. Alineación por correlación de plantillas (dx, dy).
        5. Fusión en GlobalVillageMap (con descarte estricto de Vista B si score < 0.65).
        """
        score_thresh = min_score if min_score is not None else self.min_correlation_score
        log.info("🔭 Iniciando escaneo rápido de aldea en 2 tomas (Norte -> Sur)...")

        # 1. Zoom-Out base
        self.device.zoom_out()
        self._wait_settled(fallback_sec=0.25)

        # 2. Posicionamiento rápido hacia el Norte (Vista A)
        nx1, ny1, nx2, ny2 = self.swipe_north_coords
        dur_n = self.north_duration_ms / 1000.0
        log.info("📷 Moviendo cámara al extremo Norte para Vista A (%d, %d -> %d, %d)...", nx1, ny1, nx2, ny2)
        if hasattr(self.device, "d") and hasattr(self.device.d, "shell"):
            self.device.d.shell(f"input swipe {nx1} {ny1} {nx2} {ny2} {int(self.north_duration_ms)}")
        else:
            self.device.swipe(nx1, ny1, nx2, ny2, duration=dur_n)
        self._wait_settled(fallback_sec=self.settle_wait_sec)

        # Captura Vista A
        img_a = self.device.screenshot()
        h_a, w_a = img_a.shape[:2] if img_a is not None else (self.device.height, self.device.width)

        # Inferencia en Vista A
        y_det = yolo_detector if yolo_detector is not None else get_detector()
        w_det = wall_detector if wall_detector is not None else get_wall_seg_detector()
        d_det = deploy_detector if deploy_detector is not None else get_deploy_zone_detector()

        raw_dets_a = y_det.detect(img_a) if (y_det and hasattr(y_det, "detect") and img_a is not None) else []
        dets_a = _filter_hud_detections(raw_dets_a, h_a, w_a)
        wall_mask_a = w_det.predict(img_a) if (w_det and hasattr(w_det, "predict") and img_a is not None) else None
        deploy_mask_a = d_det.predict_mask(img_a) if (d_det and hasattr(d_det, "predict_mask") and img_a is not None) else None

        # 3. Barrido continuo controlado hacia el Sur (Vista B)
        sx1, sy1, sx2, sy2 = self.swipe_south_coords
        dur_s = self.south_duration_ms / 1000.0
        log.info("📷 Moviendo cámara al extremo Sur para Vista B (%d, %d -> %d, %d)...", sx1, sy1, sx2, sy2)
        if hasattr(self.device, "d") and hasattr(self.device.d, "shell"):
            self.device.d.shell(f"input swipe {sx1} {sy1} {sx2} {sy2} {int(self.south_duration_ms)}")
        else:
            self.device.swipe(sx1, sy1, sx2, sy2, duration=dur_s)
        self._wait_settled(fallback_sec=self.settle_wait_sec)

        # Captura Vista B
        img_b = self.device.screenshot()
        h_b, w_b = img_b.shape[:2] if img_b is not None else (self.device.height, self.device.width)

        # 4. Cálculo de desplazamiento milimétrico
        self.last_img_a = img_a
        self.last_img_b = img_b
        self.current_flank = "sur"
        shift_res = self.compute_camera_shift(img_a, img_b, min_score=score_thresh)

        # REGLA ESTRICTA DE SEGURIDAD ACORDADA:
        # Si score < 0.65 o falló la correlación, se DESCARTA COMPLETAMENTE la Vista B
        # y se retorna el GlobalVillageMap inicializado únicamente con Vista A.
        if shift_res is None or shift_res[2] < score_thresh:
            actual_score = shift_res[2] if shift_res is not None else 0.0
            log.warning(
                "⚠️ Correlación de cámara insuficiente (score=%.2f < %.2f). "
                "FALLBACK ACTIVO: Descartando Vista B por seguridad; operando exclusivamente con Vista A.",
                actual_score, score_thresh
            )
            gmap = GlobalVillageMap(initial_screen_size=(w_a, h_a))
            gmap.add_viewport("vista_a", (0, 0), img_a, dets_a, wall_mask_a, deploy_mask_a)
            gmap.shift_score = actual_score
            gmap.is_single_view = True
            self.current_flank = "norte"
            return gmap

        # Si el score >= min_score, procesar Vista B y fusionar
        dx, dy, score = shift_res
        log.info("✅ Registro milimétrico exitoso: dx=%d, dy=%d (score=%.2f >= %.2f)", dx, dy, score, score_thresh)

        raw_dets_b = y_det.detect(img_b) if (y_det and hasattr(y_det, "detect") and img_b is not None) else []
        dets_b = _filter_hud_detections(raw_dets_b, h_b, w_b)
        wall_mask_b = w_det.predict(img_b) if (w_det and hasattr(w_det, "predict") and img_b is not None) else None
        deploy_mask_b = d_det.predict_mask(img_b) if (d_det and hasattr(d_det, "predict_mask") and img_b is not None) else None

        gmap = GlobalVillageMap(initial_screen_size=(w_a, h_a))
        gmap.shift_score = score
        gmap.add_viewport("vista_a", (0, 0), img_a, dets_a, wall_mask_a, deploy_mask_a)
        gmap.add_viewport("vista_b", (dx, dy), img_b, dets_b, wall_mask_b, deploy_mask_b)

        log.info(
            "🗺️ Mapa Global construido con éxito: %d edificios totales (%d deduplicados), dimensiones: %dx%d.",
            len(gmap.buildings), (len(dets_a) + len(dets_b)) - len(gmap.buildings), gmap.canvas_w, gmap.canvas_h
        )
        return gmap

    def reposition_and_recalibrate(
        self,
        target_flank: str,
        global_map: GlobalVillageMap,
        min_score: float = 0.65,
    ) -> tuple[int, int]:
        """
        Reposiciona la cámara al flanco deseado y recalibra el desplazamiento real post-swipe
        para compensar la inercia residual física de ADB.

        RESTRICCIÓN 1 (Límite de Flanco):
        Solo ejecuta desplazamientos verticales a lo largo del corredor registrado (Norte <-> Sur).
        Los flancos 'este' y 'oeste' se cubren por elevación vertical sin hacer paneos horizontales.

        RESTRICCIÓN 2 (Ajuste #2 / Fallback Seguro):
        Si la correlación tras el movimiento es baja (score < 0.65), utiliza como fallback seguro
        el desplazamiento nominal correspondiente sin propagar derivas erróneas.
        """
        flank_key = target_flank.lower().strip()
        expected_flank = "norte" if flank_key in ("norte", "north") else "sur"

        nominal_north = (0, 0)
        nominal_south = global_map.shift_b or (0, 0)

        # Si el mapa es de vista única o no hay desplazamiento registrado, operar en (0, 0)
        if global_map.is_single_view or global_map.shift_b is None:
            log.info("ℹ️ Mapa global opera en vista única; offset fijo (0, 0).")
            return 0, 0

        # Si el flanco deseado ya coincide con la posición actual de la cámara
        current_pos = getattr(self, "current_flank", "sur")
        if expected_flank == current_pos:
            log.info("📷 Cámara ya se encuentra en flanco %s. Sin necesidad de swipe.", expected_flank.upper())
            nominal_offset = nominal_north if expected_flank == "norte" else nominal_south
            ref_img = self.last_img_a if expected_flank == "norte" else self.last_img_b
            if ref_img is not None:
                cur_screen = self.device.screenshot()
                shift_res = self.compute_camera_shift(ref_img, cur_screen, min_score=min_score)
                if shift_res is not None and shift_res[2] >= min_score:
                    dx, dy, score = shift_res
                    return nominal_offset[0] + dx, nominal_offset[1] + dy
            return nominal_offset

        # Ejecutar desplazamiento exclusivamente VERTICAL
        if expected_flank == "norte":
            nx1, ny1, nx2, ny2 = self.swipe_north_coords
            dur = self.north_duration_ms / 1000.0
            log.info("📷 Reposicionando cámara verticalmente al Norte (%d,%d -> %d,%d)...", nx1, ny1, nx2, ny2)
            if hasattr(self.device, "d") and hasattr(self.device.d, "shell"):
                self.device.d.shell(f"input swipe {nx1} {ny1} {nx2} {ny2} {int(self.north_duration_ms)}")
            else:
                self.device.swipe(nx1, ny1, nx2, ny2, duration=dur)
            self._wait_settled(fallback_sec=self.settle_wait_sec)
            self.current_flank = "norte"
            nominal_offset = nominal_north
            ref_img = self.last_img_a
        else:
            sx1, sy1, sx2, sy2 = self.swipe_south_coords
            dur = self.south_duration_ms / 1000.0
            log.info("📷 Reposicionando cámara verticalmente al Sur (%d,%d -> %d,%d)...", sx1, sy1, sx2, sy2)
            if hasattr(self.device, "d") and hasattr(self.device.d, "shell"):
                self.device.d.shell(f"input swipe {sx1} {sy1} {sx2} {sy2} {int(self.south_duration_ms)}")
            else:
                self.device.swipe(sx1, sy1, sx2, sy2, duration=dur)
            self._wait_settled(fallback_sec=self.settle_wait_sec)
            self.current_flank = "sur"
            nominal_offset = nominal_south
            ref_img = self.last_img_b

        # Recalibración de inercia
        cur_screen = self.device.screenshot()
        if ref_img is None:
            return nominal_offset

        shift_res = self.compute_camera_shift(ref_img, cur_screen, min_score=min_score)
        if shift_res is None or shift_res[2] < min_score:
            actual_score = shift_res[2] if shift_res is not None else 0.0
            log.warning(
                "⚠️ Recalibración post-swipe con score bajo (score=%.2f < %.2f). "
                "FALLBACK SEGURO: Usando offset nominal %s sin deriva.",
                actual_score, min_score, nominal_offset
            )
            return nominal_offset

        dx, dy, score = shift_res
        calibrated_offset = (nominal_offset[0] + dx, nominal_offset[1] + dy)
        log.info(
            "🎯 Inercia recalibrada con éxito para flanco %s: offset=(%d, %d) [deriva=(%d, %d), score=%.2f]",
            expected_flank.upper(), calibrated_offset[0], calibrated_offset[1], dx, dy, score
        )
        return calibrated_offset

    def recalibrate_camera_offset(
        self,
        current_screen: np.ndarray,
        reference_screen: np.ndarray,
        base_offset: tuple[int, int] = (0, 0),
    ) -> tuple[int, int, float]:
        """
        Recalibra el desplazamiento real tras un swipe para compensar la inercia residual.
        Retorna (real_dx, real_dy, score).
        """
        res = self.compute_camera_shift(reference_screen, current_screen, min_score=0.50)
        if res is None:
            return base_offset[0], base_offset[1], 0.0
        return res[0], res[1], res[2]
