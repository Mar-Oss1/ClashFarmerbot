"""
attack/perception_service.py
Servicio de percepción compartido para análisis de frame (DeployZoneDetector, YOLO,
WallSegDetector, frontera legal y accesibilidad por zona).
"""
import math
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

from attack import geometry as _geometry
from core.config import SETTINGS
from core.logger import get_logger
from core.perf import perf_span
from core.vision import build_dated_capture_path, save_debug_image_async
from vision.hud import get_battle_hud_mask
from vision.yolo_detector import Detection, get_detector

log = get_logger("deployment")


class PerceptionService:
    """Encapsula inferencia CV/ONNX, congelamiento de máscaras y accesibilidad por zona."""

    def __init__(
        self,
        *,
        frozen_deploy_masks: Optional[dict[str, dict]] = None,
        combat_zones: Optional[set[str]] = None,
    ):
        self.frozen_deploy_masks: dict[str, dict] = (
            frozen_deploy_masks if frozen_deploy_masks is not None else {}
        )
        self.combat_zones: set[str] = combat_zones if combat_zones is not None else set()
        self.last_zone_wall_mask: Optional[np.ndarray] = None

    @staticmethod
    def get_ready_deploy_zone_detector(dz=None):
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
    def dz_has_valid_mask(dz, screen: Optional[np.ndarray]) -> bool:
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

    def freeze_clean_deploy_mask(
        self,
        screen: Optional[np.ndarray],
        zone_name: str = "CENTRO",
        dz=None,
        force: bool = False,
        *,
        settings_cfg: Optional[dict] = None,
    ) -> Optional[np.ndarray]:
        """
        Captura y congela la máscara limpia de DeployZoneDetector para `zone_name`
        ANTES de lanzar hechizos o tropas (evitando corrupción por brillos de Jump/Haste).
        Si la vista es un flanco tras paneo y existe máscara limpia congelada de CENTRO,
        combina la región solapada limpia trasladada por el shift real con el borde nuevo.
        """
        cfg = settings_cfg if settings_cfg is not None else SETTINGS
        zone_key = (zone_name or "CENTRO").strip().upper()
        existing = self.frozen_deploy_masks.get(zone_key)
        if existing is not None and not force:
            return existing.get("mask")
        if zone_key in self.combat_zones and not force:
            return existing.get("mask") if existing is not None else None

        dz_obj = self.get_ready_deploy_zone_detector(dz)
        mode = cfg.get("attack", {}).get("boundary_detection_mode", "deploy_zone_finder")

        pan_mask: Optional[np.ndarray] = None
        if dz_obj is not None and screen is not None:
            has_valid = self.dz_has_valid_mask(dz_obj, screen)
            if (
                not has_valid
                and mode in ("deploy_zone_finder", "ai", "ai_deploy_zone")
                and (np.any(screen) or type(dz_obj).__name__ != "DeployZoneDetector")
            ):
                try:
                    dz_obj.predict_mask(screen)
                    has_valid = self.dz_has_valid_mask(dz_obj, screen)
                except Exception:
                    has_valid = False
            if has_valid and isinstance(getattr(dz_obj, "last_mask", None), np.ndarray):
                pan_mask = dz_obj.last_mask.copy()

        center_entry = self.frozen_deploy_masks.get("CENTRO") if zone_key != "CENTRO" else None
        final_mask = pan_mask
        if (
            center_entry is not None
            and screen is not None
            and center_entry.get("screen") is not None
            and isinstance(center_entry.get("mask"), np.ndarray)
        ):
            shift = _geometry.compute_exact_camera_shift(
                center_entry["screen"], screen, settings_cfg=cfg
            )
            if shift is not None:
                dx, dy = shift
                shifted_center = _geometry.translate_mask_by_shift(
                    center_entry["mask"], dx, dy, fill_value=255, exclude_hud=True
                )
                known_overlap = shifted_center != 255
                if pan_mask is not None and pan_mask.shape == shifted_center.shape:
                    final_mask = np.where(known_overlap, shifted_center, pan_mask).astype(np.uint8)
                else:
                    final_mask = shifted_center

        if final_mask is None:
            return None

        self.frozen_deploy_masks[zone_key] = {
            "mask": final_mask.copy(),
            "screen": screen.copy() if isinstance(screen, np.ndarray) else None,
            "detector": dz_obj,
        }
        return self.frozen_deploy_masks[zone_key]["mask"]

    def resolve_deploy_mask_for_screen(
        self,
        screen: Optional[np.ndarray],
        zone_name: str = "CENTRO",
        dz=None,
        *,
        settings_cfg: Optional[dict] = None,
    ) -> tuple[Optional[np.ndarray], Optional[object]]:
        """
        Retorna `(mask_para_encuadre, detector)` priorizando la máscara limpia congelada.
        Si el encuadre cambió tras un paneo o desplazamiento de cámara, traslada la máscara
        congelada usando el desplazamiento real `compute_exact_camera_shift`.
        """
        cfg = settings_cfg if settings_cfg is not None else SETTINGS
        cache_cv_enabled = bool(cfg.get("perf", {}).get("cache_cv_ops", False))
        zone_key = (zone_name or "CENTRO").strip().upper()
        dz_obj = self.get_ready_deploy_zone_detector(dz)
        entry = self.frozen_deploy_masks.get(zone_key)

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
                        _geometry.frame_fingerprint(screen) == _geometry.frame_fingerprint(ref_screen)
                        if cache_cv_enabled
                        else np.array_equal(screen, ref_screen)
                    )
                )
            ):
                return ref_mask, det_ref

            shift = _geometry.compute_exact_camera_shift(ref_screen, screen, settings_cfg=cfg)
            if shift is not None:
                dx, dy = shift
                shifted = _geometry.translate_mask_by_shift(
                    ref_mask, dx, dy, fill_value=255, exclude_hud=(dx != 0 or dy != 0)
                )
                if dz_obj is not None and self.dz_has_valid_mask(dz_obj, screen):
                    live_m = dz_obj.last_mask
                    if isinstance(live_m, np.ndarray) and live_m.shape == shifted.shape:
                        shifted = np.where(shifted != 255, shifted, live_m).astype(np.uint8)
                return shifted, det_ref

            if zone_key in self.combat_zones:
                return ref_mask, det_ref

        if zone_key not in self.combat_zones and dz_obj is not None:
            if self.dz_has_valid_mask(dz_obj, screen) and isinstance(getattr(dz_obj, "last_mask", None), np.ndarray):
                frozen = self.freeze_clean_deploy_mask(
                    screen, zone_name=zone_key, dz=dz_obj, settings_cfg=cfg
                )
                if frozen is not None:
                    return frozen, dz_obj

        center_entry = self.frozen_deploy_masks.get("CENTRO")
        if (
            center_entry is not None
            and screen is not None
            and center_entry.get("screen") is not None
            and isinstance(center_entry.get("mask"), np.ndarray)
        ):
            shift = _geometry.compute_exact_camera_shift(
                center_entry["screen"], screen, settings_cfg=cfg
            )
            if shift is not None:
                dx, dy = shift
                shifted_c = _geometry.translate_mask_by_shift(
                    center_entry["mask"], dx, dy, fill_value=255, exclude_hud=(dx != 0 or dy != 0)
                )
                det_ref = dz_obj if dz_obj is not None else center_entry.get("detector")
                return shifted_c, det_ref

        if dz_obj is not None and self.dz_has_valid_mask(dz_obj, screen):
            lm = getattr(dz_obj, "last_mask", None)
            if isinstance(lm, np.ndarray):
                return lm, dz_obj

        return None, None

    def classify_zone_accessibility(
        self,
        screen: Optional[np.ndarray],
        detections: list[Detection],
        clean_mask: Optional[np.ndarray],
        zone_name: str,
        precomputed_wall_mask: Optional[np.ndarray] = None,
        skip_wall_seg: bool = False,
        projected_active_jumps: Optional[list[tuple[int, int, float]]] = None,
        *,
        tier_counts_summary: Optional[dict[int, int]] = None,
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
            self.last_zone_wall_mask = wall_mask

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
            if tier_counts_summary is not None:
                for t_k in (0, 1, 2):
                    tier_counts_summary[t_k] = tier_counts_summary.get(t_k, 0) + res.tier_counts.get(t_k, 0)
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

    def detect_red_exclusion_boundary(
        self,
        detections: Optional[list[Detection]] = None,
        screen_flash: Optional[np.ndarray] = None,
        mode: Optional[str] = None,
        *,
        device: Any = None,
        select_goblins_fn: Optional[Callable[[], Any]] = None,
        raw_click_fn: Optional[Callable[[int, int], Any]] = None,
        detector: Any = None,
        detect_boundary_fn: Optional[Callable[..., tuple[Any, Any]]] = None,
        settings_cfg: Optional[dict] = None,
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[str]]:
        """
        Sondea la retícula roja de exclusión y retorna `(red_contour, green_contour, debug_path)`.
        """
        cfg = settings_cfg if settings_cfg is not None else SETTINGS
        boundary_fn = detect_boundary_fn or _geometry.detect_village_boundary
        try:
            active_mode = mode or cfg.get("attack", {}).get("boundary_detection_mode", "canonical_diamond")
            if screen_flash is None:
                if active_mode not in ("canonical_diamond", "deploy_zone_finder", "ai", "ai_deploy_zone"):
                    if select_goblins_fn is not None:
                        select_goblins_fn()
                    if raw_click_fn is not None:
                        raw_click_fn(1200, 540)
                    time.sleep(0.08)
                if device is not None:
                    screen_flash = device.screenshot()

            if screen_flash is None:
                return None, None, None

            if detections is None:
                det = detector if detector is not None else get_detector()
                if det and det.is_ready():
                    detections = det.detect(screen_flash)
                else:
                    detections = []

            red_contour, green_contour = boundary_fn(screen_flash, detections=detections, mode=active_mode)
            debug_path: Optional[str] = None

            if green_contour is not None and len(green_contour) >= 3:
                dbg = screen_flash.copy()
                _, w = dbg.shape[:2]

                if red_contour is not None:
                    cv2.drawContours(dbg, [red_contour], -1, (0, 0, 255), 2)
                cv2.drawContours(dbg, [green_contour], -1, (0, 255, 0), 3)

                if detections:
                    for d in detections:
                        x1, y1, x2, y2 = d.bbox_xyxy
                        cv2.rectangle(dbg, (x1, y1), (x2, y2), (255, 200, 0), 2)
                        cv2.putText(
                            dbg,
                            d.cls_name,
                            (x1, max(y1 - 6, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (255, 200, 0),
                            1,
                        )

                moments = cv2.moments(green_contour)
                if moments["m00"] > 0:
                    cx = int(moments["m10"] / moments["m00"])
                    cy = int(moments["m01"] / moments["m00"])
                    cv2.drawMarker(dbg, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 25, 2)

                cv2.rectangle(dbg, (0, 0), (w, 40), (20, 20, 20), -1)
                banner_text = (
                    f"Boundary Mode: {active_mode} | Red Pts: {len(red_contour) if red_contour is not None else 0} "
                    f"| Green Pts: {len(green_contour)} | Buildings: {len(detections or [])} (0 Cuts)"
                )
                cv2.putText(dbg, banner_text, (20, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

                debug_path = build_dated_capture_path("red_boundary_detected.png")
                if cfg.get("debug", {}).get("save_debug_images", True):
                    save_debug_image_async(debug_path, dbg)
                    log.info(
                        "🎯 Línea roja detectada con éxito (modo=%s). Guardada frontera legal verde en: %s",
                        active_mode,
                        debug_path,
                    )
            return red_contour, green_contour, debug_path
        except Exception as e:
            log.warning("Sondeo de zona roja omitido o fallido: %s", e)
            return None, None, None

    def detect_valid_targets(
        self,
        screen: np.ndarray,
        zone_name: str,
        *,
        detector: Any = None,
        filter_resource_fn: Optional[Callable[[list[Detection]], list[Detection]]] = None,
        exclude_centers: Optional[list[tuple[int, int]]] = None,
        precomputed_detections: Optional[list[Detection]] = None,
    ) -> tuple[bool, list[Detection], np.ndarray]:
        """
        Ejecuta YOLO (si no viene precomputado), filtra por recurso objetivo y excluye HUD/centros.
        Retorna `(detector_ready, valid_dets, hud_mask)`.
        """
        h, w = screen.shape[:2]
        det = detector if detector is not None else get_detector()
        if not det or not det.is_ready():
            log.warning("[%s] Detector YOLO no disponible.", zone_name)
            return False, [], get_battle_hud_mask(h, w, include_drop_safe_strip=True)

        raw_dets = precomputed_detections if precomputed_detections is not None else det.detect(screen)
        if filter_resource_fn is not None:
            raw_dets = filter_resource_fn(raw_dets)
        hud_visible = get_battle_hud_mask(h, w, include_drop_safe_strip=False)
        hud_mask = get_battle_hud_mask(h, w, include_drop_safe_strip=True)

        excluded_pts = list(exclude_centers) if exclude_centers else []
        valid_dets = []
        for d in raw_dets:
            cx, cy = d.center
            if excluded_pts and any(math.hypot(cx - ex, cy - ey) < 25.0 for ex, ey in excluded_pts):
                continue
            if 0 <= cy < h and 0 <= cx < w and hud_visible[cy, cx] == 0:
                valid_dets.append(d)

        return True, valid_dets, hud_mask

    def resolve_zone_boundary(
        self,
        screen: np.ndarray,
        valid_dets: list[Detection],
        zone_name: str,
        *,
        precomputed_red: Optional[np.ndarray] = None,
        precomputed_green: Optional[np.ndarray] = None,
        detect_boundary_fn: Optional[Callable[..., tuple[Any, Any]]] = None,
        settings_cfg: Optional[dict] = None,
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Resuelve `(red_contour, green_contour)` para la zona dada bajo el span `zone.boundary`."""
        cfg = settings_cfg if settings_cfg is not None else SETTINGS
        if precomputed_green is not None and precomputed_red is not None:
            return precomputed_red, precomputed_green
        mode = cfg.get("attack", {}).get("boundary_detection_mode", "high_res_contour")
        boundary_fn = detect_boundary_fn or _geometry.detect_village_boundary
        with perf_span("zone.boundary"):
            return boundary_fn(screen, detections=valid_dets, mode=mode, zone_name=zone_name)
