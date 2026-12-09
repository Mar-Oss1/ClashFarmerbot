"""
attack/zone_quota_executor.py
Ejecutor de despliegue por cuotas dentro de una zona para DeploymentStrategy.
"""
import math
import time
from typing import Any, Optional

import cv2
import numpy as np

from attack import geometry as _geometry
from attack import jump_planner
from core.config import SETTINGS
from core.logger import get_logger
from core.perf import perf_span
from core.vision import build_dated_capture_path, save_debug_image_async
from humanizer.behavior import HumanBehavior

log = get_logger("deployment")


class ZoneQuotaExecutor:
    """Encapsula el ciclo de despliegue por cuotas, validación legal de drop y hechizos/SWB por zona."""

    def __init__(self, strategy: Any):
        self.strategy = strategy

    @staticmethod
    def is_legal_drop(
        px: int,
        py: int,
        *,
        w: int,
        h: int,
        hud_mask: np.ndarray,
        red_contour: Optional[np.ndarray],
        valid_dets: list,
        legal_margin_px: int,
        clean_mask: Optional[np.ndarray],
        binary_clean_mask: Optional[np.ndarray],
        has_clean_forbidden: bool,
        dz_live: Any,
        cache_cv_ops: bool,
        override_mask: Optional[np.ndarray] = None,
        override_dz: Any = None,
    ) -> bool:
        """Valida que `(px, py)` esté fuera de HUD, zona roja, bboxes y píxeles no desplegables."""
        if not (0 <= py < h and 0 <= px < w):
            return False
        if hud_mask[py, px] > 0:
            return False
        for det in valid_dets:
            bx1, by1, bx2, by2 = getattr(det, "bbox_xyxy", (0, 0, -1, -1))
            if (bx1 - 8) <= px <= (bx2 + 8) and (by1 - 8) <= py <= (by2 + 8):
                return False
        if cache_cv_ops and (override_mask is None or override_mask is clean_mask):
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
        if (active_b is None or not active_has_forbidden) and red_contour is not None and len(red_contour) >= 3:
            if cv2.pointPolygonTest(red_contour, (float(px), float(py)), True) > -min(6.0, float(legal_margin_px)):
                return False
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

    def execute_single_zone_quota_deploy(
        self,
        zone_name: str,
        deployed_drops_log: list,
        skip_spells: bool = False,
        precomputed_screen: Optional[np.ndarray] = None,
        precomputed_detections: Optional[list] = None,
        precomputed_green: Optional[np.ndarray] = None,
        precomputed_red: Optional[np.ndarray] = None,
        unreviewed_flanks: Optional[list[str]] = None,
        pending_flank_targets: Optional[list] = None,
        exterior_only: bool = False,
        exclude_centers: Optional[set[tuple[int, int]] | list[tuple[int, int]]] = None,
        attacked_centers_out: Optional[list[tuple[int, int]]] = None,
        precomputed_wall_mask: Optional[np.ndarray] = None,
        *,
        detector: Any = None,
        detect_boundary_fn: Any = None,
        settings_cfg: Optional[dict] = None,
    ) -> tuple[int, list]:
        """Ejecuta un ciclo completo y autónomo de despliegue por cuotas en `zone_name`."""
        s = self.strategy
        cfg = settings_cfg if settings_cfg is not None else SETTINGS
        cache_cv_ops = bool(cfg.get("perf", {}).get("cache_cv_ops", False))

        screen = precomputed_screen if precomputed_screen is not None else s.device.screenshot()
        if screen is None:
            log.warning("[%s] No se pudo obtener captura de pantalla.", zone_name)
            return 0, []
        s._last_attack_screen = screen
        s._last_zone_wall_mask = None

        h, w = screen.shape[:2]

        perception_svc = s._get_perception_service()
        det_ready, valid_dets, hud_mask = perception_svc.detect_valid_targets(
            screen=screen,
            zone_name=zone_name,
            detector=detector,
            filter_resource_fn=s.filter_detections_by_target_resource,
            exclude_centers=exclude_centers,
            precomputed_detections=precomputed_detections,
        )
        if not det_ready:
            return 0, []

        if not valid_dets:
            log.info("[%s] No se detectaron objetivos con botín en esta vista.", zone_name)
            return 0, []

        # 3. Detectar contorno de exclusión y contorno verde legal para ESTA vista
        red_contour, green_contour = perception_svc.resolve_zone_boundary(
            screen=screen,
            valid_dets=valid_dets,
            zone_name=zone_name,
            precomputed_red=precomputed_red,
            precomputed_green=precomputed_green,
            detect_boundary_fn=detect_boundary_fn,
            settings_cfg=cfg,
        )
        if precomputed_green is None or precomputed_red is None:
            s._cached_red_contour = red_contour
            s._cached_green_contour = green_contour

        if green_contour is None or len(green_contour) < 3:
            log.warning("[%s] No se pudo resolver la frontera legal de la aldea en esta zona.", zone_name)
            return 0, valid_dets

        # 4. Clasificar objetivos alcanzables y objetivos bloqueados por HUD
        reachable_targets = []
        unreached_targets = []

        safe_y_min = int(cfg.get("attack", {}).get("safe_drop_y_min", s._SAFE_Y_MIN))
        safe_y_max = int(cfg.get("attack", {}).get("safe_drop_y_max", s._SAFE_Y_MAX))
        offset_px = _geometry.get_sneaky_border_offset_px(cfg)
        legal_margin_px = min(8, max(4, int(round(offset_px * 0.5))))
        zone_key = (zone_name or "CENTRO").strip().upper()

        # Congelar máscara limpia ANTES de lanzar hechizos/tropas (evita corrupción por brillo de Jump/Haste)
        s._freeze_clean_deploy_mask(screen, zone_name=zone_key)
        clean_mask, dz_live = s._resolve_deploy_mask_for_screen(screen, zone_name=zone_key)
        binary_clean_mask = (
            np.where(clean_mask == 0, 0, 1).astype(np.uint8)
            if isinstance(clean_mask, np.ndarray) and clean_mask.ndim == 2
            else None
        )
        has_clean_forbidden = bool(binary_clean_mask is not None and np.any(binary_clean_mask != 0))
        prep_clean_mask = (
            _geometry.sanitize_deploy_mask(clean_mask, settings_cfg=cfg)
            if clean_mask is not None and has_clean_forbidden
            else None
        )
        safe_bounds_eval = (s._SAFE_X_MIN, safe_y_min, s._SAFE_X_MAX, safe_y_max)

        zone_shift: Optional[tuple[int, int]] = None
        if zone_key != "CENTRO":
            center_entry = getattr(s, "_frozen_deploy_masks", {}).get("CENTRO")
            if isinstance(center_entry, dict) and isinstance(center_entry.get("screen"), np.ndarray):
                zone_shift = s._compute_exact_camera_shift(center_entry["screen"], screen)
        projected_active_jumps = s._get_projected_active_jumps(zone_name=zone_key, shift_from_center=zone_shift)

        skip_wall_seg = (
            zone_key != "CENTRO"
            and s._troop_inventory.get("jump", 0) <= 0
            and s._troop_inventory.get("swb", 0) <= 0
            and not projected_active_jumps
        )
        with perf_span("zone.accessibility"):
            acc_res, acc_map = s._classify_zone_accessibility(
                screen=screen,
                detections=valid_dets,
                clean_mask=clean_mask,
                zone_name=zone_key,
                precomputed_wall_mask=precomputed_wall_mask,
                skip_wall_seg=skip_wall_seg,
                projected_active_jumps=projected_active_jumps,
            )

        prev_zone_screen = getattr(s, "_active_zone_screen", None)
        s._active_zone_screen = screen
        try:
            for d in valid_dets:
                ct_acc = acc_map.get(id(d)) if acc_map else None
                if (
                    ct_acc is not None
                    and ct_acc.tier == 0
                    and ct_acc.drop_point is not None
                    and s._SAFE_X_MIN <= ct_acc.drop_point[0] <= s._SAFE_X_MAX
                    and safe_y_min <= ct_acc.drop_point[1] <= safe_y_max
                    and hud_mask[ct_acc.drop_point[1], ct_acc.drop_point[0]] == 0
                ):
                    drop_x, drop_y = int(ct_acc.drop_point[0]), int(ct_acc.drop_point[1])
                else:
                    drop_x, drop_y = s._get_drop_point_on_contour(
                        d.center,
                        green_contour,
                        red_contour=red_contour,
                        extra_margin_px=45.0,
                        zone_name=zone_name,
                        all_detections=valid_dets,
                    )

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
                        zone_anchor = jump_planner.get_zone_anchor_center(zone_key, (w, h), settings_cfg=cfg)
                        snapped_fix = (
                            _geometry.snap_ray_to_deploy_mask_border(
                                target_pt=d.center,
                                anchor_pt=zone_anchor,
                                deploy_mask=clean_mask,
                                offset_px=offset_px,
                                safe_bounds=safe_bounds_eval,
                                hud_mask=hud_mask,
                                all_detections=valid_dets,
                                zone_name=zone_key,
                                settings_cfg=cfg,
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

                # Fallback para objetivos tier=0 (aldeas de progreso / huecos internos):
                # si el drop quedó > 180 px o fuera de zona segura, buscar el píxel legal más cercano en DeployZone.
                target_tier_eval = ct_acc.tier if ct_acc is not None else 0
                cur_drop_dist = math.hypot(float(drop_x) - float(d.center[0]), float(drop_y) - float(d.center[1]))
                out_of_safe_strip = (
                    drop_y < safe_y_min
                    or drop_y > safe_y_max
                    or not (0 <= drop_y < h and 0 <= drop_x < w)
                    or hud_mask[drop_y, drop_x] > 0
                )
                if (
                    target_tier_eval == 0
                    and clean_mask is not None
                    and has_clean_forbidden
                    and (inside_red or out_of_safe_strip or cur_drop_dist > 180.0)
                ):
                    nearest_pt = _geometry.find_nearest_legal_drop_in_mask(
                        target_pt=d.center,
                        deploy_mask=clean_mask,
                        safe_bounds=safe_bounds_eval,
                        hud_mask=hud_mask,
                        red_contour=red_contour,
                        all_detections=valid_dets,
                        min_clearance_px=legal_margin_px,
                        roi_radius_px=320,
                        prepared_mask=prep_clean_mask,
                        settings_cfg=cfg,
                    )
                    if nearest_pt is not None:
                        nx, ny = nearest_pt
                        n_dist = math.hypot(float(nx) - float(d.center[0]), float(ny) - float(d.center[1]))
                        dz_ok = (
                            dz_live is None
                            or dz_live.is_point_deployable(
                                nx, ny, mask=binary_clean_mask, safety_margin_px=legal_margin_px
                            )
                        )
                        if dz_ok and (inside_red or out_of_safe_strip or n_dist < cur_drop_dist):
                            drop_x, drop_y = nx, ny
                            inside_red = False

                if inside_red or drop_y < safe_y_min or drop_y > safe_y_max or hud_mask[drop_y, drop_x] > 0:
                    unreached_targets.append(d)
                elif exterior_only and "collector" not in d.cls_name and s._storages_are_interior_locked([d], green_contour):
                    unreached_targets.append(d)
                else:
                    reachable_targets.append((d, (drop_x, drop_y)))
        finally:
            s._active_zone_screen = prev_zone_screen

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
            zone_name,
            len(reachable_targets),
            len(unreached_targets),
        )

        try:
            dbg_zone = screen.copy()
            if zone_key == "CENTRO":
                zx1, zy1, zx2, zy2 = (
                    int(safe_bounds_eval[0]),
                    int(safe_bounds_eval[1]),
                    int(safe_bounds_eval[2]),
                    int(safe_bounds_eval[3]),
                )
                cv2.rectangle(dbg_zone, (zx1, zy1), (zx2, zy2), (255, 255, 0), 2)
                margin_lbl = (
                    f"CENTRO ({zx1},{zy1})-({zx2},{zy2}) | "
                    f"margin L:{zx1} R:{max(0, w - 1 - zx2)} T:{zy1} B:{max(0, h - 1 - zy2)}"
                )
                cv2.putText(
                    dbg_zone,
                    margin_lbl,
                    (zx1 + 8, max(24, zy1 + 22)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (255, 255, 0),
                    1,
                )
            if red_contour is not None and len(red_contour) >= 3:
                cv2.polylines(dbg_zone, [red_contour.reshape(-1, 1, 2).astype(np.int32)], True, (0, 0, 255), 2)
            if green_contour is not None and len(green_contour) >= 3:
                cv2.polylines(dbg_zone, [green_contour.reshape(-1, 1, 2).astype(np.int32)], True, (0, 255, 0), 2)
            for d, (dx, dy) in reachable_targets:
                cv2.circle(dbg_zone, (dx, dy), 7, (255, 0, 255), -1)
                cv2.arrowedLine(dbg_zone, (dx, dy), (int(d.center[0]), int(d.center[1])), (255, 255, 0), 2, tipLength=0.15)
                cv2.putText(dbg_zone, f"{d.cls_name}", (dx - 20, max(20, dy - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)
            for ud in unreached_targets:
                cv2.circle(dbg_zone, (int(ud.center[0]), int(ud.center[1])), 8, (0, 0, 255), 2)
                cv2.putText(dbg_zone, f"UNREACHED: {ud.cls_name}", (int(ud.center[0]) - 30, int(ud.center[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 255), 1)
            out_zpath = build_dated_capture_path(f"zone_{zone_name}_debug.png")
            s.last_zone_debug_path = out_zpath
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
                    d
                    for d, _ in reachable_targets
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
                if (storages and s._storages_are_interior_locked(storages, green_contour)) or (acc_map and has_tier12_cluster):
                    centro_drop_points = [drop_pt for _, drop_pt in reachable_targets]
                    s._deploy_strategic_spells_centered(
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
                s._deploy_flank_spells(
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

        safe_bounds = (s._SAFE_X_MIN, safe_y_min, s._SAFE_X_MAX, safe_y_max)

        def _is_legal_drop(
            px: int,
            py: int,
            override_mask: Optional[np.ndarray] = None,
            override_dz=None,
        ) -> bool:
            return self.is_legal_drop(
                px,
                py,
                w=w,
                h=h,
                hud_mask=hud_mask,
                red_contour=red_contour,
                valid_dets=valid_dets,
                legal_margin_px=legal_margin_px,
                clean_mask=clean_mask,
                binary_clean_mask=binary_clean_mask,
                has_clean_forbidden=has_clean_forbidden,
                dz_live=dz_live,
                cache_cv_ops=cache_cv_ops,
                override_mask=override_mask,
                override_dz=override_dz,
            )

        # Alinear puntos de drop de almacenes interiores con entrada de Salto en máscara limpia
        if (
            clean_mask is not None
            and has_clean_forbidden
            and getattr(s, "_used_jump_points", None)
            and cfg.get("attack", {}).get("boundary_detection_mode", "deploy_zone_finder")
            in ("deploy_zone_finder", "ai", "ai_deploy_zone")
        ):
            zone_anchor = jump_planner.get_zone_anchor_center(zone_key, (w, h), settings_cfg=cfg)
            prep_jump_mask = _geometry.sanitize_deploy_mask(clean_mask, settings_cfg=cfg)
            if prep_jump_mask is not None:
                for idx_rt, (rt_d, _) in enumerate(reachable_targets):
                    if "collector" in rt_d.cls_name:
                        continue
                    closest_j = min(
                        s._used_jump_points,
                        key=lambda jp: np.hypot(jp[0] - rt_d.center[0], jp[1] - rt_d.center[1]),
                    )
                    if np.hypot(closest_j[0] - rt_d.center[0], closest_j[1] - rt_d.center[1]) <= 150.0:
                        j_drop = _geometry.snap_ray_to_deploy_mask_border(
                            target_pt=closest_j,
                            anchor_pt=zone_anchor,
                            deploy_mask=clean_mask,
                            offset_px=offset_px,
                            safe_bounds=safe_bounds,
                            hud_mask=hud_mask,
                            all_detections=valid_dets,
                            zone_name=zone_key,
                            prepared_mask=prep_jump_mask,
                            settings_cfg=cfg,
                        )
                        if (
                            j_drop is not None
                            and np.hypot(j_drop[0] - closest_j[0], j_drop[1] - closest_j[1]) <= 240.0
                            and _is_legal_drop(j_drop[0], j_drop[1])
                        ):
                            reachable_targets[idx_rt] = (rt_d, j_drop)

        # 5.5. Despliegue de Súper Rompemuros para detonar Capa 1 exterior (prohibido en Tier 0)
        t_last_swb = None
        atk_cfg_z = cfg.get("attack", {})
        use_swb = atk_cfg_z.get("use_super_wall_breakers", True) and not exterior_only
        swb_per_entry = int(atk_cfg_z.get("wb_per_breach", atk_cfg_z.get("swb_per_entry", 1)))
        swb_delay = float(atk_cfg_z.get("swb_sequence_delay_sec", 0.20))
        max_swb_breaches = int(atk_cfg_z.get("swb_max_breaches", 4))
        wb_exclusion_radius = float(atk_cfg_z.get("wb_breach_exclusion_radius_px", 160.0))

        swb_drop_points = []
        if use_swb and s._troop_inventory.get("swb", 0) > 0 and reachable_targets:
            active_jumps = getattr(s, "_used_jump_points", [])

            def has_jump_coverage(pt):
                if pt is None:
                    return False
                for jx, jy in active_jumps:
                    if np.hypot(pt[0] - jx, pt[1] - jy) < 140.0:
                        return True
                return False

            if acc_map:
                tier1_items = [
                    (d, dx, dy, acc_map[id(d)])
                    for d, (dx, dy) in reachable_targets
                    if id(d) in acc_map
                    and acc_map[id(d)].tier == 1
                    and not has_jump_coverage(d.center)
                    and not has_jump_coverage(acc_map[id(d)].first_wall_point)
                ]
                tier1_items.sort(
                    key=lambda item: (
                        0 if ("storage" in item[0].cls_name or item[0].cls_name == "town_hall") else 1,
                        s._QUOTA_PRIORITY.index(item[0].cls_name) if item[0].cls_name in s._QUOTA_PRIORITY else 99,
                    )
                )
                zone_anchor_wb = jump_planner.get_zone_anchor_center(zone_key, (w, h), settings_cfg=cfg)
                breach_wall_history = list(getattr(s, "_opened_wall_breaches", []))
                breach_drop_history = list(getattr(s, "_opened_breaches", set()))
                for d, dx, dy, ct_wb in tier1_items:
                    fwp = ct_wb.first_wall_point
                    wb_ref = fwp if fwp is not None else (dx, dy)
                    if fwp is not None and any(math.hypot(fwp[0] - bx, fwp[1] - by) < wb_exclusion_radius for bx, by in breach_wall_history):
                        continue
                    wb_dx, wb_dy = dx, dy
                    if ct_wb.drop_point is not None and _is_legal_drop(ct_wb.drop_point[0], ct_wb.drop_point[1]):
                        wb_dx, wb_dy = ct_wb.drop_point
                    elif fwp is not None and clean_mask is not None:
                        snapped_wb = _geometry.snap_ray_to_deploy_mask_border(
                            target_pt=fwp,
                            anchor_pt=zone_anchor_wb,
                            deploy_mask=clean_mask,
                            offset_px=offset_px,
                            safe_bounds=safe_bounds,
                            hud_mask=hud_mask,
                            all_detections=valid_dets,
                            zone_name=zone_key,
                            settings_cfg=cfg,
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
                candidates_priority = [
                    (d, dx, dy)
                    for d, (dx, dy) in reachable_targets
                    if ("storage" in d.cls_name or d.cls_name == "town_hall") and not has_jump_coverage(d.center)
                ]
                candidates_secondary = [
                    (d, dx, dy)
                    for d, (dx, dy) in reachable_targets
                    if not has_jump_coverage(d.center) and (d, dx, dy) not in candidates_priority
                ]
                candidates_fallback = [
                    (d, dx, dy)
                    for d, (dx, dy) in reachable_targets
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

            if swb_drop_points and s._ensure_super_wall_breaker_selected():
                if hasattr(s, "_combat_zones"):
                    s._combat_zones.add(zone_key)
                swb_tap_history: list[tuple[int, int]] = []
                for swb_dx, swb_dy, target_d, wall_pt in swb_drop_points:
                    if s._troop_inventory.get("swb", 0) <= 0:
                        break
                    count_to_deploy = min(swb_per_entry, s._troop_inventory.get("swb", 0))
                    log.info(
                        "💣 [%s] Lanzando %d Súper Rompemuros secuenciales en (%d, %d) hacia %s%s... (Remanente: %d)",
                        zone_name,
                        count_to_deploy,
                        swb_dx,
                        swb_dy,
                        target_d.cls_name,
                        f" (muro={wall_pt})" if wall_pt else "",
                        s._troop_inventory.get("swb", 0) - count_to_deploy,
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
                        s._raw_click(jx, jy)
                        swb_tap_history.append((jx, jy))
                        s._troop_inventory["swb"] -= 1
                        s._opened_breaches.add((swb_dx, swb_dy))
                        if wall_pt is not None and hasattr(s, "_opened_wall_breaches"):
                            s._opened_wall_breaches.append(wall_pt)
                        HumanBehavior.sleep_jittered(swb_delay, spread=0.15)
                    HumanBehavior.sleep_jittered(0.11, spread=0.25)
                t_last_swb = time.monotonic()

        # 5.6. Despliegue de Héroes de Vanguardia
        use_heroes = cfg.get("attack", {}).get("use_heroes", True) and not exterior_only
        if use_heroes and not getattr(s, "_heroes_deployed_in_battle", False):
            if swb_drop_points:
                hero_drop_x, hero_drop_y = swb_drop_points[0][0], swb_drop_points[0][1]
            elif reachable_targets:
                hero_drop_x, hero_drop_y = reachable_targets[0][1][0], reachable_targets[0][1][1]
            else:
                hero_drop_x, hero_drop_y = 1200, safe_y_max

            log.info("👑 [%s] Desplegando Héroes de Vanguardia en brecha principal (%d, %d)...", zone_name, hero_drop_x, hero_drop_y)
            s._deploy_heroes_spearhead(hero_drop_x, hero_drop_y, safe_y_min, safe_y_max)

        # 5.7. Despliegue táctico de Hechizos de Aceleración vinculados preferentemente a Saltos
        haste_per_breach = 0 if exterior_only else int(cfg.get("attack", {}).get("haste_per_breach", 1))
        if haste_per_breach > 0 and s._troop_inventory.get("haste", 0) > 0 and reachable_targets:
            if acc_map:
                haste_targets = [
                    item
                    for item in reachable_targets
                    if getattr(acc_map.get(id(item[0])), "tier", 0) >= 1
                    and ("storage" in item[0].cls_name or item[0].cls_name == "town_hall")
                ]
            else:
                haste_targets = [item for item in reachable_targets if "storage" in item[0].cls_name or item[0].cls_name == "town_hall"]
                if not haste_targets:
                    haste_targets = reachable_targets[:1]

            active_jumps = getattr(s, "_used_jump_points", [])
            haste_tap_history: list[tuple[int, int]] = []
            for h_target, (h_dx, h_dy) in haste_targets[:2]:
                if s._troop_inventory.get("haste", 0) <= 0:
                    break
                closest_jump = None
                if active_jumps:
                    closest_jump = min(active_jumps, key=lambda j: np.hypot(j[0] - h_target.center[0], j[1] - h_target.center[1]))
                    if np.hypot(closest_jump[0] - h_target.center[0], closest_jump[1] - h_target.center[1]) > 220.0:
                        closest_jump = None

                if closest_jump is not None:
                    s._deploy_haste_near_jump(closest_jump, h_target.center, zone_name=zone_name, safe_y_min=safe_y_min, safe_y_max=safe_y_max)
                else:
                    mid_hx = int(round((h_dx + h_target.center[0]) / 2.0))
                    mid_hy = int(round((h_dy + h_target.center[1]) / 2.0))
                    mid_hx = int(np.clip(mid_hx, s._SAFE_X_MIN, s._SAFE_X_MAX))
                    mid_hy = int(np.clip(mid_hy, safe_y_min, safe_y_max))

                    if not s._is_spell_duplicate("haste", mid_hx, mid_hy) and s._ensure_spell_selected("haste"):
                        count_haste = min(haste_per_breach, s._troop_inventory.get("haste", 0))
                        log.info(
                            "⚡ [%s] Lanzando %d Hechizo de Aceleración en corredor hacia %s en (%d, %d)... (Remanente: %d)",
                            zone_name,
                            count_haste,
                            h_target.cls_name,
                            mid_hx,
                            mid_hy,
                            s._troop_inventory.get("haste", 0) - count_haste,
                        )
                        for _ in range(count_haste):
                            jx, jy = HumanBehavior.enforce_min_separation(
                                (mid_hx, mid_hy),
                                previous_points=haste_tap_history[-3:],
                                min_dist_px=8.0,
                                bounds=safe_bounds,
                                jitter_px=4,
                            )
                            s._raw_click(jx, jy)
                            haste_tap_history.append((jx, jy))
                            s._troop_inventory["haste"] -= 1
                            s._record_cast_spell("haste", jx, jy)
                            HumanBehavior.sleep_jittered(0.12, spread=0.20)
                        HumanBehavior.sleep_jittered(0.12, spread=0.20)
                    elif s._is_spell_duplicate("haste", mid_hx, mid_hy):
                        continue
                    else:
                        break

        # 6. Despliegue de tropas con ranura cacheada
        if t_last_swb is not None:
            elapsed_swb = time.monotonic() - t_last_swb
            lead_wait = float(cfg.get("attack", {}).get("swb_travel_lead_sec", 0.85))
            if elapsed_swb < lead_wait and not getattr(s.device, "is_mock", False):
                time.sleep(lead_wait - elapsed_swb)

        if s._troop_inventory.get("goblins", 0) > 0:
            if s._is_goblin_slot_exhausted(screen):
                log.info(
                    "🛑 [%s] Tarjeta de Duendes Furtivos agotada (slot en escala de grises). "
                    "Sincronizando inventario a 0 y deteniendo despliegue.",
                    zone_name,
                )
                s._troop_inventory["goblins"] = 0
                return 0, unreached_targets
            s._ensure_goblins_selected()
            if s._is_goblin_slot_exhausted(screen):
                log.info(
                    "🛑 [%s] Tarjeta de Duendes Furtivos agotada (slot en escala de grises). "
                    "Sincronizando inventario a 0 y deteniendo despliegue.",
                    zone_name,
                )
                s._troop_inventory["goblins"] = 0
                return 0, unreached_targets
        if hasattr(s, "_combat_zones"):
            s._combat_zones.add(zone_key)
        total_deployed = 0

        def target_openness_rank(item):
            d, (drop_x, drop_y) = item
            is_collector = "collector" in d.cls_name
            has_jump = any(np.hypot(d.center[0] - jx, d.center[1] - jy) < 150.0 for jx, jy in s._used_jump_points)
            has_breach = any(np.hypot(drop_x - bx, drop_y - by) < 150.0 for bx, by in s._opened_breaches)

            if d.cls_name == "town_hall":
                dist_to_drop = float(np.hypot(d.center[0] - drop_x, d.center[1] - drop_y))
                is_open = has_jump or dist_to_drop < 160.0
            else:
                is_open = is_collector or has_jump or has_breach

            loot_prio = s._QUOTA_PRIORITY.index(d.cls_name) if d.cls_name in s._QUOTA_PRIORITY else 99
            return (0 if is_open else 1, loot_prio)

        reachable_targets.sort(key=target_openness_rank)

        if acc_map:
            wb_excl = float(cfg.get("attack", {}).get("wb_breach_exclusion_radius_px", 160.0))
            open_targets = []
            skipped_closed_count = 0
            for d_item, (r_dx, r_dy) in reachable_targets:
                ct_item = acc_map.get(id(d_item))
                if ct_item is not None and ct_item.tier >= 1:
                    fwp = getattr(ct_item, "first_wall_point", None)
                    has_jump = any(
                        np.hypot(d_item.center[0] - jx, d_item.center[1] - jy) < 160.0
                        or (fwp is not None and np.hypot(fwp[0] - jx, fwp[1] - jy) < 160.0)
                        for jx, jy in s._used_jump_points
                    ) or (
                        bool(projected_active_jumps)
                        and (
                            s._has_projected_active_jump_near(d_item.center, projected_active_jumps, factor=1.2)
                            or (fwp is not None and s._has_projected_active_jump_near(fwp, projected_active_jumps, factor=1.2))
                        )
                    )
                    has_wb_drop = any(
                        np.hypot(r_dx - bx, r_dy - by) < wb_excl
                        for bx, by in s._opened_breaches
                    )
                    has_wb_wall = bool(
                        fwp is not None
                        and any(
                            np.hypot(fwp[0] - bx, fwp[1] - by) < wb_excl
                            for bx, by in getattr(s, "_opened_wall_breaches", [])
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

        min_drop_sep = float(cfg.get("attack", {}).get("min_drop_separation_px", 18.0))
        min_burst_sep = float(cfg.get("attack", {}).get("min_burst_tap_separation_px", 5.0))
        red_push_px = float(cfg.get("attack", {}).get("red_zone_outward_push_px", 45.0))
        zone_drop_history: list[tuple[int, int]] = []
        burst_tap_history: list[tuple[int, int]] = []

        def _sync_live_goblin_bar(cur_screen: Optional[np.ndarray]) -> Optional[int]:
            if cur_screen is None or not isinstance(cur_screen, np.ndarray) or cur_screen.size == 0:
                return None
            if s.army is None or not hasattr(s.army, "read_goblin_count_in_battle_bar"):
                return None
            try:
                gpos = s._cached_goblin_slot_pos or getattr(getattr(s, "_battle_slots", None), "goblin", None)
                val = s.army.read_goblin_count_in_battle_bar(cur_screen, goblin_pos=gpos)
                if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                    return val
            except Exception:
                return None
            return None

        def _tap_goblin_burst(pt: tuple[int, int], burst_quota: int) -> int:
            fast_enabled = bool(cfg.get("attack", {}).get("fast_deploy_enabled", True))
            is_real_dev = (
                s.device is not None
                and not getattr(s.device, "is_mock", False)
                and type(s.device).__name__ != "MagicMock"
            )
            if fast_enabled and is_real_dev and burst_quota >= 4 and hasattr(s.device, "hold_burst"):
                jx, jy = HumanBehavior.enforce_min_separation(
                    pt,
                    previous_points=burst_tap_history[-3:],
                    min_dist_px=min_burst_sep,
                    bounds=safe_bounds,
                    jitter_px=5,
                    validator=_is_legal_drop,
                )
                s.device.hold_burst(jx, jy, count=burst_quota)
                burst_tap_history.append((jx, jy))
                s._troop_inventory["goblins"] -= burst_quota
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
                if fast_enabled and is_real_dev and hasattr(s.device, "fast_tap"):
                    s.device.fast_tap(jx, jy)
                else:
                    s._raw_click(jx, jy)
                burst_tap_history.append((jx, jy))
                s._troop_inventory["goblins"] -= 1
                deployed_n += 1
                if idx_q < burst_quota - 1 and not getattr(s.device, "is_mock", False):
                    HumanBehavior.burst_tap_delay()
            return deployed_n

        n_targets = len(reachable_targets)
        max_dist_t0 = float(atk_cfg_z.get("max_deploy_dist_tier0_px", 420.0))
        max_dist_enc = float(atk_cfg_z.get("max_deploy_dist_enclosed_px", 200.0))
        for idx_t, (d, (raw_drop_x, raw_drop_y)) in enumerate(reachable_targets):
            if s._troop_inventory.get("goblins", 0) <= 0:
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
                    zone_name,
                    d.cls_name,
                    deploy_dist,
                    max_allowed_dist,
                    target_tier,
                )
                unreached_targets.append(d)
                continue

            zone_drop_history.append((drop_x, drop_y))

            desired_quota = s._GOBLIN_QUOTA.get(d.cls_name, 2)
            quota = min(desired_quota, s._troop_inventory.get("goblins", 0))
            rem_after = s._troop_inventory.get("goblins", 0) - quota
            log.info(
                "  🎯 [%s] %s  centro=(%d,%d) -> drop=(%d,%d) [Cuota: %d, Remanente: %d]",
                zone_name,
                d.cls_name,
                int(d.center[0]),
                int(d.center[1]),
                drop_x,
                drop_y,
                quota,
                rem_after,
            )

            deployed_here = _tap_goblin_burst((drop_x, drop_y), quota)
            drop_used = (drop_x, drop_y)
            target_bounced_permanently = False

            verify_mode = str(cfg.get("attack", {}).get("verify_red_zone_mode", "first_per_zone")).lower()
            if verify_mode == "first_per_zone":
                verify_cond = idx_t == 0
            else:
                verify_cond = (
                    idx_t == 0
                    or idx_t == n_targets - 1
                    or "storage" in d.cls_name
                    or d.cls_name == "town_hall"
                    or (idx_t % 3 == 0)
                )
            should_verify_bounce = (
                s.device is not None
                and cfg.get("attack", {}).get("verify_red_zone_bounce", True)
                and verify_cond
            )
            if should_verify_bounce and deployed_here > 0:
                post_screen = s.device.screenshot()
                if isinstance(post_screen, np.ndarray) and post_screen.size > 0:
                    bounced = s.has_red_zone_warning(post_screen)
                    live_after = _sync_live_goblin_bar(post_screen)
                    if not bounced and live_after is not None and live_after > s._troop_inventory.get("goblins", 0):
                        bounced = True
                    if bounced:
                        s._last_red_zone_bounced = True
                        if live_after is not None and live_after > s._troop_inventory.get("goblins", 0):
                            s._troop_inventory["goblins"] = live_after
                        else:
                            s._troop_inventory["goblins"] += deployed_here
                        deployed_here = 0

                        log.warning(
                            "⚠️ [%s] Rebote en ZONA ROJA detectado tras toque (%d, %d) hacia %s! Empujando hacia exterior...",
                            zone_name,
                            drop_x,
                            drop_y,
                            d.cls_name,
                        )
                        retry_x, retry_y = s._push_drop_outward(
                            (drop_x, drop_y),
                            d.center,
                            zone_name=zone_name,
                            push_px=red_push_px,
                            safe_bounds=safe_bounds,
                            red_contour=red_contour,
                            hud_mask=hud_mask,
                            all_detections=valid_dets,
                        )
                        post_mask, post_dz = s._resolve_deploy_mask_for_screen(
                            post_screen, zone_name=zone_key, dz=dz_live
                        )
                        post_shift = s._compute_exact_camera_shift(screen, post_screen)
                        if post_shift is not None and post_shift != (0, 0):
                            retry_x, retry_y = s._translate_point_by_shift(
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
                                    zone_anchor_rec = jump_planner.get_zone_anchor_center(zone_key, (w, h), settings_cfg=cfg)
                                    snapped_rec = _geometry.snap_ray_to_deploy_mask_border(
                                        target_pt=(retry_x, retry_y),
                                        anchor_pt=zone_anchor_rec,
                                        deploy_mask=post_mask,
                                        offset_px=offset_px + 10.0,
                                        safe_bounds=safe_bounds,
                                        hud_mask=hud_mask,
                                        all_detections=valid_dets,
                                        zone_name=zone_key,
                                        settings_cfg=cfg,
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

                        s._goblins_currently_active = False
                        s._ensure_goblins_selected()
                        retry_quota = min(desired_quota, s._troop_inventory.get("goblins", 0))
                        if retry_quota > 0 and _is_legal_drop(
                            retry_x, retry_y, override_mask=post_mask, override_dz=post_dz
                        ):
                            retry_n = _tap_goblin_burst((retry_x, retry_y), retry_quota)
                            retry_screen = s.device.screenshot()
                            still_bounced = (
                                isinstance(retry_screen, np.ndarray)
                                and retry_screen.size > 0
                                and s.has_red_zone_warning(retry_screen)
                            )
                            live_retry = _sync_live_goblin_bar(retry_screen) if isinstance(retry_screen, np.ndarray) else None
                            if still_bounced:
                                if live_retry is not None and live_retry > s._troop_inventory.get("goblins", 0):
                                    s._troop_inventory["goblins"] = live_retry
                                else:
                                    s._troop_inventory["goblins"] += retry_n
                                target_bounced_permanently = True
                                unreached_targets.append(d)
                                log.warning(
                                    "⚠️ [%s] Rebote persistente para %s en (%d, %d); preservando %d duendes sin abortar ataque.",
                                    zone_name,
                                    d.cls_name,
                                    retry_x,
                                    retry_y,
                                    s._troop_inventory.get("goblins", 0),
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
                    "quota": deployed_here,
                })

            slot_check_screen = post_screen if (should_verify_bounce and deployed_here > 0) else None
            if slot_check_screen is None and s.device is not None and ((idx_t + 1) % 4 == 0):
                slot_check_screen = s.device.screenshot()
            if s._troop_inventory.get("goblins", 0) > 0 and s._is_goblin_slot_exhausted(slot_check_screen):
                log.info(
                    "🛑 [%s] Tarjeta de Duendes Furtivos agotada en barra (escala de grises tras drop #%d). "
                    "Sincronizando inventario a 0 y deteniendo oleada.",
                    zone_name,
                    idx_t + 1,
                )
                s._troop_inventory["goblins"] = 0
                break

            HumanBehavior.sleep_jittered(0.06, spread=0.33, min_sec=0.04)

        if s.device is not None and s._troop_inventory.get("goblins", 0) <= 5:
            end_screen = s.device.screenshot()
            live_end = _sync_live_goblin_bar(end_screen)
            if live_end is not None and live_end > s._troop_inventory.get("goblins", 0):
                log.info(
                    "🔄 [%s] Sincronizando duendes remanentes en barra (%d -> %d).",
                    zone_name,
                    s._troop_inventory.get("goblins", 0),
                    live_end,
                )
                s._troop_inventory["goblins"] = live_end
                s._last_red_zone_bounced = True

        return total_deployed, unreached_targets
