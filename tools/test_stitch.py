#!/usr/bin/env python3
"""
tools/test_stitch.py
Herramienta de diagnóstico y auditoría para el Mapeo Global de Aldea (Fase 1)
y validación de alineación de 2 tomas (Vista A y Vista B).

Uso:
  python tools/test_stitch.py --view-a tests/fixtures/current_screen.png
  python tools/test_stitch.py --view-a logs/pan_test_3_north.png --view-b logs/pan_test_1_south.png
  python tools/test_stitch.py --offline (legacy)
"""
import os
import sys
import argparse
import time
import cv2
import numpy as np

# Asegurar path de importación
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.logger import get_logger
from core.camera_survey import CameraSurveyController
from vision.global_village_map import GlobalVillageMap
from vision.yolo_detector import get_detector
from vision.wall_seg_detector import get_wall_seg_detector
from vision.deploy_zone_detector import get_deploy_zone_detector
from vision.hud import get_battle_hud_mask

log = get_logger("test_stitch")


def _filter_hud(raw_dets, h, w):
    h_mask = get_battle_hud_mask(h, w)
    return [
        d for d in raw_dets
        if 0 <= int(d.center[1]) < h and 0 <= int(d.center[0]) < w and h_mask[int(d.center[1]), int(d.center[0])] == 0
    ]


def run_two_shot_mapping(view_a_img: np.ndarray, view_b_img: np.ndarray | None, min_score: float = 0.65) -> GlobalVillageMap:
    """Ejecuta el pipeline de registro y mapeo global en 2 tomas y exporta logs/yolo/global_map_audit.png."""
    h_a, w_a = view_a_img.shape[:2]
    log.info("🖼️ Dimensiones base Vista A: %dx%d", w_a, h_a)

    detector = get_detector()
    wall_detector = get_wall_seg_detector()
    deploy_detector = get_deploy_zone_detector()

    # Inferencia Vista A
    dets_a = []
    if detector and detector.is_ready():
        dets_a = _filter_hud(detector.detect(view_a_img), h_a, w_a)
    wall_mask_a = wall_detector.predict(view_a_img) if wall_detector and wall_detector.is_ready() else None
    deploy_mask_a = deploy_detector.predict_mask(view_a_img) if deploy_detector and deploy_detector.is_ready() else None

    # Inicializar mapa global
    gmap = GlobalVillageMap(initial_screen_size=(w_a, h_a))
    gmap.add_viewport("vista_a", (0, 0), view_a_img, detections=dets_a, wall_mask=wall_mask_a, deploy_mask=deploy_mask_a)

    if view_b_img is not None:
        h_b, w_b = view_b_img.shape[:2]
        shift = CameraSurveyController.compute_camera_shift(view_a_img, view_b_img, min_score=min_score)

        # REGLA ESTRICTA DE SEGURIDAD (Condición de Aprobación):
        # Si score < 0.65, el fallback descarta Vista B y mantiene solo Vista A
        if shift is None or shift[2] < min_score:
            actual_score = shift[2] if shift is not None else 0.0
            log.warning(
                "⚠️ Correlación insuficiente entre Vista A y Vista B (score=%.2f < %.2f). "
                "FALLBACK ESTRICTO ACTIVO: Descartando Vista B.",
                actual_score, min_score
            )
            gmap.shift_score = actual_score
            gmap.is_single_view = True
        else:
            dx, dy, score = shift
            log.info("📐 Desplazamiento exacto calculado: dx=%d, dy=%d (score=%.2f >= %.2f)", dx, dy, score, min_score)
            gmap.shift_score = score
            gmap.is_single_view = False

            dets_b = []
            if detector and detector.is_ready():
                dets_b = _filter_hud(detector.detect(view_b_img), h_b, w_b)
            wall_mask_b = wall_detector.predict(view_b_img) if wall_detector and wall_detector.is_ready() else None
            deploy_mask_b = deploy_detector.predict_mask(view_b_img) if deploy_detector and deploy_detector.is_ready() else None

            gmap.add_viewport("vista_b", (dx, dy), view_b_img, detections=dets_b, wall_mask=wall_mask_b, deploy_mask=deploy_mask_b)
    else:
        log.info("ℹ️ Operando en modo vista única (solo Vista A proporcionada).")

    # Flanco óptimo
    best_flank = gmap.get_best_attack_flank()
    log.info("🎯 Flanco óptimo de ataque estimado: %s", best_flank.upper())

    # Generar y guardar overlay de auditoría
    overlay = gmap.render_debug_overlay()
    os.makedirs("logs/yolo", exist_ok=True)
    out_path = "logs/yolo/global_map_audit.png"
    cv2.imwrite(out_path, overlay)
    log.info(
        "✅ Mapa global guardado en: %s (canvas: %dx%d, edificios deduplicados: %d)",
        out_path, gmap.canvas_w, gmap.canvas_h, len(gmap.buildings)
    )

    return gmap


def main():
    parser = argparse.ArgumentParser(description="Test Stitching y Mapeo Global en 2 Tomas (Fase 1)")
    parser.add_argument("--view-a", default=None, help="Ruta de la captura Vista A (Norte)")
    parser.add_argument("--view-b", default=None, help="Ruta de la captura Vista B (Sur)")
    parser.add_argument("--min-score", type=float, default=0.65, help="Umbral mínimo de correlación (default: 0.65)")

    # Compatibilidad con flags legacy
    parser.add_argument("--offline", action="store_true", help="Modo offline legacy")
    parser.add_argument("--center", default="logs/pan_test_4_center.png", help="Captura central (legacy)")
    parser.add_argument("--south", default="logs/pan_test_1_south.png", help="Captura sur (legacy)")
    parser.add_argument("--north", default="logs/pan_test_3_north.png", help="Captura norte (legacy)")

    args = parser.parse_args()

    # Determinar rutas de imágenes
    path_a = args.view_a
    path_b = args.view_b

    if path_a is None and (args.offline or args.center):
        # Mapear legacy --north como view-a y --south como view-b
        north_full = os.path.join(PROJECT_ROOT, args.north) if args.north else None
        south_full = os.path.join(PROJECT_ROOT, args.south) if args.south else None
        center_full = os.path.join(PROJECT_ROOT, args.center) if args.center else None

        if north_full and os.path.exists(north_full):
            path_a = north_full
            path_b = south_full if (south_full and os.path.exists(south_full)) else center_full
        elif center_full and os.path.exists(center_full):
            path_a = center_full
            path_b = south_full if (south_full and os.path.exists(south_full)) else None
        else:
            # Fallback a fixture de prueba estándar
            fallback_fixture = os.path.join(PROJECT_ROOT, "tests", "fixtures", "current_screen.png")
            if os.path.exists(fallback_fixture):
                path_a = fallback_fixture
                log.info("Usando fixture por defecto para Vista A: %s", fallback_fixture)

    if not path_a or not os.path.exists(path_a):
        log.error("❌ No se encontró ninguna imagen válida para Vista A.")
        sys.exit(1)

    img_a = cv2.imread(path_a)
    img_b = cv2.imread(path_b) if (path_b and os.path.exists(path_b)) else None

    if img_a is None:
        log.error("❌ Error al decodificar imagen Vista A: %s", path_a)
        sys.exit(1)

    log.info("🚀 Ejecutando Mapeo Global 2-Tomas con Vista A: %s y Vista B: %s", path_a, path_b)
    run_two_shot_mapping(img_a, img_b, min_score=args.min_score)


if __name__ == "__main__":
    main()
