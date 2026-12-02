"""
tools/test_tier_map.py
Prueba visual del mapa de accesibilidad por raycast local (clashbot/accessibility.py)
sobre las 8 capturas auto_20261130_170645_0023.png .. 0030.png.

Guarda en logs/tier_debug/ una imagen por aldea con:
  - Máscara de muros cerrados (cian semitransparente)
  - Cajas YOLO coloreadas por Tier (Verde=T0, Amarillo=T1, Rojo=T2)
  - Rayo ganador desde drop_point hasta la base isométrica
  - Punto blanco en first_wall_point (cuando existe cruce de muro)
"""
from __future__ import annotations

import argparse
import os
import sys
import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from clashbot.accessibility import (
    TIER_0,
    TIER_1,
    TIER_2,
    classify_targets,
    no_deploy_to_deploy_mask,
)
from core.logger import get_logger
from vision.deploy_zone_detector import DeployZoneDetector
from vision.wall_seg_detector import WallSegDetector
from vision.yolo_detector import YoloDetector

log = get_logger("test_tier_map")

TIER_BOX_COLORS = {
    TIER_0: (0, 255, 0),      # Verde
    TIER_1: (0, 255, 255),    # Amarillo
    TIER_2: (0, 0, 255),      # Rojo
}

TARGET_FILENAMES = [
    f"auto_20261130_170645_{idx:04d}.png"
    for idx in range(23, 31)
]


def get_target_images() -> list[str]:
    """Retorna las rutas exactas de las 8 capturas objetivo en datasets/coc/images/raw."""
    raw_dir = os.path.join(PROJECT_ROOT, "datasets", "coc", "images", "raw")
    paths = []
    for name in TARGET_FILENAMES:
        p = os.path.join(raw_dir, name)
        if os.path.exists(p):
            paths.append(p)
        else:
            log.warning("Captura no encontrada: %s", p)
    return paths


def render_raycast_overlay(img_bgr: np.ndarray, result) -> np.ndarray:
    """Renderiza muros cerrados, cajas YOLO por Tier, rayo ganador y first_wall_point."""
    canvas = img_bgr.copy()
    ctx = result.context

    # 1. Máscara de muros cerrados (cian semitransparente)
    wall_pixels = ctx.closed_wall_mask > 0
    if np.any(wall_pixels):
        cyan = np.full((int(np.count_nonzero(wall_pixels)), 3), (255, 255, 0), dtype=np.uint8)
        canvas[wall_pixels] = cv2.addWeighted(canvas[wall_pixels], 0.50, cyan, 0.50, 0.0)

    # 2. Cajas YOLO, rayo ganador y first_wall_point
    for t in result.targets:
        color = TIER_BOX_COLORS.get(t.tier, (255, 255, 255))
        x1, y1, x2, y2 = t.bbox_xyxy
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        # Rayo ganador desde drop_point hasta la base isométrica
        if t.drop_point is not None:
            cv2.line(canvas, t.drop_point, t.base_point, color, 2, cv2.LINE_AA)
            cv2.circle(canvas, t.drop_point, 4, color, -1)
        cv2.circle(canvas, t.base_point, 4, color, -1)

        # Punto blanco en el primer píxel de muro impactado
        if t.first_wall_point is not None:
            cv2.circle(canvas, t.first_wall_point, 5, (255, 255, 255), -1)
            cv2.circle(canvas, t.first_wall_point, 6, (0, 0, 0), 1)

        label = f"{t.cls_name} T{t.tier} (w={t.wall_layers})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        cv2.rectangle(canvas, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 2, max(th + 2, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    return canvas


def main():
    parser = argparse.ArgumentParser(description="Prueba visual de Tier Map por raycast local")
    parser.add_argument("--scale", type=float, default=0.5, help="Escala de preprocesado")
    parser.add_argument("--close-kernel", type=int, default=5, help="Kernel MORPH_CLOSE ligero")
    parser.add_argument("--out-dir", type=str, default=os.path.join(PROJECT_ROOT, "logs", "tier_debug"))
    args = parser.parse_args()

    images = get_target_images()
    if not images:
        log.error("No se encontraron las capturas objetivo en datasets/coc/images/raw")
        sys.exit(1)

    os.makedirs(args.out_dir, exist_ok=True)

    log.info("Inicializando detectores (YoloDetector, DeployZoneDetector, WallSegDetector)...")
    yolo = YoloDetector(model_path="models/yolov8s.onnx", conf=0.40, imgsz=1280)
    deploy_det = DeployZoneDetector(model_path="models/deploy_zone_finder.onnx")
    wall_det = WallSegDetector(model_path="models/wall_seg.onnx")

    print("\n=== RESUMEN TIER MAP (RAYCAST LOCAL) ===")
    for idx, img_path in enumerate(images, 1):
        img = cv2.imread(img_path)
        if img is None:
            log.warning("No se pudo leer: %s", img_path)
            continue

        detections = yolo.detect(img) if yolo.is_ready() else []
        no_deploy_mask = deploy_det.predict_mask(img)
        if no_deploy_mask is None:
            log.warning("DeployZoneDetector falló en %s; saltando.", img_path)
            continue
        deploy_mask = no_deploy_to_deploy_mask(no_deploy_mask)
        wall_mask = wall_det.predict_mask(img, detections=detections, deploy_zone_mask=no_deploy_mask)

        res = classify_targets(
            detections=detections,
            deploy_mask=deploy_mask,
            wall_mask=wall_mask,
            scale=args.scale,
            close_kernel_px=args.close_kernel,
        )

        vis = render_raycast_overlay(img, res)
        c0 = res.tier_counts.get(TIER_0, 0)
        c1 = res.tier_counts.get(TIER_1, 0)
        c2 = res.tier_counts.get(TIER_2, 0)
        banner = (
            f"Raycast (scale={args.scale}, close_k={args.close_kernel}) | "
            f"Targets={len(res.targets)} (T0={c0}, T1={c1}, T2={c2}) | "
            f"wall_cov={res.context.wall_coverage_ratio * 100:.2f}% | "
            f"wall_mask_empty={res.wall_mask_empty}"
        )
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 36), (15, 15, 15), -1)
        b_color = (0, 0, 255) if res.wall_mask_empty else (0, 255, 0)
        cv2.putText(vis, banner, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.68, b_color, 2, cv2.LINE_AA)

        stem = os.path.splitext(os.path.basename(img_path))[0]
        out_path = os.path.join(args.out_dir, f"{stem}_tier_debug.png")
        cv2.imwrite(out_path, vis)

        print(
            f"[{idx}/{len(images)}] {os.path.basename(img_path)} -> "
            f"T0={c0} | T1={c1} | T2={c2} | wall_cov={res.context.wall_coverage_ratio * 100:.2f}% | "
            f"wall_mask_empty={res.wall_mask_empty}"
        )

    print(f"\nImágenes guardadas en: {args.out_dir}")


if __name__ == "__main__":
    main()
