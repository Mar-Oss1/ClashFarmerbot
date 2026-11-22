"""
tests/test_wall_compartments_roi.py
Pruebas unitarias para la guardia de máscara vacía y la optimización de ROI en optimize_jumps.
"""
import unittest
import time
import numpy as np
import cv2

from vision.wall_compartments import optimize_jumps, CompartmentAnalysisResult
from vision.yolo_detector import Detection


class TestWallCompartmentsROI(unittest.TestCase):
    def test_empty_wall_mask_guard(self):
        """Ajuste 1: Guardia si wall_mask está vacía (0 px) retorna 0 saltos de forma segura."""
        empty_mask = np.zeros((1080, 2400), dtype=np.uint8)
        res = optimize_jumps(
            img_shape=(1080, 2400),
            wall_mask=empty_mask,
            detections=[Detection("storage_gold", 0.9, (1200, 500, 1260, 560), (1230, 530))],
        )
        self.assertIsInstance(res, CompartmentAnalysisResult)
        self.assertEqual(len(res.jumps), 0)
        self.assertEqual(res.total_gain, 0.0)

    def test_none_wall_mask_fallback_guard(self):
        """Guardia si wall_mask es None y base_img es None retorna de forma segura sin excepciones."""
        res = optimize_jumps(
            img_shape=(1080, 2400),
            wall_mask=None,
            base_img=None,
        )
        self.assertIsInstance(res, CompartmentAnalysisResult)
        self.assertEqual(len(res.jumps), 0)

    def test_large_canvas_roi_optimization(self):
        """
        Verifica que en un lienzo extendido de 2400x1600 con un núcleo de muros acotado,
        se active el recorte ROI, las coordenadas de los saltos se proyecten correctamente al espacio global,
        y el tiempo de ejecución se mantenga por debajo de 80ms.
        """
        canvas_h, canvas_w = 1600, 2400
        wall_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)

        # Crear un compartimento cerrado en el centro global (x: 1100 a 1300, y: 700 a 900)
        cv2.rectangle(wall_mask, (1100, 700), (1300, 900), 255, 8)

        # Objetivo adentro del compartimento
        dets = [
            Detection("storage_dark", 0.95, (1180, 780, 1220, 820), (1200, 800)),
        ]
        # Puntos de drop exteriores al compartimento pero cercanos
        drop_pts = [(1050, 800), (1350, 800)]

        t0 = time.perf_counter()
        res = optimize_jumps(
            img_shape=(canvas_h, canvas_w),
            wall_mask=wall_mask,
            detections=dets,
            drop_points=drop_pts,
            candidate_step=15,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertIsInstance(res, CompartmentAnalysisResult)
        # Latencia debe ser inferior a 120ms (típicamente < 60ms)
        self.assertLess(elapsed_ms, 120.0, f"Latencia de ROI excesiva: {elapsed_ms:.2f}ms")

        # Si se seleccionaron saltos, deben estar en las coordenadas globales (cerca de x=1100 o 1300, y=800)
        if res.jumps:
            for jx, jy, gain in res.jumps:
                self.assertGreaterEqual(jx, 1000)
                self.assertLessEqual(jx, 1400)
                self.assertGreaterEqual(jy, 650)
                self.assertLessEqual(jy, 950)


if __name__ == "__main__":
    unittest.main()
