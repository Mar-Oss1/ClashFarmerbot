"""
tests/test_global_village_map.py
Suite de pruebas unitarias exhaustiva para vision/global_village_map.py.
"""
import unittest
import numpy as np
import cv2

from vision.global_village_map import GlobalVillageMap, _boxes_iou_xyxy, _get_line_kernel
from vision.yolo_detector import Detection


class TestGlobalVillageMap(unittest.TestCase):
    def setUp(self):
        self.gmap = GlobalVillageMap(initial_screen_size=(2400, 1080))

    def test_screen_to_global_and_inverse(self):
        """Verifica que las transformaciones de coordenadas de pantalla a global y viceversa sean exactas."""
        # Configurar dos vistas: Vista A en (0,0) y Vista B en (15, 320)
        img_a = np.zeros((1080, 2400, 3), dtype=np.uint8)
        img_b = np.zeros((1080, 2400, 3), dtype=np.uint8)

        self.gmap.add_viewport("vista_a", (0, 0), img_a)
        self.gmap.add_viewport("vista_b", (15, 320), img_b)

        # Probar punto en Vista A
        pt_screen_a = (500, 400)
        gx_a, gy_a = self.gmap.screen_to_global(pt_screen_a, offset=(0, 0))
        self.assertEqual((gx_a, gy_a), (500, 400))
        sx_a, sy_a = self.gmap.global_to_screen((gx_a, gy_a), offset=(0, 0))
        self.assertEqual((sx_a, sy_a), pt_screen_a)

        # Probar punto en Vista B
        pt_screen_b = (600, 250)
        gx_b, gy_b = self.gmap.screen_to_global(pt_screen_b, offset=(15, 320))
        self.assertEqual((gx_b, gy_b), (615, 570))
        sx_b, sy_b = self.gmap.global_to_screen((gx_b, gy_b), offset=(15, 320))
        self.assertEqual((sx_b, sy_b), pt_screen_b)

    def test_deduplication_keeps_higher_confidence(self):
        """Deduplica edificios superpuestos en la costura conservando la mayor confianza."""
        img = np.zeros((1080, 2400, 3), dtype=np.uint8)

        # Mismo almacén detectado en Vista A (offset 0,0) y Vista B (offset 0, 300)
        # En Vista A está en y=600 -> global y=600
        # En Vista B está en y=300 -> global y=300 + 300 = 600
        det_a = [Detection("storage_gold", 0.75, (1200, 580, 1260, 620), (1230, 600))]
        det_b = [Detection("storage_gold", 0.92, (1202, 281, 1258, 319), (1231, 300))]

        self.gmap.add_viewport("vista_a", (0, 0), img, detections=det_a)
        self.gmap.add_viewport("vista_b", (0, 300), img, detections=det_b)

        self.assertEqual(len(self.gmap.buildings), 1)
        dedup_b = self.gmap.buildings[0]
        # Debe conservar la confianza más alta (0.92)
        self.assertAlmostEqual(dedup_b.confidence, 0.92, places=2)
        self.assertEqual(dedup_b.cls_name, "storage_gold")

    def test_distinct_buildings_are_preserved(self):
        """Edificios alejados en diferentes cuadrantes se conservan sin fusionarse erróneamente."""
        img = np.zeros((1080, 2400, 3), dtype=np.uint8)

        det_north = [Detection("storage_dark", 0.88, (1200, 150, 1260, 210), (1230, 180))]
        det_south = [Detection("town_hall", 0.95, (1200, 750, 1300, 850), (1250, 800))]

        self.gmap.add_viewport("vista_a", (0, 0), img, detections=det_north)
        self.gmap.add_viewport("vista_b", (0, 300), img, detections=det_south)

        self.assertEqual(len(self.gmap.buildings), 2)
        classes = {b.cls_name for b in self.gmap.buildings}
        self.assertEqual(classes, {"storage_dark", "town_hall"})

    def test_wall_mask_fusion_and_morph_closing(self):
        """Verifica que dos máscaras de muros se fusionen en el lienzo continuo y se suelden discontinuidades."""
        wall_a = np.zeros((1080, 2400), dtype=np.uint8)
        wall_b = np.zeros((1080, 2400), dtype=np.uint8)

        # Dibujar una línea de muro en Vista A que termina en y=600
        cv2.line(wall_a, (1000, 400), (1000, 600), 255, 6)
        # Dibujar continuación en Vista B con pequeña separación (y_local=302, offset dy=300 -> global y=602)
        cv2.line(wall_b, (1000, 302), (1000, 500), 255, 6)

        img = np.zeros((1080, 2400, 3), dtype=np.uint8)
        self.gmap.add_viewport("vista_a", (0, 0), img, wall_mask=wall_a)
        self.gmap.add_viewport("vista_b", (0, 300), img, wall_mask=wall_b)

        self.assertIsNotNone(self.gmap.wall_mask)
        # El canvas debe haber crecido a al menos 1080 + 300 = 1380
        self.assertGreaterEqual(self.gmap.canvas_h, 1380)

        # Verificar que el punto de costura en x=1000, y=601 esté sellado por el cierre morfológico
        val_seam = self.gmap.wall_mask[601, 1000]
        self.assertGreater(val_seam, 0, "El cierre morfológico debió soldar el gap de 2px en la costura")

    def test_deploy_mask_fusion(self):
        """Verifica que las zonas prohibidas de despliegue se unan con lógica de máximo/OR."""
        mask_a = np.zeros((1080, 2400), dtype=np.uint8)
        mask_b = np.zeros((1080, 2400), dtype=np.uint8)

        mask_a[200:500, 800:1600] = 1
        mask_b[100:400, 800:1600] = 1  # con dy=300 -> global y in [400:700]

        img = np.zeros((1080, 2400, 3), dtype=np.uint8)
        self.gmap.add_viewport("vista_a", (0, 0), img, deploy_mask=mask_a)
        self.gmap.add_viewport("vista_b", (0, 300), img, deploy_mask=mask_b)

        self.assertIsNotNone(self.gmap.deploy_mask)
        # La zona continua prohibida debe cubrir desde y=200 hasta y=700
        self.assertEqual(self.gmap.deploy_mask[300, 1000], 1)
        self.assertEqual(self.gmap.deploy_mask[450, 1000], 1)  # Zona de solapamiento
        self.assertEqual(self.gmap.deploy_mask[650, 1000], 1)
        self.assertEqual(self.gmap.deploy_mask[50, 1000], 0)   # Césped legal exterior

    def test_is_point_on_screen(self):
        """Valida que la consulta de márgenes seguros en pantalla responda correctamente."""
        # Punto global (1200, 500) visto desde offset (0, 0)
        self.assertTrue(self.gmap.is_point_on_screen((1200, 500), offset=(0, 0)))

        # Punto global (1200, 1000) visto desde offset (0, 0) está fuera de safe_y_max (845)
        self.assertFalse(self.gmap.is_point_on_screen((1200, 1000), offset=(0, 0)))

        # Pero si la cámara se mueve con offset (0, 300), ahora el punto (1200, 1000)
        # tiene coordenada de pantalla y = 1000 - 300 = 700 (dentro de safe_margins)
        self.assertTrue(self.gmap.is_point_on_screen((1200, 1000), offset=(0, 300)))

    def test_flank_scoring_decision(self):
        """Valida la selección del flanco prioritario de ataque según distribución de botín."""
        img = np.zeros((1080, 2400, 3), dtype=np.uint8)
        # 3 almacenes de oscuro y 2 de oro concentrados en el Norte
        north_dets = [
            Detection("storage_dark", 0.9, (1100, 100, 1150, 150), (1125, 125)),
            Detection("storage_dark", 0.9, (1200, 100, 1250, 150), (1225, 125)),
            Detection("storage_gold", 0.9, (1300, 100, 1350, 150), (1325, 125)),
        ]
        # 1 almacén de elixir en el Sur
        south_dets = [
            Detection("storage_elixir", 0.8, (1200, 600, 1250, 650), (1225, 625)),
        ]

        self.gmap.add_viewport("vista_a", (0, 0), img, detections=north_dets)
        self.gmap.add_viewport("vista_b", (0, 300), img, detections=south_dets)

        best_flank = self.gmap.get_best_attack_flank()
        self.assertEqual(best_flank, "norte")

    def test_render_debug_overlay(self):
        """Verifica que el renderizado de overlay no falle y devuelva un lienzo RGB válido."""
        img = np.zeros((1080, 2400, 3), dtype=np.uint8)
        det = [Detection("storage_gold", 0.85, (1000, 400, 1060, 460), (1030, 430))]
        self.gmap.add_viewport("vista_a", (0, 0), img, detections=det)

        overlay = self.gmap.render_debug_overlay()
        self.assertEqual(overlay.shape[:2], (self.gmap.canvas_h, self.gmap.canvas_w))
        self.assertEqual(overlay.ndim, 3)


if __name__ == "__main__":
    unittest.main()
