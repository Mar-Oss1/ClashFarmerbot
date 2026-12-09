"""
tests/test_deploy_zone_detector.py
Pruebas unitarias para el detector de zona de despliegue IA (DeployZoneDetector)
y su integración con detect_village_boundary.
"""
import os
import unittest
import numpy as np
import cv2

from core.config import PROJECT_ROOT
from vision.deploy_zone_detector import DeployZoneDetector, get_deploy_zone_detector
from attack.deployment_strategy import detect_village_boundary


class TestDeployZoneDetector(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.detector = get_deploy_zone_detector()
        cls.test_img_path = os.path.join(PROJECT_ROOT, "tests", "fixtures", "current_screen.png")
        if os.path.exists(cls.test_img_path):
            cls.test_img = cv2.imread(cls.test_img_path)
        else:
            # Fallback a imagen sintética 2400x1080 con círculo central simulando aldea
            cls.test_img = np.zeros((1080, 2400, 3), dtype=np.uint8)
            cv2.circle(cls.test_img, (1200, 540), 300, (60, 140, 60), -1)

    def test_01_detector_initialization(self):
        """Verifica que el detector cargue la sesión ONNX y reporte estado listo."""
        self.assertIsNotNone(self.detector)
        self.assertTrue(self.detector.is_ready(), "DeployZoneDetector debería estar listo con models/deploy_zone_finder.onnx")

    def test_02_predict_mask_shape_and_values(self):
        """Verifica que la predicción retorne una máscara binaria 2D del tamaño original."""
        mask = self.detector.predict_mask(self.test_img)
        self.assertIsNotNone(mask, "La máscara retornada no debe ser None")
        self.assertEqual(mask.shape, self.test_img.shape[:2], "La máscara debe coincidir con la resolución de entrada")
        self.assertTrue(np.all((mask == 0) | (mask == 1)), "La máscara debe ser estrictamente binaria (0 y 1)")

    def test_03_is_point_deployable(self):
        """Verifica que el validador distinga coordenadas válidas de inválidas."""
        mask = self.detector.predict_mask(self.test_img)
        self.assertIsNotNone(mask)

        # Césped exterior despejado (debe ser desplegable)
        self.assertTrue(self.detector.is_point_deployable(200, 500, mask=mask, safety_margin_px=5))

        # HUD superior izquierdo (debe ser no desplegable)
        self.assertFalse(self.detector.is_point_deployable(100, 100, mask=mask, safety_margin_px=0))

        # Puntos fuera de los límites de pantalla (deben ser rechazados)
        self.assertFalse(self.detector.is_point_deployable(-5, 500, mask=mask))
        self.assertFalse(self.detector.is_point_deployable(2405, 500, mask=mask))

    def test_04_find_closest_deployable_point(self):
        """Verifica que proyecte un punto prohibido hacia una coordenada legal segura."""
        mask = self.detector.predict_mask(self.test_img)
        self.assertIsNotNone(mask)

        # Si el centro es no desplegable, proyectar hacia el borde exterior
        center_x, center_y = 1200, 540
        if not self.detector.is_point_deployable(center_x, center_y, mask=mask, safety_margin_px=0):
            proj_x, proj_y = self.detector.find_closest_deployable_point(center_x, center_y, margin_px=20, mask=mask)
            self.assertTrue(self.detector.is_point_deployable(proj_x, proj_y, mask=mask, safety_margin_px=15),
                            f"El punto proyectado ({proj_x}, {proj_y}) debe ser legal para despliegue")

    def test_05_boundary_polygons(self):
        """Verifica la generación de contornos pts_bld y pts_grass."""
        pts_bld, pts_grass = self.detector.get_boundary_polygons(self.test_img, margin_px=25)
        self.assertIsNotNone(pts_bld, "pts_bld debe ser generado")
        self.assertIsNotNone(pts_grass, "pts_grass debe ser generado")
        self.assertGreater(len(pts_bld), 10, "El contorno de la aldea debe tener suficientes vértices")
        self.assertGreater(len(pts_grass), 10, "El contorno de césped debe tener suficientes vértices")

    def test_06_integration_detect_village_boundary(self):
        """Verifica la integración transparente dentro de detect_village_boundary con modo IA."""
        pts_bld, pts_grass = detect_village_boundary(self.test_img, mode="deploy_zone_finder")
        self.assertIsNotNone(pts_bld)
        self.assertIsNotNone(pts_grass)
        self.assertGreater(len(pts_bld), 10)
        self.assertGreater(len(pts_grass), 10)

    def test_07_lower_center_hud_boost_heroes_and_cards_blocked(self):
        """Verifica bloqueo de franja inferior central (y > 750) en settings, HUD y DeployZoneDetector."""
        from core.config import SETTINGS
        from vision.hud import get_battle_hud_mask

        self.assertLessEqual(int(SETTINGS["attack"]["safe_drop_y_max"]), 885)

        hud = get_battle_hud_mask(1080, 2400)
        # Zona sobre Boost Heroes y tarjetas de héroes debe estar bloqueada
        self.assertEqual(hud[790, 800], 255)
        self.assertEqual(hud[830, 1200], 255)
        self.assertEqual(hud[830, 1700], 255)

        mask = self.detector.predict_mask(self.test_img)
        self.assertIsNotNone(mask)
        self.assertFalse(self.detector.is_point_deployable(800, 790, mask=mask, safety_margin_px=0))
        self.assertFalse(self.detector.is_point_deployable(1200, 830, mask=mask, safety_margin_px=0))

        px, py = self.detector.find_closest_deployable_point(1200, 820, margin_px=15, mask=mask)
        self.assertTrue(py <= 750 or px < 340 or px > 1960, f"Punto proyectado ({px}, {py}) cayó en HUD inferior")

    def test_08_enclosed_holes_filled_and_top_left_coin_hud_blocked(self):
        """Rellena bolsas interiores 0 cerradas dentro de zona roja y bloquea iconos de botín izquierdo."""
        from vision.hud import get_battle_hud_mask

        det = DeployZoneDetector.__new__(DeployZoneDetector)
        det._boundary_pts_cache = {}
        det._last_dist_map = None
        det.last_mask = None

        # Aldea prohibida con bolsillo interior cerrado (0) alrededor de (1200, 520)
        mask = np.zeros((1080, 2400), dtype=np.uint8)
        mask[280:740, 820:1580] = 1
        mask[480:560, 1140:1260] = 0

        filled = det._fill_enclosed_holes(mask)
        self.assertEqual(filled[520, 1200], 1, "El bolsillo interior cerrado debe rellenarse como no-desplegable")
        self.assertEqual(filled[200, 200], 0, "El césped exterior conectado al borde debe permanecer desplegable")

        px, py = det.find_closest_deployable_point(1200, 520, margin_px=20, mask=mask, safe_bounds=(120, 140, 2280, 750))
        self.assertTrue(
            py < 280 or py > 740 or px < 820 or px > 1580,
            f"El punto proyectado ({px}, {py}) cayó en un bolsillo interior en vez de salir al perímetro exterior",
        )

        # Iconos de moneda superior izquierda (Available Loot, ej. (25, 183)) deben quedar enmascarados
        hud = get_battle_hud_mask(1080, 2400)
        self.assertEqual(hud[183, 25], 255)
        self.assertEqual(hud[260, 50], 255)
        self.assertEqual(hud[125, 125], 0)

    def test_09_isolated_blob_forbidden(self):
        """Verifica que un componente conexo aislado en la máscara sea considerado prohibido."""
        det = DeployZoneDetector.__new__(DeployZoneDetector)
        det.session = None
        det.input_name = "input"
        det.output_name = "output"
        det.input_shape = (1, 3, 288, 512)
        det.last_mask = None
        det.last_pts_bld = None
        det.last_pts_grass = None

        mask = np.zeros((1080, 2400), dtype=np.uint8)
        mask[300:700, 900:1500] = 1
        mask[200:260, 400:460] = 1

        self.assertFalse(
            det.is_point_deployable(430, 230, mask=mask, safety_margin_px=5),
            "El edificio aislado debe considerarse zona prohibida",
        )
        self.assertTrue(
            det.is_point_deployable(200, 200, mask=mask, safety_margin_px=5),
            "Césped libre debe ser desplegable",
        )

    def test_10_none_mask_behavior(self):
        """Verifica el comportamiento seguro cuando la máscara es None."""
        det = DeployZoneDetector.__new__(DeployZoneDetector)
        det.session = None
        det.input_name = "input"
        det.output_name = "output"
        det.input_shape = (1, 3, 288, 512)
        det.last_mask = None
        det.last_pts_bld = None
        det.last_pts_grass = None

        res = det.is_point_deployable(500, 500, mask=None, safety_margin_px=10)
        self.assertIsInstance(res, bool)

    def test_11_f2_get_boundary_polygons_reuses_last_mask_when_matches_frame(self):
        """F2: con perf.dz_reuse_mask=True, get_boundary_polygons reutiliza last_mask si matches_frame es True."""
        from unittest.mock import MagicMock, patch

        det = DeployZoneDetector.__new__(DeployZoneDetector)
        det._ready = True
        det._boundary_pts_cache = {}
        det._last_dist_map = None

        screen_a = np.full((1080, 2400, 3), 40, dtype=np.uint8)
        screen_b = np.full((1080, 2400, 3), 180, dtype=np.uint8)
        mask = np.zeros((1080, 2400), dtype=np.uint8)
        mask[300:750, 800:1600] = 1
        det.last_mask = mask
        det._last_frame_fingerprint = det._compute_frame_fingerprint(screen_a)

        with patch("vision.deploy_zone_detector.SETTINGS", {"perf": {"dz_reuse_mask": True}}), \
             patch.object(det, "predict_mask", return_value=mask) as spy_predict:
            pts_bld, pts_grass = det.get_boundary_polygons(screen_a, margin_px=25)
            self.assertIsNotNone(pts_bld)
            self.assertIsNotNone(pts_grass)
            spy_predict.assert_not_called()

            # Cambio de frame -> debe invalidar y llamar predict_mask
            pts_bld2, pts_grass2 = det.get_boundary_polygons(screen_b, margin_px=25)
            self.assertIsNotNone(pts_bld2)
            self.assertIsNotNone(pts_grass2)
            spy_predict.assert_called_once()


if __name__ == "__main__":
    unittest.main()
