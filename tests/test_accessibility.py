import unittest
import numpy as np
import cv2

from clashbot.accessibility import (
    TIER_0,
    TIER_1,
    TIER_2,
    classify_targets,
    no_deploy_to_deploy_mask,
    prepare_accessibility_context,
)
from vision.yolo_detector import Detection


class TestAccessibilityRaycast(unittest.TestCase):
    def _make_base_masks(self, size: int = 500):
        """Crea deploy_mask en el borde exterior de 50 px y wall_mask vacío."""
        deploy_mask = np.zeros((size, size), dtype=np.uint8)
        deploy_mask[:50, :] = 255
        deploy_mask[-50:, :] = 255
        deploy_mask[:, :50] = 255
        deploy_mask[:, -50:] = 255
        wall_mask = np.zeros((size, size), dtype=np.uint8)
        return deploy_mask, wall_mask

    def test_open_corridor_opposite_side_stays_tier1(self):
        """
        (a) Base con pasillo abierto en el lado opuesto (derecha):
        El objetivo cerca del muro izquierdo debe evaluarse por el rayo local cercano -> Tier 1,
        sin fugarse a Tier 0 por el hueco lejano del lado opuesto.
        """
        deploy_mask, wall_mask = self._make_base_masks(500)
        # Rectángulo cerrado excepto un pasillo abierto en el lado derecho (x=420)
        cv2.line(wall_mask, (80, 80), (420, 80), 255, thickness=12)
        cv2.line(wall_mask, (80, 80), (80, 420), 255, thickness=12)
        cv2.line(wall_mask, (80, 420), (420, 420), 255, thickness=12)
        # Lado derecho abierto: sin muro en x=420

        # Edificio pegado al lado izquierdo (x=110..150, y=220..280)
        det = Detection("storage_gold", 0.90, (110, 220, 150, 280), (130, 250))
        res = classify_targets([det], deploy_mask, wall_mask)

        self.assertEqual(len(res.targets), 1)
        t = res.targets[0]
        self.assertEqual(t.tier, TIER_1)
        self.assertEqual(t.wall_layers, 1)
        self.assertIsNotNone(t.first_wall_point)
        self.assertIsNotNone(t.drop_point)

    def test_thick_25px_wall_counts_as_single_crossing(self):
        """
        (b) Muro grueso de 25 px (incluso con micro-hueco interno de 1 px) debe contar
        como 1 solo cruce -> Tier 1.
        """
        deploy_mask, wall_mask = self._make_base_masks(500)
        # Muro grueso de 25 px en x=90..115
        wall_mask[80:420, 90:115] = 255
        # Micro-grieta vertical interna de 2 px en resolución original (<=2 px en escala 0.5)
        wall_mask[80:420, 102:104] = 0

        det = Detection("storage_elixir", 0.92, (160, 220, 200, 280), (180, 250))
        res = classify_targets([det], deploy_mask, wall_mask)

        t = res.targets[0]
        self.assertEqual(t.tier, TIER_1)
        self.assertEqual(t.wall_layers, 1)
        self.assertIsNotNone(t.first_wall_point)

    def test_exterior_target_tier0_no_wall_hit(self):
        """(c) Objetivo exterior (sin muros entre deploy_mask y su base) -> Tier 0 y first_wall_point=None."""
        deploy_mask, wall_mask = self._make_base_masks(500)
        cv2.rectangle(wall_mask, (120, 120), (380, 380), 255, thickness=12)

        # Extractor en el césped exterior / entre borde de deploy_mask y muro
        det = Detection("collector_gold", 0.95, (60, 220, 100, 280), (80, 250))
        res = classify_targets([det], deploy_mask, wall_mask)

        t = res.targets[0]
        self.assertEqual(t.tier, TIER_0)
        self.assertEqual(t.wall_layers, 0)
        self.assertIsNone(t.first_wall_point)
        self.assertIsNotNone(t.drop_point)

    def test_double_wall_tier2(self):
        """(d) Doble muralla concéntrica -> objetivo en el núcleo debe dar Tier 2."""
        deploy_mask, wall_mask = self._make_base_masks(500)
        cv2.rectangle(wall_mask, (90, 90), (410, 410), 255, thickness=12)
        cv2.rectangle(wall_mask, (160, 160), (340, 340), 255, thickness=12)

        det = Detection("town_hall", 0.96, (220, 210, 280, 270), (250, 240))
        res = classify_targets([det], deploy_mask, wall_mask)

        t = res.targets[0]
        self.assertEqual(t.tier, TIER_2)
        self.assertGreaterEqual(t.wall_layers, 2)
        self.assertIsNotNone(t.first_wall_point)

    def test_wall_mask_empty_alert_and_helper(self):
        deploy_mask, wall_mask = self._make_base_masks(200)
        ctx = prepare_accessibility_context(deploy_mask, wall_mask)
        self.assertTrue(ctx.wall_mask_empty)

        no_deploy = np.array([[0, 1], [1, 0]], dtype=np.uint8)
        deploy = no_deploy_to_deploy_mask(no_deploy)
        self.assertEqual(deploy[0, 0], 255)
        self.assertEqual(deploy[0, 1], 0)

    def test_hud_bottom_strip_excluded_from_drop_point(self):
        """Ningún drop_point debe caer en la franja inferior del HUD (y >= 0.79 * H)."""
        h, w = 500, 500
        deploy_mask = np.zeros((h, w), dtype=np.uint8)
        # Todo el borde inferior (incluyendo y >= 0.79*H) marcado como desplegable en bruto
        deploy_mask[380:, :] = 255
        wall_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.line(wall_mask, (50, 350), (450, 350), 255, thickness=12)

        # Edificio justo encima de la franja del HUD
        det = Detection("storage_gold", 0.90, (220, 300, 280, 340), (250, 320))
        res = classify_targets([det], deploy_mask, wall_mask)

        t = res.targets[0]
        self.assertIsNotNone(t.drop_point)
        self.assertLess(t.drop_point[1], int(0.79 * h))

    def test_micro_crack_in_closed_wall_does_not_leak_tier0(self):
        """Una grieta de 1-2 px en un muro cerrado no debe convertir el compartimento en Tier 0."""
        deploy_mask, wall_mask = self._make_base_masks(500)
        cv2.rectangle(wall_mask, (100, 100), (400, 400), 255, thickness=12)
        # Grieta horizontal de 2 px en resolución original (1 px en escala 0.5) justo frente al objetivo
        wall_mask[249:251, 90:115] = 0

        det = Detection("storage_elixir", 0.90, (140, 220, 180, 280), (160, 250))
        # close_kernel_px=1 para aislar que el corredor de 3 px bloquea la rendija por sí solo
        res = classify_targets([det], deploy_mask, wall_mask, close_kernel_px=1)

        t = res.targets[0]
        self.assertEqual(t.tier, TIER_1)
        self.assertGreaterEqual(t.wall_layers, 1)


if __name__ == "__main__":
    unittest.main()
