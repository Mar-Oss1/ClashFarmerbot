import unittest
from unittest.mock import MagicMock, patch
import numpy as np
import cv2

from attack.deployment_strategy import DeploymentStrategy
from attack.jump_planner import prioritize_jump_targets_by_accessibility
from vision.accessibility import (
    TIER_0,
    TIER_1,
    TIER_2,
    ClassifiedTarget,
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


class TestAccessibilityDeploymentIntegration(unittest.TestCase):
    def _make_strategy(self):
        device = MagicMock()
        device.width = 2400
        device.height = 1080
        device.is_mock = True
        device.screenshot.return_value = np.zeros((1080, 2400, 3), dtype=np.uint8)
        vision = MagicMock()
        army = MagicMock()
        army.read_goblin_count_in_battle_bar.return_value = None
        strat = DeploymentStrategy(device=device, vision=vision, army_checker=army)
        strat._troop_inventory = {"goblins": 80, "swb": 6, "jump": 4, "haste": 3}
        return strat, device

    def _make_synthetic_village(self):
        """Crea pantalla y máscaras 2400x1080 con borde desplegable y recinto amurallado central."""
        h, w = 1080, 2400
        screen = np.zeros((h, w, 3), dtype=np.uint8)
        # no_deploy_mask: 0=desplegable (exterior), 1=prohibido (interior)
        no_deploy_mask = np.zeros((h, w), dtype=np.uint8)
        no_deploy_mask[240:740, 500:1900] = 1
        wall_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.rectangle(wall_mask, (650, 300), (1750, 680), 255, thickness=16)
        green_hull = np.array([[480, 220], [1920, 220], [1920, 750], [480, 750]], dtype=np.int32)
        red_contour = np.array([[520, 250], [1880, 250], [1880, 730], [520, 730]], dtype=np.int32)
        return screen, no_deploy_mask, wall_mask, green_hull, red_contour

    def test_tier0_never_triggers_jump_or_wb(self):
        """(a) Objetivos Tier 0 solo despliegan Sneaky Goblins: prohibido Salto o WB."""
        strat, device = self._make_strategy()
        screen, no_deploy_mask, wall_mask, green_hull, red_contour = self._make_synthetic_village()
        # Almacén en zona exterior entre el borde de despliegue y el muro -> Tier 0
        det_ext = Detection("storage_gold", 0.95, (530, 420, 600, 490), (565, 455))
        fake_det = MagicMock()
        fake_det.is_ready.return_value = True

        with patch("attack.deployment_strategy.get_detector", return_value=fake_det), \
             patch.object(strat, "_resolve_deploy_mask_for_screen", return_value=(no_deploy_mask, None)), \
             patch.object(strat, "_freeze_clean_deploy_mask"), \
             patch.object(strat, "_ensure_goblins_selected", return_value=True), \
             patch.object(strat, "_ensure_spell_selected", return_value=True) as mock_spell_sel, \
             patch.object(strat, "_ensure_super_wall_breaker_selected", return_value=True) as mock_wb_sel:
            deployed, _ = strat._execute_single_zone_quota_deploy(
                zone_name="CENTRO",
                deployed_drops_log=[],
                skip_spells=False,
                precomputed_screen=screen,
                precomputed_detections=[det_ext],
                precomputed_green=green_hull,
                precomputed_red=red_contour,
                precomputed_wall_mask=wall_mask,
            )

        self.assertGreater(deployed, 0)
        mock_spell_sel.assert_not_called()
        mock_wb_sel.assert_not_called()
        self.assertEqual(strat._troop_inventory["jump"], 4)
        self.assertEqual(strat._troop_inventory["swb"], 6)
        self.assertEqual(len(strat._cast_spells_log), 0)

    def test_spell_dedup_blocks_two_same_spells_within_exclusion_radius(self):
        """(b) No se lanzan dos hechizos iguales (Salto 220px, Aceleración 180px) dentro del radio de exclusión."""
        strat, device = self._make_strategy()
        strat._record_cast_spell("jump", 1000, 500)
        strat._used_jump_points.append((1000, 500))
        self.assertTrue(strat._is_spell_duplicate("jump", 1120, 520))   # ~121 px < 220 px
        self.assertFalse(strat._is_spell_duplicate("jump", 1300, 500))  # 300 px >= 220 px

        # Verificar bloqueo efectivo en _deploy_haste_near_jump dentro de 180 px
        strat._deploy_haste_near_jump((1000, 500), target_pt=(1100, 500), zone_name="CENTRO")
        self.assertEqual(strat._troop_inventory["haste"], 2)
        haste_pt = [pt for t, x, y in strat._cast_spells_log if t == "haste" for pt in [(x, y)]][0]
        # Segundo intento dentro de 180 px debe bloquearse
        with patch.object(strat, "_ensure_spell_selected", return_value=True):
            strat._deploy_haste_near_jump((haste_pt[0] + 50, haste_pt[1]), zone_name="CENTRO")
        self.assertEqual(strat._troop_inventory["haste"], 2)

        # Un Salto en el mismo punto que Aceleración NO debe bloquearse porque son tipos distintos
        self.assertFalse(strat._is_spell_duplicate("jump", haste_pt[0] + 400, haste_pt[1]))

    def test_wb_not_burned_twice_on_same_first_wall_point(self):
        """(c) No se queman múltiples WB sobre el mismo first_wall_point (radio de exclusión 160 px)."""
        strat, device = self._make_strategy()
        screen, no_deploy_mask, wall_mask, green_hull, red_contour = self._make_synthetic_village()
        # Dos almacenes Tier 1 cercanos detrás del mismo tramo de muro izquierdo (x=650)
        no_deploy_mask[180:800, 500:1900] = 1
        wall_mask = np.zeros((1080, 2400), dtype=np.uint8)
        cv2.rectangle(wall_mask, (620, 220), (1780, 760), 255, thickness=16)
        green_hull = np.array([[480, 160], [1920, 160], [1920, 820], [480, 820]], dtype=np.int32)
        red_contour = np.array([[520, 190], [1880, 190], [1880, 790], [520, 790]], dtype=np.int32)
        d1 = Detection("storage_gold", 0.95, (670, 420, 730, 480), (700, 450))
        d2 = Detection("storage_elixir", 0.94, (670, 500, 730, 560), (700, 530))
        fake_det = MagicMock()
        fake_det.is_ready.return_value = True

        test_cfg = {
            "attack": {
                "use_spells": False,
                "use_heroes": False,
                "use_super_wall_breakers": True,
                "wb_per_breach": 1,
                "wb_breach_exclusion_radius_px": 160.0,
                "haste_per_breach": 0,
                "verify_red_zone_bounce": False,
                "boundary_detection_mode": "deploy_zone_finder",
            }
        }
        with patch("attack.deployment_strategy.SETTINGS", test_cfg), \
             patch("attack.deployment_strategy.get_detector", return_value=fake_det), \
             patch.object(strat, "_resolve_deploy_mask_for_screen", return_value=(no_deploy_mask, None)), \
             patch.object(strat, "_freeze_clean_deploy_mask"), \
             patch.object(strat, "_ensure_goblins_selected", return_value=True), \
             patch.object(strat, "_ensure_super_wall_breaker_selected", return_value=True):
            strat._execute_single_zone_quota_deploy(
                zone_name="CENTRO",
                deployed_drops_log=[],
                skip_spells=True,
                precomputed_screen=screen,
                precomputed_detections=[d1, d2],
                precomputed_green=green_hull,
                precomputed_red=red_contour,
                precomputed_wall_mask=wall_mask,
            )

        # Con wb_per_breach=1 y exclusión 160 px, solo se abre 1 brecha (gasta exactamente 1 SWB de 6 -> quedan 5)
        self.assertEqual(strat._troop_inventory["swb"], 5)
        self.assertEqual(len(strat._opened_breaches), 1)

    def test_prioritize_jump_targets_by_accessibility(self):
        """Solo selecciona Tier 1/2 con first_wall_point cubriendo almacenes/TH o >=2 objetivos."""
        d0 = Detection("storage_gold", 0.9, (100, 100, 150, 150), (125, 125))
        d1 = Detection("storage_dark", 0.9, (800, 400, 860, 460), (830, 430))
        d2 = Detection("collector_gold", 0.9, (1200, 400, 1260, 460), (1230, 430))
        cts = [
            ClassifiedTarget(d0, "storage_gold", 0.9, d0.bbox_xyxy, d0.center, (125, 136), TIER_0, 0, (90, 125), None, 35.0),
            ClassifiedTarget(d1, "storage_dark", 0.9, d1.bbox_xyxy, d1.center, (830, 443), TIER_2, 2, (500, 443), (720, 443), 330.0),
            ClassifiedTarget(d2, "collector_gold", 0.9, d2.bbox_xyxy, d2.center, (1230, 443), TIER_1, 1, (1400, 443), (1320, 443), 170.0),
        ]
        jumps = prioritize_jump_targets_by_accessibility(cts, max_jumps=4, exclusion_radius_px=220.0)
        # Solo d1 (storage_dark en Tier 2) cumple; d0 es Tier 0 y d2 es un único collector aislado
        self.assertEqual(len(jumps), 1)
        self.assertEqual(jumps[0][1], (720, 443))

    def test_skips_unbreached_tier1_targets_in_goblin_loop(self):
        """Objetivos Tier >= 1 sin brecha WB ni Salto se omiten y no gastan duendes."""
        strat, _ = self._make_strategy()
        strat._troop_inventory["swb"] = 0
        strat._troop_inventory["jump"] = 0
        screen, no_deploy_mask, wall_mask, green_hull, red_contour = self._make_synthetic_village()
        det_walled = Detection("storage_gold", 0.95, (720, 420, 790, 490), (755, 455))
        fake_det = MagicMock()
        fake_det.is_ready.return_value = True

        with patch("attack.deployment_strategy.get_detector", return_value=fake_det), \
             patch.object(strat, "_resolve_deploy_mask_for_screen", return_value=(no_deploy_mask, None)), \
             patch.object(strat, "_freeze_clean_deploy_mask"), \
             patch.object(strat, "_ensure_goblins_selected", return_value=True):
            deployed, unreached = strat._execute_single_zone_quota_deploy(
                zone_name="CENTRO",
                deployed_drops_log=[],
                skip_spells=True,
                precomputed_screen=screen,
                precomputed_detections=[det_walled],
                precomputed_green=green_hull,
                precomputed_red=red_contour,
                precomputed_wall_mask=wall_mask,
            )

        self.assertEqual(deployed, 0)
        self.assertEqual(strat._troop_inventory["goblins"], 80)
        self.assertIn(det_walled, unreached)

    def test_interzone_dloot_exit_triggers_low_loot_rate_exit(self):
        """Evalúa dLoot/dt entre zonas y dispara low_loot_rate_exit si delta_loot < min_loot_rate_6s."""
        import time
        strat, _ = self._make_strategy()
        strat._battle_start_ts = time.monotonic() - 16.0
        strat._loot_ge_window = [(time.monotonic() - 6.0, 500000)]
        reader_mock = MagicMock()
        reader_mock.read_enemy_loot.return_value = {"gold": 240000, "elixir": 250000, "dark_elixir": 1000}

        with patch("attack.deployment_strategy.SETTINGS", {"attack": {"enable_dloot_exit": True, "min_loot_rate_6s": 35000}}), \
             patch.object(strat, "_get_resource_reader", return_value=reader_mock):
            triggered = strat._check_interzone_dloot_exit("NORTE")

        self.assertTrue(triggered)
        self.assertTrue(strat._dloot_early_exit)
        self.assertEqual(strat._early_exit_reason, "low_loot_rate_exit")

    def test_get_attack_usage_summary_counts(self):
        strat, _ = self._make_strategy()
        strat._initial_troop_inventory = {"goblins": 96, "swb": 8, "jump": 4, "haste": 3}
        strat._troop_inventory = {"goblins": 40, "swb": 6, "jump": 2, "haste": 1}
        strat._tier_counts_summary = {0: 5, 1: 4, 2: 2}
        summary = strat.get_attack_usage_summary()
        self.assertEqual(summary["jumps_used"], 2)
        self.assertEqual(summary["wb_used"], 2)
        self.assertEqual(summary["haste_used"], 2)
        self.assertEqual(summary["tier_counts"], {0: 5, 1: 4, 2: 2})


if __name__ == "__main__":
    unittest.main()
