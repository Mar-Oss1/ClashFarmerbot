"""
Tests unitarios y de integración para attack/jump_planner.py,
vision/village_analyzer.py y la modularización de attack/deployment_strategy.py
(Fase 4 - Mejora 05).
"""
import glob
import os
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from vision.yolo_detector import Detection
from vision.wall_compartments import CompartmentAnalysisResult
from attack.jump_planner import (
    compute_adaptive_jump_targets_from_detections,
    _compute_compartment_jump_targets,
    _compute_wall_raycast_jump_targets,
    _compute_cluster_intersection_jump_targets,
    _compute_legacy_quadrant_jump_targets,
    compute_canonical_diamond_drop,
    compute_zone_jump_budget,
    adjust_jump_point_geometry,
)
from vision.village_analyzer import VillageScene, VillageAnalyzer
from attack.deployment_strategy import DeploymentStrategy
import attack.deployment_strategy as ds_mod
from core.config import SETTINGS


class TestJumpPlannerIntegration(unittest.TestCase):
    def setUp(self):
        self.w, self.h = 2400, 1080
        self.screen = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        self.detections = [
            Detection(cls_name="storage_gold", confidence=0.95, bbox_xyxy=(1000, 450, 1080, 530), center=(1040, 490)),
            Detection(cls_name="storage_elixir", confidence=0.92, bbox_xyxy=(1300, 450, 1380, 530), center=(1340, 490)),
            Detection(cls_name="storage_dark", confidence=0.98, bbox_xyxy=(1160, 460, 1240, 540), center=(1200, 500)),
            Detection(cls_name="town_hall", confidence=0.99, bbox_xyxy=(1150, 350, 1250, 450), center=(1200, 400)),
        ]

    @patch("vision.wall_compartments.optimize_jumps")
    def test_coverage_optimizer_invokes_optimize_jumps(self, mock_opt):
        """Verifica que jump_placement='coverage_optimizer' invoca optimize_jumps()."""
        mock_opt.return_value = MagicMock(
            jumps=[(1100, 480, 4.0), (1280, 480, 3.5)],
            debug_overlay=None
        )

        test_settings = dict(SETTINGS)
        test_settings["attack"] = dict(SETTINGS.get("attack", {}))
        test_settings["attack"]["jump_placement"] = "coverage_optimizer"

        with patch.dict(ds_mod.SETTINGS, test_settings):
            targets = compute_adaptive_jump_targets_from_detections(
                self.detections, (self.w, self.h), screen=self.screen
            )

        mock_opt.assert_called_once()
        self.assertEqual(len(targets), 2)
        self.assertEqual(targets[0], (1100, 480))
        self.assertEqual(targets[1], (1280, 480))

    @patch("vision.wall_compartments.optimize_jumps")
    def test_compute_adaptive_jump_targets_passes_drop_points(self, mock_opt):
        """Verifica que drop_points se propaga correctamente a optimize_jumps()."""
        mock_opt.return_value = MagicMock(jumps=[], debug_overlay=None)

        test_settings = dict(SETTINGS)
        test_settings["attack"] = dict(SETTINGS.get("attack", {}))
        test_settings["attack"]["jump_placement"] = "coverage_optimizer"

        custom_drops = [(500, 200), (1800, 200)]
        with patch.dict(ds_mod.SETTINGS, test_settings):
            compute_adaptive_jump_targets_from_detections(
                self.detections, (self.w, self.h), screen=self.screen, drop_points=custom_drops
            )

        mock_opt.assert_called_once()
        _, kwargs = mock_opt.call_args
        self.assertEqual(kwargs.get("drop_points"), custom_drops)

    def test_deploy_flank_spells_uses_jump_planner(self):
        """Verifica que _deploy_flank_spells use jump_planner.plan_flank_jump_crossings."""
        mock_dev = MagicMock()
        mock_dev.width = 2400
        mock_dev.height = 1080
        mock_vis = MagicMock()
        mock_army = MagicMock()
        strat = DeploymentStrategy(mock_dev, mock_vis, mock_army)
        strat._troop_inventory["jump"] = 2
        strat._troop_inventory["haste"] = 1

        flank_storage = Detection(cls_name="storage_gold", confidence=0.9, bbox_xyxy=(1200, 300, 1260, 360), center=(1230, 330))
        reachable = [(flank_storage, (1230, 160))]

        with patch.object(strat, "_ensure_spell_selected", return_value=True), \
             patch("attack.jump_planner.plan_flank_jump_crossings", return_value=[(1230, 245)]) as mock_cross:
            strat._deploy_flank_spells(
                screen=np.zeros((1080, 2400, 3), dtype=np.uint8),
                zone_name="NORTE",
                reachable_targets=reachable,
                green_contour=np.array([[1000, 100], [1500, 100], [1500, 800], [1000, 800]]),
                safe_y_min=140,
                safe_y_max=845,
            )
            mock_cross.assert_called_once()
            self.assertEqual(strat._troop_inventory["jump"], 1)

    def test_deploy_strategic_spells_centered_avoids_unbound_local_error(self):
        """Verifica que _deploy_strategic_spells_centered ejecuta la rama de hechizos de salto y aceleración
        con drop_points precomputados sin lanzar UnboundLocalError en compute_canonical_diamond_drop.
        """
        mock_dev = MagicMock()
        mock_dev.width = 2400
        mock_dev.height = 1080
        mock_vis = MagicMock()
        mock_army = MagicMock()

        strat = DeploymentStrategy(mock_dev, mock_vis, mock_army)
        strat._troop_inventory["jump"] = 2
        strat._troop_inventory["haste"] = 1

        screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        detections = [
            Detection(cls_name="storage_dark", confidence=0.95, bbox_xyxy=(1160, 460, 1240, 540), center=(1200, 500)),
        ]

        test_settings = dict(SETTINGS)
        test_settings["attack"] = dict(SETTINGS.get("attack", {}))
        test_settings["attack"]["use_spells"] = True
        test_settings["attack"]["use_yolo"] = True
        test_settings["attack"]["use_haste_on_deep_corridor"] = True
        test_settings["attack"]["deep_core_distance_px"] = 50.0

        with patch.dict(ds_mod.SETTINGS, test_settings), \
             patch.object(strat, "_ensure_spell_selected", return_value=True), \
             patch("attack.deployment_strategy.compute_adaptive_jump_targets_from_detections", return_value=[(1100, 480)]):
            strat._deploy_strategic_spells_centered(
                screen=screen,
                precomputed_detections=detections,
                drop_points=[(500, 200)],
            )

        self.assertEqual(strat._troop_inventory["jump"], 1)
        self.assertEqual(strat._troop_inventory["haste"], 0)
        self.assertGreaterEqual(mock_dev.tap.call_count, 2)

    @patch("vision.wall_compartments.optimize_jumps")
    def test_compartments_mode_invokes_optimize_jumps(self, mock_opt):
        """Verifica que jump_placement='compartments' es un alias válido que invoca optimize_jumps()."""
        mock_opt.return_value = MagicMock(
            jumps=[(1150, 470, 5.0)],
            debug_overlay=None
        )

        test_settings = dict(SETTINGS)
        test_settings["attack"] = dict(SETTINGS.get("attack", {}))
        test_settings["attack"]["jump_placement"] = "compartments"

        with patch.dict(ds_mod.SETTINGS, test_settings):
            targets = compute_adaptive_jump_targets_from_detections(
                self.detections, (self.w, self.h), screen=self.screen
            )

        mock_opt.assert_called_once()
        self.assertEqual(targets, [(1150, 470)])

    def test_coverage_optimizer_fallback_when_screen_is_none(self):
        """Si screen es None bajo coverage_optimizer, debe recurrir con gracia a wall_raycast/cluster."""
        test_settings = dict(SETTINGS)
        test_settings["attack"] = dict(SETTINGS.get("attack", {}))
        test_settings["attack"]["jump_placement"] = "coverage_optimizer"

        with patch.dict(ds_mod.SETTINGS, test_settings):
            targets = compute_adaptive_jump_targets_from_detections(
                self.detections, (self.w, self.h), screen=None
            )

        # Debe devolver saltos calculados por fallback sin lanzar excepción
        self.assertIsInstance(targets, list)
        self.assertGreaterEqual(len(targets), 1)

    def test_reset_battle_inventory_loads_from_settings(self):
        """Verifica que _reset_battle_inventory() toma valores de SETTINGS['attack']['army_inventory']."""
        mock_dev = MagicMock()
        mock_dev.width = 2400
        mock_dev.height = 1080
        mock_vis = MagicMock()
        mock_army = MagicMock()

        strat = DeploymentStrategy(mock_dev, mock_vis, mock_army)

        # 1. Valores por defecto
        inv = strat._reset_battle_inventory()
        self.assertEqual(inv["goblins"], 96)
        self.assertEqual(inv["swb"], 8)
        self.assertEqual(inv["jump"], 4)
        self.assertEqual(inv["haste"], 3)
        self.assertEqual(strat._troop_inventory, inv)

        # 2. Valores personalizados configurados
        custom_settings = dict(SETTINGS)
        custom_settings["attack"] = dict(SETTINGS.get("attack", {}))
        custom_settings["attack"]["army_inventory"] = {
            "goblins": 120,
            "swb": 12,
            "jump": 5,
            "haste": 2,
        }

        with patch.dict(ds_mod.SETTINGS, custom_settings):
            custom_inv = strat._reset_battle_inventory()
            self.assertEqual(custom_inv["goblins"], 120)
            self.assertEqual(custom_inv["swb"], 12)
            self.assertEqual(custom_inv["jump"], 5)
            self.assertEqual(custom_inv["haste"], 2)
            self.assertEqual(strat._troop_inventory, custom_inv)

    @patch("cv2.imwrite")
    @patch("attack.deployment_strategy.save_debug_image_async")
    def test_combat_paths_do_not_call_sync_cv2_imwrite(self, mock_async_save, mock_cv2_imwrite):
        """Verifica que las rutas de combate no hacen llamadas síncronas a cv2.imwrite."""
        mock_dev = MagicMock()
        mock_dev.width = 2400
        mock_dev.height = 1080
        mock_vis = MagicMock()
        mock_army = MagicMock()

        strat = DeploymentStrategy(mock_dev, mock_vis, mock_army)

        # Probar _save_yolo_attack_debug
        strat._save_yolo_attack_debug(self.screen, self.detections, [(1100, 480)])
        mock_cv2_imwrite.assert_not_called()
        mock_async_save.assert_called()

        mock_async_save.reset_mock()

        # Probar _detect_red_exclusion_boundary
        strat._detect_red_exclusion_boundary(self.screen)
        mock_cv2_imwrite.assert_not_called()

    def test_no_device_class_name_hacks_in_attack_directory(self):
        """Verifica explícitamente que no queda ningún hack de .__class__.__name__ == 'Device' en attack/."""
        attack_py_files = glob.glob(os.path.join("attack", "**", "*.py"), recursive=True)
        self.assertGreater(len(attack_py_files), 0, "No se encontraron archivos en attack/")

        violations = []
        for file_path in attack_py_files:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
                if '__class__.__name__' in content:
                    violations.append(file_path)

        self.assertEqual(
            violations, [],
            f"Se encontraron hacks de __class__.__name__ en: {violations}"
        )

    def test_no_sync_cv2_imwrite_in_attack_directory(self):
        """Verifica explícitamente que no queda ninguna llamada síncrona a cv2.imwrite en attack/."""
        attack_py_files = glob.glob(os.path.join("attack", "**", "*.py"), recursive=True)
        self.assertGreater(len(attack_py_files), 0)

        violations = []
        for file_path in attack_py_files:
            with open(file_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
                for line_no, line in enumerate(lines, start=1):
                    # Ignorar comentarios
                    stripped = line.strip()
                    if stripped.startswith("#"):
                        continue
                    if "cv2.imwrite" in line:
                        violations.append(f"{file_path}:{line_no} -> {stripped}")

        self.assertEqual(
            violations, [],
            f"Se encontraron llamadas directas a cv2.imwrite en: {violations}"
        )

    @patch("attack.deployment_strategy.detect_village_boundary")
    @patch("vision.village_analyzer.get_detector")
    def test_village_analyzer_analyze_e2e(self, mock_get_detector, mock_detect_boundary):
        """Verifica que VillageAnalyzer.analyze devuelve un VillageScene coherente."""
        mock_yolo = MagicMock()
        mock_yolo.detect.return_value = self.detections
        mock_get_detector.return_value = mock_yolo

        fake_red = np.array([[[100, 100]], [[200, 100]], [[200, 200]], [[100, 200]]], dtype=np.int32)
        fake_green = np.array([[[120, 120]], [[180, 120]], [[180, 180]], [[120, 180]]], dtype=np.int32)
        mock_detect_boundary.return_value = (fake_red, fake_green)

        scene = VillageAnalyzer.analyze(self.screen, zone_name="CENTRO")

        self.assertIsInstance(scene, VillageScene)
        self.assertEqual(scene.zone_name, "CENTRO")
        self.assertEqual(scene.detections, self.detections)
        self.assertIs(scene.screen, self.screen)
        np.testing.assert_array_equal(scene.red_contour, fake_red)
        np.testing.assert_array_equal(scene.green_contour, fake_green)

    @patch("attack.jump_planner.find_wall_crossings", return_value=[(1560, 480)])
    @patch("vision.wall_compartments.optimize_jumps")
    def test_supplement_jumps_adds_real_wall_crossings_for_uncovered_closed_targets(self, mock_opt, mock_crossings):
        """Si optimize_jumps deja compartimentos cerrados sin cobertura, suplementa con cruces reales de muro."""
        mock_opt.return_value = MagicMock(
            jumps=[(1050, 600, 2.0)],
            debug_overlay=None,
        )

        dets = [
            Detection(cls_name="storage_dark", confidence=0.95, bbox_xyxy=(1060, 560, 1120, 620), center=(1090, 590)),
            Detection(cls_name="storage_gold", confidence=0.94, bbox_xyxy=(1470, 380, 1530, 440), center=(1500, 410)),
        ]
        test_settings = dict(SETTINGS)
        test_settings["attack"] = dict(SETTINGS.get("attack", {}))
        test_settings["attack"]["jump_placement"] = "compartments"
        test_settings["attack"]["max_jumps"] = 4

        with patch.dict(ds_mod.SETTINGS, test_settings):
            targets = compute_adaptive_jump_targets_from_detections(
                dets, (self.w, self.h), screen=self.screen
            )

        self.assertEqual(targets, [(1050, 600), (1560, 480)])
        mock_crossings.assert_called()
        self.assertLessEqual(float(SETTINGS["attack"]["jump_optimizer"]["min_marginal_gain"]), 0.25)
        self.assertGreaterEqual(float(SETTINGS["attack"]["jump_optimizer"]["time_budget_sec"]), 0.45)

    def test_zone_jump_budget_reserves_for_target_resource_filtered_flanks(self):
        """Reserva saltos únicamente para flancos pendientes con objetivos válidos filtrados por target_resource."""
        unreached = [
            Detection("storage_gold", 0.94, (1150, 150, 1210, 210), (1180, 180)),    # NORTE
            Detection("storage_elixir", 0.92, (1150, 770, 1210, 830), (1180, 800)),  # SUR
        ]

        # Con target_resource='gold', solo NORTE tiene objetivo válido -> reserva 1 (presupuesto 2 de 3)
        budget_gold = compute_zone_jump_budget(
            zone_name="CENTRO",
            available_jumps=3,
            unreached_targets=unreached,
            remaining_battle_sec=140.0,
            target_resource="gold",
            include_town_hall=False,
            enable_pan=True,
            enable_full_cross_pan=False,
            configured_flanks=["north", "south"],
        )
        self.assertEqual(budget_gold, 2)

        # Con target_resource='all', tanto NORTE como SUR tienen objetivo válido -> reserva 2 (presupuesto 1 de 3)
        budget_all = compute_zone_jump_budget(
            zone_name="CENTRO",
            available_jumps=3,
            unreached_targets=unreached,
            remaining_battle_sec=140.0,
            target_resource="all",
            include_town_hall=False,
            enable_pan=True,
            enable_full_cross_pan=False,
            configured_flanks=["north", "south"],
        )
        self.assertEqual(budget_all, 1)

        # Con enable_pan=False no reserva saltos para flancos
        budget_no_pan = compute_zone_jump_budget(
            zone_name="CENTRO",
            available_jumps=4,
            unreached_targets=unreached,
            remaining_battle_sec=140.0,
            target_resource="all",
            enable_pan=False,
        )
        self.assertEqual(budget_no_pan, 4)

    def test_zone_jump_budget_stops_late_jumps_on_low_remaining_time_or_zero_goblins(self):
        """Frena el lanzamiento de saltos tardíos si queda poco margen temporal o sin duendes útiles."""
        self.assertEqual(
            compute_zone_jump_budget(
                zone_name="CENTRO",
                available_jumps=3,
                remaining_battle_sec=12.0,
            ),
            0,
        )
        self.assertEqual(
            compute_zone_jump_budget(
                zone_name="NORTE",
                available_jumps=2,
                remaining_battle_sec=20.0,
            ),
            0,
        )
        self.assertEqual(
            compute_zone_jump_budget(
                zone_name="CENTRO",
                available_jumps=3,
                remaining_battle_sec=120.0,
                available_goblins=0,
            ),
            0,
        )

    def test_adjust_jump_point_geometry_shifts_inward_upward_and_respects_center_veto(self):
        """Desplaza el punto de salto hacia el interior/arriba con acotamiento y bloquea y > 750 en CENTRO."""
        # 1. Desplazamientos extremos deben quedar acotados por max_inward_shift_px / max_upward_shift_px
        jx, jy = adjust_jump_point_geometry(
            (1700, 500),
            village_center=(1220, 500),
            screen_size=(2400, 1080),
            zone_name="CENTRO",
            inward_shift_px=120.0,
            upward_shift_px=120.0,
        )
        self.assertLess(jx, 1700)
        self.assertLess(jy, 500)
        self.assertGreaterEqual(jx, 1700 - 24 - 1)
        self.assertGreaterEqual(jy, 500 - 16 - 1)

        # 2. Punto en franja inferior vetada (y > 750 en CENTRO) debe desplazarse y validarse a y <= 750
        vx, vy = adjust_jump_point_geometry(
            (1220, 790),
            village_center=(1220, 500),
            screen_size=(2400, 1080),
            zone_name="CENTRO",
        )
        self.assertTrue(120 <= vx <= 2280)
        self.assertTrue(140 <= vy <= 750)

    @patch("attack.jump_planner.find_wall_crossings")
    def test_filter_and_relocate_peripheral_jumps_prunes_or_relocates(self, mock_crossings):
        """Descarta o reubica saltos periféricos en esquinas (> 155px de objetivos) hacia cruces interiores."""
        from attack.jump_planner import filter_and_relocate_peripheral_jumps

        dets = [
            Detection("storage_elixir", 0.92, (1530, 370, 1610, 450), (1570, 410)),
        ]
        # 1) Sin cruce interior útil: descarta esquina periférica (1684, 250) (dist=196.4 > 155)
        mock_crossings.return_value = [(1692, 253)]
        pruned = filter_and_relocate_peripheral_jumps(
            [(1684, 250)],
            detections=dets,
            screen=self.screen,
            screen_size=(self.w, self.h),
        )
        self.assertEqual(pruned, [])

        # 2) Con muro interior cercano al almacén: reubica esquina periférica al muro interior (1590, 360)
        mock_crossings.return_value = [(1692, 253), (1590, 360)]
        relocated = filter_and_relocate_peripheral_jumps(
            [(1684, 250)],
            detections=dets,
            screen=self.screen,
            screen_size=(self.w, self.h),
        )
        self.assertEqual(relocated, [(1590, 360)])

    @patch("attack.jump_planner.find_wall_crossings")
    @patch("vision.wall_compartments.optimize_jumps")
    def test_supplement_jumps_skips_outer_corner_when_inner_wall_too_far(self, mock_opt, mock_crossings):
        """_supplement_jumps_for_closed_targets rechaza muros exteriores lejanos (>155px) y prefiere cruce interior."""
        mock_opt.return_value = MagicMock(
            jumps=[(1050, 600, 2.0)],
            final_cost=1.5,
            debug_overlay=None,
        )
        dets = [
            Detection("storage_dark", 0.95, (1060, 560, 1120, 620), (1090, 590)),
            Detection("storage_elixir", 0.92, (1530, 370, 1610, 450), (1570, 410)),
        ]
        test_settings = dict(SETTINGS)
        test_settings["attack"] = dict(SETTINGS.get("attack", {}))
        test_settings["attack"]["jump_placement"] = "compartments"
        test_settings["attack"]["max_jumps"] = 4

        # Solo muro exterior lejano (1692, 253) -> dist 196.4 px -> NO se agrega
        mock_crossings.return_value = [(1692, 253)]
        with patch.dict(ds_mod.SETTINGS, test_settings):
            res_no_outer = compute_adaptive_jump_targets_from_detections(
                dets, (self.w, self.h), screen=self.screen
            )
        self.assertEqual(res_no_outer, [(1050, 600)])

        # Con muro exterior + interior (1595, 370) -> elige el interior (55px <= 155px)
        mock_crossings.return_value = [(1692, 253), (1595, 370)]
        with patch.dict(ds_mod.SETTINGS, test_settings):
            res_inner = compute_adaptive_jump_targets_from_detections(
                dets, (self.w, self.h), screen=self.screen
            )
        self.assertEqual(res_inner, [(1050, 600), (1595, 370)])

    def test_settings_and_cluster_intersections_weight_town_hall(self):
        """town_hall tiene peso positivo en jump_loot_weights y min_jump_score>=2 evita colectores aislados."""
        self.assertGreater(float(SETTINGS["attack"]["jump_loot_weights"]["town_hall"]), 0.0)
        self.assertGreaterEqual(float(SETTINGS["attack"]["min_jump_score"]), 2.0)

        from attack.jump_planner import _compute_cluster_intersection_jump_targets
        dets = [
            Detection("town_hall", 0.95, (1150, 450, 1250, 550), (1200, 500)),
            Detection("collector_gold", 0.90, (300, 600, 360, 660), (330, 630)),
        ]
        jumps = _compute_cluster_intersection_jump_targets(dets, (self.w, self.h))
        self.assertEqual(len(jumps), 1)
        self.assertLess(np.hypot(jumps[0][0] - 1200, jumps[0][1] - 500), 120.0)

    def test_deep_core_corridor_jump_generation(self):
        """Verifica que un almacén oscuro en el núcleo profundo genere saltos encadenados."""
        from attack.deployment_strategy import CANONICAL_CENTER, _compute_cluster_intersection_jump_targets

        cx, cy = CANONICAL_CENTER
        detections = [
            Detection("storage_dark", 0.92, (int(cx - 25), int(cy - 25), int(cx + 25), int(cy + 25)), (int(cx), int(cy))),
            Detection("storage_gold", 0.88, (1500, 480, 1550, 530), (1525, 505)),
            Detection("storage_elixir", 0.85, (900, 480, 950, 530), (925, 505)),
        ]
        targets = _compute_cluster_intersection_jump_targets(detections, (self.w, self.h))
        self.assertGreater(len(targets), 0, "Debe generar al menos 1 objetivo de salto")
        max_jumps = int(SETTINGS.get("attack", {}).get("max_jumps", 4))
        self.assertLessEqual(len(targets), max_jumps, f"No debe exceder max_jumps = {max_jumps}")

    def test_rejects_jump_on_inner_wall_without_tier0_access(self):
        """Rechaza un Salto en un muro interior sin acceso Tier 0 (`drop_point=None`)."""
        from attack.jump_planner import prioritize_jump_targets_by_accessibility
        from vision.accessibility import ClassifiedTarget, TIER_2

        d_locked = Detection("storage_dark", 0.95, (1170, 470, 1230, 530), (1200, 500))
        ct_no_drop = ClassifiedTarget(
            detection=d_locked,
            cls_name="storage_dark",
            confidence=0.95,
            bbox_xyxy=d_locked.bbox_xyxy,
            center=d_locked.center,
            base_point=(1200, 513),
            tier=TIER_2,
            wall_layers=2,
            drop_point=None,
            first_wall_point=(1100, 500),
            distance_px=float("inf"),
        )
        jumps = prioritize_jump_targets_by_accessibility([ct_no_drop], max_jumps=4)
        self.assertEqual(jumps, [])

    def test_rejects_jump_without_storages_or_th_behind_wall(self):
        """Rechaza un Salto en muro vacío o con solo recolectores (sin almacenes/TH a <=260 px)."""
        from attack.jump_planner import prioritize_jump_targets_by_accessibility
        from vision.accessibility import ClassifiedTarget, TIER_1

        c1 = Detection("collector_gold", 0.90, (900, 420, 960, 480), (930, 450))
        c2 = Detection("collector_elixir", 0.90, (920, 490, 980, 550), (950, 520))
        cts = [
            ClassifiedTarget(c1, "collector_gold", 0.90, c1.bbox_xyxy, c1.center, (930, 463), TIER_1, 1, (750, 463), (840, 463), 180.0),
            ClassifiedTarget(c2, "collector_elixir", 0.90, c2.bbox_xyxy, c2.center, (950, 533), TIER_1, 1, (750, 533), (840, 533), 200.0),
        ]
        jumps = prioritize_jump_targets_by_accessibility(cts, max_jumps=4)
        self.assertEqual(jumps, [])


class TestActiveJumpsSpatialMemory(unittest.TestCase):
    """Pruebas unitarias para memoria espacial `_active_jumps` entre CENTRO y flancos."""

    def test_active_jump_projection_and_duplicate_prevention(self):
        mock_dev = MagicMock()
        mock_dev.width = 2400
        mock_dev.height = 1080
        strat = DeploymentStrategy(mock_dev, MagicMock(), MagicMock())
        strat._troop_inventory = {"goblins": 50, "swb": 0, "jump": 2, "haste": 0}
        strat._ensure_spell_selected = MagicMock(return_value=True)

        # Salto lanzado en CENTRO en (1469, 422); en NORTE shift=(0, -290) -> proyectado (1469, 712)
        strat._register_active_jump(1469, 422, zone_name="CENTRO", radius_px=90.0)
        projected = strat._get_projected_active_jumps(zone_name="NORTE", shift_from_center=(0, -290))
        self.assertEqual(len(projected), 1)
        self.assertEqual(projected[0][:2], (1469, 712))

        # Intento de lanzar Salto en NORTE cerca de (1470, 712) debe bloquearse como duplicado
        th = Detection("town_hall", 0.95, (1430, 670, 1510, 750), (1470, 710))
        green_rect = np.array([[400, 150], [2000, 150], [2000, 820], [400, 820]], dtype=np.int32)
        strat._deploy_flank_spells(
            screen=np.zeros((1080, 2400, 3), dtype=np.uint8),
            zone_name="NORTE",
            reachable_targets=[(th, (1470, 500))],
            green_contour=green_rect,
            safe_y_min=140,
            safe_y_max=750,
            projected_active_jumps=projected,
            shift_from_center=(0, -290),
        )
        mock_dev.tap.assert_not_called()
        self.assertEqual(strat._troop_inventory["jump"], 2)

        # Registrar Salto lanzado en flanco (1470, 712) con shift=(0, -290) debe guardarse en CENTRO como (1470, 422)
        strat._register_active_jump(1470, 712, zone_name="NORTE", shift_from_center=(0, -290), radius_px=90.0)
        self.assertEqual((strat._active_jumps[-1]["x_center"], strat._active_jumps[-1]["y_center"]), (1470.0, 422.0))

    def test_active_jump_opens_wall_mask_when_jump_inventory_is_zero(self):
        mock_dev = MagicMock()
        mock_dev.width = 2400
        mock_dev.height = 1080
        strat = DeploymentStrategy(mock_dev, MagicMock(), MagicMock())
        strat._troop_inventory = {"goblins": 50, "swb": 0, "jump": 0, "haste": 0}

        # Crear wall_mask con compartimento cerrado alrededor del TH (600, 400)
        clean_mask = np.zeros((1080, 2400), dtype=np.uint8)
        clean_mask[200:600, 450:800] = 255  # borde más cercano en x=449 (dist=151px < 200px)
        wall_mask = np.zeros((1080, 2400), dtype=np.uint8)
        wall_mask[320:480, 495:510] = 255  # muro izquierdo
        wall_mask[320:480, 690:705] = 255  # muro derecho
        wall_mask[320:335, 495:705] = 255  # muro superior
        wall_mask[465:480, 495:705] = 255  # muro inferior
        wall_mask[650:800, 1200:1350] = 255  # muro lejano para mantener wall_mask no vacía

        th = Detection("town_hall", 0.95, (570, 370, 630, 430), (600, 400))

        # Sin salto activo, el muro bloquea (tier >= 1)
        res_closed, map_closed = strat._classify_zone_accessibility(
            screen=np.zeros((1080, 2400, 3), dtype=np.uint8),
            detections=[th],
            clean_mask=clean_mask,
            zone_name="NORTE",
            precomputed_wall_mask=wall_mask,
            projected_active_jumps=[],
        )
        self.assertIsNotNone(res_closed)
        self.assertGreaterEqual(map_closed[id(th)].tier, 1)

        # Con salto activo proyectado sobre el muro (502, 400) y jump==0, limpia 0.85*90px y queda Tier 0
        res_open, map_open = strat._classify_zone_accessibility(
            screen=np.zeros((1080, 2400, 3), dtype=np.uint8),
            detections=[th],
            clean_mask=clean_mask,
            zone_name="NORTE",
            precomputed_wall_mask=wall_mask,
            projected_active_jumps=[(502, 400, 90.0)],
        )
        self.assertIsNotNone(res_open)
        self.assertEqual(map_open[id(th)].tier, 0)


if __name__ == "__main__":
    unittest.main()
