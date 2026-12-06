"""
tests/test_edrag_strategy.py
Pruebas unitarias para la estrategia de Dragones Eléctricos + Furias (EDrag Rush 50%).
"""
import os
import unittest
from unittest.mock import MagicMock
import numpy as np
import cv2

from core.vision import Vision
from vision.army_checker import ArmyChecker
from vision.resource_reader import ResourceReader
from vision.yolo_detector import Detection
from attack.edrag_strategy import EDragStrategy, DIAMOND_EDGES
from core.config import SETTINGS


class TestEDragStrategy(unittest.TestCase):
    """Verifica todos los componentes de la estrategia EDrag Rush 50%."""

    def setUp(self):
        self.vision = Vision()
        self.mock_device = MagicMock()
        self.mock_device.width = 2400
        self.mock_device.height = 1080
        # Dummy screenshot de 2400x1080
        self.dummy_screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        self.mock_device.screenshot.return_value = self.dummy_screen
        self.strategy = EDragStrategy(self.mock_device, self.vision)
        self.strategy.funnel_wait_sec = 0.01
        self.strategy.hero_ability_delay_sec = 0.01
        self.strategy.rage_core_delay_sec = 0.01
        self.strategy.haste_wave_delay_sec = 0.01
        self.strategy.sweep_stroke_duration_sec = 0.01
        self.strategy.sweep_anchor_sec = 0.01

    def test_new_templates_exist_and_load(self):
        """Verifica que todos los archivos de plantilla nuevos existen y son válidos."""
        templates = [
            "assets/buttons/edrag_slot.png",
            "assets/buttons/spell_rage.png",
            "assets/buttons/hero_minion_prince_slot.png",
            "assets/buttons/hero_champion_slot.png",
            "assets/buttons/hero_warden_slot.png",
            "assets/buttons/hero_duke_dragon_slot.png",
            "assets/buttons/hero_king_slot.png",
        ]
        for tpl_path in templates:
            self.assertTrue(os.path.exists(tpl_path), f"Plantilla no encontrada: {tpl_path}")
            img = cv2.imread(tpl_path)
            self.assertIsNotNone(img, f"No se pudo cargar la imagen: {tpl_path}")
            self.assertGreater(img.shape[0], 20, f"Altura insuficiente: {tpl_path}")
            self.assertGreater(img.shape[1], 20, f"Anchura insuficiente: {tpl_path}")

    def test_north_triangle_drops_geometry(self):
        """Verifica que los drops calculados caen en cuadrantes seguros, altos y alejados en el norte."""
        nw_drops, ne_drops = self.strategy.compute_north_triangle_drops()
        self.assertGreaterEqual(len(nw_drops), 4)
        self.assertGreaterEqual(len(ne_drops), 4)

        for x, y in nw_drops:
            # Flanco Noroeste alto y seguro
            self.assertGreaterEqual(x, 600)
            self.assertLessEqual(x, 1100)
            self.assertGreaterEqual(y, 100)
            self.assertLessEqual(y, 300)

        for x, y in ne_drops:
            # Flanco Noreste alto y seguro
            self.assertGreaterEqual(x, 1300)
            self.assertLessEqual(x, 1800)
            self.assertGreaterEqual(y, 100)
            self.assertLessEqual(y, 300)

    def test_opening_and_core_rage_points(self):
        """Verifica que los puntos de Furia de apertura y núcleo están en zonas estratégicas."""
        opening = self.strategy.get_opening_rage_points()
        self.assertGreaterEqual(len(opening), 2)
        for x, y in opening:
            self.assertGreater(y, 180)
            self.assertLess(y, 450)

        core = self.strategy.get_core_rage_points()
        self.assertGreaterEqual(len(core), 2)
        for x, y in core:
            self.assertGreater(y, 300)
            self.assertLess(y, 650)

    def test_dynamic_loot_criteria_edrag_vs_sneaky(self):
        """Verifica que meets_attack_criteria aplica los umbrales reducidos para EDrag."""
        edrag_criteria = {
            "min_gold": 500000,
            "min_elixir": 500000,
            "min_dark_elixir": 6000,
            "conditions_required": 2,
        }
        loot_test = {"gold": 550000, "elixir": 520000, "dark_elixir": 4000}

        meets_edrag = ResourceReader.meets_attack_criteria(loot_test, criteria_override=edrag_criteria)
        self.assertTrue(meets_edrag)

        meets_classic = ResourceReader.meets_attack_criteria(loot_test)
        self.assertFalse(meets_classic)

    def test_army_detection_with_live_screenshot(self):
        """Verifica la detección automática del ejército EDrag sobre la captura real del usuario."""
        live_img_path = "logs/yolo/edrag_attack_start_20261111_184514.png"
        if not os.path.exists(live_img_path):
            self.skipTest(f"{live_img_path} no existe en este entorno")

        img = cv2.imread(live_img_path)
        army = ArmyChecker(self.vision)

        with unittest.mock.patch.dict(SETTINGS["attack"], {"attack_strategy": "auto"}):
            detected_type = army.detect_active_army_type(img)
            self.assertEqual(detected_type, "edrag_rush")

        heroes = army.find_all_heroes_in_battle_bar(img)
        self.assertIn("champion", heroes)
        self.assertIn("minion_prince", heroes)
        self.assertIn("warden", heroes)
        self.assertTrue("duke_dragon" in heroes or "king" in heroes)

    def test_execute_attack_mock_run(self):
        """Verifica que execute_attack corre con barrido horizontal, Haste/Rage y despliega los 4 héroes."""
        army = self.strategy.army
        army.find_edrag_in_battle_bar = MagicMock(return_value=(407, 955))
        army.find_haste_spell_in_battle_bar = MagicMock(return_value=(1480, 960))
        army.find_rage_spell_in_battle_bar = MagicMock(return_value=(1345, 960))
        army.find_all_heroes_in_battle_bar = MagicMock(return_value={
            "champion": (725, 960),
            "minion_prince": (880, 960),
            "warden": (1035, 960),
            "duke_dragon": (1190, 960),
        })

        success = self.strategy.execute_attack()
        self.assertTrue(success)
        self.mock_device.zoom_half.assert_called_once()
        self.assertGreaterEqual(self.mock_device.pan_camera.call_count, 2)
        # Debe ejecutar exactamente 1 barrido continuo (stroke_points) de >= 5 puntos en el borde
        self.mock_device.stroke_points.assert_called_once()
        sweep_arg = self.mock_device.stroke_points.call_args[0][0]
        self.assertEqual(len(sweep_arg), self.strategy.sweep_points_per_side)
        # Los 4 héroes deben desplegarse detrás del centro real del barrido
        hero_anchor = sweep_arg[len(sweep_arg) // 2]
        anchor_calls = [
            call for call in self.mock_device.tap.call_args_list
            if len(call[0]) >= 2 and (call[0][0], call[0][1]) == hero_anchor
        ]
        self.assertEqual(len(anchor_calls), 4)

    def test_execute_attack_custom_heroes_only_champion_and_prince(self):
        """Verifica que si el usuario solo lleva Royal Champion y Minion Prince, se despliegan exactamente ellos dos sin toques fantasma."""
        self.mock_device.tap.reset_mock()
        army = self.strategy.army
        army.find_edrag_in_battle_bar = MagicMock(return_value=(407, 955))
        army.find_haste_spell_in_battle_bar = MagicMock(return_value=None)
        army.find_rage_spell_in_battle_bar = MagicMock(return_value=(1345, 960))
        army.find_all_heroes_in_battle_bar = MagicMock(return_value={
            "champion": (725, 960),
            "minion_prince": (880, 960),
        })

        success = self.strategy.execute_attack()
        self.assertTrue(success)

        sweep_arg = self.mock_device.stroke_points.call_args[0][0]
        anchor_pt = sweep_arg[len(sweep_arg) // 2]
        anchor_calls = [
            call for call in self.mock_device.tap.call_args_list
            if len(call[0]) >= 2 and (call[0][0], call[0][1]) == anchor_pt
        ]
        # Exactamente 2 héroes soltados en el ancla del barrido
        self.assertEqual(len(anchor_calls), 2)

        # Verificar que se seleccionaron las 2 ranuras y se activaron sus habilidades (2 taps en slot + 2 taps en slot para habilidad = 4 taps totales en slots)
        slot_taps = [call[0] for call in self.mock_device.tap.call_args_list if call[0] in [(725, 960), (880, 960)]]
        self.assertEqual(len(slot_taps), 4)

    def test_init_accepts_injected_army_checker(self):
        """Verifica que EDragStrategy acepte e inyecte una instancia externa de ArmyChecker."""
        custom_army = ArmyChecker(self.vision)
        strat = EDragStrategy(self.mock_device, self.vision, army_checker=custom_army)
        self.assertIs(strat.army, custom_army)

    def test_execute_attack_uses_async_debug_save(self):
        """Verifica que execute_attack guarde capturas vía save_debug_image_async sin llamadas síncronas a cv2.imwrite."""
        army = self.strategy.army
        army.find_edrag_in_battle_bar = MagicMock(return_value=(407, 955))
        army.find_rage_spell_in_battle_bar = MagicMock(return_value=(1345, 960))
        army.find_all_heroes_in_battle_bar = MagicMock(return_value={})

        self.strategy.rage_core_delay_sec = 0.01
        self.strategy.hero_ability_delay_sec = 0.01

        with unittest.mock.patch("attack.edrag_strategy.save_debug_image_async") as mock_save_async, \
             unittest.mock.patch("cv2.imwrite") as mock_imwrite:
            success = self.strategy.execute_attack()
            self.assertTrue(success)
            self.assertGreaterEqual(mock_save_async.call_count, 2)
            mock_imwrite.assert_not_called()

    def test_compute_north_triangle_drops_only_anchors_efficiency(self):
        """Verifica que only_anchors=True solo consulte DeployZoneDetector para los 2 puntos ancla."""
        mock_dz = MagicMock()
        mock_dz.is_ready.return_value = True
        mock_dz.predict_mask.return_value = np.zeros((1080, 2400), dtype=np.uint8)
        mock_dz.is_point_deployable.return_value = True

        with unittest.mock.patch("vision.deploy_zone_detector.get_deploy_zone_detector", return_value=mock_dz):
            # 1. only_anchors=True -> exactamente 2 llamadas
            nw_anchors, ne_anchors = self.strategy.compute_north_triangle_drops(self.dummy_screen, only_anchors=True)
            self.assertEqual(mock_dz.is_point_deployable.call_count, 2)

            mock_dz.is_point_deployable.reset_mock()

            # 2. only_anchors=False (compatibilidad) -> 10 llamadas (5 NW + 5 NE)
            nw_all, ne_all = self.strategy.compute_north_triangle_drops(self.dummy_screen, only_anchors=False)
            self.assertEqual(mock_dz.is_point_deployable.call_count, 10)


    def test_default_config_values(self):
        """Verifica los valores por defecto de configuración EDrag Sweep + Haste y compatibilidad."""
        fresh = EDragStrategy(self.mock_device, self.vision)
        self.assertTrue(fresh.use_horizontal_sweep)
        self.assertTrue(fresh.prefer_haste_over_rage)
        self.assertEqual(fresh.sweep_points_per_side, 5)
        self.assertGreaterEqual(fresh.min_haste_separation_px, 180.0)
        self.assertEqual(fresh.funnel_wait_sec, 2.5)
        self.assertEqual(fresh.default_edge, "NO")
        self.assertEqual(fresh.selected_edge, "NO")
        self.assertEqual(fresh.hero_ability_delay_sec, 2.0)
        self.assertEqual(fresh.rage_core_delay_sec, 10.0)

    def test_score_diamond_edges_density_and_weights(self):
        """Valida que la puntuación de bordes elija el lado con mayor densidad, cercanía y peso de objetivos."""
        # 1. Concentración en Noreste (NE)
        dets_ne = [
            Detection("storage_gold", 0.9, (1500, 200, 1560, 260), (1530, 230)),
            Detection("storage_elixir", 0.88, (1600, 250, 1660, 310), (1630, 280)),
            Detection("town_hall", 0.95, (1450, 180, 1530, 260), (1490, 220)),
            Detection("collector_gold", 0.8, (800, 750, 850, 800), (825, 775)),  # 1 colector lejos en SO
        ]
        scores_ne = self.strategy.score_diamond_edges(dets_ne)
        self.assertGreater(scores_ne["NE"], scores_ne["NO"])
        self.assertGreater(scores_ne["NE"], scores_ne["SO"])
        self.assertGreater(scores_ne["NE"], scores_ne["SE"])
        best_edge, _ = self.strategy.select_best_edge(detections=dets_ne)
        self.assertEqual(best_edge, "NE")

        # 2. Concentración en Suroeste (SO)
        dets_so = [
            Detection("storage_dark", 0.92, (850, 720, 910, 780), (880, 750)),
            Detection("storage_gold", 0.85, (780, 680, 840, 740), (810, 710)),
            Detection("collector_dark", 0.80, (920, 760, 970, 810), (945, 785)),
        ]
        scores_so = self.strategy.score_diamond_edges(dets_so)
        self.assertGreater(scores_so["SO"], scores_so["NO"])
        self.assertGreater(scores_so["SO"], scores_so["NE"])
        self.assertGreater(scores_so["SO"], scores_so["SE"])
        best_edge_so, _ = self.strategy.select_best_edge(detections=dets_so)
        self.assertEqual(best_edge_so, "SO")

        # 3. Concentración en Sureste (SE)
        dets_se = [
            Detection("storage_elixir", 0.90, (1500, 720, 1560, 780), (1530, 750)),
            Detection("storage_gold", 0.89, (1600, 680, 1660, 740), (1630, 710)),
            Detection("town_hall", 0.94, (1450, 740, 1530, 820), (1490, 780)),
        ]
        scores_se = self.strategy.score_diamond_edges(dets_se)
        self.assertGreater(scores_se["SE"], scores_se["NO"])
        self.assertGreater(scores_se["SE"], scores_se["NE"])
        self.assertGreater(scores_se["SE"], scores_se["SO"])
        best_edge_se, _ = self.strategy.select_best_edge(detections=dets_se)
        self.assertEqual(best_edge_se, "SE")

        # 4. Concentración en Noroeste (NO)
        dets_no = [
            Detection("storage_gold", 0.91, (850, 220, 910, 280), (880, 250)),
            Detection("storage_dark", 0.87, (780, 280, 840, 340), (810, 310)),
            Detection("storage_elixir", 0.89, (920, 180, 980, 240), (950, 210)),
        ]
        scores_no = self.strategy.score_diamond_edges(dets_no)
        self.assertGreater(scores_no["NO"], scores_no["NE"])
        self.assertGreater(scores_no["NO"], scores_no["SO"])
        self.assertGreater(scores_no["NO"], scores_no["SE"])
        best_edge_no, _ = self.strategy.select_best_edge(detections=dets_no)
        self.assertEqual(best_edge_no, "NO")

        # 5. Validación de ponderación: Town Hall (4.0) > Almacén (3.0) > Colector (1.0)
        self.assertGreater(self.strategy._get_target_weight("town_hall"), self.strategy._get_target_weight("storage_gold"))
        self.assertGreater(self.strategy._get_target_weight("storage_dark"), self.strategy._get_target_weight("collector_elixir"))

    def test_target_resource_filtering_with_config(self):
        """Verifica que filter_detections_by_config aplique target_resource e include_town_hall correctamente."""
        all_dets = [
            Detection("storage_gold", 0.9, (0, 0, 10, 10), (5, 5)),
            Detection("collector_gold", 0.8, (0, 0, 10, 10), (5, 5)),
            Detection("storage_elixir", 0.9, (0, 0, 10, 10), (5, 5)),
            Detection("storage_dark", 0.9, (0, 0, 10, 10), (5, 5)),
            Detection("town_hall", 0.95, (0, 0, 10, 10), (5, 5)),
        ]

        # Solo oro sin TH
        filtered_gold_no_th = self.strategy.filter_detections_by_config(
            all_dets, target_resource="gold", include_town_hall=False
        )
        classes_gold = {d.cls_name for d in filtered_gold_no_th}
        self.assertEqual(classes_gold, {"storage_gold", "collector_gold"})

        # Solo oscuro con TH
        filtered_dark_th = self.strategy.filter_detections_by_config(
            all_dets, target_resource="dark", include_town_hall=True
        )
        classes_dark = {d.cls_name for d in filtered_dark_th}
        self.assertEqual(classes_dark, {"storage_dark", "town_hall"})

        # Todos sin TH
        filtered_all_no_th = self.strategy.filter_detections_by_config(
            all_dets, target_resource="all", include_town_hall=False
        )
        self.assertEqual(len(filtered_all_no_th), 4)
        self.assertNotIn("town_hall", [d.cls_name for d in filtered_all_no_th])

    def test_fallback_when_zero_detections(self):
        """Verifica que con 0 detecciones YOLO active automáticamente el respaldo ciego sin fallar."""
        edge, scores = self.strategy.select_best_edge(detections=[])
        self.assertEqual(edge, self.strategy.default_edge)
        self.assertEqual(edge, "NO")
        self.assertTrue(all(s == 0.0 for s in scores.values()))

        # Ejecución completa con 0 detecciones
        army = self.strategy.army
        army.find_edrag_in_battle_bar = MagicMock(return_value=(407, 955))
        army.find_rage_spell_in_battle_bar = MagicMock(return_value=(1345, 960))
        army.find_all_heroes_in_battle_bar = MagicMock(return_value={})

        with unittest.mock.patch("vision.yolo_detector.get_detector") as mock_get_det:
            mock_detector = MagicMock()
            mock_detector.is_ready.return_value = True
            mock_detector.detect.return_value = []
            mock_get_det.return_value = mock_detector

            success = self.strategy.execute_attack()
            self.assertTrue(success)
            self.assertEqual(self.strategy.selected_edge, "NO")

    def test_fallback_when_yolo_fails_or_unready(self):
        """Verifica que si YOLO lanza excepción o no está listo, se aplique el respaldo ciego sin detener el ataque."""
        with unittest.mock.patch("vision.yolo_detector.get_detector") as mock_get_det:
            # Caso 1: Excepción al detectar
            mock_detector = MagicMock()
            mock_detector.is_ready.return_value = True
            mock_detector.detect.side_effect = RuntimeError("ONNX inference crash")
            mock_get_det.return_value = mock_detector

            edge, _ = self.strategy.select_best_edge(screen=self.dummy_screen)
            self.assertEqual(edge, "NO")

            # Caso 2: Detector no listo
            mock_detector.is_ready.return_value = False
            edge_not_ready, _ = self.strategy.select_best_edge(screen=self.dummy_screen)
            self.assertEqual(edge_not_ready, "NO")

            # Caso 3: execute_attack completo bajo fallo
            army = self.strategy.army
            army.find_edrag_in_battle_bar = MagicMock(return_value=(407, 955))
            army.find_rage_spell_in_battle_bar = MagicMock(return_value=(1345, 960))
            army.find_all_heroes_in_battle_bar = MagicMock(return_value={})

            success = self.strategy.execute_attack()
            self.assertTrue(success)
            self.assertEqual(self.strategy.selected_edge, "NO")

    def test_funnel_deployment_order_and_coordination(self):
        """Verifica compatibilidad cuando se desactiva use_horizontal_sweep (flujo funnel clásico)."""
        self.strategy.use_horizontal_sweep = False
        army = self.strategy.army
        army.find_edrag_in_battle_bar = MagicMock(return_value=(407, 955))
        army.find_haste_spell_in_battle_bar = MagicMock(return_value=None)
        army.find_rage_spell_in_battle_bar = MagicMock(return_value=(1345, 960))
        army.find_all_heroes_in_battle_bar = MagicMock(return_value={"champion": (725, 960)})

        # Concentrar objetivos en NE para que elija el borde NE
        dets_ne = [
            Detection("town_hall", 0.95, (1450, 180, 1530, 260), (1490, 220)),
            Detection("storage_gold", 0.90, (1500, 200, 1560, 260), (1530, 230)),
        ]

        action_log = []

        def record_tap(x, y, *args, **kwargs):
            action_log.append(("tap", (x, y)))

        def record_hold_tap(x, y, *args, **kwargs):
            action_log.append(("hold_tap", (x, y)))

        self.mock_device.tap.side_effect = record_tap
        self.mock_device.hold_tap.side_effect = record_hold_tap

        with unittest.mock.patch("vision.yolo_detector.get_detector") as mock_get_det, \
             unittest.mock.patch("time.sleep") as mock_sleep:
            mock_det = MagicMock()
            mock_det.is_ready.return_value = True
            mock_det.detect.return_value = dets_ne
            mock_get_det.return_value = mock_det

            success = self.strategy.execute_attack()
            self.assertTrue(success)
            self.assertEqual(self.strategy.selected_edge, "NE")

            # Verificar que time.sleep fue llamado con funnel_wait_sec (o su valor configurado)
            sleep_calls = [c[0][0] for c in mock_sleep.call_args_list]
            self.assertIn(self.strategy.funnel_wait_sec, sleep_calls)

            first_tap_edrag_idx = next(i for i, (act, pt) in enumerate(action_log) if pt == (407, 955))
            funnel_1_idx = first_tap_edrag_idx + 1
            funnel_2_idx = first_tap_edrag_idx + 2

            pt_f1 = action_log[funnel_1_idx][1]
            pt_f2 = action_log[funnel_2_idx][1]
            self.assertAlmostEqual(pt_f1[0], 1420, delta=15)
            self.assertAlmostEqual(pt_f1[1], 145, delta=15)
            self.assertAlmostEqual(pt_f2[0], 1760, delta=15)
            self.assertAlmostEqual(pt_f2[1], 360, delta=15)

            first_hold_tap_idx = next(i for i, (act, pt) in enumerate(action_log) if act == "hold_tap")
            self.assertGreater(first_hold_tap_idx, funnel_2_idx)

    def test_edge_points_and_hold_taps_maintain_minimum_separation_and_safe_bounds(self):
        """Verifica separación mínima cuando DeployZoneDetector colapsa puntos y en hold_tap consecutivos."""
        self.strategy.use_horizontal_sweep = False
        mock_dz = MagicMock()
        mock_dz.is_ready.return_value = True
        mock_dz.predict_mask.return_value = np.zeros((1080, 2400), dtype=np.uint8)
        mock_dz.has_valid_mask.return_value = True
        # Simular puntos iniciales no desplegables que colapsan al mismo punto cercano
        mock_dz.is_point_deployable.side_effect = lambda x, y, **kw: x >= 1100 and y >= 200
        mock_dz.find_closest_deployable_point.return_value = (1150, 240)

        with unittest.mock.patch("vision.deploy_zone_detector.get_deploy_zone_detector", return_value=mock_dz):
            pts = self.strategy.get_edge_deployment_points(edge="NO", screen=self.dummy_screen)

        c1, c2 = pts["corners"]
        m1, m2 = pts["center_drops"]
        corner_dist = float(np.hypot(c1[0] - c2[0], c1[1] - c2[1]))
        center_dist = float(np.hypot(m1[0] - m2[0], m1[1] - m2[1]))
        self.assertGreaterEqual(corner_dist, self.strategy.min_drop_separation_px - 1.0)
        self.assertGreaterEqual(center_dist, self.strategy.min_drop_separation_px - 1.0)

        army = self.strategy.army
        army.find_edrag_in_battle_bar = MagicMock(return_value=(407, 955))
        army.find_haste_spell_in_battle_bar = MagicMock(return_value=None)
        army.find_rage_spell_in_battle_bar = MagicMock(return_value=(1345, 960))
        army.find_all_heroes_in_battle_bar = MagicMock(return_value={})

        with unittest.mock.patch("vision.yolo_detector.get_detector") as mock_get_det, \
             unittest.mock.patch("vision.deploy_zone_detector.get_deploy_zone_detector", return_value=mock_dz):
            mock_det = MagicMock()
            mock_det.is_ready.return_value = True
            mock_det.detect.return_value = []
            mock_get_det.return_value = mock_det

            ok = self.strategy.execute_attack()
        self.assertTrue(ok)
        self.assertEqual(self.mock_device.hold_tap.call_count, 2)
        h1 = self.mock_device.hold_tap.call_args_list[0][0]
        h2 = self.mock_device.hold_tap.call_args_list[1][0]
        hold_dist = float(np.hypot(h1[0] - h2[0], h1[1] - h2[1]))
        self.assertGreaterEqual(hold_dist, self.strategy.min_drop_separation_px - 1.0)
        for hx, hy in (h1, h2):
            self.assertGreaterEqual(hx, 120)
            self.assertLessEqual(hx, 2280)
            self.assertGreaterEqual(hy, 140)
            self.assertLessEqual(hy, 845)

    def test_light_delay_jitter_bounds_without_long_waits(self):
        """Verifica que HumanBehavior.jitter_delay varía suavemente sin añadir esperas largas y preserva <=0.05s."""
        from humanizer.behavior import HumanBehavior

        self.assertEqual(HumanBehavior.jitter_delay(0.01, spread=0.15), 0.01)
        self.assertEqual(HumanBehavior.jitter_delay(0.0, spread=0.15), 0.0)

        samples = [HumanBehavior.jitter_delay(2.5, spread=0.12, max_delta=0.5) for _ in range(30)]
        for s in samples:
            self.assertGreaterEqual(s, 2.5 - 0.3001)
            self.assertLessEqual(s, 2.5 + 0.3001)
        self.assertGreater(len(set(round(s, 4) for s in samples)), 1)

    def test_horizontal_sweep_across_edge_without_funnel_wait_and_tap_fallback(self):
        """Barrido horizontal respeta HUD (y<=750), omite espera de funnel y soporta fallback sin stroke_points."""
        army = self.strategy.army
        army.find_edrag_in_battle_bar = MagicMock(return_value=(407, 955))
        army.find_haste_spell_in_battle_bar = MagicMock(return_value=(1480, 960))
        army.find_rage_spell_in_battle_bar = MagicMock(return_value=None)
        army.find_all_heroes_in_battle_bar = MagicMock(return_value={"warden": (1035, 960)})

        # Verificar en borde Sur/Sureste que ningún punto caiga sobre franja inferior central y > 750
        for edge_name in DIAMOND_EDGES:
            pts = self.strategy.get_edge_sweep_points(edge=edge_name)
            self.assertGreaterEqual(len(pts), 5)
            for idx, (px, py) in enumerate(pts):
                self.assertTrue(120 <= px <= 2280 and 140 <= py <= 750, f"Punto fuera de banda segura ({px},{py})")
                if idx > 0:
                    prev_x, prev_y = pts[idx - 1]
                    self.assertGreaterEqual(float(np.hypot(px - prev_x, py - prev_y)), self.strategy.min_drop_separation_px)

        # Ejecutar sin funnel_wait_sec
        self.strategy.funnel_wait_sec = 9.9
        with unittest.mock.patch("time.sleep") as mock_sleep:
            ok = self.strategy.execute_attack()
        self.assertTrue(ok)
        sleep_vals = [c[0][0] for c in mock_sleep.call_args_list if c[0]]
        self.assertFalse(any(abs(v - 9.9) <= 2.0 for v in sleep_vals), "El barrido horizontal no debe esperar funnel previo")

        # Fallback sin stroke_points: debe repartir toques a lo largo de toda la línea del barrido
        del self.mock_device.stroke_points
        self.mock_device.tap.reset_mock()
        ok_fb = self.strategy.execute_attack()
        self.assertTrue(ok_fb)
        map_taps = [
            (c[0][0], c[0][1]) for c in self.mock_device.tap.call_args_list
            if len(c[0]) >= 2 and c[0][1] <= 750
        ]
        # Mínimo 5 puntos de sweep + círculos de Haste + ancla héroe
        self.assertGreaterEqual(len(map_taps), 7)

    def test_staggered_haste_prefers_haste_advances_forward_without_overlapping(self):
        """Prioriza Haste sobre Rage, avanza progresivamente hacia objetivos vivos y mantiene >= min_haste_separation_px."""
        self.strategy.progressive_pan_enabled = False
        dets_no = [
            Detection("collector_gold", 0.9, (840, 260, 900, 320), (870, 290)),
            Detection("storage_gold", 0.9, (1000, 340, 1060, 400), (1030, 370)),
            Detection("town_hall", 0.95, (1180, 460, 1260, 540), (1220, 500)),
            Detection("storage_dark", 0.95, (1340, 520, 1400, 580), (1370, 550)),
        ]
        army = self.strategy.army
        army.find_edrag_in_battle_bar = MagicMock(return_value=(407, 955))
        army.find_haste_spell_in_battle_bar = MagicMock(return_value=(1480, 960))
        army.find_rage_spell_in_battle_bar = MagicMock(return_value=(1345, 960))
        army.find_all_heroes_in_battle_bar = MagicMock(return_value={})

        with unittest.mock.patch("vision.yolo_detector.get_detector") as mock_get_det:
            mock_det = MagicMock()
            mock_det.is_ready.return_value = True
            mock_det.detect.return_value = dets_no
            mock_get_det.return_value = mock_det

            ok = self.strategy.execute_attack()

        self.assertTrue(ok)
        tap_pts = [tuple(c[0][:2]) for c in self.mock_device.tap.call_args_list if len(c[0]) >= 2]
        self.assertIn((1480, 960), tap_pts, "Debe seleccionar ranura Haste prioritariamente")
        self.assertNotIn((1345, 960), tap_pts, "No debe seleccionar Rage cuando existe ranura Haste")

        # Verificar separación mínima entre todos los círculos lanzados en el mapa
        spell_map_taps = [p for p in tap_pts if p[1] <= 750 and p[0] <= 2280]
        self.assertGreaterEqual(len(spell_map_taps), 4)
        for i in range(len(spell_map_taps)):
            for j in range(i + 1, len(spell_map_taps)):
                dist = float(np.hypot(spell_map_taps[i][0] - spell_map_taps[j][0], spell_map_taps[i][1] - spell_map_taps[j][1]))
                self.assertGreaterEqual(dist, self.strategy.min_haste_separation_px - 1.0, f"Haste encimadas en {spell_map_taps[i]} y {spell_map_taps[j]}")

    def test_haste_waves_skip_cleaned_zones_on_live_redetection(self):
        """En oleadas posteriores, omite flancos ya limpiados y apunta únicamente a objetivos vivos restantes."""
        sweep = self.strategy.get_edge_sweep_points(edge="NO")
        # Simulamos que la oleada 1 ya cubrió (960, 290) en la izquierda
        used_history = [(960, 290), (1160, 240)]

        # Re-detección viva solo conserva almacén y TH vivos en el sector derecho/núcleo (izquierda limpia)
        live_dets_remaining = [
            Detection("storage_dark", 0.94, (1440, 480, 1500, 540), (1470, 510)),
            Detection("town_hall", 0.96, (1240, 500, 1320, 580), (1280, 540)),
        ]
        wave2 = self.strategy.plan_haste_wave_points(
            edge="NO",
            sweep_points=sweep,
            detections=live_dets_remaining,
            used_haste_history=used_history,
            wave_index=1,
            spell_count=3,
            require_live_targets=True,
        )
        self.assertGreaterEqual(len(wave2), 1)
        for hx, hy in wave2:
            # No debe lanzar en zona izquierda ya limpia (< 1080)
            self.assertGreater(hx, 1080, f"Haste cayó en zona izquierda ya limpia: {(hx, hy)}")
            for px, py in used_history:
                self.assertGreaterEqual(float(np.hypot(hx - px, hy - py)), self.strategy.min_haste_separation_px)

        # Si ya no quedan objetivos vivos en pantalla, debe devolver lista vacía sin gastar hechizos
        wave_empty = self.strategy.plan_haste_wave_points(
            edge="NO",
            sweep_points=sweep,
            detections=[],
            used_haste_history=used_history,
            wave_index=2,
            spell_count=2,
            require_live_targets=True,
        )
        self.assertEqual(wave_empty, [])

    def test_early_exit_on_target_destruction_or_stagnation_and_state_machine_handoff(self):
        """Detiene oleadas restantes cuando alcanza target_destruction_percent/estancamiento y ClashStateMachine cierra de inmediato."""
        from core.state_machine import ClashStateMachine, BotState

        army = self.strategy.army
        army.find_edrag_in_battle_bar = MagicMock(return_value=(407, 955))
        army.find_haste_spell_in_battle_bar = MagicMock(return_value=(1480, 960))
        army.find_rage_spell_in_battle_bar = MagicMock(return_value=None)
        army.find_all_heroes_in_battle_bar = MagicMock(return_value={"queen": (880, 960)})

        fake_reader = MagicMock()
        fake_reader.read_destruction_percentage.return_value = 74  # >= 70% objetivo cumplido antes de oleada 2
        self.strategy._damage_reader = fake_reader

        with unittest.mock.patch.dict(SETTINGS["attack"], {"event_spam_mode": False}):
            ok = self.strategy.execute_attack()
        self.assertTrue(ok)
        self.assertTrue(self.strategy._early_exit_triggered)
        self.assertTrue(self.strategy._allow_early_surrender)
        self.assertIn("74pct", self.strategy._early_exit_reason)

        # Solo debió seleccionar Haste para la oleada #1 (se cortaron las oleadas #2 y #3)
        haste_slot_taps = [c for c in self.mock_device.tap.call_args_list if tuple(c[0][:2]) == (1480, 960)]
        self.assertEqual(len(haste_slot_taps), 1)

        # Validar estancamiento directo en should_abort_attack
        self.strategy._last_damage_pct = 42
        self.strategy._last_damage_increase_ts = 0.0
        with unittest.mock.patch("attack.edrag_strategy.time.monotonic", return_value=10.0):
            fake_reader.read_destruction_percentage.return_value = 42
            stag_abort, stag_reason = self.strategy.should_abort_attack(self.dummy_screen, elapsed_sec=13.0)
        self.assertTrue(stag_abort)
        self.assertIn("stagnated_42pct", stag_reason)

        # Validar integración en ClashStateMachine WAITING_BATTLE_END (_tick)
        sm = ClashStateMachine.__new__(ClashStateMachine)
        sm.device = self.mock_device
        sm.vision = self.vision
        sm.edrag_deployer = self.strategy
        sm.active_army_type = "edrag_rush"
        sm.state = BotState.WAITING_BATTLE_END
        sm.ledger = MagicMock(attacks_completed=0)
        sm.finish_battle_sequence = MagicMock()

        with unittest.mock.patch("core.state_machine.save_debug_image_async"):
            sm._tick()
        sm.finish_battle_sequence.assert_called_once_with(allow_surrender=True)
        self.assertEqual(sm.state, BotState.COLLECTING_LOOT)

    def test_progressive_pan_follows_downward_front_and_re_evaluates_live_targets(self):
        """En oleadas posteriores, la cámara panea hacia abajo acotada, desplaza historial y re-evalúa objetivos sin cruzar y>750."""
        # Construir pantallas sintéticas texturizadas para medir _estimate_camera_view_shift real (-120px en Y)
        rng = np.random.default_rng(42)
        world_canvas = rng.integers(30, 220, size=(1600, 2400, 3), dtype=np.uint8)
        scr_start = world_canvas[0:1080, 0:2400].copy()
        scr_wave2 = world_canvas[140:1220, 0:2400].copy()  # Cámara bajó 140px (mundo subió dy=-140px)
        scr_wave3 = world_canvas[280:1360, 0:2400].copy()  # Cámara bajó otros 140px

        shift_measured = self.strategy._estimate_camera_view_shift(scr_start, scr_wave2, cam_dx_rel=0.0, cam_dy_rel=0.16)
        self.assertEqual(shift_measured, (0, -140))

        # Flujo completo desde NO avanzando hacia objetivos bajos (y=680) -> dispara paneo progresivo hacia abajo (sy1 > sy2)
        army = self.strategy.army
        army.find_edrag_in_battle_bar = MagicMock(return_value=(407, 955))
        army.find_haste_spell_in_battle_bar = MagicMock(return_value=(1480, 960))
        army.find_rage_spell_in_battle_bar = MagicMock(return_value=None)
        army.find_all_heroes_in_battle_bar = MagicMock(return_value={})

        dets_start = [
            Detection("storage_gold", 0.92, (880, 260, 940, 320), (910, 290)),
            Detection("collector_elixir", 0.90, (820, 220, 880, 280), (850, 250)),
            Detection("town_hall", 0.95, (1180, 620, 1260, 700), (1220, 660)),
        ]
        # Tras bajar cámara en oleada 2, el núcleo aparece claramente en zona media-baja y parte superior ya limpiada
        dets_wave2 = [
            Detection("town_hall", 0.95, (1180, 520, 1260, 600), (1220, 560)),
            Detection("storage_dark", 0.94, (1320, 580, 1380, 640), (1350, 610)),
        ]
        # En oleada 3, queda un objetivo aún más al sur reveló por el 2do paneo
        dets_wave3 = [
            Detection("storage_elixir", 0.93, (1380, 600, 1440, 660), (1410, 630)),
        ]

        # screenshot se llama en: start, pre2, wait2, post_pan2, pre3, wait3, post_pan3, final
        self.mock_device.screenshot.side_effect = [
            scr_start, scr_start, scr_start, scr_wave2,
            scr_wave2, scr_wave2, scr_wave3, scr_wave3,
        ]

        with unittest.mock.patch("vision.yolo_detector.get_detector") as mock_get_det:
            mock_det = MagicMock()
            mock_det.is_ready.return_value = True
            mock_det.detect.side_effect = [dets_start, dets_wave2, dets_wave3]
            mock_get_det.return_value = mock_det

            ok = self.strategy.execute_attack()

        self.assertTrue(ok)
        # Debió invocar YOLO inicialmente + tras cada paneo progresivo (3 detecciones)
        self.assertEqual(mock_det.detect.call_count, 3)

        # Verificar paneos progresivos posteriores al inicial (cam_dy > 0 => sy1 > sy2 dentro de [0.22..0.68])
        pan_calls = [c[0] for c in self.mock_device.pan_camera.call_args_list]
        self.assertGreaterEqual(len(pan_calls), 3)
        for sx1, sy1, sx2, sy2 in pan_calls[1:]:
            self.assertGreater(sy1, sy2, f"El paneo progresivo de seguimiento debe deslizar hacia arriba para bajar la cámara: {(sx1, sy1, sx2, sy2)}")
            self.assertTrue(0.22 <= sx1 <= 0.78 and 0.22 <= sx2 <= 0.78)
            self.assertTrue(0.22 <= sy1 <= 0.68 and 0.22 <= sy2 <= 0.68)

        # Todos los toques de Haste en el mapa deben permanecer dentro de límites seguros (y <= 750)
        map_taps = [tuple(c[0][:2]) for c in self.mock_device.tap.call_args_list if len(c[0]) >= 2 and c[0][1] < 850]
        self.assertGreaterEqual(len(map_taps), 4)
        for hx, hy in map_taps:
            self.assertTrue(120 <= hx <= 2280 and 140 <= hy <= 750, f"Hechizo fuera de límites seguros: {(hx, hy)}")

        # En espacio global tras ajustar por cada paneo, los círculos nunca se enciman
        world_pts = self.strategy._last_haste_world_points
        self.assertGreaterEqual(len(world_pts), 4)
        for i in range(len(world_pts)):
            for j in range(i + 1, len(world_pts)):
                w_dist = float(np.hypot(world_pts[i][0] - world_pts[j][0], world_pts[i][1] - world_pts[j][1]))
                self.assertGreaterEqual(w_dist, self.strategy.min_haste_separation_px - 1.0, f"Haste global encimado tras paneo: {world_pts[i]} y {world_pts[j]}")

        # El paneo acumulado jamás excede progressive_pan_max_total_rel (+ tolerancia numérica)
        cum_x, cum_y = self.strategy._cumulative_pan_rel
        self.assertLessEqual(abs(cum_x), self.strategy.progressive_pan_max_total_rel + 0.05)
        self.assertLessEqual(abs(cum_y), self.strategy.progressive_pan_max_total_rel + 0.05)

    def test_south_edge_selection_triggers_downward_initial_follow_pan(self):
        """Si YOLO elige un borde Sur (SO/SE), ajusta la cámara hacia abajo antes del barrido y respeta y<=750."""
        dets_se = [
            Detection("storage_elixir", 0.90, (1500, 680, 1560, 740), (1530, 710)),
            Detection("storage_gold", 0.89, (1600, 660, 1660, 720), (1630, 690)),
            Detection("town_hall", 0.94, (1450, 640, 1530, 720), (1490, 680)),
        ]
        army = self.strategy.army
        army.find_edrag_in_battle_bar = MagicMock(return_value=(407, 955))
        army.find_haste_spell_in_battle_bar = MagicMock(return_value=(1480, 960))
        army.find_rage_spell_in_battle_bar = MagicMock(return_value=None)
        army.find_all_heroes_in_battle_bar = MagicMock(return_value={})

        with unittest.mock.patch("vision.yolo_detector.get_detector") as mock_get_det:
            mock_det = MagicMock()
            mock_det.is_ready.return_value = True
            mock_det.detect.return_value = dets_se
            mock_get_det.return_value = mock_det

            ok = self.strategy.execute_attack()

        self.assertTrue(ok)
        self.assertEqual(self.strategy.selected_edge, "SE")
        pan_calls = [c[0] for c in self.mock_device.pan_camera.call_args_list]
        # Llamada 0: zoom Norte inicial (sy1 < sy2); Llamada 1: re-encuadre hacia abajo para revelar borde Sur (sy1 > sy2)
        self.assertGreaterEqual(len(pan_calls), 2)
        self.assertGreater(pan_calls[1][1], pan_calls[1][3], "Debe bajar la cámara cuando el borde seleccionado es Sur (SE/SO)")

        sweep_arg = self.mock_device.stroke_points.call_args[0][0]
        for sx, sy in sweep_arg:
            self.assertTrue(120 <= sx <= 2280 and 140 <= sy <= 750, f"Sweep Sur cayó en franja inferior vetada: {(sx, sy)}")

    def test_early_exit_low_loot_stalled_triggers_and_records_telemetry(self):
        """(a) Cierre anticipado si botín restante cae bajo umbrales y destrucción lleva estancada >= early_exit_stall_sec."""
        import tempfile
        from core.circuit_breaker import CircuitBreaker
        from core.state_machine import BotState, ClashStateMachine
        from core.telemetry import Telemetry

        fake_dmg = MagicMock()
        fake_dmg.read_destruction_percentage.return_value = 55
        self.strategy._damage_reader = fake_dmg

        fake_rr = MagicMock()
        fake_rr.read_enemy_loot.return_value = {
            "gold": 12_000,
            "elixir": 18_000,
            "dark_elixir": 120,
        }
        self.strategy._resource_reader = fake_rr
        self.strategy._last_damage_pct = 55
        self.strategy._last_damage_increase_ts = 10.0

        with unittest.mock.patch("attack.edrag_strategy.time.monotonic", return_value=15.0):
            abort, reason = self.strategy.should_abort_attack(self.dummy_screen, elapsed_sec=6.0)
        self.assertTrue(abort)
        self.assertEqual(reason, "low_loot_stalled")

        # Verificar integración en ClashStateMachine (WAITING_BATTLE_END -> COLLECTING_LOOT -> SQLite end_reason='low_loot_stalled')
        with tempfile.TemporaryDirectory() as tmpdir:
            tel = Telemetry(db_path=os.path.join(tmpdir, "tel.db"))
            cb = CircuitBreaker(threshold=3, fails_dir=os.path.join(tmpdir, "fails"), safe_pause_sec=0)
            sm = ClashStateMachine(self.mock_device, self.vision, telemetry=tel, circuit_breaker=cb)
            sm.active_army_type = "edrag_rush"
            sm.edrag_deployer = self.strategy
            sm.state = BotState.WAITING_BATTLE_END
            sm._attack_in_progress = True
            sm._attack_start_mono = 0.0
            sm.damage_reader = fake_dmg
            sm.reader = fake_rr
            sm.finish_battle_sequence = MagicMock()

            t_clock = [0.0]
            def fake_mono():
                val = t_clock[0]
                t_clock[0] += 2.5
                return val

            with unittest.mock.patch("core.state_machine.save_debug_image_async"), \
                 unittest.mock.patch("core.state_machine.time.sleep", return_value=None), \
                 unittest.mock.patch("core.state_machine.time.monotonic", side_effect=fake_mono):
                sm._tick()

            sm.finish_battle_sequence.assert_called_once_with(allow_surrender=True)
            self.assertEqual(sm._attack_end_reason, "low_loot_stalled")
            sm._record_attack_telemetry(loot_gain={"gold": 500_000, "elixir": 500_000, "dark_elixir": 5_000})
            attacks = tel.get_attacks()
            self.assertEqual(len(attacks), 1)
            self.assertEqual(attacks[0]["end_reason"], "low_loot_stalled")

    def test_no_early_exit_when_loot_high_or_ocr_none_despite_stall(self):
        """(b) NO cierra anticipadamente si aún queda botín alto o si OCR devuelve None aunque se estanque brevemente."""
        fake_dmg = MagicMock()
        fake_dmg.read_destruction_percentage.return_value = 48
        self.strategy._damage_reader = fake_dmg

        fake_rr = MagicMock()
        self.strategy._resource_reader = fake_rr
        self.strategy._last_damage_pct = 48
        self.strategy._last_damage_increase_ts = 10.0

        # Caso 1: Botín alto todavía disponible, estancamiento breve (4.5s < min_combat_sec 12s)
        fake_rr.read_enemy_loot.return_value = {
            "gold": 350_000,
            "elixir": 420_000,
            "dark_elixir": 3_200,
        }
        with unittest.mock.patch("attack.edrag_strategy.time.monotonic", return_value=14.5):
            abort_high, reason_high = self.strategy.should_abort_attack(self.dummy_screen, elapsed_sec=7.0)
        self.assertFalse(abort_high)
        self.assertEqual(reason_high, "")

        # Caso 2: OCR devuelve None (frame sucio) -> botín desconocido, NO dispara low_loot_stalled
        fake_rr.read_enemy_loot.return_value = {
            "gold": None,
            "elixir": 10_000,
            "dark_elixir": 0,
        }
        with unittest.mock.patch("attack.edrag_strategy.time.monotonic", return_value=14.5):
            abort_none, reason_none = self.strategy.should_abort_attack(self.dummy_screen, elapsed_sec=7.0)
        self.assertFalse(abort_none)
        self.assertEqual(reason_none, "")

    def test_event_spam_mode_config_template_and_routing(self):
        """Verifica que event_spam_mode=False conserva sneaky_farming y True reutiliza EDrag con template de evento."""
        event_tpl = SETTINGS.get("attack", {}).get(
            "event_troop_template", "templates/events/christmas/yeti_nevado.png"
        )
        self.assertTrue(os.path.exists(event_tpl), f"Falta template de evento: {event_tpl}")
        loaded = self.vision._load_template(event_tpl)
        self.assertIsNotNone(loaded, "Vision debe poder cargar y cachear el template de evento")

        army = ArmyChecker(self.vision)
        # Por defecto (event_spam_mode=False) no altera sneaky_farming
        with unittest.mock.patch.dict(SETTINGS["attack"], {"attack_strategy": "sneaky_farming", "event_spam_mode": False}):
            self.assertEqual(army.detect_active_army_type(self.dummy_screen), "sneaky_farming")

        # Con event_spam_mode=True enruta a edrag_rush tanto desde sneaky_farming como desde edrag_rush
        for base_strategy in ("sneaky_farming", "edrag_rush"):
            with unittest.mock.patch.dict(SETTINGS["attack"], {"attack_strategy": base_strategy, "event_spam_mode": True}):
                self.assertEqual(army.detect_active_army_type(self.dummy_screen), "edrag_rush")

    def test_event_spam_mode_execute_attack_uses_event_troop_slot(self):
        """Verifica que EDragStrategy.execute_attack usa find_event_troop_in_battle_bar cuando event_spam_mode=True."""
        army = self.strategy.army
        army.find_event_troop_in_battle_bar = MagicMock(return_value=(515, 955))
        army.find_edrag_in_battle_bar = MagicMock(return_value=None)
        army.find_haste_spell_in_battle_bar = MagicMock(return_value=(1480, 960))
        army.find_rage_spell_in_battle_bar = MagicMock(return_value=None)
        army.find_all_heroes_in_battle_bar = MagicMock(return_value={"king": (725, 960)})

        custom_tpl = "templates/events/christmas/yeti_nevado.png"
        for base_strategy in ("sneaky_farming", "edrag_rush"):
            self.mock_device.reset_mock()
            army.find_event_troop_in_battle_bar.reset_mock()
            with unittest.mock.patch.dict(
                SETTINGS["attack"],
                {"attack_strategy": base_strategy, "event_spam_mode": True, "event_troop_template": custom_tpl},
            ):
                success = self.strategy.execute_attack()

            self.assertTrue(success)
            army.find_event_troop_in_battle_bar.assert_called_once_with(self.dummy_screen, template_path=custom_tpl)
            tap_points = [(c[0][0], c[0][1]) for c in self.mock_device.tap.call_args_list if len(c[0]) >= 2]
            self.assertIn((515, 955), tap_points)
            self.assertNotIn((407, 955), tap_points)
            self.mock_device.stroke_points.assert_called_once()

        # Si aparecen tanto Super Yetis como E-Drags en la barra, despliega ambos
        self.mock_device.reset_mock()
        army.find_edrag_in_battle_bar = MagicMock(return_value=(407, 955))
        with unittest.mock.patch.dict(
            SETTINGS["attack"],
            {"attack_strategy": "edrag_rush", "event_spam_mode": True, "event_troop_template": custom_tpl},
        ):
            success_both = self.strategy.execute_attack()
        self.assertTrue(success_both)
        tap_points_both = [(c[0][0], c[0][1]) for c in self.mock_device.tap.call_args_list if len(c[0]) >= 2]
        self.assertIn((515, 955), tap_points_both)
        self.assertIn((407, 955), tap_points_both)
        self.assertEqual(self.mock_device.stroke_points.call_count, 2)

    def test_event_spam_mode_exits_on_two_consecutive_20pct_loot_readings_ignoring_destruction(self):
        """En event_spam_mode=True ignora % de destrucción y cierra tras 2 lecturas <= 20% del botín inicial."""
        import tempfile
        from core.state_machine import ClashStateMachine, BotState
        from core.telemetry import Telemetry
        from core.circuit_breaker import CircuitBreaker

        with tempfile.TemporaryDirectory() as tmpdir:
            tel = Telemetry(db_path=os.path.join(tmpdir, "tel.db"))
            cb = CircuitBreaker(threshold=3, fails_dir=os.path.join(tmpdir, "fails"), safe_pause_sec=0)
            sm = ClashStateMachine(
                self.mock_device,
                self.vision,
                telemetry=tel,
                circuit_breaker=cb,
                human_breaks={"enabled": False},
            )
            sm.active_army_type = "edrag_rush"
            sm.edrag_deployer = self.strategy
            sm.edrag_deployer._early_exit_triggered = False
            sm.edrag_deployer._combat_deploy_start_ts = 100.0
            sm._attack_in_progress = True
            sm._attack_start_mono = 100.0
            sm._attack_strategy = "edrag_rush"
            sm._attack_offered_loot = {"gold": 1_000_000, "elixir": 1_000_000, "dark_elixir": 10_000}
            sm.state = BotState.WAITING_BATTLE_END

            sm.vision.find_any = MagicMock(return_value=None)
            # Destrucción alta (85% >= 70%) NO debe cerrar en event_spam_mode
            sm.damage_reader.read_destruction_percentage = MagicMock(return_value=85)
            # Lectura 1: 500k+500k (50%), Lectura 2: 200k+200k (20% -> streak=1), Lectura 3: 180k+180k (18% -> streak=2 -> cierra)
            sm.reader.read_enemy_loot = MagicMock(side_effect=[
                {"gold": 500_000, "elixir": 500_000, "dark_elixir": 5_000},
                {"gold": 200_000, "elixir": 200_000, "dark_elixir": 2_000},
                {"gold": 180_000, "elixir": 180_000, "dark_elixir": 1_500},
            ])
            sm.finish_battle_sequence = MagicMock()

            with unittest.mock.patch.dict(
                SETTINGS["attack"],
                {"event_spam_mode": True, "event_spam_max_remaining_loot_pct": 0.20},
            ), unittest.mock.patch("core.state_machine.time.sleep", return_value=None), \
               unittest.mock.patch("core.state_machine.time.monotonic", return_value=101.0):
                sm._tick()

            self.assertEqual(sm.state, BotState.COLLECTING_LOOT)
            self.assertEqual(sm._attack_end_reason, "event_loot_threshold")
            self.assertEqual(sm.reader.read_enemy_loot.call_count, 3)
            sm.finish_battle_sequence.assert_called_once_with(allow_surrender=True)


if __name__ == "__main__":
    unittest.main()
