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
        """Verifica que execute_attack corre sin excepciones y envía las secuencias de taps correctas."""
        army = self.strategy.army
        army.find_edrag_in_battle_bar = MagicMock(return_value=(407, 955))
        army.find_rage_spell_in_battle_bar = MagicMock(return_value=(1345, 960))
        army.find_all_heroes_in_battle_bar = MagicMock(return_value={
            "champion": (725, 960),
            "minion_prince": (880, 960),
            "warden": (1035, 960),
            "duke_dragon": (1190, 960),
        })

        self.strategy.rage_core_delay_sec = 0.05
        self.strategy.hero_ability_delay_sec = 0.05

        success = self.strategy.execute_attack()
        self.assertTrue(success)
        # Debe llamar zoom_half (modo half por defecto) y pan_camera hacia el norte
        self.mock_device.zoom_half.assert_called_once()
        self.mock_device.pan_camera.assert_called_once()
        # Debe ejecutar exactamente 2 taps sostenidos separados para los dragones
        self.assertEqual(self.mock_device.hold_tap.call_count, 2)
        # Debe desplegar los 4 héroes uno a uno en el mismo punto ancla de los primeros dragones
        nw_drops, _ = self.strategy.compute_north_triangle_drops(self.dummy_screen)
        anchor_pt = nw_drops[1]
        anchor_calls = [call for call in self.mock_device.tap.call_args_list if call[0] == anchor_pt or (len(call[0]) >= 2 and (call[0][0], call[0][1]) == anchor_pt)]
        self.assertEqual(len(anchor_calls), 4)

    def test_execute_attack_custom_heroes_only_champion_and_prince(self):
        """Verifica que si el usuario solo lleva Royal Champion y Minion Prince, se despliegan exactamente ellos dos sin toques fantasma."""
        self.mock_device.tap.reset_mock()
        army = self.strategy.army
        army.find_edrag_in_battle_bar = MagicMock(return_value=(407, 955))
        army.find_rage_spell_in_battle_bar = MagicMock(return_value=(1345, 960))
        army.find_all_heroes_in_battle_bar = MagicMock(return_value={
            "champion": (725, 960),
            "minion_prince": (880, 960),
        })

        self.strategy.rage_core_delay_sec = 0.01
        self.strategy.hero_ability_delay_sec = 0.01

        success = self.strategy.execute_attack()
        self.assertTrue(success)

        nw_drops, _ = self.strategy.compute_north_triangle_drops(self.dummy_screen)
        anchor_pt = nw_drops[1]
        anchor_calls = [call for call in self.mock_device.tap.call_args_list if call[0] == anchor_pt or (len(call[0]) >= 2 and (call[0][0], call[0][1]) == anchor_pt)]
        # Exactamente 2 héroes soltados en el ancla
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
        """Verifica los valores por defecto del funnel y del borde fijo."""
        fresh = EDragStrategy(self.mock_device, self.vision)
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
        """Verifica que el despliegue del funnel ocurra primero en los extremos y antes de la línea principal."""
        army = self.strategy.army
        army.find_edrag_in_battle_bar = MagicMock(return_value=(407, 955))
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

            # Verificar orden de acciones:
            # 1. Tap edrag slot (407, 955)
            # 2. Funnel corner 1 en NE ~ (1420, 145)
            # 3. Funnel corner 2 en NE ~ (1760, 360)
            # 4. Opening rage
            # 5. Main push con hold_tap en centro 1 y centro 2
            # 6. Hero tap en hero_anchor
            # Encontrar el índice de las acciones clave
            first_tap_edrag_idx = next(i for i, (act, pt) in enumerate(action_log) if pt == (407, 955))
            funnel_1_idx = first_tap_edrag_idx + 1
            funnel_2_idx = first_tap_edrag_idx + 2

            # Los dos taps siguientes deben ser en las esquinas de NE
            pt_f1 = action_log[funnel_1_idx][1]
            pt_f2 = action_log[funnel_2_idx][1]
            # Cercanos a (1420, 145) y (1760, 360) con margen por jitter
            self.assertAlmostEqual(pt_f1[0], 1420, delta=15)
            self.assertAlmostEqual(pt_f1[1], 145, delta=15)
            self.assertAlmostEqual(pt_f2[0], 1760, delta=15)
            self.assertAlmostEqual(pt_f2[1], 360, delta=15)

            # Las llamadas de hold_tap (empuje central) deben ocurrir DESPUÉS del funnel
            first_hold_tap_idx = next(i for i, (act, pt) in enumerate(action_log) if act == "hold_tap")
            self.assertGreater(first_hold_tap_idx, funnel_2_idx)

    def test_edge_points_and_hold_taps_maintain_minimum_separation_and_safe_bounds(self):
        """Verifica separación mínima cuando DeployZoneDetector colapsa puntos y en hold_tap consecutivos."""
        mock_dz = MagicMock()
        mock_dz.is_ready.return_value = True
        mock_dz.predict_mask.return_value = np.zeros((1080, 2400), dtype=np.uint8)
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

        # Ejecutar ataque y verificar que los 2 hold_tap tienen separación mínima y están en zona segura
        army = self.strategy.army
        army.find_edrag_in_battle_bar = MagicMock(return_value=(407, 955))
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


if __name__ == "__main__":
    unittest.main()
