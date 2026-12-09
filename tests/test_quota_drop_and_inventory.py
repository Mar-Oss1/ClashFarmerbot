"""
tests/test_quota_drop_and_inventory.py
Batería de pruebas automatizadas para:
1. Control estricto de inventario de batalla (96 Duendes, 8 SWB, 4 Saltos, 3 Aceleraciones).
2. Detección zonal del rombo canónico y eliminación de falsos 'fuera de margen' en vistas paneadas (5 iteraciones por zona).
3. Distancia de drop cercana (15-25px del perímetro legal exterior).
4. Paneo inteligente condicional con estabilización a 1.3s y retorno a 0.85s.
"""
import unittest
from unittest.mock import MagicMock, patch, call
import cv2
import numpy as np
import random
import time

from vision.yolo_detector import Detection
from attack.deployment_strategy import (
    DeploymentStrategy,
    detect_village_boundary,
    compute_canonical_diamond_drop,
    CANONICAL_CENTER,
    CANONICAL_RX_GRASS,
    CANONICAL_RY_GRASS,
    CANONICAL_RX_BUILDABLE,
    CANONICAL_RY_BUILDABLE,
)


class TestTroopInventoryLimits(unittest.TestCase):
    def setUp(self):
        self.mock_dev = MagicMock()
        self.mock_dev.width = 2400
        self.mock_dev.height = 1080
        self.mock_dev.screenshot.return_value = np.zeros((1080, 2400, 3), dtype=np.uint8)

        self.mock_vis = MagicMock()
        self.mock_army = MagicMock()
        self.mock_army.find_super_wall_breaker_in_battle_bar.return_value = (580, 960)
        self.mock_army.find_goblins_in_battle_bar.return_value = (420, 960)
        self.mock_army.find_jump_spell_in_battle_bar.return_value = (1530, 960)
        self.mock_army.find_haste_spell_in_battle_bar.return_value = (1660, 960)

        self.strat = DeploymentStrategy(self.mock_dev, self.mock_vis, self.mock_army)

    def test_initial_inventory(self):
        """Verifica que el inventario se inicializa con los valores exactos."""
        self.assertEqual(self.strat._troop_inventory["goblins"], 96)
        self.assertEqual(self.strat._troop_inventory["swb"], 8)
        self.assertEqual(self.strat._troop_inventory["jump"], 4)
        self.assertEqual(self.strat._troop_inventory["haste"], 3)

    def test_swb_inventory_cap(self):
        """Verifica que nunca se lancen más de 8 SWB aunque se soliciten múltiples brechas."""
        self.strat._troop_inventory["swb"] = 8
        self.strat._ensure_super_wall_breaker_selected = MagicMock(return_value=True)

        # Generar 6 edificios que requerirían 2 SWB cada uno (12 en total)
        targets = [
            Detection(cls_name="storage_gold", confidence=0.9, bbox_xyxy=(500 + i * 200, 500, 550 + i * 200, 550), center=(525 + i * 200, 525))
            for i in range(6)
        ]
        deployed_log = []

        with patch("attack.deployment_strategy.SETTINGS", {"attack": {"use_super_wall_breakers": True, "wb_per_breach": 2, "swb_max_breaches": 4, "use_heroes": False, "haste_per_breach": 0, "verify_red_zone_bounce": False}}), \
             patch.object(self.strat, "_ensure_super_wall_breaker_selected", return_value=True), \
             patch.object(self.strat, "_ensure_goblins_selected", return_value=True), \
             patch.object(self.strat, "_ensure_spell_selected", return_value=False), \
             patch.object(self.strat, "_deploy_heroes_spearhead"):
            self.strat._execute_single_zone_quota_deploy(
                zone_name="CENTRO",
                deployed_drops_log=deployed_log,
                skip_spells=True,
                precomputed_screen=np.zeros((1080, 2400, 3), dtype=np.uint8),
                precomputed_detections=targets,
            )

        # La cuota de SWB debe haber quedado en 0 exactamente al usar las 4 brechas (8 SWB)
        self.assertEqual(self.strat._troop_inventory["swb"], 0)

        # Simular agotamiento forzado a 0 y verificar que no se intenta desplegar más
        self.strat._troop_inventory["swb"] = 0
        with patch.object(self.strat, "_ensure_super_wall_breaker_selected") as mock_swb_sel:
            self.strat._execute_single_zone_quota_deploy(
                zone_name="CENTRO",
                deployed_drops_log=[],
                skip_spells=True,
                precomputed_screen=np.zeros((1080, 2400, 3), dtype=np.uint8),
                precomputed_detections=targets,
            )
            mock_swb_sel.assert_not_called()

    def test_all_4_jumps_deployed(self):
        """Verifica que se generen y desplieguen los 4 Hechizos de Salto."""
        targets = [
            Detection(cls_name="storage_dark", confidence=0.9, bbox_xyxy=(1200, 500, 1250, 550), center=(1225, 525)),
            Detection(cls_name="storage_gold", confidence=0.9, bbox_xyxy=(900, 300, 950, 350), center=(925, 325)),
            Detection(cls_name="storage_elixir", confidence=0.9, bbox_xyxy=(1500, 300, 1550, 350), center=(1525, 325)),
            Detection(cls_name="town_hall", confidence=0.9, bbox_xyxy=(1200, 700, 1250, 750), center=(1225, 725)),
        ]
        with patch.object(self.strat, "_ensure_spell_selected", return_value=True), \
             patch.object(self.strat, "_ensure_goblins_selected", return_value=True), \
             patch("attack.deployment_strategy.SETTINGS", {"attack": {"use_spells": True, "use_yolo": True, "max_jumps": 4, "min_jump_score": 1.0}}):
            deployed = self.strat._deploy_strategic_spells_centered(
                screen=np.zeros((1080, 2400, 3), dtype=np.uint8),
                precomputed_detections=targets
            )
            self.assertEqual(len(deployed), 4, "Debe desplegar exactamente los 4 Hechizos de Salto")
            self.assertEqual(self.strat._troop_inventory["jump"], 0, "Inventario de saltos debe quedar en 0")

    def test_haste_inventory_cap(self):
        """Verifica que nunca se lancen más de 3 Hechizos de Aceleración."""
        self.strat._troop_inventory["haste"] = 3
        # Forzar que _ensure_spell_selected retorne True
        with patch.object(self.strat, "_ensure_spell_selected", return_value=True), \
             patch.object(self.strat, "_ensure_goblins_selected", return_value=True), \
             patch.object(self.strat, "_ensure_super_wall_breaker_selected", return_value=False):
            targets = [
                Detection(cls_name="storage_gold", confidence=0.9, bbox_xyxy=(500, 500, 550, 550), center=(525, 525)),
                Detection(cls_name="storage_elixir", confidence=0.9, bbox_xyxy=(700, 500, 750, 550), center=(725, 525)),
                Detection(cls_name="storage_dark", confidence=0.9, bbox_xyxy=(900, 500, 950, 550), center=(925, 525)),
            ]
            self.strat._execute_single_zone_quota_deploy(
                zone_name="CENTRO",
                deployed_drops_log=[],
                skip_spells=True,
                precomputed_screen=np.zeros((1080, 2400, 3), dtype=np.uint8),
                precomputed_detections=targets,
            )

        # Se deben haber gastado exactamente 2 hastes (hasta 2 almacenes en esta vista)
        self.assertEqual(self.strat._troop_inventory["haste"], 1)

        # Simular que solo queda 1 y se piden 2 (nuevo ataque sin hechizos previos registrados)
        self.strat._cast_spells_log.clear()
        with patch.object(self.strat, "_ensure_spell_selected", return_value=True), \
             patch.object(self.strat, "_ensure_goblins_selected", return_value=True), \
             patch.object(self.strat, "_ensure_super_wall_breaker_selected", return_value=False):
            self.strat._execute_single_zone_quota_deploy(
                zone_name="CENTRO",
                deployed_drops_log=[],
                skip_spells=True,
                precomputed_screen=np.zeros((1080, 2400, 3), dtype=np.uint8),
                precomputed_detections=targets,
            )
        self.assertEqual(self.strat._troop_inventory["haste"], 0)

        # Con 0 restantes, no debe llamar a _ensure_spell_selected("haste")
        with patch.object(self.strat, "_ensure_spell_selected") as mock_spell_sel, \
             patch.object(self.strat, "_ensure_goblins_selected", return_value=True), \
             patch.object(self.strat, "_ensure_super_wall_breaker_selected", return_value=False):
            self.strat._execute_single_zone_quota_deploy(
                zone_name="CENTRO",
                deployed_drops_log=[],
                skip_spells=True,
                precomputed_screen=np.zeros((1080, 2400, 3), dtype=np.uint8),
                precomputed_detections=targets,
            )
            for c in mock_spell_sel.call_args_list:
                self.assertNotEqual(c[0][0], "haste")

    def test_goblin_inventory_cap(self):
        """Verifica que el despliegue de duendes se detiene exactamente al llegar a 0 de los 96."""
        self.strat._troop_inventory["goblins"] = 10
        # Generar 3 almacenes (cuota 6 cada uno -> requerirían 18 duendes)
        targets = [
            Detection(cls_name="storage_gold", confidence=0.9, bbox_xyxy=(500, 500, 550, 550), center=(525, 525)),
            Detection(cls_name="storage_elixir", confidence=0.9, bbox_xyxy=(700, 500, 750, 550), center=(725, 525)),
            Detection(cls_name="storage_dark", confidence=0.9, bbox_xyxy=(900, 500, 950, 550), center=(925, 525)),
        ]
        with patch.object(self.strat, "_ensure_goblins_selected", return_value=True), \
             patch.object(self.strat, "_ensure_super_wall_breaker_selected", return_value=False), \
             patch.object(self.strat, "_ensure_spell_selected", return_value=False):
            deployed_count, unreached = self.strat._execute_single_zone_quota_deploy(
                zone_name="CENTRO",
                deployed_drops_log=[],
                skip_spells=True,
                precomputed_screen=np.zeros((1080, 2400, 3), dtype=np.uint8),
                precomputed_detections=targets,
            )

        # Debe desplegar exactamente 10 duendes y el inventario quedar en 0
        self.assertEqual(deployed_count, 10)
        self.assertEqual(self.strat._troop_inventory["goblins"], 0)

    def test_deploy_uses_live_goblin_count_from_battle_slots(self):
        """Si scan_battle_bar detectó goblin_count=85, _deploy_by_structure_quotas usa 85 y no 96."""
        from vision.army_checker import BattleBarSlots

        self.strat._battle_slots = BattleBarSlots(goblin=(370, 955), goblin_count=85)
        with patch.object(self.strat, "_execute_single_zone_quota_deploy", return_value=(10, [])) as mock_exec, \
             patch("attack.deployment_strategy.SETTINGS", {"attack": {"enable_camera_pan": False}}):
            self.strat._deploy_by_structure_quotas(
                detections=[],
                screen_centered=np.zeros((1080, 2400, 3), dtype=np.uint8),
            )

        self.assertEqual(self.strat._troop_inventory["goblins"], 85)
        mock_exec.assert_called_once()


class TestZonalBoundaryAndDropLegality(unittest.TestCase):
    """
    Simulación de 5 iteraciones por cada zona (Centro, Norte, Sur, Este, Oeste).
    Verifica que en ninguna zona los objetivos legales son descartados como 'fuera de margen',
    y que los drops caen dentro de la franja segura 138 <= y <= 845 y fuera de la zona roja.
    """
    def setUp(self):
        self.mock_dev = MagicMock()
        self.mock_dev.width = 2400
        self.mock_dev.height = 1080
        self.mock_dev.screenshot.return_value = np.zeros((1080, 2400, 3), dtype=np.uint8)
        self.strat = DeploymentStrategy(self.mock_dev, MagicMock(), MagicMock())
        self.screen_dummy = np.zeros((1080, 2400, 3), dtype=np.uint8)

    def test_5_iterations_centro(self):
        """5 iteraciones en Zona Central: todos los drops deben ser 100% legales y fuera de zona roja."""
        red, green = detect_village_boundary(self.screen_dummy, mode="canonical_diamond", zone_name="CENTRO")
        self.assertIsNotNone(red)
        self.assertIsNotNone(green)

        for iteration in range(5):
            # Probar diferentes ubicaciones de edificios interiores y periféricos
            test_x = random.randint(900, 1500)
            test_y = random.randint(350, 650)
            drop_x, drop_y = self.strat._get_drop_point_on_contour(
                (test_x, test_y), green, red_contour=red, zone_name="CENTRO"
            )

            # 1. Dentro de los límites seguros de pantalla
            self.assertGreaterEqual(drop_y, self.strat._SAFE_Y_MIN, f"[CENTRO #{iteration}] Drop Y debe ser >= safe_y_min")
            self.assertLessEqual(drop_y, self.strat._SAFE_Y_MAX, f"[CENTRO #{iteration}] Drop Y debe ser <= safe_y_max")
            self.assertGreaterEqual(drop_x, self.strat._SAFE_X_MIN, f"[CENTRO #{iteration}] Drop X debe ser >= safe_x_min")
            self.assertLessEqual(drop_x, self.strat._SAFE_X_MAX, f"[CENTRO #{iteration}] Drop X debe ser <= safe_x_max")

            # 2. Fuera de la zona roja construible
            dist_red = cv2.pointPolygonTest(red, (float(drop_x), float(drop_y)), True)
            self.assertLessEqual(dist_red, 0.0, f"[CENTRO #{iteration}] Drop ({drop_x}, {drop_y}) no debe caer dentro del rombo rojo")

    def test_5_iterations_norte(self):
        """5 iteraciones en Flanco Norte: el rombo se desplaza a Y=1.25*H y los drops son legales."""
        red, green = detect_village_boundary(self.screen_dummy, mode="canonical_diamond", zone_name="NORTE")
        self.assertIsNotNone(red)
        # El centro debe estar en (1200, 1350)
        center_red_y = np.mean(red[:, 0, 1])
        self.assertAlmostEqual(center_red_y, 1080 * 1.25, delta=10)

        for iteration in range(5):
            test_x = random.randint(900, 1500)
            test_y = random.randint(200, 450)
            drop_x, drop_y = self.strat._get_drop_point_on_contour(
                (test_x, test_y), green, red_contour=red, zone_name="NORTE"
            )

            self.assertGreaterEqual(drop_y, self.strat._SAFE_Y_MIN, f"[NORTE #{iteration}] Drop Y >= safe_y_min")
            self.assertLessEqual(drop_y, self.strat._SAFE_Y_MAX, f"[NORTE #{iteration}] Drop Y <= safe_y_max")
            dist_red = cv2.pointPolygonTest(red, (float(drop_x), float(drop_y)), True)
            self.assertLessEqual(dist_red, 0.0, f"[NORTE #{iteration}] Drop ({drop_x}, {drop_y}) no debe ser inside_red")

    def test_5_iterations_sur(self):
        """5 iteraciones en Flanco Sur: el rombo se desplaza a Y=-0.25*H y los drops son legales."""
        red, green = detect_village_boundary(self.screen_dummy, mode="canonical_diamond", zone_name="SUR")
        self.assertIsNotNone(red)
        center_red_y = np.mean(red[:, 0, 1])
        self.assertAlmostEqual(center_red_y, -1080 * 0.25, delta=10)

        for iteration in range(5):
            test_x = random.randint(900, 1500)
            test_y = random.randint(550, 800)
            drop_x, drop_y = self.strat._get_drop_point_on_contour(
                (test_x, test_y), green, red_contour=red, zone_name="SUR"
            )

            self.assertGreaterEqual(drop_y, self.strat._SAFE_Y_MIN, f"[SUR #{iteration}] Drop Y >= safe_y_min")
            self.assertLessEqual(drop_y, self.strat._SAFE_Y_MAX, f"[SUR #{iteration}] Drop Y <= safe_y_max")
            dist_red = cv2.pointPolygonTest(red, (float(drop_x), float(drop_y)), True)
            self.assertLessEqual(dist_red, 0.0, f"[SUR #{iteration}] Drop ({drop_x}, {drop_y}) no debe ser inside_red")

    def test_5_iterations_este(self):
        """5 iteraciones en Flanco Este: el rombo se desplaza a X=-0.25*W y los drops son legales."""
        red, green = detect_village_boundary(self.screen_dummy, mode="canonical_diamond", zone_name="ESTE")
        self.assertIsNotNone(red)
        center_red_x = np.mean(red[:, 0, 0])
        self.assertAlmostEqual(center_red_x, -2400 * 0.25, delta=10)

        for iteration in range(5):
            test_x = random.randint(1400, 2000)
            test_y = random.randint(300, 700)
            drop_x, drop_y = self.strat._get_drop_point_on_contour(
                (test_x, test_y), green, red_contour=red, zone_name="ESTE"
            )

            self.assertGreaterEqual(drop_y, self.strat._SAFE_Y_MIN, f"[ESTE #{iteration}] Drop Y >= safe_y_min")
            self.assertLessEqual(drop_y, self.strat._SAFE_Y_MAX, f"[ESTE #{iteration}] Drop Y <= safe_y_max")
            dist_red = cv2.pointPolygonTest(red, (float(drop_x), float(drop_y)), True)
            self.assertLessEqual(dist_red, 0.0, f"[ESTE #{iteration}] Drop ({drop_x}, {drop_y}) no debe ser inside_red")

    def test_5_iterations_oeste(self):
        """5 iteraciones en Flanco Oeste: el rombo se desplaza a X=1.25*W y los drops son legales."""
        red, green = detect_village_boundary(self.screen_dummy, mode="canonical_diamond", zone_name="OESTE")
        self.assertIsNotNone(red)
        center_red_x = np.mean(red[:, 0, 0])
        self.assertAlmostEqual(center_red_x, 2400 * 1.25, delta=10)

        for iteration in range(5):
            test_x = random.randint(400, 1000)
            test_y = random.randint(300, 700)
            drop_x, drop_y = self.strat._get_drop_point_on_contour(
                (test_x, test_y), green, red_contour=red, zone_name="OESTE"
            )

            self.assertGreaterEqual(drop_y, self.strat._SAFE_Y_MIN, f"[OESTE #{iteration}] Drop Y >= safe_y_min")
            self.assertLessEqual(drop_y, self.strat._SAFE_Y_MAX, f"[OESTE #{iteration}] Drop Y <= safe_y_max")
            dist_red = cv2.pointPolygonTest(red, (float(drop_x), float(drop_y)), True)
            self.assertLessEqual(dist_red, 0.0, f"[OESTE #{iteration}] Drop ({drop_x}, {drop_y}) no debe ser inside_red")


class TestSmartConditionalPanning(unittest.TestCase):
    def setUp(self):
        self.mock_dev = MagicMock()
        self.mock_dev.width = 2400
        self.mock_dev.height = 1080
        self.strat = DeploymentStrategy(self.mock_dev, MagicMock(), MagicMock())

    def test_no_pan_when_all_targets_reached(self):
        """Verifica que si la vista Central alcanza el 100% de los objetivos, NO se ejecutan paneos."""
        screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        # Mock _execute_single_zone_quota_deploy para CENTRO retornando 0 unreached
        with patch.object(self.strat, "_execute_single_zone_quota_deploy", return_value=(19, [])) as mock_exec, \
             patch("attack.deployment_strategy.SETTINGS", {"attack": {"enable_camera_pan": True, "enable_full_cross_pan": False, "min_unreached_targets_for_pan": 1}}):
            self.strat._deploy_by_structure_quotas(
                detections=[],
                screen_centered=screen,
            )

        # Solo debe haberse ejecutado CENTRO, 0 paneos
        self.assertEqual(mock_exec.call_count, 1)
        self.assertEqual(mock_exec.call_args_list[0][1]["zone_name"], "CENTRO")
        # El shell no debe haber recibido ningún swipe de paneo
        self.mock_dev.d.shell.assert_not_called()

    def test_pan_only_to_flank_with_unreached_target(self):
        """Verifica que si solo hay objetivos pendientes en el Norte, solo panea al Norte y regresa."""
        screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        unreached_north_target = Detection(cls_name="storage_gold", confidence=0.9, bbox_xyxy=(1200, 200, 1250, 250), center=(1225, 225))

        # Primer llamado retorna el unreached del norte, el segundo (en Norte) retorna alcanzado
        mock_returns = [
            (10, [unreached_north_target]),
            (2, []),
        ]

        with patch.object(self.strat, "_execute_single_zone_quota_deploy", side_effect=mock_returns) as mock_exec, \
             patch("attack.deployment_strategy.SETTINGS", {"attack": {"enable_camera_pan": True, "enable_full_cross_pan": False, "min_unreached_targets_for_pan": 1, "zone_attack_flanks": ["north", "south", "east", "west"]}}):
            self.strat._deploy_by_structure_quotas(
                detections=[],
                screen_centered=screen,
            )

        # Se llamó CENTRO y luego únicamente NORTE
        self.assertEqual(mock_exec.call_count, 2)
        self.assertEqual(mock_exec.call_args_list[0][1]["zone_name"], "CENTRO")
        self.assertEqual(mock_exec.call_args_list[1][1]["zone_name"], "NORTE")

        # Verificar que el swipe ejecutó swipe hacia abajo (ir a Norte) y retorno recíproco
        shell_calls = [c[0][0] for c in self.mock_dev.d.shell.call_args_list]
        self.assertTrue(any("1200 240 1200 820" in s for s in shell_calls), "Debe ejecutar swipe hacia el Norte")
        self.assertTrue(any("1200 820 1200 240" in s for s in shell_calls), "Debe ejecutar swipe recíproco al Centro")

    def test_full_cross_pan_always_runs_all_4_flanks(self):
        """Verifica que con enable_full_cross_pan=True, los 4 flancos se visitan siempre."""
        screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        # Retornar (5, []) para cada zona
        mock_returns = [(5, []) for _ in range(5)]

        with patch.object(self.strat, "_execute_single_zone_quota_deploy", side_effect=mock_returns) as mock_exec, \
             patch("attack.deployment_strategy.SETTINGS", {"attack": {"enable_camera_pan": True, "enable_full_cross_pan": True, "min_unreached_targets_for_pan": 1, "zone_attack_flanks": ["north", "south", "east", "west"]}}):
            self.strat._deploy_by_structure_quotas(
                detections=[],
                screen_centered=screen,
            )

        # Se llamó CENTRO, NORTE, SUR, ESTE, OESTE (5 llamadas en total)
        self.assertEqual(mock_exec.call_count, 5)
        called_zones = [c[1]["zone_name"] for c in mock_exec.call_args_list]
        self.assertEqual(called_zones, ["CENTRO", "NORTE", "SUR", "ESTE", "OESTE"])

    def test_flank_pans_skipped_when_goblins_exhausted(self):
        """Verifica que si _troop_inventory['goblins'] queda en 0 tras CENTRO, se omiten todos los paneos de flancos."""
        screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        unreached_dummy = [Detection(cls_name="storage_gold", confidence=0.9, bbox_xyxy=(100, 100, 200, 200), center=(150, 150))]

        def mock_center_depletes_goblins(zone_name, deployed_drops_log, **kwargs):
            if zone_name == "CENTRO":
                self.strat._troop_inventory["goblins"] = 0
                return 96, unreached_dummy
            return 0, []

        with patch.object(self.strat, "_execute_single_zone_quota_deploy", side_effect=mock_center_depletes_goblins) as mock_exec, \
             patch("attack.deployment_strategy.SETTINGS", {"attack": {"enable_camera_pan": True, "enable_full_cross_pan": True, "min_unreached_targets_for_pan": 1, "zone_attack_flanks": ["north", "south", "east", "west"]}}):
            self.strat._deploy_by_structure_quotas(
                detections=[],
                screen_centered=screen,
            )

        # Solo debe haberse llamado a CENTRO (1 llamada)
        self.assertEqual(mock_exec.call_count, 1)
        self.assertEqual(mock_exec.call_args_list[0][1]["zone_name"], "CENTRO")
        # No debe haber ningún swipe de paneo registrado en adb
        self.assertEqual(self.mock_dev.d.shell.call_count, 0)

    def test_zero_center_targets_forces_north_and_south_pans(self):
        """Verifica que si CENTRO devuelve 0 objetivos y goblins > 0, fuerza paneos a Norte y Sur."""
        screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        self.strat._troop_inventory["goblins"] = 96

        mock_returns = [
            (0, []),  # CENTRO devuelve 0 desplegados y 0 unreached
            (6, []),  # NORTE encuentra y ataca
            (6, []),  # SUR encuentra y ataca
        ]

        with patch.object(self.strat, "_execute_single_zone_quota_deploy", side_effect=mock_returns) as mock_exec, \
             patch("attack.deployment_strategy.SETTINGS", {"attack": {"enable_camera_pan": True, "enable_full_cross_pan": False, "min_unreached_targets_for_pan": 1, "zone_attack_flanks": ["north", "south", "east", "west"]}}):
            self.strat._deploy_by_structure_quotas(
                detections=[],
                screen_centered=screen,
            )

        # Se llamó CENTRO, luego forzó NORTE y luego forzó SUR (3 llamadas en total; Este y Oeste omitidos)
        self.assertEqual(mock_exec.call_count, 3)
        called_zones = [c[1]["zone_name"] for c in mock_exec.call_args_list]
        self.assertEqual(called_zones, ["CENTRO", "NORTE", "SUR"])

        # Verificar que se hicieron los swipes correspondientes a Norte y Sur con sus retornos recíprocos
        shell_calls = [c[0][0] for c in self.mock_dev.d.shell.call_args_list]
        self.assertTrue(any("1200 240 1200 820" in s for s in shell_calls), "Debe ejecutar swipe a Norte")
        self.assertTrue(any("1200 820 1200 240" in s for s in shell_calls), "Debe ejecutar swipe recíproco al Centro")

    def test_zero_center_targets_north_depletes_goblins_skips_south(self):
        """Verifica que si CENTRO devuelve 0 objetivos pero NORTE agota los duendes, SUR se omite limpiamente."""
        screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        self.strat._troop_inventory["goblins"] = 12

        def mock_deploy_depletes(zone_name, deployed_drops_log, **kwargs):
            if zone_name == "CENTRO":
                return 0, []
            elif zone_name == "NORTE":
                self.strat._troop_inventory["goblins"] = 0
                return 12, []
            return 0, []

        with patch.object(self.strat, "_execute_single_zone_quota_deploy", side_effect=mock_deploy_depletes) as mock_exec, \
             patch("attack.deployment_strategy.SETTINGS", {"attack": {"enable_camera_pan": True, "enable_full_cross_pan": False, "min_unreached_targets_for_pan": 1, "zone_attack_flanks": ["north", "south", "east", "west"]}}):
            self.strat._deploy_by_structure_quotas(
                detections=[],
                screen_centered=screen,
            )

        # Se llamó CENTRO y NORTE; SUR se omitió porque el inventario de duendes quedó en 0
        self.assertEqual(mock_exec.call_count, 2)
        called_zones = [c[1]["zone_name"] for c in mock_exec.call_args_list]
        self.assertEqual(called_zones, ["CENTRO", "NORTE"])

    def test_zero_center_targets_after_target_resource_filter_forces_ns_pan(self):
        """Si CENTRO queda sin objetivos válidos tras filtrar por target_resource y hay duendes, fuerza Norte y Sur."""
        screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        self.mock_dev.screenshot.return_value = screen
        self.strat.target_resource = "dark"
        self.strat.include_town_hall = False

        # En centro solo hay oro (filtrado a [] bajo target_resource='dark')
        gold_only_center = [
            Detection(cls_name="storage_gold", confidence=0.95, bbox_xyxy=(1100, 450, 1180, 530), center=(1140, 490)),
            Detection(cls_name="collector_gold", confidence=0.90, bbox_xyxy=(950, 400, 1000, 450), center=(975, 425)),
        ]

        dark_north = Detection(cls_name="storage_dark", confidence=0.92, bbox_xyxy=(1150, 720, 1220, 780), center=(1185, 750))
        dark_south = Detection(cls_name="collector_dark", confidence=0.88, bbox_xyxy=(1180, 270, 1240, 330), center=(1210, 300))

        mock_det = MagicMock()
        mock_det.is_ready.return_value = True
        # Llamadas frescas para NORTE y SUR
        mock_det.detect.side_effect = [[dark_north], [dark_south]]

        with patch("attack.deployment_strategy.get_detector", return_value=mock_det), \
             patch.object(self.strat, "_ensure_goblins_selected", return_value=True), \
             patch.object(self.strat, "_ensure_super_wall_breaker_selected", return_value=False), \
             patch.object(self.strat, "_ensure_spell_selected", return_value=False), \
             patch.object(self.strat, "_deploy_heroes_spearhead"), \
             patch("attack.deployment_strategy.SETTINGS", {
                 "attack": {
                     "boundary_detection_mode": "canonical_diamond",
                     "enable_camera_pan": True,
                     "enable_full_cross_pan": False,
                     "min_unreached_targets_for_pan": 1,
                     "zone_attack_flanks": ["east", "west"],  # Incluso sin north/south en flanks
                     "use_super_wall_breakers": False,
                     "use_heroes": False,
                     "haste_per_breach": 0,
                 }
             }), \
             patch("time.sleep"):
            with patch.object(self.strat, "_execute_single_zone_quota_deploy", wraps=self.strat._execute_single_zone_quota_deploy) as spy_exec:
                ok = self.strat._deploy_by_structure_quotas(
                    detections=gold_only_center,
                    screen_centered=screen,
                )

        self.assertTrue(ok)
        called_zones = [c[1]["zone_name"] for c in spy_exec.call_args_list]
        self.assertEqual(called_zones, ["CENTRO", "NORTE", "SUR"])
        # Verificamos que en Norte/Sur se desplegaron duendes tras re-escanear
        self.assertLess(self.strat._troop_inventory["goblins"], 96)


class TestTapSeparationAndLightHumanization(unittest.TestCase):
    """Verifica separación mínima entre puntos consecutivos y jitter acotado a zona legal."""

    def setUp(self):
        self.mock_dev = MagicMock()
        self.mock_dev.width = 2400
        self.mock_dev.height = 1080
        self.mock_dev.screenshot.return_value = np.zeros((1080, 2400, 3), dtype=np.uint8)
        self.mock_army = MagicMock()
        self.mock_army.find_goblins_in_battle_bar.return_value = (420, 960)
        self.strat = DeploymentStrategy(self.mock_dev, MagicMock(), self.mock_army)

    def test_consecutive_structure_drops_and_burst_taps_are_separated_within_safe_bounds(self):
        """Dos estructuras proyectadas al mismo punto reciben drops separados y ráfagas sin clics encimados."""
        screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        targets = [
            Detection(cls_name="collector_gold", confidence=0.92, bbox_xyxy=(1160, 260, 1210, 310), center=(1185, 285)),
            Detection(cls_name="collector_elixir", confidence=0.91, bbox_xyxy=(1190, 265, 1240, 315), center=(1215, 290)),
            Detection(cls_name="collector_dark", confidence=0.90, bbox_xyxy=(1175, 270, 1225, 320), center=(1200, 295)),
        ]
        # Contorno rojo pequeño en el centro y verde amplio para permitir separación legal
        red_contour = np.array([[1000, 350], [1400, 350], [1400, 700], [1000, 700]], dtype=np.int32)
        green_contour = np.array([[600, 180], [1800, 180], [1800, 820], [600, 820]], dtype=np.int32)
        deployed_log = []

        # Forzar que _get_drop_point_on_contour devuelva exactamente el mismo punto base para los 3
        with patch.object(self.strat, "_get_drop_point_on_contour", return_value=(1200, 220)), \
             patch.object(self.strat, "_ensure_goblins_selected", return_value=True), \
             patch("attack.deployment_strategy.SETTINGS", {
                 "attack": {
                     "use_super_wall_breakers": False,
                     "use_heroes": False,
                     "haste_per_breach": 0,
                     "min_drop_separation_px": 20.0,
                     "min_burst_tap_separation_px": 5.0,
                 }
             }), \
             patch("time.sleep"):
            total_deployed, _ = self.strat._execute_single_zone_quota_deploy(
                zone_name="CENTRO",
                deployed_drops_log=deployed_log,
                skip_spells=True,
                precomputed_screen=screen,
                precomputed_detections=targets,
                precomputed_green=green_contour,
                precomputed_red=red_contour,
            )

        self.assertEqual(total_deployed, 6)
        self.assertEqual(len(deployed_log), 3)

        # Verificar separación mínima entre drops base de estructuras distintas
        drops = [entry["drop"] for entry in deployed_log]
        for i in range(len(drops)):
            for j in range(i + 1, len(drops)):
                dist = float(np.hypot(drops[i][0] - drops[j][0], drops[i][1] - drops[j][1]))
                self.assertGreaterEqual(dist, 19.0, f"Drops {drops[i]} y {drops[j]} quedaron demasiado cerca ({dist:.1f}px)")

        # Verificar que todos los clics están en límites seguros, fuera de zona roja y sin encimarse consecutivamente
        clicks = [c[0] for c in self.mock_dev.d.click.call_args_list]
        self.assertEqual(len(clicks), 6)
        for idx, (cx, cy) in enumerate(clicks):
            self.assertGreaterEqual(cx, self.strat._SAFE_X_MIN)
            self.assertLessEqual(cx, self.strat._SAFE_X_MAX)
            self.assertGreaterEqual(cy, self.strat._SAFE_Y_MIN)
            self.assertLessEqual(cy, self.strat._SAFE_Y_MAX)
            self.assertLessEqual(cv2.pointPolygonTest(red_contour, (float(cx), float(cy)), True), 0.0)
            if idx > 0:
                px, py = clicks[idx - 1]
                consec_dist = float(np.hypot(cx - px, cy - py))
                self.assertGreaterEqual(consec_dist, 4.0, f"Clics consecutivos encimados: {(px, py)} -> {(cx, cy)}")


class TestFlankSpellsAndHasteNearJumps(unittest.TestCase):
    """Suite de validación de saltos en flancos paneados y colocación de haste junto a saltos."""

    def setUp(self):
        self.mock_dev = MagicMock()
        self.mock_dev.width = 2400
        self.mock_dev.height = 1080
        self.mock_dev.screenshot.return_value = np.zeros((1080, 2400, 3), dtype=np.uint8)

        self.mock_vis = MagicMock()
        self.mock_army = MagicMock()
        self.mock_army.find_jump_spell_in_battle_bar.return_value = (1530, 960)
        self.mock_army.find_haste_spell_in_battle_bar.return_value = (1660, 960)
        self.mock_army.find_goblins_in_battle_bar.return_value = (420, 960)

        self.strat = DeploymentStrategy(self.mock_dev, self.mock_vis, self.mock_army)

    def test_flank_spells_deployment_when_storage_walled(self):
        """Verifica que en una vista de flanco (NORTE) con almacén bloqueado tras muro, se despliega Salto y Haste."""
        self.strat._troop_inventory["jump"] = 2
        self.strat._troop_inventory["haste"] = 2
        self.strat._troop_inventory["goblins"] = 20

        flank_storage = Detection(
            cls_name="storage_gold",
            confidence=0.92,
            bbox_xyxy=(1200, 300, 1260, 360),
            center=(1230, 330)
        )
        reachable = [(flank_storage, (1230, 160))]

        with patch.object(self.strat, "_ensure_spell_selected", return_value=True), \
             patch("attack.deployment_strategy.find_wall_crossings", return_value=[(1230, 240)]):
            self.strat._deploy_flank_spells(
                screen=np.zeros((1080, 2400, 3), dtype=np.uint8),
                zone_name="NORTE",
                reachable_targets=reachable,
                green_contour=np.array([[1000, 100], [1500, 100], [1500, 800], [1000, 800]]),
                safe_y_min=140,
                safe_y_max=845,
            )

        # Debe haber gastado 1 salto y 1 haste en el flanco
        self.assertEqual(self.strat._troop_inventory["jump"], 1, "Debe quedar 1 salto tras desplegar en flanco")
        self.assertEqual(self.strat._troop_inventory["haste"], 1, "Debe quedar 1 haste tras desplegar junto al salto")
        # El salto debe estar registrado en _used_jump_points
        self.assertEqual(len(self.strat._used_jump_points), 1)
        self.assertAlmostEqual(self.strat._used_jump_points[0][1], 240, delta=5, msg="Y de salto debe ser en el cruce de muro con jitter")

    def test_haste_near_jump_location(self):
        """Verifica que el hechizo de aceleración se coloca junto a las coordenadas del salto (+sesgo <= 25px)."""
        self.strat._troop_inventory["haste"] = 2
        jump_point = (1200, 400)
        target_point = (1200, 500)

        with patch.object(self.strat, "_ensure_spell_selected", return_value=True):
            self.strat._deploy_haste_near_jump(jump_point, target_point, zone_name="CENTRO")

        self.assertEqual(self.strat._troop_inventory["haste"], 1)
        # La posición enviada a tap debe estar cerca de jump_point (distancia < 35px)
        tapped_x, tapped_y = self.mock_dev.tap.call_args[0]
        dist = np.hypot(tapped_x - 1200, tapped_y - 400)
        self.assertLessEqual(dist, 35.0, "Haste debe caer a menos de 35px del Salto")

    def test_loot_priority_orders_storages_before_collectors(self):
        """Verifica que los almacenes de oro, elixir y oscuro se ordenan antes que los recolectores."""
        collector = Detection(cls_name="collector_gold", confidence=0.9, bbox_xyxy=(100, 100, 150, 150), center=(125, 125))
        storage = Detection(cls_name="storage_dark", confidence=0.9, bbox_xyxy=(500, 500, 550, 550), center=(525, 525))
        reachable = [(collector, (100, 200)), (storage, (500, 300))]

        loot_priority = {
            "storage_dark": 10,
            "storage_gold": 8,
            "storage_elixir": 8,
            "town_hall": 7,
            "collector_dark": 4,
            "collector_gold": 3,
            "collector_elixir": 3,
        }
        reachable.sort(key=lambda item: loot_priority.get(item[0].cls_name, 1), reverse=True)
        self.assertEqual(reachable[0][0].cls_name, "storage_dark", "storage_dark debe ir de primero")
        self.assertEqual(reachable[1][0].cls_name, "collector_gold", "collector_gold debe ir de segundo")

    def test_center_reserves_jumps_for_pending_ns_flanks_in_quota_deploy(self):
        """CENTRO no consume los 4 saltos de golpe cuando NORTE y SUR tienen objetivos pendientes válidos."""
        screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        self.mock_dev.screenshot.return_value = screen
        self.strat._troop_inventory["jump"] = 4
        self.strat._troop_inventory["haste"] = 0
        self.strat._troop_inventory["goblins"] = 60

        center_storage = Detection("storage_dark", 0.95, (1170, 470, 1230, 530), (1200, 500))
        unreached_north = Detection("storage_gold", 0.94, (1170, 160, 1230, 220), (1200, 190))
        unreached_south = Detection("storage_elixir", 0.93, (1170, 770, 1230, 830), (1200, 800))

        # Flanco NORTE tendrá almacén encerrado (1 salto) y SUR igual (1 salto)
        north_storage = Detection("storage_gold", 0.94, (1170, 290, 1230, 350), (1200, 320))
        south_storage = Detection("storage_elixir", 0.93, (1170, 590, 1230, 650), (1200, 620))

        mock_det = MagicMock()
        mock_det.is_ready.return_value = True
        mock_det.detect.side_effect = [[north_storage], [south_storage]]

        red_rect = np.array([[1000, 350], [1400, 350], [1400, 700], [1000, 700]], dtype=np.int32)
        green_rect = np.array([[750, 170], [1650, 170], [1650, 740], [750, 740]], dtype=np.int32)

        def fake_detect_bnd(scr, detections=None, mode=None, zone_name=None):
            return red_rect, green_rect

        # Con presupuesto 2 en CENTRO (reservando 2 para NORTE+SUR), CENTRO solo puede lanzar <= 2 saltos
        with patch("attack.deployment_strategy.get_detector", return_value=mock_det), \
             patch("attack.deployment_strategy.detect_village_boundary", side_effect=fake_detect_bnd), \
             patch("attack.deployment_strategy.compute_adaptive_jump_targets_from_detections", return_value=[(1050, 480), (1350, 480), (1200, 400), (1200, 600)]) as mock_center_jumps, \
             patch("attack.jump_planner.plan_flank_jump_crossings", side_effect=[[(1200, 240)], [(1200, 680)]]), \
             patch.object(self.strat, "_ensure_spell_selected", return_value=True), \
             patch.object(self.strat, "_ensure_goblins_selected", return_value=True), \
             patch.object(self.strat, "_ensure_super_wall_breaker_selected", return_value=False), \
             patch.object(self.strat, "_deploy_heroes_spearhead"), \
             patch("attack.deployment_strategy.SETTINGS", {
                 "attack": {
                     "use_spells": True,
                     "use_yolo": True,
                     "enable_camera_pan": True,
                     "enable_full_cross_pan": False,
                     "min_unreached_targets_for_pan": 1,
                     "zone_attack_flanks": ["north", "south"],
                     "use_super_wall_breakers": False,
                     "use_heroes": False,
                     "haste_per_breach": 0,
                     "use_haste_on_deep_corridor": False,
                     "safe_drop_y_min": 140,
                     "safe_drop_y_max": 750,
                     "army_inventory": {"goblins": 60, "swb": 0, "jump": 4, "haste": 0},
                 }
             }), \
             patch("time.sleep"):
            # Almacén en CENTRO dentro de rectángulo rojo; simular 1 alcanzado en CENTRO y 2 no alcanzados en N/S
            def custom_get_drop(center, green_contour=None, red_contour=None, extra_margin_px=45.0, zone_name=None, all_detections=None):
                if zone_name == "CENTRO":
                    if center == (1200, 190):
                        return (1200, 120)  # < safe_y_min -> UNREACHED NORTE
                    if center == (1200, 800):
                        return (1200, 790)  # > safe_y_max -> UNREACHED SUR
                    return (760, 500)       # Alcanzable en CENTRO (>150px del centro -> interior locked)
                return (1200, 160) if zone_name == "NORTE" else (1200, 720)

            with patch.object(self.strat, "_get_drop_point_on_contour", side_effect=custom_get_drop):
                self.strat._deploy_by_structure_quotas(
                    detections=[center_storage, unreached_north, unreached_south],
                    screen_centered=screen,
                    green_hull=green_rect,
                    red_contour=red_rect,
                )

        # Se pidió presupuesto max_jumps_override == 2 para CENTRO
        self.assertEqual(mock_center_jumps.call_args.kwargs.get("max_jumps_override"), 2)
        # De 4 saltos, CENTRO usó 2, NORTE usó 1 y SUR usó 1 -> 4 totales distribuidos en 3 zonas
        self.assertEqual(len(self.strat._used_jump_points), 4)
        self.assertEqual(self.strat._troop_inventory["jump"], 0)

    def test_late_battle_timer_prevents_late_jump_deployment(self):
        """Frena el despliegue de saltos si el cronómetro indica poco tiempo restante de batalla."""
        self.strat._troop_inventory["jump"] = 4
        self.strat._troop_inventory["haste"] = 0
        self.strat._troop_inventory["goblins"] = 50
        # Simular 165s transcurridos de 180s -> quedan ~15s (< 18s centro y < 22s flanco)
        self.strat._battle_start_ts = time.monotonic() - 165.0

        targets = [
            Detection("storage_dark", 0.95, (1160, 460, 1240, 540), (1200, 500)),
        ]
        with patch.object(self.strat, "_ensure_spell_selected", return_value=True), \
             patch.object(self.strat, "_ensure_goblins_selected", return_value=True), \
             patch("attack.deployment_strategy.compute_adaptive_jump_targets_from_detections", return_value=[(1100, 480)]):
            deployed_center = self.strat._deploy_strategic_spells_centered(
                screen=np.zeros((1080, 2400, 3), dtype=np.uint8),
                precomputed_detections=targets,
            )
            self.strat._deploy_flank_spells(
                screen=np.zeros((1080, 2400, 3), dtype=np.uint8),
                zone_name="SUR",
                reachable_targets=[(targets[0], (1200, 700))],
                green_contour=np.array([[900, 140], [1500, 140], [1500, 750], [900, 750]]),
                safe_y_min=140,
                safe_y_max=750,
            )

        self.assertEqual(deployed_center, [])
        self.assertEqual(self.strat._troop_inventory["jump"], 4)
        self.assertEqual(self.strat._used_jump_points, [])

    def test_center_jump_coordinates_never_land_on_lower_veto_strip(self):
        """Saltos centrales en y > 750 se ajustan hacia arriba/interior quedando dentro de franja segura."""
        self.strat._troop_inventory["jump"] = 1
        self.strat._troop_inventory["haste"] = 0
        self.strat._troop_inventory["goblins"] = 40

        targets = [
            Detection("storage_gold", 0.95, (1160, 680, 1240, 740), (1200, 710)),
        ]
        with patch.object(self.strat, "_ensure_spell_selected", return_value=True), \
             patch.object(self.strat, "_ensure_goblins_selected", return_value=True), \
             patch("attack.deployment_strategy.compute_adaptive_jump_targets_from_detections", return_value=[(1200, 790)]):
            deployed = self.strat._deploy_strategic_spells_centered(
                screen=np.zeros((1080, 2400, 3), dtype=np.uint8),
                precomputed_detections=targets,
            )

        self.assertEqual(len(deployed), 1)
        jx, jy = deployed[0]
        self.assertTrue(120 <= jx <= 2280)
        self.assertTrue(140 <= jy <= 750, f"Salto cayó en franja inferior vetada: ({jx}, {jy})")

    def test_get_drop_point_validates_against_red_contour_and_buildings_in_ai_mode(self):
        """En modo AI, un punto devuelto dentro de red_contour o edificio se empuja estrictamente al exterior."""
        from types import SimpleNamespace
        from core.config import SETTINGS
        import attack.deployment_strategy as ds_mod

        fake_dz = MagicMock()
        fake_dz.is_ready.return_value = True
        fake_dz.last_mask = np.zeros((1080, 2400), dtype=np.uint8)
        fake_dz.matches_frame.return_value = True
        fake_dz.has_valid_mask.return_value = True
        fake_dz.find_closest_deployable_point.return_value = (1180, 520)  # Dentro de zona roja/edificio
        fake_dz.is_point_deployable.return_value = True

        red_rect = np.array([[950, 350], [1450, 350], [1450, 680], [950, 680]], dtype=np.int32)
        green_rect = np.array([[850, 250], [1550, 250], [1550, 750], [850, 750]], dtype=np.int32)
        bld = SimpleNamespace(cls_name="storage_dark", center=(1180, 520), bbox_xyxy=(1130, 470, 1230, 570))

        test_cfg = dict(SETTINGS)
        test_cfg["attack"] = dict(SETTINGS.get("attack", {}))
        test_cfg["attack"]["boundary_detection_mode"] = "deploy_zone_finder"

        with patch.dict(ds_mod.SETTINGS, test_cfg), \
             patch("vision.deploy_zone_detector.get_deploy_zone_detector", return_value=fake_dz):
            dx, dy = self.strat._get_drop_point_on_contour(
                (1180, 520),
                green_rect,
                red_contour=red_rect,
                zone_name="CENTRO",
                all_detections=[bld],
            )

        self.assertLessEqual(
            cv2.pointPolygonTest(red_rect, (float(dx), float(dy)), True),
            0.0,
            f"Drop ({dx}, {dy}) siguió dentro de red_contour pese a validación cruzada",
        )
        self.assertFalse(
            (1115 <= dx <= 1245 and 455 <= dy <= 585),
            f"Drop ({dx}, {dy}) cayó sobre huella de edificio",
        )

    def test_red_zone_bounce_restores_inventory_pushes_outward_and_triggers_ns_pan(self):
        """Ante banner de zona roja, restaura inventario no gastado, empuja afuera y fuerza paneo N/S."""
        from types import SimpleNamespace
        from core.config import SETTINGS
        import attack.deployment_strategy as ds_mod

        # Crear captura con banner rojo superior 'You cannot deploy troops...' y otra limpia post-empuje
        screen_clean = np.zeros((1080, 2400, 3), dtype=np.uint8)
        screen_warn = np.zeros((1080, 2400, 3), dtype=np.uint8)
        cv2.putText(
            screen_warn,
            "YOU CANNOT DEPLOY TROOPS ON THE RED AREA!",
            (600, 210),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (25, 25, 245),
            3,
        )
        self.assertTrue(DeploymentStrategy.has_red_zone_warning(screen_warn))
        self.assertFalse(DeploymentStrategy.has_red_zone_warning(screen_clean))

        # Asegurar que un rectángulo rojo sólido (tejado) no dé falso positivo
        screen_roof = np.zeros((1080, 2400, 3), dtype=np.uint8)
        cv2.rectangle(screen_roof, (900, 150), (1400, 250), (20, 20, 230), -1)
        self.assertFalse(DeploymentStrategy.has_red_zone_warning(screen_roof))

        self.mock_dev.width = 2400
        self.mock_dev.height = 1080
        self.mock_dev.is_mock = False
        self.mock_dev.screenshot.side_effect = [screen_warn, screen_clean, screen_clean]
        self.mock_army.read_goblin_count_in_battle_bar.side_effect = [85, 79, 79]

        mock_det = MagicMock()
        mock_det.is_ready.return_value = True
        det_center = SimpleNamespace(
            cls_name="collector_gold", confidence=0.95, bbox_xyxy=(910, 470, 970, 530), center=(940, 500)
        )
        mock_det.detect.return_value = [det_center]

        green_rect = np.array([[700, 200], [1700, 200], [1700, 740], [700, 740]], dtype=np.int32)
        red_rect = np.array([[850, 350], [1550, 350], [1550, 680], [850, 680]], dtype=np.int32)

        logs_list = []
        self.strat._troop_inventory["goblins"] = 85
        self.strat._troop_inventory["swb"] = 0
        self.strat._troop_inventory["jump"] = 0
        self.strat._troop_inventory["haste"] = 0

        with patch("attack.deployment_strategy.get_detector", return_value=mock_det), \
             patch.object(self.strat, "_ensure_goblins_selected", return_value=True), \
             patch("attack.deployment_strategy.HumanBehavior.burst_tap_delay"), \
             patch("attack.deployment_strategy.HumanBehavior.sleep_jittered"):
            total_dep, _ = self.strat._execute_single_zone_quota_deploy(
                zone_name="CENTRO",
                deployed_drops_log=logs_list,
                skip_spells=True,
                precomputed_screen=screen_clean,
                precomputed_detections=[det_center],
                precomputed_green=green_rect,
                precomputed_red=red_rect,
            )

        self.assertTrue(self.strat._last_red_zone_bounced)
        self.assertEqual(total_dep, 2)
        self.assertEqual(self.strat._troop_inventory["goblins"], 83, "Los 2 duendes rebotados no deben desperdiciarse")
        self.assertEqual(len(logs_list), 1)
        clicks = [c[0] for c in self.mock_dev.d.click.call_args_list]
        self.assertGreater(len(clicks), 2, "Debe reintentar el despliegue tras empujar hacia afuera")
        self.assertLess(clicks[2][0], clicks[0][0], "El punto reintentado debe haberse empujado hacia el exterior")

        # Ahora verificar que _last_red_zone_bounced dispara paneos Norte/Sur aunque total_dep > 0
        pan_zones = []
        def fake_zone_exec(zone_name="CENTRO", deployed_drops_log=None, **kwargs):
            pan_zones.append(zone_name)
            if zone_name == "CENTRO":
                self.strat._last_red_zone_bounced = True
                self.strat._troop_inventory["goblins"] = 67
                return 6, []
            return 2, []

        test_cfg = dict(SETTINGS)
        test_cfg["attack"] = dict(SETTINGS.get("attack", {}))
        test_cfg["attack"]["enable_camera_pan"] = True
        test_cfg["attack"]["enable_full_cross_pan"] = False
        test_cfg["attack"]["zone_attack_flanks"] = ["north", "south"]

        with patch.dict(ds_mod.SETTINGS, test_cfg), \
             patch.object(self.strat, "_execute_single_zone_quota_deploy", side_effect=fake_zone_exec), \
             patch.object(self.strat, "_pan_flank"), \
             patch.object(self.strat, "_wait_after_pan"), \
             patch("attack.deployment_strategy.HumanBehavior.sleep_jittered"):
            self.strat._deploy_by_structure_quotas(
                detections=[det_center],
                green_hull=green_rect,
                red_contour=red_rect,
                screen_centered=screen_clean,
            )

        self.assertIn("NORTE", pan_zones)
        self.assertIn("SUR", pan_zones)


class TestSneakyBorderSnappingAndPanShift(unittest.TestCase):
    """Pruebas unitarias de snapping al borde exterior, congelado limpio, fallback y traslado por paneo."""

    def setUp(self):
        self.mock_dev = MagicMock()
        self.mock_dev.width = 2400
        self.mock_dev.height = 1080
        self.mock_dev.is_mock = True
        self.mock_dev.screenshot.return_value = np.zeros((1080, 2400, 3), dtype=np.uint8)
        self.mock_army = MagicMock()
        self.mock_army.find_goblins_in_battle_bar.return_value = (420, 960)
        self.strat = DeploymentStrategy(self.mock_dev, MagicMock(), self.mock_army)

    @staticmethod
    def _make_rect_deploy_mask(x1: int = 700, y1: int = 300, x2: int = 1700, y2: int = 700) -> np.ndarray:
        mask = np.zeros((1080, 2400), dtype=np.uint8)
        mask[y1:y2, x1:x2] = 1
        return mask

    @staticmethod
    def _make_dz_mock(mask: np.ndarray | None, valid: bool = True):
        from vision.deploy_zone_detector import DeployZoneDetector

        helper = DeployZoneDetector.__new__(DeployZoneDetector)
        helper._boundary_pts_cache = {}
        helper._last_dist_map = None
        helper.last_mask = mask

        fake_dz = MagicMock()
        fake_dz.is_ready.return_value = True
        fake_dz.last_mask = mask
        fake_dz.matches_frame.return_value = valid
        fake_dz.has_valid_mask.return_value = valid
        fake_dz.is_point_deployable.side_effect = lambda px, py, mask=mask, safety_margin_px=8: helper.is_point_deployable(
            px, py, mask=mask, safety_margin_px=safety_margin_px
        )
        fake_dz.find_closest_deployable_point.side_effect = (
            lambda tx, ty, margin_px=25, mask=mask, safe_bounds=(120, 140, 2280, 750): helper.find_closest_deployable_point(
                tx, ty, margin_px=margin_px, mask=mask, safe_bounds=safe_bounds
            )
        )
        return fake_dz

    def test_sneaky_drop_snaps_to_outer_border_with_configurable_offset(self):
        """El drop de un recolector periférico se ajusta al borde exterior + sneaky_border_offset_px (14-18px)."""
        from core.config import SETTINGS
        import attack.deployment_strategy as ds_mod

        mask = self._make_rect_deploy_mask(x1=700, y1=300, x2=1700, y2=700)
        fake_dz = self._make_dz_mock(mask, valid=True)
        screen = np.full((1080, 2400, 3), 40, dtype=np.uint8)

        for offset_val in (14, 16, 18):
            self.strat._frozen_deploy_masks = {}
            self.strat._combat_zones = set()
            test_cfg = dict(SETTINGS)
            test_cfg["attack"] = dict(SETTINGS.get("attack", {}))
            test_cfg["attack"]["boundary_detection_mode"] = "deploy_zone_finder"
            test_cfg["attack"]["sneaky_border_offset_px"] = offset_val

            with patch.dict(ds_mod.SETTINGS, test_cfg), \
                 patch("vision.deploy_zone_detector.get_deploy_zone_detector", return_value=fake_dz):
                dx, dy = self.strat._get_drop_point_on_contour(
                    (760, 500),
                    zone_name="CENTRO",
                    screen=screen,
                )

            # Borde oeste de mask=1 es x=700 -> drop esperado cerca de 699 - offset_val (~685..681)
            self.assertEqual(mask[dy, dx], 0, f"Drop ({dx}, {dy}) cayó en zona roja")
            self.assertTrue(fake_dz.is_point_deployable(dx, dy, mask=mask, safety_margin_px=min(8, offset_val // 2)))
            dist_to_border = 700 - dx
            self.assertGreaterEqual(dist_to_border, offset_val - 1)
            self.assertLessEqual(dist_to_border, offset_val + 2)
            self.assertAlmostEqual(dy, 500, delta=3)

    def test_jump_entry_corridor_snaps_to_outer_border_with_offset(self):
        """Para la entrada de un Salto, proyecta un rayo hacia afuera y ajusta al borde + margen."""
        from attack.deployment_strategy import compute_corridor_drop_geometry

        mask = self._make_rect_deploy_mask(x1=700, y1=300, x2=1700, y2=700)
        drop_pt, stroke_pts = compute_corridor_drop_geometry(
            center_pt=(1200.0, 500.0),
            jump_pt=(1600, 500),
            screen_size=(2400, 1080),
            deploy_mask=mask,
            border_offset_px=16.0,
        )
        # Borde este de mask=1 termina en x=1699 -> primer legal en 1700 + margen 16 -> ~1715
        self.assertEqual(mask[drop_pt[1], drop_pt[0]], 0)
        self.assertGreaterEqual(drop_pt[0], 1714)
        self.assertLessEqual(drop_pt[0], 1718)
        self.assertAlmostEqual(drop_pt[1], 500, delta=3)
        for sx, sy in stroke_pts:
            self.assertEqual(mask[sy, sx], 0, f"Endpoint de barrido {(sx, sy)} cayó en zona roja")

    def test_fallback_to_geometric_when_mask_invalid_or_projection_fails(self):
        """Si not has_valid_mask o falla la proyección, usa el fallback geométrico actual."""
        from core.config import SETTINGS
        import attack.deployment_strategy as ds_mod
        from attack.deployment_strategy import compute_corridor_drop_geometry

        screen = np.full((1080, 2400, 3), 40, dtype=np.uint8)
        invalid_dz = self._make_dz_mock(self._make_rect_deploy_mask(), valid=False)

        test_cfg = dict(SETTINGS)
        test_cfg["attack"] = dict(SETTINGS.get("attack", {}))
        test_cfg["attack"]["boundary_detection_mode"] = "deploy_zone_finder"
        test_cfg["attack"]["sneaky_border_offset_px"] = 16

        expected_fallback = compute_canonical_diamond_drop(
            building_center=(760, 500),
            center_pt=CANONICAL_CENTER,
            rx_grass=CANONICAL_RX_GRASS,
            ry_grass=CANONICAL_RY_GRASS,
            safe_y_min=self.strat._SAFE_Y_MIN,
            safe_y_max=int(test_cfg["attack"].get("safe_drop_y_max", self.strat._SAFE_Y_MAX)),
            safe_x_min=self.strat._SAFE_X_MIN,
            safe_x_max=self.strat._SAFE_X_MAX,
        )

        with patch.dict(ds_mod.SETTINGS, test_cfg), \
             patch("vision.deploy_zone_detector.get_deploy_zone_detector", return_value=invalid_dz):
            dx, dy = self.strat._get_drop_point_on_contour(
                (760, 500),
                zone_name="CENTRO",
                screen=screen,
            )

        self.assertEqual((dx, dy), expected_fallback)

        # Máscara degenerada (todo prohibido -> falla proyección en compute_corridor_drop_geometry) -> fallback geométrico
        all_blocked = np.ones((1080, 2400), dtype=np.uint8)
        drop_fb, _ = compute_corridor_drop_geometry(
            center_pt=(1200.0, 500.0),
            jump_pt=(1600, 500),
            screen_size=(2400, 1080),
            deploy_mask=all_blocked,
            border_offset_px=16.0,
        )
        drop_geom, _ = compute_corridor_drop_geometry(
            center_pt=(1200.0, 500.0),
            jump_pt=(1600, 500),
            screen_size=(2400, 1080),
            deploy_mask=None,
        )
        self.assertEqual(drop_fb, drop_geom)

    def test_frozen_clean_mask_not_corrupted_during_combat_or_bounce(self):
        """La máscara limpia congelada antes de hechizos/tropas no se recalcula sobre brillos en combate."""
        from types import SimpleNamespace
        from core.config import SETTINGS
        import attack.deployment_strategy as ds_mod

        clean_mask = self._make_rect_deploy_mask(x1=750, y1=320, x2=1650, y2=680)
        fake_dz = self._make_dz_mock(clean_mask, valid=True)
        # Si alguien llamara predict_mask sobre pantalla de combate, devolvería máscara corrupta
        corrupted_mask = np.ones((1080, 2400), dtype=np.uint8)
        fake_dz.predict_mask.return_value = corrupted_mask

        screen_clean = np.full((1080, 2400, 3), 30, dtype=np.uint8)
        screen_warn = np.full((1080, 2400, 3), 30, dtype=np.uint8)
        cv2.putText(
            screen_warn,
            "YOU CANNOT DEPLOY TROOPS ON THE RED AREA!",
            (600, 210),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (25, 25, 245),
            3,
        )
        self.mock_dev.is_mock = False
        self.mock_dev.screenshot.side_effect = [screen_warn, screen_clean, screen_clean]
        self.mock_army.read_goblin_count_in_battle_bar.side_effect = [85, 83, 83]

        mock_det = MagicMock()
        mock_det.is_ready.return_value = True
        det_west = SimpleNamespace(
            cls_name="collector_gold", confidence=0.95, bbox_xyxy=(780, 470, 840, 530), center=(810, 500)
        )
        mock_det.detect.return_value = [det_west]

        red_rect = np.array([[750, 320], [1650, 320], [1650, 680], [750, 680]], dtype=np.int32)
        green_rect = np.array([[710, 280], [1690, 280], [1690, 720], [710, 720]], dtype=np.int32)

        self.strat._troop_inventory["goblins"] = 85
        self.strat._troop_inventory["swb"] = 0
        self.strat._troop_inventory["jump"] = 0
        self.strat._troop_inventory["haste"] = 0
        self.strat._frozen_deploy_masks = {}
        self.strat._combat_zones = set()

        test_cfg = dict(SETTINGS)
        test_cfg["attack"] = dict(SETTINGS.get("attack", {}))
        test_cfg["attack"]["boundary_detection_mode"] = "deploy_zone_finder"
        test_cfg["attack"]["sneaky_border_offset_px"] = 16
        test_cfg["attack"]["use_super_wall_breakers"] = False
        test_cfg["attack"]["use_heroes"] = False
        test_cfg["attack"]["haste_per_breach"] = 0

        with patch.dict(ds_mod.SETTINGS, test_cfg), \
             patch("vision.deploy_zone_detector.get_deploy_zone_detector", return_value=fake_dz), \
             patch("attack.deployment_strategy.get_detector", return_value=mock_det), \
             patch.object(self.strat, "_ensure_goblins_selected", return_value=True), \
             patch("attack.deployment_strategy.HumanBehavior.burst_tap_delay"), \
             patch("attack.deployment_strategy.HumanBehavior.sleep_jittered"):
            total_dep, _ = self.strat._execute_single_zone_quota_deploy(
                zone_name="CENTRO",
                deployed_drops_log=[],
                skip_spells=True,
                precomputed_screen=screen_clean,
                precomputed_detections=[det_west],
                precomputed_green=green_rect,
                precomputed_red=red_rect,
            )

        self.assertEqual(total_dep, 2)
        fake_dz.predict_mask.assert_not_called()
        self.assertIn("CENTRO", self.strat._frozen_deploy_masks)

    def test_pan_frame_shift_translates_mask_and_drop_to_avoid_red_zone(self):
        """Si tras un paneo cambia el encuadre, traslada la máscara/punto con el desplazamiento real."""
        rng = np.random.default_rng(42)
        world = rng.integers(30, 190, size=(1600, 3000, 3), dtype=np.uint8)
        # Dibujar rasgos claros para correlación cruzada exacta
        cv2.rectangle(world, (1100, 500), (1900, 1000), (45, 130, 60), -1)
        cv2.circle(world, (1500, 750), 90, (200, 170, 50), -1)
        cv2.rectangle(world, (1300, 640), (1420, 760), (60, 80, 200), -1)

        # Vista centro recorta world[200:1280, 300:2700]
        img_center = world[200:1280, 300:2700].copy()
        # Vista tras paneo: cámara se desplazó +120px en X y -150px en Y (coord_center = coord_pan + (120, -150))
        img_pan = world[50:1130, 420:2820].copy()

        mask_center = self._make_rect_deploy_mask(x1=780, y1=320, x2=1620, y2=680)
        fake_dz = self._make_dz_mock(mask_center, valid=True)
        # En el frame paneado, fake_dz sin re-inferencia no coincide con img_pan
        fake_dz.has_valid_mask.side_effect = lambda scr: scr is not None and np.array_equal(scr, img_center)
        fake_dz.matches_frame.side_effect = lambda scr: scr is not None and np.array_equal(scr, img_center)

        self.strat._frozen_deploy_masks = {}
        self.strat._combat_zones = set()
        with patch("vision.deploy_zone_detector.get_deploy_zone_detector", return_value=fake_dz):
            self.strat._freeze_clean_deploy_mask(img_center, zone_name="CENTRO", dz=fake_dz)

        # Un punto legal al borde oeste en img_center: x = 780 - 16 = 764, y = 500
        # Al panear (shift=(120, -150)), ese mismo borde en img_pan está en x = 780 - 120 = 660, y = 320 + 150 = 470..830
        # Si se usara (764, 500) sin trasladar, caería DENTRO de la zona roja trasladada [470:830, 660:1500]!
        with patch("vision.deploy_zone_detector.get_deploy_zone_detector", return_value=fake_dz):
            translated_pt, translated_mask = self.strat._translate_and_validate_drop_for_screen(
                drop_pt=(764, 500),
                ref_screen=img_center,
                cur_screen=img_pan,
                zone_name="CENTRO",
            )

        self.assertIsNotNone(translated_mask)
        self.assertEqual(translated_pt, (644, 650))
        self.assertEqual(translated_mask[translated_pt[1], translated_pt[0]], 0)
        # Verificar que (764, 500) sin trasladar SÍ habría caído en zona roja del nuevo encuadre
        self.assertEqual(translated_mask[500, 764], 1)


class TestTwoPhaseSneakyDeployment(unittest.TestCase):
    """(c) Verifica Duendes en 2 fases: Fase 1 exterior sin Saltos y omisión de Fase 2 si el botín restante es bajo."""

    def setUp(self):
        self.mock_dev = MagicMock()
        self.mock_dev.width = 2400
        self.mock_dev.height = 1080
        self.mock_dev.is_mock = True
        self.mock_dev.screenshot.return_value = np.zeros((1080, 2400, 3), dtype=np.uint8)
        self.mock_army = MagicMock()
        self.mock_army.find_goblins_in_battle_bar.return_value = (420, 960)
        self.strat = DeploymentStrategy(self.mock_dev, MagicMock(), self.mock_army)

    def test_skips_phase2_and_saves_jumps_when_exterior_clear_leaves_low_loot(self):
        """Tras limpiar exterior (Fase 1), si el botín restante cae bajo umbral, NO ejecuta Fase 2 ni gasta Saltos."""
        screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        exterior_collector = Detection("collector_gold", 0.95, (720, 480, 770, 530), (745, 505))
        core_storage = Detection("storage_dark", 0.95, (1170, 480, 1230, 540), (1200, 510))
        green_rect = np.array([[700, 250], [1700, 250], [1700, 750], [700, 750]], dtype=np.int32)
        red_rect = np.array([[850, 320], [1550, 320], [1550, 680], [850, 680]], dtype=np.int32)

        fake_rr = MagicMock()
        fake_rr.read_enemy_loot.return_value = {
            "gold": 40_000,
            "elixir": 35_000,
            "dark_elixir": 200,
        }
        self.strat._resource_reader = fake_rr

        fake_det = MagicMock()
        fake_det.is_ready.return_value = True
        fake_det.detect.return_value = [exterior_collector, core_storage]

        two_phase_cfg = {
            "attack": {
                "two_phase_sneaky_enabled": True,
                "exterior_settle_sec": 0.0,
                "core_entry_min_gold": 150_000,
                "core_entry_min_elixir": 150_000,
                "core_entry_min_dark": 1_500,
                "enable_camera_pan": True,
                "enable_full_cross_pan": True,
                "use_super_wall_breakers": False,
                "use_heroes": False,
                "haste_per_breach": 0,
                "verify_red_zone_bounce": False,
                "boundary_detection_mode": "canonical_diamond",
            }
        }

        with patch("attack.deployment_strategy.SETTINGS", two_phase_cfg), \
             patch("attack.deployment_strategy.get_detector", return_value=fake_det), \
             patch.object(self.strat, "_ensure_goblins_selected", return_value=True), \
             patch.object(self.strat, "_deploy_strategic_spells_centered") as mock_jumps, \
             patch.object(self.strat, "_pan_flank") as mock_pan, \
             patch("time.sleep"):
            ok = self.strat._deploy_by_structure_quotas(
                detections=[exterior_collector, core_storage],
                green_hull=green_rect,
                red_contour=red_rect,
                screen_centered=screen,
            )

        self.assertTrue(ok)
        self.assertTrue(self.strat._exterior_only_exit)
        self.assertEqual(self.strat._early_exit_reason, "exterior_clear_only")
        # No debe haber gastado saltos ni paneado a flancos de Fase 2
        mock_jumps.assert_not_called()
        mock_pan.assert_not_called()
        self.assertEqual(self.strat._troop_inventory["jump"], 4)
        # Sí desplegó duendes sobre el recolector exterior
        self.assertLess(self.strat._troop_inventory["goblins"], 96)

    def test_enters_phase2_when_mid_loot_ocr_returns_none(self):
        """Si OCR tras Fase 1 devuelve None (botín desconocido), NO omite Fase 2 y sigue flujo normal."""
        screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        fake_rr = MagicMock()
        fake_rr.read_enemy_loot.return_value = {"gold": None, "elixir": 10_000, "dark_elixir": 0}
        self.strat._resource_reader = fake_rr

        two_phase_cfg = {
            "attack": {
                "two_phase_sneaky_enabled": True,
                "exterior_settle_sec": 0.0,
                "core_entry_min_gold": 150_000,
                "core_entry_min_elixir": 150_000,
                "core_entry_min_dark": 1_500,
                "enable_camera_pan": False,
            }
        }

        call_flags = []

        def fake_zone_exec(zone_name, deployed_drops_log, **kwargs):
            call_flags.append((zone_name, kwargs.get("skip_spells"), kwargs.get("exterior_only")))
            return (4, []) if kwargs.get("exterior_only") else (6, [])

        with patch("attack.deployment_strategy.SETTINGS", two_phase_cfg), \
             patch.object(self.strat, "_execute_single_zone_quota_deploy", side_effect=fake_zone_exec), \
             patch("time.sleep"):
            ok = self.strat._deploy_by_structure_quotas(detections=[], screen_centered=screen)

        self.assertTrue(ok)
        self.assertFalse(self.strat._exterior_only_exit)
        self.assertEqual(call_flags, [("CENTRO", True, True), ("CENTRO", False, False)])

    def test_exterior_settle_sec_default_is_5_seconds(self):
        """Verifica que settings.json y DeploymentStrategy usen exterior_settle_sec=5.0 antes de evaluar Fase 2."""
        from core.config import SETTINGS

        self.assertEqual(float(SETTINGS["attack"]["exterior_settle_sec"]), 5.0)
        self.mock_dev.is_mock = False
        screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        fake_rr = MagicMock()
        fake_rr.read_enemy_loot.return_value = {"gold": 10_000, "elixir": 10_000, "dark_elixir": 100}
        self.strat._resource_reader = fake_rr

        cfg_default_settle = {
            "attack": {
                "two_phase_sneaky_enabled": True,
                "core_entry_min_gold": 150_000,
                "core_entry_min_elixir": 150_000,
                "core_entry_min_dark": 1_500,
                "enable_camera_pan": False,
            }
        }
        with patch("attack.deployment_strategy.SETTINGS", cfg_default_settle), \
             patch.object(self.strat, "_execute_single_zone_quota_deploy", return_value=(4, [])), \
             patch("attack.deployment_strategy.time.sleep") as mock_sleep:
            ok = self.strat._deploy_by_structure_quotas(detections=[], screen_centered=screen)

        self.assertTrue(ok)
        self.assertTrue(self.strat._exterior_only_exit)
        mock_sleep.assert_any_call(5.0)


class TestGoblinSlotExhaustionGuard(unittest.TestCase):
    """Verifica detención inmediata cuando la tarjeta de Duendes aparece en escala de grises."""

    def setUp(self):
        self.mock_dev = MagicMock()
        self.mock_dev.width = 2400
        self.mock_dev.height = 1080
        self.mock_dev.is_mock = True
        self.mock_army = MagicMock()
        self.mock_army.find_goblins_in_battle_bar.return_value = (420, 960)
        self.strat = DeploymentStrategy(self.mock_dev, MagicMock(), self.mock_army)

    @staticmethod
    def _make_screen_with_slot(colored: bool) -> np.ndarray:
        screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        # Pintar ROI del slot (420, 960) con contraste real
        roi = screen[915:1005, 380:460]
        if colored:
            # Verde saturado con variación de brillo (tarjeta activa)
            roi[:, :, 0] = 35
            roi[:, :, 1] = 175
            roi[:, :, 2] = 45
            roi[:45, :, 1] = 115
        else:
            # Escala de grises con variación de brillo (tarjeta vacía/agotada)
            roi[:, :] = (130, 130, 130)
            roi[:45, :] = (85, 85, 85)
        return screen

    def test_colored_goblin_slot_continues_deploying(self):
        """(a) Si el slot de Duendes tiene color, continúa desplegando normalmente."""
        screen_colored = self._make_screen_with_slot(colored=True)
        self.mock_dev.screenshot.return_value = screen_colored
        self.strat._troop_inventory["goblins"] = 20
        self.strat._cached_goblin_slot_pos = (420, 960)

        targets = [
            Detection("collector_gold", 0.95, (720, 480, 770, 530), (745, 505)),
            Detection("collector_elixir", 0.95, (720, 560, 770, 610), (745, 585)),
        ]
        green_rect = np.array([[700, 250], [1700, 250], [1700, 750], [700, 750]], dtype=np.int32)
        red_rect = np.array([[850, 320], [1550, 320], [1550, 680], [850, 680]], dtype=np.int32)

        cfg = {
            "attack": {
                "use_super_wall_breakers": False,
                "use_heroes": False,
                "haste_per_breach": 0,
                "verify_red_zone_bounce": False,
                "boundary_detection_mode": "canonical_diamond",
            }
        }
        with patch("attack.deployment_strategy.SETTINGS", cfg), \
             patch("attack.deployment_strategy.get_detector", return_value=MagicMock(is_ready=lambda: True)), \
             patch.object(strat, "_resolve_deploy_mask_for_screen", return_value=(None, None)), \
             patch("time.sleep"):
            deployed, _ = self.strat._execute_single_zone_quota_deploy(
                zone_name="CENTRO",
                deployed_drops_log=[],
                skip_spells=True,
                precomputed_screen=screen_colored,
                precomputed_detections=targets,
                precomputed_green=green_rect,
                precomputed_red=red_rect,
            )

        self.assertEqual(deployed, 4)
        self.assertEqual(self.strat._troop_inventory["goblins"], 16)

    def test_grayscale_goblin_slot_stops_deployment_and_zeroes_inventory(self):
        """(b) Si el slot está en escala de grises aunque el contador local sea > 0, corta el despliegue y pone 0."""
        screen_gray = self._make_screen_with_slot(colored=False)
        self.mock_dev.screenshot.return_value = screen_gray
        self.strat._troop_inventory["goblins"] = 40
        self.strat._cached_goblin_slot_pos = (420, 960)

        targets = [
            Detection("collector_gold", 0.95, (720, 480, 770, 530), (745, 505)),
        ]
        green_rect = np.array([[700, 250], [1700, 250], [1700, 750], [700, 750]], dtype=np.int32)
        red_rect = np.array([[850, 320], [1550, 320], [1550, 680], [850, 680]], dtype=np.int32)

        cfg = {
            "attack": {
                "use_super_wall_breakers": False,
                "use_heroes": False,
                "haste_per_breach": 0,
                "verify_red_zone_bounce": False,
                "boundary_detection_mode": "canonical_diamond",
            }
        }
        with patch("attack.deployment_strategy.SETTINGS", cfg), \
             patch("attack.deployment_strategy.get_detector", return_value=MagicMock(is_ready=lambda: True)), \
             patch.object(strat, "_resolve_deploy_mask_for_screen", return_value=(None, None)), \
             patch("time.sleep"):
            deployed, _ = self.strat._execute_single_zone_quota_deploy(
                zone_name="CENTRO",
                deployed_drops_log=[],
                skip_spells=True,
                precomputed_screen=screen_gray,
                precomputed_detections=targets,
                precomputed_green=green_rect,
                precomputed_red=red_rect,
            )

        self.assertEqual(deployed, 0)
        self.assertEqual(self.strat._troop_inventory["goblins"], 0)
        self.assertTrue(self.strat.are_goblins_exhausted())
        self.mock_dev.tap.assert_not_called()

    def test_goblin_exhausted_sat_threshold_configurable_default_26(self):
        """Verifica que goblin_exhausted_sat_threshold=26.0 se lea de settings.json y detecte gris con brillo."""
        from core.config import SETTINGS

        self.assertEqual(float(SETTINGS["attack"]["goblin_exhausted_sat_threshold"]), 26.0)
        self.assertEqual(float(SETTINGS["attack"]["goblins_exhausted_stall_sec"]), 5.5)

        screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        roi = screen[915:1005, 380:460]
        # Tarjeta gris con ligero tinte de borde/brillo (saturación ~23 < 26.0)
        roi[:, :] = (130, 130, 142)
        roi[:45, :] = (85, 85, 95)

        self.strat._cached_goblin_slot_pos = (420, 960)
        self.assertTrue(self.strat._is_goblin_slot_exhausted(screen))


class TestSouthRescuePan(unittest.TestCase):
    """Verifica el paneo de rescate al Sur cuando hay 0 objetivos pendientes pero botín alto y duendes suficientes."""

    def setUp(self):
        self.mock_dev = MagicMock()
        self.mock_dev.width = 2400
        self.mock_dev.height = 1080
        self.mock_dev.is_mock = True
        self.mock_dev.screenshot.return_value = np.zeros((1080, 2400, 3), dtype=np.uint8)
        self.strat = DeploymentStrategy(self.mock_dev, MagicMock(), MagicMock())

    def test_south_rescue_triggers_when_no_south_targets_but_high_loot_and_goblins(self):
        """(a) 0 objetivos iniciales en Sur + botín alto + duendes suficientes -> dispara paneo de rescate al Sur."""
        screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        fake_rr = MagicMock()
        fake_rr.read_enemy_loot.return_value = {"gold": 250_000, "elixir": 220_000, "dark_elixir": 1_000}
        self.strat._resource_reader = fake_rr

        cfg = {
            "attack": {
                "enable_camera_pan": True,
                "enable_full_cross_pan": False,
                "min_unreached_targets_for_pan": 1,
                "zone_attack_flanks": ["north", "south", "east", "west"],
                "two_phase_sneaky_enabled": False,
                "south_rescue_enabled": True,
                "south_rescue_min_loot": 400_000,
                "south_rescue_min_goblins": 15,
            }
        }
        called_zones = []

        def fake_zone_exec(zone_name, deployed_drops_log, **kwargs):
            called_zones.append(zone_name)
            if zone_name == "CENTRO":
                return 8, []  # 0 objetivos pendientes en ningún flanco
            if zone_name == "SUR":
                deployed_drops_log.append({"zone": "SUR", "building": "storage_gold", "center": (1200, 700), "drop": (1200, 740), "quota": 6})
                return 6, []
            return 0, []

        with patch("attack.deployment_strategy.SETTINGS", cfg), \
             patch.object(self.strat, "_execute_single_zone_quota_deploy", side_effect=fake_zone_exec), \
             patch.object(self.strat, "_pan_flank") as mock_pan, \
             patch.object(self.strat, "_wait_after_pan"), \
             patch("attack.deployment_strategy.HumanBehavior.sleep_jittered"):
            ok = self.strat._deploy_by_structure_quotas(detections=[], screen_centered=screen)

        self.assertTrue(ok)
        self.assertEqual(called_zones, ["CENTRO", "SUR"])
        mock_pan.assert_any_call("south")
        mock_pan.assert_any_call("south", reverse=True)

    def test_south_rescue_skipped_on_low_loot_ocr_none_or_low_goblins(self):
        """(b) Botín bajo, OCR en None o duendes insuficientes/agotados -> NO dispara paneo de rescate."""
        screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        fake_rr = MagicMock()
        self.strat._resource_reader = fake_rr

        cfg = {
            "attack": {
                "enable_camera_pan": True,
                "enable_full_cross_pan": False,
                "min_unreached_targets_for_pan": 1,
                "zone_attack_flanks": ["north", "south", "east", "west"],
                "two_phase_sneaky_enabled": False,
                "south_rescue_enabled": True,
                "south_rescue_min_loot": 400_000,
                "south_rescue_min_goblins": 15,
            }
        }

        def _run_case(loot_val, remaining_goblins):
            fake_rr.read_enemy_loot.return_value = loot_val
            called = []

            def fake_exec(zone_name, deployed_drops_log, **kwargs):
                called.append(zone_name)
                if zone_name == "CENTRO":
                    self.strat._troop_inventory["goblins"] = remaining_goblins
                return 8, []

            with patch("attack.deployment_strategy.SETTINGS", cfg), \
                 patch.object(self.strat, "_execute_single_zone_quota_deploy", side_effect=fake_exec), \
                 patch.object(self.strat, "_pan_flank") as mock_pan:
                self.strat._deploy_by_structure_quotas(detections=[], screen_centered=screen)
            self.assertEqual(called, ["CENTRO"])
            mock_pan.assert_not_called()

        # 1. Botín bajo (< 400k)
        _run_case({"gold": 120_000, "elixir": 150_000, "dark_elixir": 500}, 40)
        # 2. OCR devuelve None
        _run_case({"gold": None, "elixir": 300_000, "dark_elixir": 500}, 40)
        # 3. Duendes insuficientes (< 15) o agotados (0)
        _run_case({"gold": 300_000, "elixir": 300_000, "dark_elixir": 500}, 10)
        _run_case({"gold": 300_000, "elixir": 300_000, "dark_elixir": 500}, 0)


class TestHeroSpearheadDeployment(unittest.TestCase):
    def setUp(self):
        self.mock_device = MagicMock()
        self.mock_device.width = 2400
        self.mock_device.height = 1080
        self.mock_device.d = MagicMock()
        self.mock_vision = MagicMock()
        self.mock_army = MagicMock()
        self.strategy = DeploymentStrategy(self.mock_device, self.mock_vision, self.mock_army)

    @patch("attack.deployment_strategy.SETTINGS")
    def test_deploy_heroes_and_trigger_abilities(self, mock_settings):
        """Verifica que despliega los 4 héroes y toca inmediatamente sus slots para activar habilidades."""
        mock_settings.get.side_effect = lambda k, d=None: {
            "attack": {
                "use_heroes": True,
                "instant_hero_abilities": True,
            }
        }.get(k, d if d is not None else {})

        dummy_screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        self.mock_device.screenshot.return_value = dummy_screen
        self.strategy.army.find_all_heroes_in_battle_bar = MagicMock(return_value={
            "king": (920, 960),
            "queen": (1070, 970),
            "warden": (1230, 950),
            "champion": (1370, 950),
        })

        deployed_count = self.strategy._deploy_heroes_spearhead(1400, 500, 138, 845)

        self.assertEqual(deployed_count, 4)
        self.assertTrue(self.strategy._heroes_deployed_in_battle)

        slot_taps = [call for call in self.mock_device.tap.call_args_list]
        self.assertGreaterEqual(len(slot_taps), 8)

        drop_clicks = [call for call in self.mock_device.d.click.call_args_list]
        self.assertEqual(len(drop_clicks), 4)

    @patch("attack.deployment_strategy.SETTINGS")
    def test_heroes_deploy_only_once_per_battle(self, mock_settings):
        """Verifica que los héroes no se vuelven a desplegar en fases subsecuentes."""
        mock_settings.get.side_effect = lambda k, d=None: {
            "attack": {"use_heroes": True}
        }.get(k, d if d is not None else {})

        self.strategy._heroes_deployed_in_battle = True
        count = self.strategy._deploy_heroes_spearhead(1200, 500, 138, 845)
        self.assertEqual(count, 0)


class TestSuperWallBreakerSelection(unittest.TestCase):
    def test_swb_graceful_fallback(self):
        """Verifica que si no hay SWB en la barra, _ensure_super_wall_breaker_selected retorne False."""
        mock_dev = MagicMock()
        mock_dev.width = 2400
        mock_dev.height = 1080
        mock_dev.screenshot.return_value = np.zeros((1080, 2400, 3), dtype=np.uint8)

        strat = DeploymentStrategy(mock_dev, MagicMock(), MagicMock())
        strat.army.find_super_wall_breaker_in_battle_bar.return_value = None
        selected = strat._ensure_super_wall_breaker_selected(force_rescan=True)
        self.assertFalse(selected, "Debe retornar False cuando no hay SWB")

    def test_swb_selected_success(self):
        """Verifica que si hay SWB en la barra, lo seleccione y retorne True."""
        mock_dev = MagicMock()
        mock_dev.width = 2400
        mock_dev.height = 1080
        mock_dev.screenshot.return_value = np.zeros((1080, 2400, 3), dtype=np.uint8)

        strat = DeploymentStrategy(mock_dev, MagicMock(), MagicMock())
        strat.army.find_super_wall_breaker_in_battle_bar.return_value = (520, 930)
        selected = strat._ensure_super_wall_breaker_selected(force_rescan=True)
        self.assertTrue(selected, "Debe retornar True cuando detecta SWB")
        mock_dev.tap.assert_called_with(520, 930)


class TestFase2ASettleAndFlankROI(unittest.TestCase):
    """Pruebas unitarias para Fase 2A + 2B: settle sin capturas, filtro ROI de flancos y omisión de último retorno."""

    def test_wait_after_pan_skips_frame_settle_check_when_disabled(self):
        mock_dev = MagicMock()
        mock_dev.is_mock = False
        mock_dev.width = 2400
        mock_dev.height = 1080
        mock_dev.wait_camera_settled = MagicMock(return_value=True)

        strat = DeploymentStrategy(mock_dev, MagicMock(), MagicMock())
        cfg = {"camera": {"use_frame_settle_check": False, "pan_settle_min_sec": 0.28, "pan_settle_max_sec": 0.42}}
        with patch("attack.deployment_strategy.SETTINGS", cfg), \
             patch("attack.deployment_strategy.HumanBehavior.sleep_range") as mock_sleep_range:
            strat._wait_after_pan()

        mock_dev.wait_camera_settled.assert_not_called()
        mock_sleep_range.assert_called_once_with(0.28, 0.42)

    def test_flank_roi_skips_low_value_flanks_and_last_reciprocal_return(self):
        mock_dev = MagicMock()
        mock_dev.is_mock = True
        mock_dev.width = 2400
        mock_dev.height = 1080
        mock_dev.screenshot.return_value = np.zeros((1080, 2400, 3), dtype=np.uint8)

        strat = DeploymentStrategy(mock_dev, MagicMock(), MagicMock())
        strat._offered_loot = {"gold": 800_000, "elixir": 800_000, "dark_elixir": 5_000}

        # Inventario sin saltos ni SWB: Norte solo tiene 1 recolector (omitido), Sur tiene 2 recolectores (visitado, sin retorno recíproco)
        unreached = [
            Detection("collector_gold", 0.9, (1200, 100, 1250, 150), (1225, 125)),  # Norte: 1 recolector -> omitido
            Detection("collector_elixir", 0.9, (1100, 920, 1150, 970), (1125, 945)),  # Sur #1
            Detection("collector_dark", 0.9, (1300, 930, 1350, 980), (1325, 955)),    # Sur #2 -> visitado
        ]

        strat._reset_battle_inventory = MagicMock(return_value={"goblins": 40, "swb": 0, "jump": 0, "haste": 0})
        strat._execute_single_zone_quota_deploy = MagicMock(
            side_effect=[
                (4, unreached),  # CENTRO
                (4, []),         # SUR
            ]
        )
        strat._pan_flank = MagicMock()
        strat._check_interzone_dloot_exit = MagicMock(return_value=False)
        strat._save_quota_attack_debug_image = MagicMock()

        cfg = {
            "attack": {
                "enable_camera_pan": True,
                "enable_full_cross_pan": False,
                "two_phase_sneaky_enabled": False,
                "min_remaining_loot_for_flank_pan": 220000,
                "zone_attack_flanks": ["north", "south", "east", "west"],
            }
        }
        with patch("attack.deployment_strategy.SETTINGS", cfg), \
             patch("attack.deployment_strategy.jump_planner.classify_unreached_by_flank", return_value={
                 "north": [unreached[0]],
                 "south": [unreached[1], unreached[2]],
                 "east": [],
                 "west": [],
             }):
            strat._troop_inventory = {"goblins": 40, "swb": 0, "jump": 0, "haste": 0}
            ok = strat._deploy_by_structure_quotas(
                detections=unreached,
                green_hull=np.array([[100, 100], [2300, 100], [2300, 900], [100, 900]], dtype=np.int32),
                screen_size=(2400, 1080),
                screen_centered=np.zeros((1080, 2400, 3), dtype=np.uint8),
            )

        self.assertTrue(ok)
        # Solo debe panear hacia 'south' y NO hacer retorno recíproco (solo 1 llamada a _pan_flank)
        strat._pan_flank.assert_called_once_with("south")

    def test_interzone_dloot_does_not_abort_when_flanks_pending_and_goblins_available(self):
        """Entre flancos, dLoot/6s bajo NO aborta si quedan flancos y goblins >= 10, pero SÍ aborta si botín < umbral."""
        mock_dev = MagicMock()
        mock_dev.width = 2400
        mock_dev.height = 1080
        dummy_scr = np.zeros((1080, 2400, 3), dtype=np.uint8)
        strat = DeploymentStrategy(mock_dev, MagicMock(), MagicMock())
        strat._troop_inventory = {"goblins": 35, "swb": 0, "jump": 0, "haste": 0}
        strat._offered_loot = {"gold": 1_000_000, "elixir": 1_000_000, "dark_elixir": 5_000}
        strat._battle_start_ts = 100.0
        strat._loot_ge_window = [(110.0, 1_500_000)]

        fake_rr = MagicMock()
        # 1) dLoot/6s = 1,500,000 - 1,490,000 = 10,000 (< 55,000), pero quedan flancos y 35 goblins -> NO aborta
        # 2) Botín cae a 150,000 (< 220,000 umbral) -> SÍ aborta
        fake_rr.read_enemy_loot = MagicMock(side_effect=[
            {"gold": 745_000, "elixir": 745_000, "dark_elixir": 4_000},
            {"gold": 75_000, "elixir": 75_000, "dark_elixir": 500},
        ])
        strat._get_resource_reader = MagicMock(return_value=fake_rr)

        cfg = {"attack": {"enable_dloot_exit": True, "min_loot_rate_6s": 55000, "min_remaining_loot_for_flank_pan": 220000}}
        with patch("attack.deployment_strategy.SETTINGS", cfg), \
             patch("attack.deployment_strategy.time.monotonic", return_value=120.0):
            aborted_pending = strat._check_interzone_dloot_exit("ESTE", screen=dummy_scr, has_pending_flanks=True)
            self.assertFalse(aborted_pending)
            self.assertFalse(strat._dloot_early_exit)

            aborted_low_abs = strat._check_interzone_dloot_exit("ESTE", screen=dummy_scr, has_pending_flanks=True)
            self.assertTrue(aborted_low_abs)
            self.assertTrue(strat._dloot_early_exit)

    def test_fast_deploy_uses_fast_tap_for_collectors_and_hold_burst_for_storages(self):
        """Con fast_deploy_enabled=True, cuotas <=3 usan fast_tap y cuotas >=4 usan hold_burst."""
        from core.device import Device
        dev = Device(serial="test")
        dev.is_mock = False
        dev.width = 2400
        dev.height = 1080
        dev.fast_tap = MagicMock()
        dev.hold_burst = MagicMock()
        dev.raw_tap = MagicMock()
        dev.tap = MagicMock()
        screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        dev.screenshot = MagicMock(return_value=screen)

        strat = DeploymentStrategy(dev, MagicMock(), MagicMock())
        strat._troop_inventory = {"goblins": 40, "swb": 0, "jump": 0, "haste": 0}
        strat._cached_goblin_slot_pos = (420, 960)
        strat._ensure_goblins_selected = MagicMock(return_value=True)
        strat._is_goblin_slot_exhausted = MagicMock(return_value=False)

        targets = [
            Detection("storage_gold", 0.95, (720, 480, 770, 530), (745, 505)),   # cuota 6 -> hold_burst
            Detection("collector_gold", 0.95, (720, 320, 770, 370), (745, 345)), # cuota 2 -> fast_tap x2
        ]
        green_rect = np.array([[650, 200], [1750, 200], [1750, 750], [650, 750]], dtype=np.int32)
        red_rect = np.array([[850, 320], [1550, 320], [1550, 680], [850, 680]], dtype=np.int32)

        cfg = {
            "attack": {
                "fast_deploy_enabled": True,
                "max_deploy_dist_tier0_px": 600,
                "use_super_wall_breakers": False,
                "use_heroes": False,
                "haste_per_breach": 0,
                "verify_red_zone_bounce": False,
                "boundary_detection_mode": "canonical_diamond",
            }
        }
        with patch("attack.deployment_strategy.SETTINGS", cfg), \
             patch("attack.deployment_strategy.get_detector", return_value=MagicMock(is_ready=lambda: True)), \
             patch.object(strat, "_resolve_deploy_mask_for_screen", return_value=(None, None)), \
             patch("time.sleep"):
            deployed, _ = strat._execute_single_zone_quota_deploy(
                zone_name="CENTRO",
                deployed_drops_log=[],
                skip_spells=True,
                precomputed_screen=screen,
                precomputed_detections=targets,
                precomputed_green=green_rect,
                precomputed_red=red_rect,
            )

        self.assertEqual(deployed, 8)
        dev.hold_burst.assert_called_once()
        self.assertEqual(dev.hold_burst.call_args.kwargs.get("count"), 6)
        self.assertEqual(dev.fast_tap.call_count, 2)

    def test_f1_cached_cv_ops_preserves_legal_drop_verdicts_and_sanitized_mask(self):
        """F1: perf.cache_cv_ops=True produce los mismos drops que False y cachea _sanitize_deploy_mask."""
        import random
        import cv2
        from attack.deployment_strategy import clear_cv_caches, _sanitize_deploy_mask

        screen = np.full((1080, 2400, 3), 50, dtype=np.uint8)
        clean_mask = np.zeros((1080, 2400), dtype=np.uint8)
        clean_mask[320:680, 850:1550] = 1

        targets = [
            Detection("storage_gold", 0.95, (720, 480, 770, 530), (745, 505)),
            Detection("collector_gold", 0.95, (720, 320, 770, 370), (745, 345)),
        ]
        green_rect = np.array([[650, 200], [1750, 200], [1750, 750], [650, 750]], dtype=np.int32)
        red_rect = np.array([[850, 320], [1550, 320], [1550, 680], [850, 680]], dtype=np.int32)

        def _run(cache_enabled: bool):
            dev = MagicMock()
            dev.is_mock = True
            dev.width = 2400
            dev.height = 1080
            dev.screenshot.return_value = screen
            army = MagicMock()
            army.find_goblin_in_battle_bar.return_value = (450, 990)
            strat = DeploymentStrategy(dev, MagicMock(), army)
            strat._troop_inventory = {"goblins": 40, "swb": 0, "jump": 0, "haste": 0}
            strat._initial_troop_inventory = dict(strat._troop_inventory)
            drops_log = []
            cfg = {
                "attack": {
                    "fast_deploy_enabled": True,
                    "max_deploy_dist_tier0_px": 600,
                    "use_super_wall_breakers": False,
                    "use_heroes": False,
                    "haste_per_breach": 0,
                    "verify_red_zone_bounce": False,
                    "boundary_detection_mode": "canonical_diamond",
                },
                "perf": {"cache_cv_ops": cache_enabled},
            }
            random.seed(42)
            with patch("attack.deployment_strategy.SETTINGS", cfg), \
                 patch("attack.deployment_strategy.get_detector", return_value=MagicMock(is_ready=lambda: True)), \
                 patch.object(strat, "_resolve_deploy_mask_for_screen", return_value=(clean_mask, None)), \
                 patch("time.sleep"):
                deployed, unreached = strat._execute_single_zone_quota_deploy(
                    zone_name="CENTRO",
                    deployed_drops_log=drops_log,
                    skip_spells=True,
                    precomputed_screen=screen,
                    precomputed_detections=targets,
                    precomputed_green=green_rect,
                    precomputed_red=red_rect,
                )
            return deployed, len(unreached), drops_log

        clear_cv_caches()
        res_off = _run(False)
        clear_cv_caches()
        res_on = _run(True)
        self.assertEqual(res_off, res_on)

        # Verificar caché de _sanitize_deploy_mask
        clear_cv_caches()
        with patch("attack.deployment_strategy.SETTINGS", {"perf": {"cache_cv_ops": True}}):
            with patch("attack.deployment_strategy.cv2.distanceTransform", wraps=cv2.distanceTransform) as spy_dt:
                r1 = _sanitize_deploy_mask(clean_mask)
                r2 = _sanitize_deploy_mask(clean_mask.copy())
                self.assertIsNotNone(r1)
                self.assertIs(r1, r2)
                self.assertEqual(spy_dt.call_count, 1)

    def test_progress_base_tier0_uses_nearest_legal_pocket_and_420px_limit(self):
        """
        Aldea de progreso: almacén tier=0 con borde exterior > 300 px y hueco legal interno < 60 px.
        Debe elegir el drop interno cercano y desplegar sin omitirlo.
        """
        import copy
        from types import SimpleNamespace
        from attack.deployment_strategy import DeploymentStrategy, SETTINGS, clear_cv_caches
        from vision.yolo_detector import Detection

        strat = DeploymentStrategy.__new__(DeploymentStrategy)
        strat.device = MagicMock()
        strat.device.is_mock = True
        strat.device.width = 2400
        strat.device.height = 1080
        strat.device.screenshot.return_value = np.zeros((1080, 2400, 3), dtype=np.uint8)
        strat.army = None
        strat.target_resource = "all"
        strat.include_town_hall = True
        strat._troop_inventory = {"goblins": 40, "swb": 0, "jump": 0, "haste": 0}
        strat._cached_goblin_slot_pos = (450, 990)
        strat._goblins_currently_active = True
        strat._swb_currently_active = False
        strat._used_jump_points = []
        strat._active_jumps = []
        strat._opened_breaches = set()
        strat._opened_wall_breaches = []
        strat._frozen_deploy_masks = {}
        strat._combat_zones = set()
        strat._heroes_deployed_in_battle = True
        strat.has_red_zone_warning = MagicMock(return_value=False)
        strat._is_goblin_slot_exhausted = MagicMock(return_value=False)
        strat._raw_click = MagicMock()

        screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        # Borde exterior lejano (> 350 px del almacén en (1200, 450))
        red_rect = np.array([[750, 200], [1650, 200], [1650, 720], [750, 720]], dtype=np.int32)
        green_rect = np.array([[720, 175], [1680, 175], [1680, 745], [720, 745]], dtype=np.int32)

        # Máscara DeployZone: zona prohibida (255) dentro de [750..1650, 200..720],
        # pero con un hueco legal interno (0) de 50x50 px justo al lado del almacén (< 60 px).
        clean_mask = np.zeros((1080, 2400), dtype=np.uint8)
        clean_mask[200:721, 750:1651] = 255
        clean_mask[425:475, 1110:1160] = 0  # centro del hueco en (1135, 450) -> 65 px; borde derecho en x=1159 -> 41 px!

        storage = Detection(
            cls_name="storage_gold",
            confidence=0.95,
            bbox_xyxy=(1180, 430, 1220, 470),
            center=(1200, 450),
        )
        # Simular raycast tier=0 que devolvió drop en el borde exterior (> 300 px)
        acc_target = SimpleNamespace(detection=storage, tier=0, drop_point=(720, 450), first_wall_point=None)
        acc_res = SimpleNamespace(targets=[acc_target], wall_mask_empty=False, tier_counts={0: 1, 1: 0, 2: 0})
        acc_map = {id(storage): acc_target}

        cfg = copy.deepcopy(SETTINGS)
        cfg["attack"]["verify_red_zone_bounce"] = False
        cfg["attack"]["use_heroes"] = False
        cfg["attack"]["use_super_wall_breakers"] = False
        cfg["attack"]["haste_per_breach"] = 0
        cfg["attack"]["max_deploy_dist_tier0_px"] = 420
        cfg["attack"]["max_deploy_dist_enclosed_px"] = 200

        drops_log = []
        clear_cv_caches()
        with patch("attack.deployment_strategy.SETTINGS", cfg), \
             patch("attack.deployment_strategy.get_detector", return_value=MagicMock(is_ready=lambda: True)), \
             patch.object(strat, "_freeze_clean_deploy_mask", return_value=clean_mask), \
             patch.object(strat, "_resolve_deploy_mask_for_screen", return_value=(clean_mask, None)), \
             patch.object(strat, "_classify_zone_accessibility", return_value=(acc_res, acc_map)), \
             patch("time.sleep"):
            deployed, unreached = strat._execute_single_zone_quota_deploy(
                zone_name="CENTRO",
                deployed_drops_log=drops_log,
                skip_spells=True,
                precomputed_screen=screen,
                precomputed_detections=[storage],
                precomputed_green=green_rect,
                precomputed_red=red_rect,
            )

        self.assertGreater(deployed, 0, "El almacén tier=0 en aldea de progreso no debe omitirse")
        self.assertEqual(len(unreached), 0)
        self.assertEqual(len(drops_log), 1)
        drop_pt = drops_log[0]["drop"]
        drop_dist = float(np.hypot(drop_pt[0] - 1200, drop_pt[1] - 450))
        self.assertLess(drop_dist, 75.0, f"Debe elegir el hueco legal interno cercano, pero eligió {drop_pt} (dist={drop_dist:.1f})")


if __name__ == "__main__":
    unittest.main()

