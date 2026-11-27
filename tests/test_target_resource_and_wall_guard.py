"""
tests/test_target_resource_and_wall_guard.py
Pruebas unitarias para:
1. wall_upgrade_enabled en config/settings.json y su respeto antes de invocar wall_upgrader en state_machine.
2. target_resource ("all", "gold", "elixir", "dark") con mínimos individuales en resource_reader.
3. Filtrado de objetivos YOLO en deployment_strategy según target_resource y flag opcional include_town_hall.
"""
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from core.config import SETTINGS, load_settings
from core.state_machine import ClashStateMachine, BotState
from vision.resource_reader import ResourceReader
from vision.yolo_detector import Detection
import attack.deployment_strategy as ds_mod
from attack.deployment_strategy import (
    DeploymentStrategy,
    filter_detections_by_target_resource,
)


class TestWallUpgradeGuard(unittest.TestCase):
    """Verifica que wall_upgrade_enabled sea respetado antes de invocar wall_upgrader."""

    def test_settings_json_wall_upgrade_enabled_default(self):
        """Verifica que config/settings.json tenga wall_upgrade_enabled consistente con el default del repo (True)."""
        fresh_settings = load_settings()
        econ = fresh_settings.get("economy", {})
        self.assertIn("wall_upgrade_enabled", econ)
        self.assertIsInstance(econ["wall_upgrade_enabled"], bool)
        self.assertTrue(econ["wall_upgrade_enabled"])
        self.assertEqual(econ.get("enable_wall_upgrade"), econ["wall_upgrade_enabled"])

    def test_state_machine_skips_wall_upgrader_when_disabled(self):
        """Cuando wall_upgrade_enabled es False, state_machine no invoca wall_upgrader."""
        mock_dev = MagicMock()
        mock_vis = MagicMock()
        mock_army = MagicMock()
        mock_deployer = MagicMock()
        mock_reader = MagicMock()
        mock_ledger = MagicMock()
        mock_upgrader = MagicMock()

        sm = ClashStateMachine(mock_dev, mock_vis)
        sm.army = mock_army
        sm.deployer = mock_deployer
        sm.reader = mock_reader
        sm.ledger = mock_ledger
        sm.wall_upgrader = mock_upgrader
        sm.state = BotState.MAIN_VILLAGE
        sm.ledger.tooltip_cached = True
        sm.device.screenshot.return_value = np.zeros((1080, 2400, 3), dtype=np.uint8)
        sm.reader.read_own_resources.return_value = {"gold": 24_000_000, "elixir": 24_000_000, "dark_elixir": 420_000}
        sm.army.can_start_battle.return_value = False  # Para retornar rápido

        test_econ = dict(SETTINGS.get("economy", {}))
        test_econ["wall_upgrade_enabled"] = False
        test_econ["enable_wall_upgrade"] = False

        with patch.dict(ds_mod.SETTINGS, {"economy": test_econ}):
            with patch("core.state_machine.SETTINGS", {"economy": test_econ}):
                with patch("time.sleep"):
                    sm._tick()

        # wall_upgrader no debe haber sido llamado
        mock_upgrader.upgrade_walls_sequence.assert_not_called()
        mock_ledger.get_wall_upgrade_resources_sequence.assert_not_called()

    def test_state_machine_invokes_wall_upgrader_when_enabled(self):
        """Cuando wall_upgrade_enabled es True y hay saturación, state_machine invoca wall_upgrader."""
        mock_dev = MagicMock()
        mock_vis = MagicMock()
        mock_army = MagicMock()
        mock_deployer = MagicMock()
        mock_reader = MagicMock()
        mock_ledger = MagicMock()
        mock_upgrader = MagicMock()

        mock_ledger.get_wall_upgrade_resources_sequence.return_value = ["gold", "elixir"]
        mock_upgrader.upgrade_walls_sequence.return_value = {"gold": True, "elixir": True}

        sm = ClashStateMachine(mock_dev, mock_vis)
        sm.army = mock_army
        sm.deployer = mock_deployer
        sm.reader = mock_reader
        sm.ledger = mock_ledger
        sm.wall_upgrader = mock_upgrader
        sm.state = BotState.MAIN_VILLAGE
        sm.ledger.tooltip_cached = True
        sm.device.screenshot.return_value = np.zeros((1080, 2400, 3), dtype=np.uint8)
        sm.reader.read_own_resources.return_value = {"gold": 24_000_000, "elixir": 24_000_000, "dark_elixir": 420_000}

        test_econ = dict(SETTINGS.get("economy", {}))
        test_econ["wall_upgrade_enabled"] = True
        test_econ["enable_wall_upgrade"] = True

        with patch("core.state_machine.SETTINGS", {"economy": test_econ}):
            sm._tick()

        mock_ledger.get_wall_upgrade_resources_sequence.assert_called_once()
        mock_upgrader.upgrade_walls_sequence.assert_called_once_with(["gold", "elixir"])


class TestResourceReaderTargetResourceFiltering(unittest.TestCase):
    """Verifica el filtrado de rivales por target_resource y mínimos individuales en resource_reader."""

    def test_target_resource_gold(self):
        """target_resource='gold' aprueba rival solo si gold >= min_gold."""
        criteria = {
            "target_resource": "gold",
            "min_gold": 800_000,
            "min_elixir": 800_000,
            "min_dark_elixir": 7_000,
        }
        # Oro alto, elixir y oscuro bajos -> APROBADO
        loot_ok = {"gold": 850_000, "elixir": 100_000, "dark_elixir": 1_000}
        self.assertTrue(ResourceReader.meets_attack_criteria(loot_ok, criteria_override=criteria))

        # Oro bajo, elixir y oscuro millonarios -> RECHAZADO (porque busca oro)
        loot_fail = {"gold": 750_000, "elixir": 1_500_000, "dark_elixir": 20_000}
        self.assertFalse(ResourceReader.meets_attack_criteria(loot_fail, criteria_override=criteria))

    def test_target_resource_elixir(self):
        """target_resource='elixir' aprueba rival solo si elixir >= min_elixir."""
        criteria = {
            "target_resource": "elixir",
            "min_gold": 800_000,
            "min_elixir": 800_000,
            "min_dark_elixir": 7_000,
        }
        # Elixir alto, oro y oscuro bajos -> APROBADO
        loot_ok = {"gold": 100_000, "elixir": 950_000, "dark_elixir": 1_000}
        self.assertTrue(ResourceReader.meets_attack_criteria(loot_ok, criteria_override=criteria))

        # Elixir bajo, oro y oscuro millonarios -> RECHAZADO
        loot_fail = {"gold": 1_500_000, "elixir": 700_000, "dark_elixir": 20_000}
        self.assertFalse(ResourceReader.meets_attack_criteria(loot_fail, criteria_override=criteria))

    def test_target_resource_dark(self):
        """target_resource='dark' aprueba rival solo si dark >= min_dark."""
        criteria = {
            "target_resource": "dark",
            "min_gold": 800_000,
            "min_elixir": 800_000,
            "min_dark_elixir": 7_000,
        }
        # Oscuro alto, oro y elixir bajos -> APROBADO
        loot_ok = {"gold": 50_000, "elixir": 50_000, "dark_elixir": 8_500}
        self.assertTrue(ResourceReader.meets_attack_criteria(loot_ok, criteria_override=criteria))

        # Oscuro bajo, oro y elixir millonarios -> RECHAZADO
        loot_fail = {"gold": 1_500_000, "elixir": 1_500_000, "dark_elixir": 5_000}
        self.assertFalse(ResourceReader.meets_attack_criteria(loot_fail, criteria_override=criteria))

    def test_target_resource_dark_alias_and_min_dark(self):
        """Soporta tanto 'dark' como 'dark_elixir' y clave 'min_dark'."""
        criteria = {
            "target_resource": "dark_elixir",
            "min_dark": 6_000,
        }
        loot = {"gold": 0, "elixir": 0, "dark": 7_000}
        self.assertTrue(ResourceReader.meets_attack_criteria(loot, criteria_override=criteria))

    def test_target_resource_all_multi_condition(self):
        """target_resource='all' exige que se cumplan conditions_required (2 de 3)."""
        criteria = {
            "target_resource": "all",
            "min_gold": 800_000,
            "min_elixir": 800_000,
            "min_dark_elixir": 7_000,
            "conditions_required": 2,
        }
        # 2 de 3 cumplidas (oro y elixir) -> APROBADO
        loot_2 = {"gold": 850_000, "elixir": 850_000, "dark_elixir": 1_000}
        self.assertTrue(ResourceReader.meets_attack_criteria(loot_2, criteria_override=criteria))

        # Solo 1 cumplida (oro) -> RECHAZADO
        loot_1 = {"gold": 850_000, "elixir": 200_000, "dark_elixir": 1_000}
        self.assertFalse(ResourceReader.meets_attack_criteria(loot_1, criteria_override=criteria))

    def test_min_loot_dictionary_support(self):
        """Soporta el formato nested min_loot: {gold: ..., elixir: ..., dark: ...}."""
        criteria = {
            "target_resource": "gold",
            "min_loot": {
                "gold": 600_000,
                "elixir": 600_000,
                "dark": 5_000,
            },
        }
        loot = {"gold": 650_000, "elixir": 0, "dark": 0}
        self.assertTrue(ResourceReader.meets_attack_criteria(loot, criteria_override=criteria))

    def test_empty_or_none_loot(self):
        """Retorna False si el botín es None o diccionario vacío."""
        self.assertFalse(ResourceReader.meets_attack_criteria(None))
        self.assertFalse(ResourceReader.meets_attack_criteria({}))


class TestYoloTargetFiltering(unittest.TestCase):
    """Verifica el filtrado de objetivos YOLO en deployment_strategy según target_resource y include_town_hall."""

    def setUp(self):
        self.detections = [
            Detection("storage_gold", 0.95, (100, 100, 150, 150), (125, 125)),
            Detection("collector_gold", 0.90, (200, 100, 250, 150), (225, 125)),
            Detection("storage_elixir", 0.92, (300, 100, 350, 150), (325, 125)),
            Detection("collector_elixir", 0.88, (400, 100, 450, 150), (425, 125)),
            Detection("storage_dark", 0.97, (500, 100, 550, 150), (525, 125)),
            Detection("collector_dark", 0.85, (600, 100, 650, 150), (625, 125)),
            Detection("town_hall", 0.99, (700, 100, 800, 200), (750, 150)),
        ]

    def test_filter_gold_with_town_hall(self):
        """target_resource='gold' con include_town_hall=True conserva solo oro y TH."""
        filtered = filter_detections_by_target_resource(
            self.detections, target_resource="gold", include_town_hall=True
        )
        classes = [d.cls_name for d in filtered]
        self.assertEqual(classes, ["storage_gold", "collector_gold", "town_hall"])

    def test_filter_gold_without_town_hall(self):
        """target_resource='gold' con include_town_hall=False excluye town_hall."""
        filtered = filter_detections_by_target_resource(
            self.detections, target_resource="gold", include_town_hall=False
        )
        classes = [d.cls_name for d in filtered]
        self.assertEqual(classes, ["storage_gold", "collector_gold"])

    def test_filter_elixir_with_and_without_town_hall(self):
        """target_resource='elixir' conserva elixir y respeta el flag include_town_hall."""
        with_th = filter_detections_by_target_resource(
            self.detections, target_resource="elixir", include_town_hall=True
        )
        self.assertEqual([d.cls_name for d in with_th], ["storage_elixir", "collector_elixir", "town_hall"])

        without_th = filter_detections_by_target_resource(
            self.detections, target_resource="elixir", include_town_hall=False
        )
        self.assertEqual([d.cls_name for d in without_th], ["storage_elixir", "collector_elixir"])

    def test_filter_dark_with_and_without_town_hall(self):
        """target_resource='dark' conserva oscuro y respeta el flag include_town_hall."""
        with_th = filter_detections_by_target_resource(
            self.detections, target_resource="dark", include_town_hall=True
        )
        self.assertEqual([d.cls_name for d in with_th], ["storage_dark", "collector_dark", "town_hall"])

        without_th = filter_detections_by_target_resource(
            self.detections, target_resource="dark", include_town_hall=False
        )
        self.assertEqual([d.cls_name for d in without_th], ["storage_dark", "collector_dark"])

    def test_filter_all_resources(self):
        """target_resource='all' conserva todos los recursos y respeta include_town_hall."""
        all_with_th = filter_detections_by_target_resource(
            self.detections, target_resource="all", include_town_hall=True
        )
        self.assertEqual(len(all_with_th), 7)

        all_without_th = filter_detections_by_target_resource(
            self.detections, target_resource="all", include_town_hall=False
        )
        self.assertEqual(len(all_without_th), 6)
        self.assertNotIn("town_hall", [d.cls_name for d in all_without_th])

    def test_filter_dict_detections_compatibility(self):
        """Soporta diccionarios con clave 'cls_name' de forma transparente."""
        dict_dets = [
            {"cls_name": "storage_gold", "center": (100, 100)},
            {"cls_name": "storage_elixir", "center": (200, 200)},
            {"cls_name": "town_hall", "center": (300, 300)},
        ]
        res = filter_detections_by_target_resource(dict_dets, target_resource="gold", include_town_hall=False)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["cls_name"], "storage_gold")

    def test_deployment_strategy_instance_filtering(self):
        """Verifica que DeploymentStrategy inicializa y aplica target_resource e include_town_hall."""
        mock_dev = MagicMock()
        mock_vis = MagicMock()
        mock_army = MagicMock()

        custom_settings = dict(SETTINGS)
        custom_settings["attack"] = dict(SETTINGS.get("attack", {}))
        custom_settings["attack"]["target_resource"] = "dark"
        custom_settings["attack"]["include_town_hall"] = False

        with patch.dict(ds_mod.SETTINGS, custom_settings):
            strat = DeploymentStrategy(mock_dev, mock_vis, mock_army)
            self.assertEqual(strat.target_resource, "dark")
            self.assertFalse(strat.include_town_hall)

            filtered = strat.filter_detections_by_target_resource(self.detections)
            classes = [d.cls_name for d in filtered]
            self.assertEqual(classes, ["storage_dark", "collector_dark"])

    @patch.object(ds_mod, "compute_adaptive_jump_targets_from_detections", return_value=[(1100, 480)])
    def test_deploy_strategic_spells_filters_targets_by_resource(self, mock_adaptive_jump):
        """Verifica que _deploy_strategic_spells_centered filtre las detecciones según target_resource."""
        mock_dev = MagicMock()
        mock_vis = MagicMock()
        mock_army = MagicMock()

        strat = DeploymentStrategy(mock_dev, mock_vis, mock_army)
        strat.target_resource = "gold"
        strat.include_town_hall = False
        strat._troop_inventory["jump"] = 2
        strat._troop_inventory["haste"] = 1

        screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        with patch.object(strat, "_ensure_spell_selected", return_value=True):
            strat._deploy_strategic_spells_centered(
                screen=screen,
                precomputed_detections=self.detections,
            )

        # compute_adaptive_jump_targets_from_detections debe haber recibido solo detecciones de oro (sin TH ni elixir ni oscuro)
        called_dets = mock_adaptive_jump.call_args[0][0]
        called_classes = [d.cls_name for d in called_dets]
        self.assertEqual(called_classes, ["storage_gold", "collector_gold"])

    @patch("attack.deployment_strategy.detect_village_boundary")
    def test_execute_single_zone_quota_deploy_filters_targets_by_resource(self, mock_detect_bnd):
        """Verifica que _execute_single_zone_quota_deploy filtre los objetivos por recurso."""
        mock_dev = MagicMock()
        mock_vis = MagicMock()
        mock_army = MagicMock()

        strat = DeploymentStrategy(mock_dev, mock_vis, mock_army)
        strat.target_resource = "dark"
        strat.include_town_hall = True

        fake_contour = np.array([[100, 100], [2000, 100], [2000, 900], [100, 900]], dtype=np.int32)
        mock_detect_bnd.return_value = (fake_contour, fake_contour)

        screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        deployed_log = []

        with patch.object(strat, "_ensure_goblins_selected", return_value=True):
            total_deployed, unreached = strat._execute_single_zone_quota_deploy(
                zone_name="CENTRO",
                deployed_drops_log=deployed_log,
                skip_spells=True,
                precomputed_screen=screen,
                precomputed_detections=self.detections,
                precomputed_green=fake_contour,
                precomputed_red=fake_contour,
            )

        # Los objetivos evaluados (alcanzados o pendientes) deben ser únicamente de tipo dark o TH
        evaluated_classes = {entry["building"] for entry in deployed_log} | {d.cls_name for d in unreached}
        self.assertEqual(evaluated_classes, {"storage_dark", "collector_dark", "town_hall"})


if __name__ == "__main__":
    unittest.main()
