"""
tests/test_wall_upgrader.py
Suite de validación exhaustiva para el módulo de mejora de muros generalizado:
1. Validación de la fuente única de verdad oficial (WALL_LEVEL_COSTS) niveles 1 a 19.
2. Validación de activación de Elixir estrictamente desde nivel 5 (None en 1 a 4).
3. Validación de can_afford() y get_required_resources().
4. Validación del flag is_extrapolated (True para niveles >= 20, False para <= 19).
5. Validación de transiciones (5->6, 10->11, 18->19 y dinámicas N->N+1).
6. Validación de filtro combinado (RSS + Permanente) para cobertura del 100%.
7. Validación de la plantilla global reutilizable agnóstica de nivel y fallback sin regresión 18->19.
8. Validación de evaluación dinámica de costos (blanco vs rojo).
9. Validación de integración dinámica con Ledger y SETTINGS.
"""
import os
import unittest
from unittest.mock import MagicMock, patch
import cv2
import numpy as np

from core.wall_cost_table import (
    WALL_LEVEL_COSTS,
    get_required_resources,
    can_afford,
)
from core.wall_upgrader import (
    WallUpgradeStrategy,
    WallTransition,
    WallUpgrader,
)
from core.ledger import Ledger
from core.config import PROJECT_ROOT


class TestOfficialWallCostsAndValidation(unittest.TestCase):
    """
    Pruebas rigurosas sobre la fuente oficial de verdad y reglas de recursos:
    - Niveles 1-4: elixir_cost is None.
    - Nivel 5 en adelante: requiere Oro y Elixir simultáneamente según la tabla oficial.
    - Validación can_afford y get_required_resources.
    - Flag is_extrapolated para niveles >= 20.
    """

    def test_official_table_levels_1_to_4_no_elixir(self):
        """Verifica que los niveles 1 a 4 no requieren elixir (elixir_cost is None)."""
        expected_gold = {
            1: 0,
            2: 1_000,
            3: 5_000,
            4: 10_000,
        }
        for lvl in (1, 2, 3, 4):
            self.assertIn(lvl, WALL_LEVEL_COSTS)
            row = WALL_LEVEL_COSTS[lvl]
            self.assertIsNone(row["elixir_cost"], f"Nivel {lvl} no debe requerir elixir")
            self.assertEqual(row["gold_cost"], expected_gold[lvl])

            req = get_required_resources(lvl)
            self.assertEqual(req["gold"], expected_gold[lvl])
            self.assertIsNone(req["elixir"])

    def test_official_table_levels_5_to_19_exact_costs(self):
        """
        Verifica que del nivel 5 al 19 se requiere Oro y Elixir simultáneamente
        con los valores exactos estipulados por Supercell.
        """
        official_expected = {
            5:  {"gold": 20_000,     "elixir": 20_000,     "th": 5},
            6:  {"gold": 30_000,     "elixir": 30_000,     "th": 6},
            7:  {"gold": 50_000,     "elixir": 50_000,     "th": 7},
            8:  {"gold": 75_000,     "elixir": 75_000,     "th": 8},
            9:  {"gold": 100_000,    "elixir": 100_000,    "th": 9},
            10: {"gold": 200_000,    "elixir": 200_000,    "th": 9},
            11: {"gold": 500_000,    "elixir": 500_000,    "th": 10},
            12: {"gold": 1_000_000,  "elixir": 1_000_000,  "th": 11},
            13: {"gold": 1_500_000,  "elixir": 1_500_000,  "th": 12},
            14: {"gold": 2_000_000,  "elixir": 2_000_000,  "th": 13},
            15: {"gold": 3_000_000,  "elixir": 3_000_000,  "th": 14},
            16: {"gold": 4_000_000,  "elixir": 4_000_000,  "th": 15},
            17: {"gold": 5_000_000,  "elixir": 5_000_000,  "th": 16},
            18: {"gold": 7_000_000,  "elixir": 7_000_000,  "th": 17},
            19: {"gold": 10_000_000, "elixir": 10_000_000, "th": 18},
        }

        for lvl, expected in official_expected.items():
            self.assertIn(lvl, WALL_LEVEL_COSTS)
            row = WALL_LEVEL_COSTS[lvl]
            self.assertEqual(row["gold_cost"], expected["gold"], f"Oro incorrecto para nivel {lvl}")
            self.assertEqual(row["elixir_cost"], expected["elixir"], f"Elixir incorrecto para nivel {lvl}")
            self.assertEqual(row["th_required"], expected["th"], f"TH incorrecto para nivel {lvl}")

            req = get_required_resources(lvl)
            self.assertEqual(req["gold"], expected["gold"])
            self.assertEqual(req["elixir"], expected["elixir"])

    def test_can_afford_levels_1_to_4_ignores_elixir(self):
        """Verifica que para niveles 1-4 no se rechace por falta de elixir."""
        # Nivel 2 cuesta 1,000 Oro y 0 Elixir
        self.assertTrue(can_afford(target_level=2, available_gold=1_000, available_elixir=0))
        self.assertTrue(can_afford(target_level=2, available_gold=5_000, available_elixir=0))
        # Rechaza si falta oro
        self.assertFalse(can_afford(target_level=2, available_gold=999, available_elixir=100_000))

        # Nivel 4 cuesta 10,000 Oro y 0 Elixir
        self.assertTrue(can_afford(target_level=4, available_gold=10_000, available_elixir=0))
        self.assertFalse(can_afford(target_level=4, available_gold=9_999, available_elixir=100_000))

    def test_can_afford_level_5_plus_accepts_if_either_gold_or_elixir_sufficient(self):
        """
        Verifica que can_afford() acepte correctamente una mejora de nivel 5+
        si alcanza Oro O si alcanza Elixir (lógica OR de Clash of Clans).
        Rechaza únicamente si ambos recursos son insuficientes.
        Cubre los casos benchmark solicitados: lvl 5 (20k), lvl 10 (200k), lvl 18 (7M), lvl 19 (10M).
        """
        # Nivel 5 pide 20,000 Oro o 20,000 Elixir
        # Caso 1: Oro de sobra (100M), pero Elixir insuficiente (19,999) -> ACEPTADO (alcanza con Oro)
        self.assertTrue(
            can_afford(target_level=5, available_gold=100_000_000, available_elixir=19_999),
            "Debe aceptar nivel 5 si alcanza oro aunque falte elixir"
        )
        # Caso 2: Oro insuficiente (19,999), pero Elixir de sobra (100M) -> ACEPTADO (alcanza con Elixir)
        self.assertTrue(can_afford(target_level=5, available_gold=19_999, available_elixir=100_000_000))
        # Caso 3: Elixir exacto y Oro exacto -> ACEPTADO
        self.assertTrue(can_afford(target_level=5, available_gold=20_000, available_elixir=20_000))
        # Caso 4: Ambos insuficientes -> RECHAZADO
        self.assertFalse(can_afford(target_level=5, available_gold=19_999, available_elixir=19_999))

        # Nivel 10 pide 200,000 Oro o 200,000 Elixir
        self.assertTrue(
            can_afford(target_level=10, available_gold=50_000_000, available_elixir=199_999),
            "Debe aceptar nivel 10 si alcanza oro aunque falte elixir"
        )
        self.assertTrue(can_afford(target_level=10, available_gold=199_999, available_elixir=50_000_000))
        self.assertTrue(can_afford(target_level=10, available_gold=200_000, available_elixir=200_000))
        self.assertFalse(can_afford(target_level=10, available_gold=199_999, available_elixir=199_999))

        # Nivel 12 pide 1,000,000 Oro o 1,000,000 Elixir
        self.assertTrue(can_afford(target_level=12, available_gold=50_000_000, available_elixir=999_999))
        self.assertTrue(can_afford(target_level=12, available_gold=999_999, available_elixir=50_000_000))
        self.assertTrue(can_afford(target_level=12, available_gold=1_000_000, available_elixir=1_000_000))
        self.assertFalse(can_afford(target_level=12, available_gold=999_999, available_elixir=999_999))

        # Nivel 18 pide 7,000,000 Oro o 7,000,000 Elixir
        self.assertTrue(
            can_afford(target_level=18, available_gold=100_000_000, available_elixir=6_999_999),
            "Debe aceptar nivel 18 si alcanza oro aunque falte elixir"
        )
        self.assertTrue(can_afford(target_level=18, available_gold=6_999_999, available_elixir=100_000_000))
        self.assertTrue(can_afford(target_level=18, available_gold=7_000_000, available_elixir=7_000_000))
        self.assertFalse(can_afford(target_level=18, available_gold=6_999_999, available_elixir=6_999_999))

        # Nivel 19 pide 10,000,000 Oro o 10,000,000 Elixir
        self.assertTrue(
            can_afford(target_level=19, available_gold=20_000_000, available_elixir=9_999_999),
            "Debe aceptar nivel 19 si alcanza oro aunque falte elixir"
        )
        self.assertTrue(can_afford(target_level=19, available_gold=9_999_999, available_elixir=20_000_000))
        self.assertTrue(can_afford(target_level=19, available_gold=10_000_000, available_elixir=10_000_000))
        self.assertTrue(can_afford(target_level=19, available_gold=10_000_000, available_elixir=0))
        self.assertTrue(can_afford(target_level=19, available_gold=0, available_elixir=10_000_000))
        self.assertFalse(can_afford(target_level=19, available_gold=5_000_000, available_elixir=5_000_000))
        self.assertFalse(can_afford(target_level=19, available_gold=9_999_999, available_elixir=9_999_999))

        # Opcional: require_both=True
        self.assertFalse(can_afford(target_level=19, available_gold=10_000_000, available_elixir=0, require_both=True))
        self.assertTrue(can_afford(target_level=19, available_gold=10_000_000, available_elixir=10_000_000, require_both=True))

    def test_benchmark_levels_exact_costs_in_table(self):
        """
        Valida explícitamente los niveles benchmark requeridos en la especificación:
        - Nivel 5: 20k oro, 20k elixir
        - Nivel 10: 200k oro, 200k elixir
        - Nivel 18: 7M oro, 7M elixir
        - Nivel 19: 10M oro, 10M elixir
        """
        benchmarks = {
            5: (20_000, 20_000),
            10: (200_000, 200_000),
            18: (7_000_000, 7_000_000),
            19: (10_000_000, 10_000_000),
        }
        for lvl, (gold, elixir) in benchmarks.items():
            self.assertEqual(WALL_LEVEL_COSTS[lvl]["gold_cost"], gold)
            self.assertEqual(WALL_LEVEL_COSTS[lvl]["elixir_cost"], elixir)
            req = get_required_resources(lvl)
            self.assertEqual(req["gold"], gold)
            self.assertEqual(req["elixir"], elixir)

    def test_is_extrapolated_flag_transition_and_strategy(self):
        """
        Verifica que el flag is_extrapolated sea False para niveles <= 19
        y True para niveles >= 20 en WallTransition y WallUpgradeStrategy.
        """
        strategy = WallUpgradeStrategy()

        # Niveles tabulados oficialmente (1 a 19): is_extrapolated = False
        for tgt in (2, 5, 6, 11, 19):
            src = tgt - 1
            tr = strategy.get_transition(src, tgt)
            self.assertFalse(tr.is_extrapolated, f"Nivel {tgt} no debe ser extrapolado")
            self.assertFalse(strategy.is_extrapolated, f"Strategy no debe marcar extrapolado para {tgt}")

        # Nivel 20 (fuera de tabla oficial): is_extrapolated = True
        tr20 = strategy.get_transition(19, 20)
        self.assertTrue(tr20.is_extrapolated, "Nivel 20 debe marcar is_extrapolated = True")
        self.assertTrue(strategy.is_extrapolated, "Strategy debe marcar is_extrapolated = True")

        # Nivel 25: is_extrapolated = True
        tr25 = strategy.get_transition(24, 25)
        self.assertTrue(tr25.is_extrapolated)
        self.assertTrue(strategy.is_extrapolated_level(25))
        self.assertFalse(strategy.is_extrapolated_level(19))


class TestWallUpgradeStrategy(unittest.TestCase):
    """Pruebas unitarias de la lógica y estrategia dinámica de muros."""

    def setUp(self):
        self.strategy = WallUpgradeStrategy()

    def test_transitions_for_three_distinct_levels(self):
        """Verifica al menos 3 niveles distintos: 5->6, 10->11 y 18->19."""
        # 1. Nivel 5 -> 6 (Target 6: 30,000 Oro, 30,000 Elixir, TH6)
        tr5 = self.strategy.get_transition(5, 6)
        self.assertEqual(tr5.source_level, 5)
        self.assertEqual(tr5.target_level, 6)
        self.assertEqual(tr5.cost_gold, 30_000)
        self.assertEqual(tr5.cost_elixir, 30_000)
        self.assertTrue(tr5.can_use_elixir, "Nivel 6 permite Elixir según la tabla oficial")
        self.assertEqual(tr5.required_th, 6)
        self.assertEqual(tr5.upgrade_time_sec, 0, "Tiempo de muro siempre es instantáneo (0s)")
        self.assertFalse(tr5.is_extrapolated)

        # 2. Nivel 10 -> 11 (Target 11: 500,000 Oro, 500,000 Elixir, TH10)
        tr10 = self.strategy.get_transition(10, 11)
        self.assertEqual(tr10.source_level, 10)
        self.assertEqual(tr10.target_level, 11)
        self.assertEqual(tr10.cost_gold, 500_000)
        self.assertEqual(tr10.cost_elixir, 500_000)
        self.assertTrue(tr10.can_use_elixir, "Nivel 11 permite Elixir")
        self.assertEqual(tr10.required_th, 10)
        self.assertEqual(tr10.upgrade_time_sec, 0)
        self.assertFalse(tr10.is_extrapolated)

        # 3. Nivel 18 -> 19 (Target 19: 10,000,000 Oro, 10,000,000 Elixir, TH18)
        tr18 = self.strategy.get_transition(18, 19)
        self.assertEqual(tr18.source_level, 18)
        self.assertEqual(tr18.target_level, 19)
        self.assertEqual(tr18.cost_gold, 10_000_000)
        self.assertEqual(tr18.cost_elixir, 10_000_000)
        self.assertTrue(tr18.can_use_elixir, "Nivel 19 permite Elixir")
        self.assertEqual(tr18.required_th, 18)
        self.assertEqual(tr18.upgrade_time_sec, 0)
        self.assertFalse(tr18.is_extrapolated)

    def test_dynamic_arbitrary_transition_n_to_n_plus_one(self):
        """Valida que niveles más allá del 19 se calculan dinámicamente y se marcan como extrapolados."""
        tr20 = self.strategy.get_transition(19, 20)
        self.assertEqual(tr20.source_level, 19)
        self.assertEqual(tr20.target_level, 20)
        self.assertEqual(tr20.cost_gold, 11_000_000)
        self.assertEqual(tr20.cost_elixir, 11_000_000)
        self.assertTrue(tr20.can_use_elixir)
        self.assertTrue(tr20.is_extrapolated)
        self.assertEqual(tr20.upgrade_time_sec, 0)

        tr25 = self.strategy.get_transition(24, 25)
        self.assertEqual(tr25.source_level, 24)
        self.assertEqual(tr25.target_level, 25)
        self.assertTrue(tr25.is_extrapolated)
        self.assertGreaterEqual(tr25.required_th, 18)

    def test_resource_permissions_and_costs(self):
        """Valida que Oro siempre es válido y Elixir es válido únicamente desde nivel 5."""
        # Oro siempre permitido
        for src in (1, 4, 5, 10, 18, 20):
            self.assertTrue(self.strategy.can_use_resource(src, "gold"))
            self.assertGreater(self.strategy.get_cost(src, "gold"), 0)

        # Elixir prohibido para transiciones que culminan en niveles 1 a 4 (e.g. 1->2, 2->3, 3->4)
        for src in (1, 2, 3):
            self.assertFalse(self.strategy.can_use_resource(src, "elixir"))
            with self.assertRaises(ValueError):
                self.strategy.get_cost(src, "elixir")

        # Elixir permitido para transiciones que culminan en nivel 5 o superior (e.g. 4->5, 5->6, 10->11, 18->19)
        for src in (4, 5, 6, 8, 10, 14, 18):
            self.assertTrue(self.strategy.can_use_resource(src, "elixir"))
            self.assertGreater(self.strategy.get_cost(src, "elixir"), 0)

    def test_dynamic_batch_costs(self):
        """Verifica el cálculo dinámico de costo para lotes de múltiples muros consultando la tabla."""
        # 5 muros de nivel 5->6 (target 6, 30,000 c/u) -> 5 * 30,000 = 150,000
        self.assertEqual(self.strategy.calculate_batch_cost(5, 5, "gold"), 150_000)
        self.assertEqual(self.strategy.calculate_batch_cost(5, 5, "elixir"), 150_000)

        # 2 muros de nivel 10->11 (target 11, 500,000 c/u) -> 2 * 500,000 = 1,000,000
        self.assertEqual(self.strategy.calculate_batch_cost(10, 2, "elixir"), 1_000_000)

        # 2 muros de nivel 18->19 (target 19, 10,000,000 c/u) -> 2 * 10,000,000 = 20,000,000
        self.assertEqual(self.strategy.calculate_batch_cost(18, 2, "gold"), 20_000_000)

        # Consulta separada de ambos recursos (resource_type="both" o None)
        batch_both = self.strategy.calculate_batch_cost(5, 5, resource_type="both")
        self.assertEqual(batch_both, {"gold": 150_000, "elixir": 150_000})

        # Consulta separada para nivel bajo (1->2, elixir es None)
        batch_low = self.strategy.calculate_batch_cost(1, 3, resource_type=None)
        self.assertEqual(batch_low, {"gold": 3_000, "elixir": None})

    def test_dynamic_min_rss_threshold(self):
        """Verifica que el umbral de activación se adapta dinámicamente según el nivel."""
        # Nivel 5 (5->6, 30k c/u): 2 muros = 60,000
        self.assertEqual(self.strategy.get_min_rss_threshold(5, batch_size=2), 60_000)
        # Nivel 10 (10->11, 500k c/u): 2 muros = 1_000_000
        self.assertEqual(self.strategy.get_min_rss_threshold(10, batch_size=2), 1_000_000)
        # Nivel 18 (18->19, 10M c/u): 2 muros = 20_000_000
        self.assertEqual(self.strategy.get_min_rss_threshold(18, batch_size=2), 20_000_000)
        # Sin nivel (None): usa el fallback
        self.assertEqual(self.strategy.get_min_rss_threshold(None, fallback=21_000_000), 21_000_000)

    def test_estimate_affordable_walls(self):
        """Verifica la estimación de muros costeables según recursos."""
        # Con 150,000 en nivel 5->6 (30,000 c/u) -> 5 muros
        self.assertEqual(self.strategy.estimate_affordable_walls(150_000, 5, "gold"), 5)
        # Con 2,500,000 en nivel 10->11 (500,000 c/u) -> 5 muros
        self.assertEqual(self.strategy.estimate_affordable_walls(2_500_000, 10, "elixir"), 5)
        # Con 25,000,000 en nivel 18->19 (10,000,000 c/u) -> 2 muros
        self.assertEqual(self.strategy.estimate_affordable_walls(25_000_000, 18, "gold"), 2)


class TestWallUpgraderFilters(unittest.TestCase):
    """Pruebas de la detección real ON/OFF de filtros y la caché de sesión en RAM."""

    def setUp(self):
        self.mock_device = MagicMock()
        self.mock_device.width = 2400
        self.mock_device.height = 1080
        self.mock_device.screenshot.return_value = np.zeros((1080, 2400, 3), dtype=np.uint8)

        self.mock_vision = MagicMock()
        self.upgrader = WallUpgrader(self.mock_device, self.mock_vision)

        self._patch_sleep = patch("time.sleep", return_value=None)
        self._patch_sleep.start()
        self._patch_delay = patch("core.wall_upgrader.HumanBehavior.reaction_delay", return_value=None)
        self._patch_delay.start()

    def tearDown(self):
        self._patch_sleep.stop()
        self._patch_delay.stop()

    def test_detect_filter_states_active_fixture(self):
        """Verifica que detect_filter_states detecte exactamente gold=True, elixir=False, perm=True en sample_filters_active.jpg."""
        fixture_path = os.path.join(PROJECT_ROOT, "tests", "fixtures", "sample_filters_active.jpg")
        img = cv2.imread(fixture_path)
        self.assertIsNotNone(img, "Fixture sample_filters_active.jpg debe cargarse")
        states = self.upgrader.detect_filter_states(img)
        self.assertEqual(states, {"gold": True, "elixir": False, "perm": True})

    def test_detect_filter_states_off_fixture_no_false_positive_gold_coin(self):
        """Verifica que detect_filter_states detecte todos False en sample_filters_off.jpg sin falsos positivos por la moneda de oro."""
        fixture_path = os.path.join(PROJECT_ROOT, "tests", "fixtures", "sample_filters_off.jpg")
        img = cv2.imread(fixture_path)
        self.assertIsNotNone(img, "Fixture sample_filters_off.jpg debe cargarse")
        states = self.upgrader.detect_filter_states(img)
        self.assertEqual(states, {"gold": False, "elixir": False, "perm": False})

    def test_apply_filter_activates_both_rss_and_permanent(self):
        """
        Verifica que _apply_filter detecta estado apagado y activa tanto el filtro de recurso
        como el filtro permanente, guardando el resultado en caché.
        """
        self.mock_device.width = 2400
        self.mock_device.height = 1080
        self.mock_vision.find_template.return_value = (1800, 100)

        with patch.object(self.upgrader, "detect_filter_states", return_value={"gold": False, "elixir": False, "perm": False}):
            self.upgrader._apply_filter("gold")

        # Debe pulsar: 1. Abrir menú (1800, 100) -> 2. Botón Gold -> 3. Botón Perm -> 4. Cerrar menú (1800, 100)
        self.assertEqual(self.mock_device.tap.call_count, 4)
        taps = [call[0] for call in self.mock_device.tap.call_args_list]
        self.assertEqual(taps[0], (1800, 100))
        self.assertEqual(taps[1], (1094, 249))  # Gold
        self.assertEqual(taps[2], (1644, 541))  # Perm (calibrado)
        self.assertEqual(taps[3], (1800, 100))
        self.assertEqual(self.upgrader._session_filters, {"gold": True, "elixir": False, "perm": True})

    def test_apply_filter_elixir_and_permanent(self):
        """Verifica la activación combinada con Elixir y Permanente."""
        self.mock_device.width = 2400
        self.mock_device.height = 1080
        self.mock_vision.find_template.return_value = (1800, 100)

        with patch.object(self.upgrader, "detect_filter_states", return_value={"gold": False, "elixir": False, "perm": False}):
            self.upgrader._apply_filter("elixir")

        taps = [call[0] for call in self.mock_device.tap.call_args_list]
        self.assertEqual(taps[0], (1800, 100))
        self.assertEqual(taps[1], (1370, 249))  # Elixir
        self.assertEqual(taps[2], (1644, 541))  # Perm (calibrado)
        self.assertEqual(taps[3], (1800, 100))
        self.assertEqual(self.upgrader._session_filters, {"gold": False, "elixir": True, "perm": True})

    def test_session_cache_skips_when_already_target_state(self):
        """Verifica que si la sesión ya tiene el estado objetivo, no abre el menú (0 clicks)."""
        self.upgrader._session_filters = {"gold": True, "elixir": False, "perm": True}

        self.upgrader._apply_filter("gold")

        self.assertEqual(self.mock_device.tap.call_count, 0, "No debe ejecutar ninguna pulsación si ya está configurado")

    def test_session_cache_transition_gold_to_elixir(self):
        """
        Verifica que al cambiar de Gold a Elixir:
        - Abre menú
        - Pulsa Gold (para apagarlo)
        - Pulsa Elixir (para encenderlo)
        - NO pulsa Perm (ya estaba encendido)
        - Cierra menú
        """
        self.mock_device.width = 2400
        self.mock_device.height = 1080
        self.mock_vision.find_template.return_value = (1800, 100)
        self.upgrader._session_filters = {"gold": True, "elixir": False, "perm": True}

        with patch.object(self.upgrader, "detect_filter_states", return_value={"gold": True, "elixir": False, "perm": True}):
            self.upgrader._apply_filter("elixir")

        self.assertEqual(self.mock_device.tap.call_count, 3)
        taps = [call[0] for call in self.mock_device.tap.call_args_list]
        self.assertEqual(taps[0], (1800, 100))  # Abrir menú
        self.assertEqual(taps[1], (1370, 249))  # Elixir activar (solo 1 tap de recurso)
        self.assertEqual(taps[2], (1800, 100))  # Cerrar menú
        self.assertEqual(self.upgrader._session_filters, {"gold": False, "elixir": True, "perm": True})

    def test_reset_filter_cache(self):
        """Verifica que reset_filter_cache borre la caché de sesión."""
        self.upgrader._session_filters = {"gold": True, "elixir": False, "perm": True}
        self.upgrader.reset_filter_cache()
        self.assertIsNone(self.upgrader._session_filters)


class TestWallUpgraderTemplateAndMatching(unittest.TestCase):
    """Pruebas de la plantilla global reutilizable y detección agnóstica de nivel."""

    def setUp(self):
        self._patch_sleep = patch("time.sleep", return_value=None)
        self._patch_sleep.start()
        self._patch_delay = patch("core.wall_upgrader.HumanBehavior.reaction_delay", return_value=None)
        self._patch_delay.start()

    def tearDown(self):
        self._patch_sleep.stop()
        self._patch_delay.stop()

    def test_generic_template_file_exists(self):
        """Verifica la existencia física de la plantilla global reutilizable."""
        gen_path = os.path.join(PROJECT_ROOT, "assets/buttons/wall_row_generic.png")
        self.assertTrue(os.path.exists(gen_path), "assets/buttons/wall_row_generic.png debe existir")

        img = cv2.imread(gen_path)
        self.assertIsNotNone(img)
        self.assertEqual(img.shape[0], 38, "La altura debe ser 38px")
        self.assertEqual(img.shape[1], 75, "El ancho debe ser 75px (palabra 'Wall ')")

    def test_generic_template_matches_legacy_item(self):
        """Verifica que la plantilla global hace match perfecto (1.0) con la fila original."""
        gen_path = os.path.join(PROJECT_ROOT, "assets/buttons/wall_row_generic.png")
        leg_path = os.path.join(PROJECT_ROOT, "assets/buttons/wall_row_item.png")
        gen_img = cv2.imread(gen_path, cv2.IMREAD_GRAYSCALE)
        leg_img = cv2.imread(leg_path, cv2.IMREAD_GRAYSCALE)

        res = cv2.matchTemplate(leg_img, gen_img, cv2.TM_CCOEFF_NORMED)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
        self.assertGreaterEqual(max_val, 0.99, f"Debe coincidir con la fila original (max_val={max_val})")
        self.assertEqual(max_loc, (0, 0), "El match debe situarse al inicio de la fila")

    def test_find_and_tap_uses_generic_template_first(self):
        """Verifica que _find_and_tap_wall_in_list utiliza la plantilla genérica primero."""
        mock_device = MagicMock()
        mock_device.screenshot.return_value = np.zeros((1080, 1920, 3), dtype=np.uint8)
        mock_vision = MagicMock()

        def mock_find(screen, tpl, threshold=0.74, zona=None):
            if "wall_row_generic" in tpl:
                return (1600, 420)
            return None

        mock_vision.find_template.side_effect = mock_find
        upgrader = WallUpgrader(mock_device, mock_vision)

        found = upgrader._find_and_tap_wall_in_list()
        self.assertTrue(found)
        mock_device.tap.assert_called_once_with(1600, 420)

    def test_find_and_tap_fallback_to_legacy(self):
        """Verifica que si la genérica no coincide, el fallback a legacy (18->19) funciona."""
        mock_device = MagicMock()
        mock_device.screenshot.return_value = np.zeros((1080, 1920, 3), dtype=np.uint8)
        mock_vision = MagicMock()

        def mock_find(screen, tpl, threshold=0.74, zona=None):
            if "wall_row_item" in tpl:
                return (1600, 420)
            return None

        mock_vision.find_template.side_effect = mock_find
        upgrader = WallUpgrader(mock_device, mock_vision)

        found = upgrader._find_and_tap_wall_in_list()
        self.assertTrue(found, "Fallback legacy debe encontrar el muro")
        mock_device.tap.assert_called_once_with(1600, 420)

    def test_find_and_tap_swipes_when_not_initially_visible(self):
        """Verifica que si el muro no está en pantalla inicialmente, desliza la lista."""
        mock_device = MagicMock()
        mock_device.width = 1920
        mock_device.height = 1080
        mock_device.screenshot.return_value = np.zeros((1080, 1920, 3), dtype=np.uint8)
        mock_vision = MagicMock()

        def mock_find(screen, tpl, threshold=None, zona=None):
            if mock_device.swipe.call_count >= 1:
                return (1600, 500)
            return None

        mock_vision.find_template.side_effect = mock_find
        upgrader = WallUpgrader(mock_device, mock_vision)

        found = upgrader._find_and_tap_wall_in_list()
        self.assertTrue(found)
        self.assertTrue(mock_device.swipe.called, "Debe haber deslizado la lista")

    def test_find_and_tap_wall_rejects_false_positive_scores_under_85(self):
        """
        Verifica que coincidencias con scores entre 0.75 y 0.84 (ej. Grand Warden con ~0.80)
        sean descartadas y no generen ningún tap.
        """
        mock_device = MagicMock()
        mock_device.width = 2400
        mock_device.height = 1080
        fixture_path = os.path.join(PROJECT_ROOT, "tests", "fixtures", "sample_filters_off.jpg")
        mock_device.screenshot.return_value = cv2.imread(fixture_path)

        from core.vision import Vision
        upgrader = WallUpgrader(mock_device, Vision())
        found = upgrader._find_and_tap_wall_in_list()
        self.assertFalse(found, "Grand Warden no debe ser detectado como Wall")
        self.assertEqual(mock_device.tap.call_count, 0, "No debe pulsar ninguna posición")

    def test_find_and_tap_wall_rejects_attached_compound_words(self):
        """
        Verifica que si a la derecha inmediata de 'Wall' hay letras adheridas (ej. 'Wall Wrecker'),
        la verificación estricta descarte la coincidencia.
        """
        mock_device = MagicMock()
        mock_device.width = 2400
        mock_device.height = 1080

        # Crear imagen con 'Wall' y letras blancas pegadas inmediatamente a la derecha
        screen = np.zeros((1080, 2400, 3), dtype=np.uint8)
        lbl = cv2.imread(os.path.join(PROJECT_ROOT, "assets", "buttons", "wall_label_generic.png"))
        th, tw = lbl.shape[:2]
        lx, ly = 1600, 400
        screen[ly:ly + th, lx:lx + tw] = lbl
        screen[ly + 8:ly + th - 8, lx + tw:lx + tw + 15] = 255
        mock_device.screenshot.return_value = screen

        from core.vision import Vision
        upgrader = WallUpgrader(mock_device, Vision())
        found = upgrader._find_and_tap_wall_in_list()
        self.assertFalse(found, "Nombre compuesto con letras adheridas debe ser rechazado")
        self.assertEqual(mock_device.tap.call_count, 0)

    def test_find_and_tap_wall_accepts_wall_x_number_and_rejects_compound_and_warden(self):
        """
        Valida que 'Wall x 250' sea aceptado correctamente permitiendo el sufijo 'x N',
        mientras que palabras compuestas como 'Wall Wrecker' y coincidencias falsas
        como 'Grand Warden' sigan siendo rechazadas rigurosamente.
        """
        lbl = cv2.imread(os.path.join(PROJECT_ROOT, "assets", "buttons", "wall_label_generic.png"))
        th, tw = lbl.shape[:2]

        from core.vision import Vision

        # 1. 'Wall x 250' SÍ debe ser aceptado
        mock_device_wall_x = MagicMock()
        mock_device_wall_x.width = 2400
        mock_device_wall_x.height = 1080
        screen_wall_x = np.zeros((1080, 2400, 3), dtype=np.uint8)
        lx, ly = 1600, 400
        screen_wall_x[ly:ly + th, lx:lx + tw] = lbl
        cv2.putText(screen_wall_x, "x 250", (lx + tw + 4, ly + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        mock_device_wall_x.screenshot.return_value = screen_wall_x

        upgrader_wall_x = WallUpgrader(mock_device_wall_x, Vision())
        found_wall_x = upgrader_wall_x._find_and_tap_wall_in_list()
        self.assertTrue(found_wall_x, "'Wall x 250' debe ser aceptado")
        self.assertEqual(mock_device_wall_x.tap.call_count, 1)

        # 2. 'Wall Wrecker' DEBE ser rechazado
        mock_device_wrecker = MagicMock()
        mock_device_wrecker.width = 2400
        mock_device_wrecker.height = 1080
        screen_wrecker = np.zeros((1080, 2400, 3), dtype=np.uint8)
        screen_wrecker[ly:ly + th, lx:lx + tw] = lbl
        cv2.putText(screen_wrecker, "Wrecker", (lx + tw + 4, ly + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        mock_device_wrecker.screenshot.return_value = screen_wrecker

        upgrader_wrecker = WallUpgrader(mock_device_wrecker, Vision())
        found_wrecker = upgrader_wrecker._find_and_tap_wall_in_list()
        self.assertFalse(found_wrecker, "'Wall Wrecker' debe ser rechazado como palabra compuesta")
        self.assertEqual(mock_device_wrecker.tap.call_count, 0)

        # 3. 'Grand Warden' (sample_filters_off.jpg) DEBE ser rechazado
        mock_device_warden = MagicMock()
        mock_device_warden.width = 2400
        mock_device_warden.height = 1080
        fixture_path = os.path.join(PROJECT_ROOT, "tests", "fixtures", "sample_filters_off.jpg")
        mock_device_warden.screenshot.return_value = cv2.imread(fixture_path)

        upgrader_warden = WallUpgrader(mock_device_warden, Vision())
        found_warden = upgrader_warden._find_and_tap_wall_in_list()
        self.assertFalse(found_warden, "'Grand Warden' debe ser rechazado con umbral 0.82")
        self.assertEqual(mock_device_warden.tap.call_count, 0)


class TestCostEvaluation(unittest.TestCase):
    """Pruebas de la evaluación dinámica de costeabilidad en pantalla."""

    def setUp(self):
        mock_device = MagicMock()
        mock_vision = MagicMock()
        self.upgrader = WallUpgrader(mock_device, mock_vision)

    def test_is_cost_affordable_white_text(self):
        """Genera imagen con texto blanco brillante (costeable) -> debe retornar True."""
        screen = np.zeros((1080, 1920, 3), dtype=np.uint8)
        bx, by = 1030, 842
        y1, y2 = by - 95, by - 65
        x1, x2 = bx - 60, bx + 60
        screen[y1 + 5:y2 - 5, x1 + 10:x2 - 10] = [220, 220, 220]

        is_affordable = self.upgrader._is_cost_affordable(screen, (bx, by))
        self.assertTrue(is_affordable, "El texto blanco debe indicar costeable")

    def test_is_cost_affordable_red_text(self):
        """Genera imagen con texto rojo (costo insuficiente) -> debe retornar False."""
        screen = np.zeros((1080, 1920, 3), dtype=np.uint8)
        bx, by = 1030, 842
        y1, y2 = by - 95, by - 65
        x1, x2 = bx - 60, bx + 60
        screen[y1 + 5:y2 - 5, x1 + 10:x2 - 10] = [20, 20, 240]

        is_affordable = self.upgrader._is_cost_affordable(screen, (bx, by))
        self.assertFalse(is_affordable, "El texto rojo debe indicar insuficiente")


class TestUpgradeWallFlow(unittest.TestCase):
    """Pruebas del flujo completo para distintos niveles sin regresiones."""

    def setUp(self):
        self.mock_device = MagicMock()
        self.mock_device.width = 1920
        self.mock_device.height = 1080
        self.mock_device.screenshot.return_value = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.mock_vision = MagicMock()
        self.upgrader = WallUpgrader(self.mock_device, self.mock_vision)

        self._patch_sleep = patch("time.sleep", return_value=None)
        self._patch_sleep.start()
        self._patch_delay = patch("core.wall_upgrader.HumanBehavior.reaction_delay", return_value=None)
        self._patch_delay.start()

    def tearDown(self):
        self._patch_sleep.stop()
        self._patch_delay.stop()

    def test_upgrade_wall_prevents_elixir_on_level_1_to_4(self):
        """Comprueba que intentar mejorar niveles 1-4 con Elixir es rechazado preventivamente."""
        # Intento de mejorar nivel 1 a 2 con Elixir
        result = self.upgrader.upgrade_wall("elixir", source_level=1, target_level=2)
        self.assertFalse(result, "Nivel 1->2 no debe permitir Elixir")
        self.assertFalse(self.mock_device.tap.called, "No debe ejecutar ninguna pulsación")

        # Intento de mejorar nivel 3 a 4 con Elixir
        result3 = self.upgrader.upgrade_wall("elixir", source_level=3, target_level=4)
        self.assertFalse(result3, "Nivel 3->4 no debe permitir Elixir")

    def test_upgrade_wall_allows_elixir_on_level_5_plus(self):
        """Comprueba que intentar mejorar nivel 5 a 6 con Elixir es permitido si es costeable."""
        self.mock_vision.find_template.side_effect = lambda screen, tpl, threshold=None, zona=None: (
            (1850, 950) if "build_btn" in tpl
            else (1800, 100) if "build_filter_btn" in tpl
            else (1600, 400) if "wall_row" in tpl
            else (835, 848) if "add_wall_1" in tpl
            else (418, 850) if "remove_wall_1" in tpl
            else (960, 540) if "dialog_confirm" in tpl
            else None
        )

        self.mock_vision.wait_for_template.side_effect = lambda fn, tpl, timeout=None, threshold=None, zona=None, **kw: (
            (1500, 380) if "filter_elixir_off" in tpl
            else (1500, 450) if "filter_perm_off" in tpl
            else (960, 850) if "upgrade_more" in tpl
            else None
        )

        with patch.object(self.upgrader, "_is_cost_affordable", return_value=True), \
             patch.object(self.upgrader, "_find_upgrade_buttons_left_to_right", return_value=[(1030, 842), (1240, 840)]):
            success = self.upgrader.upgrade_wall("elixir", max_walls=2, source_level=5, target_level=6)
            self.assertTrue(success, "Nivel 5->6 debe permitir y ejecutar mejora con Elixir")

    def test_upgrade_wall_18_to_19_regression_free(self):
        """
        Verifica que para 18->19 el flujo se ejecuta sin regresiones:
        Build -> Filtro combinado -> Wall -> Upgrade More -> Multi-selección -> Upgrade -> Confirmar.
        """
        self.mock_vision.find_template.side_effect = lambda screen, tpl, threshold=None, zona=None: (
            (1850, 950) if "build_btn" in tpl
            else (1800, 100) if "build_filter_btn" in tpl
            else (1600, 400) if "wall_row" in tpl
            else (835, 848) if "add_wall_1" in tpl
            else (418, 850) if "remove_wall_1" in tpl
            else (960, 540) if "dialog_confirm" in tpl
            else None
        )

        self.mock_vision.wait_for_template.side_effect = lambda fn, tpl, timeout=None, threshold=None, zona=None, **kw: (
            (1500, 380) if "filter_elixir_off" in tpl
            else (1500, 450) if "filter_perm_off" in tpl
            else (960, 850) if "upgrade_more" in tpl
            else None
        )

        with patch.object(self.upgrader, "_is_cost_affordable", return_value=True), \
             patch.object(self.upgrader, "_find_upgrade_buttons_left_to_right", return_value=[(1030, 842), (1240, 840)]):
            success = self.upgrader.upgrade_wall("elixir", max_walls=2, source_level=18, target_level=19)
            self.assertTrue(success, "La mejora 18->19 debe completarse exitosamente")

    def test_single_remaining_wall_fallback_without_upgrade_more(self):
        """
        Si solo queda 1 muro y no aparece 'Upgrade More', debe detectar el botón de mejora
        directa (oro/elixir), hacer clic para mejorar ese único muro y no abortar el ciclo.
        """
        self.mock_vision.find_template.side_effect = lambda screen, tpl, threshold=None, zona=None: (
            (1850, 950) if "build_btn" in tpl
            else (1800, 100) if "build_filter_btn" in tpl
            else (1600, 400) if "wall_row" in tpl
            else (960, 540) if "dialog_confirm" in tpl
            else None
        )

        # upgrade_more ausente (retorna None)
        self.mock_vision.wait_for_template.side_effect = lambda fn, tpl, timeout=None, threshold=None, zona=None, **kw: (
            (1500, 380) if "filter_elixir_off" in tpl
            else (1500, 450) if "filter_perm_off" in tpl
            else None
        )

        with patch.object(self.upgrader, "_is_cost_affordable", return_value=True), \
             patch.object(self.upgrader, "_find_upgrade_buttons_left_to_right", return_value=[(1030, 842), (1240, 840)]):
            results = self.upgrader.upgrade_walls_sequence(resources=["elixir"], source_level=18, target_level=19)

        self.assertEqual(results, {"elixir": True}, "El ciclo no debe abortar cuando queda 1 solo muro")
        self.assertEqual(self.upgrader.last_upgraded_count, 1)
        self.assertEqual(self.upgrader.last_stop_reason, "single_wall_fallback")

        tapped_coords = [c.args for c in self.mock_device.tap.call_args_list]
        self.assertIn((1240, 840), tapped_coords, "Debe pulsar el botón directo de mejora con Elixir")
        self.assertIn((960, 540), tapped_coords, "Debe confirmar el diálogo si aparece")
        self.assertNotIn((835, 848), tapped_coords, "No debe intentar pulsar '+1' en el fallback de 1 muro")


class TestLedgerDynamicIntegration(unittest.TestCase):
    """Pruebas de la integración dinámica de Ledger con la estrategia de muros."""

    def test_ledger_dynamic_threshold_for_level_1(self):
        """Verifica que con nivel 1 (1->2) prohíbe Elixir y selecciona Oro."""
        ledger = Ledger()
        ledger.rss_current = {"gold": 50_000, "elixir": 10_000_000}

        with patch("core.ledger.SETTINGS", {
            "economy": {
                "enable_wall_upgrade": True,
                "wall_level_source": 1,
                "wall_batch_size": 2,
                "min_rss_to_spend": 21_000_000,
            }
        }):
            # Aunque Elixir tenga 10M, nivel 1->2 NO admite Elixir -> debe usar Oro
            res = ledger.get_wall_upgrade_resource()
            self.assertEqual(res, "gold", "Nivel 1 debe seleccionar Oro porque Elixir no es admitido")

    def test_ledger_dynamic_threshold_for_level_5(self):
        """Verifica que con nivel 5 (5->6) compara y prioriza el recurso más alto que supere 60k."""
        ledger = Ledger()
        # Caso 1: Elixir más alto que Oro -> prioriza Elixir
        ledger.rss_current = {"gold": 50_000, "elixir": 100_000}
        with patch("core.ledger.SETTINGS", {
            "economy": {
                "enable_wall_upgrade": True,
                "wall_level_source": 5,
                "wall_batch_size": 2,
                "min_rss_to_spend": 21_000_000,
            }
        }):
            res = ledger.get_wall_upgrade_resource()
            self.assertEqual(res, "elixir", "Nivel 5 debe seleccionar Elixir al ser el recurso más alto")

            # Caso 2: Oro más alto que Elixir -> prioriza Oro
            ledger.rss_current = {"gold": 120_000, "elixir": 70_000}
            res_gold = ledger.get_wall_upgrade_resource()
            self.assertEqual(res_gold, "gold", "Nivel 5 debe seleccionar Oro al ser el recurso más alto")

    def test_ledger_dynamic_threshold_for_level_10(self):
        """Verifica que con nivel 10 (10->11) compara y prioriza el recurso más alto que supere 1M."""
        ledger = Ledger()
        # Caso 1: Elixir más alto que Oro -> prioriza Elixir
        ledger.rss_current = {"gold": 1_200_000, "elixir": 3_000_000}
        with patch("core.ledger.SETTINGS", {
            "economy": {
                "enable_wall_upgrade": True,
                "wall_level_source": 10,
                "wall_batch_size": 2,
                "min_rss_to_spend": 21_000_000,
            }
        }):
            res = ledger.get_wall_upgrade_resource()
            self.assertEqual(res, "elixir", "Nivel 10 debe seleccionar Elixir cuando Elixir es mayor")

            # Caso 2: Oro más alto que Elixir -> prioriza Oro
            ledger.rss_current = {"gold": 5_000_000, "elixir": 1_500_000}
            res_gold = ledger.get_wall_upgrade_resource()
            self.assertEqual(res_gold, "gold", "Nivel 10 debe seleccionar Oro cuando Oro es mayor")

    def test_ledger_legacy_18_to_19_threshold(self):
        """Verifica que sin nivel especificado (None) mantiene el umbral estándar de 21M."""
        ledger = Ledger()
        ledger.rss_current = {"gold": 22_000_000, "elixir": 15_000_000}

        with patch("core.ledger.SETTINGS", {
            "economy": {
                "enable_wall_upgrade": True,
                "wall_level_source": None,
                "min_rss_to_spend": 21_000_000,
            }
        }):
            # Elixir tiene 15M (< 21M), Oro tiene 22M (>= 21M) -> Oro
            res = ledger.get_wall_upgrade_resource()
            self.assertEqual(res, "gold")


class TestWallUpgraderBatchRangeAndSpeed(unittest.TestCase):
    """Pruebas unitarias de ampliación de rango configurable por pasada/ciclo y cadencia controlada."""

    def setUp(self):
        self.mock_device = MagicMock()
        self.mock_device.width = 2400
        self.mock_device.height = 1080
        self.mock_device.screenshot.return_value = np.zeros((1080, 2400, 3), dtype=np.uint8)
        self.mock_vision = MagicMock()
        self.upgrader = WallUpgrader(self.mock_device, self.mock_vision)

        self._patch_sleep = patch("time.sleep", return_value=None)
        self._patch_sleep.start()

    def tearDown(self):
        self._patch_sleep.stop()

    def _configure_standard_wall_ui(self, add_wall_missing_after_calls=None):
        add_calls = {"count": 0}

        def _find_tpl(screen, tpl, threshold=None, zona=None):
            if "build_btn" in tpl:
                return (2250, 950)
            if "build_filter_btn" in tpl:
                return (2100, 120)
            if "wall_row" in tpl:
                return (1800, 420)
            if "add_wall_1" in tpl:
                add_calls["count"] += 1
                if add_wall_missing_after_calls is not None and add_calls["count"] > add_wall_missing_after_calls:
                    return None
                return (835, 848)
            if "remove_wall_1" in tpl:
                return (418, 850)
            if "dialog_confirm" in tpl:
                return (1200, 540)
            return None

        self.mock_vision.find_template.side_effect = _find_tpl
        self.mock_vision.wait_for_template.side_effect = lambda fn, tpl, timeout=None, threshold=None, zona=None, **kw: (
            (1500, 380) if "filter_elixir_off" in tpl
            else (1500, 450) if "filter_perm_off" in tpl
            else (1100, 850) if "upgrade_more" in tpl
            else None
        )

    def test_resolve_limits_from_settings_with_upper_cap(self):
        """Verifica que resolve_max_walls_per_pass respeta config, upper_limit y presupuesto."""
        with patch("core.wall_upgrader.SETTINGS", {
            "economy": {
                "wall_max_upgrades_per_pass": 32,
                "wall_max_upgrades_upper_limit": 45,
                "wall_max_upgrades_per_cycle": 80,
                "wall_max_passes_per_resource": 3,
            }
        }):
            self.assertEqual(self.upgrader.resolve_max_walls_per_pass(), 32)
            # Solicitud explícita que supera upper_limit debe acotarse al tope seguro
            self.assertEqual(self.upgrader.resolve_max_walls_per_pass(max_walls=120), 45)
            # Nivel 11->12 cuesta 1M: con 12M de saldo ajusta el tope a 12
            self.assertEqual(
                self.upgrader.resolve_max_walls_per_pass(available_rss=12_000_000, resource_type="elixir", source_level=11),
                12,
            )
            self.assertEqual(self.upgrader.resolve_max_walls_per_cycle(), 80)
            self.assertEqual(self.upgrader.resolve_max_passes_per_resource(), 3)

    def test_upgrade_wall_mid_level_11_12_upgrades_more_than_5_per_pass(self):
        """Con niveles medios (11->12) y saldo disponible, supera el antiguo límite de 5 por pasada."""
        self._configure_standard_wall_ui()
        # Permitir 18 muros costeables antes de ponerse en rojo en el 19
        afford_seq = [True] * 18 + [False]

        with patch("core.wall_upgrader.SETTINGS", {
            "economy": {
                "wall_max_upgrades_per_pass": 25,
                "wall_max_upgrades_upper_limit": 60,
            }
        }), patch.object(self.upgrader, "_is_cost_affordable", side_effect=afford_seq + [True]), \
             patch.object(self.upgrader, "_find_upgrade_buttons_left_to_right", return_value=[(1030, 842), (1240, 840)]):
            success = self.upgrader.upgrade_wall("elixir", source_level=11, target_level=12)

        self.assertTrue(success)
        self.assertEqual(self.upgrader.last_upgraded_count, 18)
        self.assertEqual(self.upgrader.last_stop_reason, "insufficient_resources")
        add_taps = [c for c in self.mock_device.tap.call_args_list if c.args == (835, 848)]
        remove_taps = [c for c in self.mock_device.tap.call_args_list if c.args == (418, 850)]
        self.assertEqual(len(add_taps), 18, "Debe intentar hasta el muro 19 que marca rojo")
        self.assertEqual(len(remove_taps), 1, "Debe retroceder una vez con -1 al detectar rojo")

    def test_upgrade_wall_stops_when_add_button_disappears(self):
        """Si el botón '+1' desaparece tras completar la fila (p. ej. 4 muros), detiene sin taps ciegos."""
        # 1a detección inicial + 2 verificaciones tras +1 -> en la 3a verificación (+1 tap #3 -> 4 muros) desaparece
        self._configure_standard_wall_ui(add_wall_missing_after_calls=3)

        with patch("core.wall_upgrader.SETTINGS", {
            "economy": {
                "wall_max_upgrades_per_pass": 25,
                "wall_max_upgrades_upper_limit": 60,
            }
        }), patch.object(self.upgrader, "_is_cost_affordable", return_value=True), \
             patch.object(self.upgrader, "_find_upgrade_buttons_left_to_right", return_value=[(1030, 842), (1240, 840)]):
            success = self.upgrader.upgrade_wall("gold", source_level=10, target_level=11)

        self.assertTrue(success)
        self.assertEqual(self.upgrader.last_upgraded_count, 4)
        self.assertEqual(self.upgrader.last_stop_reason, "add_button_exhausted")
        add_taps = [c for c in self.mock_device.tap.call_args_list if c.args == (835, 848)]
        self.assertEqual(len(add_taps), 3)

    def test_upgrade_walls_sequence_multi_pass_respects_cycle_limit_and_cost_cut(self):
        """upgrade_walls_sequence encadena pasadas si una fila termina antes del tope de ciclo y para al rojo."""
        mock_side_state = {"pass": 0}

        def _fake_upgrade_wall(resource_type, max_walls=None, source_level=None, target_level=None):
            mock_side_state["pass"] += 1
            if mock_side_state["pass"] == 1:
                self.upgrader.last_upgraded_count = 12
                self.upgrader.last_stop_reason = "add_button_exhausted"
                return True
            self.upgrader.last_upgraded_count = min(max_walls, 10)
            self.upgrader.last_stop_reason = "insufficient_resources"
            return True

        with patch("core.wall_upgrader.SETTINGS", {
            "economy": {
                "wall_max_upgrades_per_pass": 15,
                "wall_max_upgrades_per_cycle": 30,
                "wall_max_passes_per_resource": 3,
                "wall_max_upgrades_upper_limit": 60,
            }
        }), patch.object(self.upgrader, "upgrade_wall", side_effect=_fake_upgrade_wall) as mock_upg:
            results = self.upgrader.upgrade_walls_sequence(resources=["gold"])

        self.assertEqual(results, {"gold": True})
        self.assertEqual(mock_upg.call_count, 2, "Debe ejecutar 2a pasada porque la 1a agotó fila y aún quedaba presupuesto de ciclo")
        self.assertEqual(mock_upg.call_args_list[0].kwargs["max_walls"], 15)
        self.assertEqual(mock_upg.call_args_list[1].kwargs["max_walls"], 15)

    def test_controlled_click_cadence_uses_configured_delays_and_safe_floor(self):
        """La cadencia entre clics usa sleep_jittered acotado sin reaction_delay lento ni esperas nulas."""
        self._configure_standard_wall_ui()
        recorded_bases = []

        def _fake_jittered(base_sec, spread=0.15, min_sec=0.02, max_delta=0.5):
            recorded_bases.append((base_sec, min_sec))
            return base_sec

        with patch("core.wall_upgrader.SETTINGS", {
            "economy": {
                "wall_max_upgrades_per_pass": 4,
                "wall_click_delay_sec": 0.0,       # Debe elevarse al piso mínimo seguro (>= 0.04/0.05)
                "wall_add_tap_delay_sec": 0.01,    # Debe elevarse al piso mínimo seguro (>= 0.04)
                "wall_add_settle_sec": 0.02,       # Debe elevarse al piso mínimo seguro (>= 0.12)
                "wall_ui_settle_sec": 0.05,        # Debe elevarse al piso mínimo seguro (>= 0.20)
                "wall_confirm_settle_sec": 0.10,   # Debe elevarse al piso mínimo seguro (>= 0.25)
            }
        }), patch("core.wall_upgrader.HumanBehavior.reaction_delay", side_effect=AssertionError("No debe usar reaction_delay lento")), \
             patch("core.wall_upgrader.HumanBehavior.sleep_jittered", side_effect=_fake_jittered), \
             patch.object(self.upgrader, "_is_cost_affordable", return_value=True), \
             patch.object(self.upgrader, "_find_upgrade_buttons_left_to_right", return_value=[(1030, 842), (1240, 840)]):
            success = self.upgrader.upgrade_wall("elixir", source_level=11, target_level=12)

        self.assertTrue(success)
        self.assertEqual(self.upgrader.last_upgraded_count, 4)
        self.assertGreater(len(recorded_bases), 0)
        for base_sec, min_sec in recorded_bases:
            self.assertGreaterEqual(base_sec, min_sec, "Ninguna pausa puede caer debajo del piso mínimo seguro")
            self.assertGreaterEqual(min_sec, 0.04, "El piso mínimo seguro debe proteger contra clics perdidos")

    def test_cost_red_after_minus_one_aborts_safely(self):
        """Si tras retroceder (-1) el costo sigue en rojo, aborta limpiamente sin pulsar Upgrade."""
        self._configure_standard_wall_ui()
        # 1 muro blanco, 2o muro rojo, verificación tras -1 sigue rojo -> aborta sin pulsar target_pos ni confirm
        with patch.object(self.upgrader, "_is_cost_affordable", side_effect=[True, False, False]), \
             patch.object(self.upgrader, "_find_upgrade_buttons_left_to_right", return_value=[(1030, 842), (1240, 840)]):
            success = self.upgrader.upgrade_wall("elixir", max_walls=5, source_level=12, target_level=13)

        self.assertFalse(success)
        self.assertEqual(self.upgrader.last_stop_reason, "unaffordable")
        confirm_taps = [c for c in self.mock_device.tap.call_args_list if c.args == (1200, 540)]
        upgrade_taps = [c for c in self.mock_device.tap.call_args_list if c.args == (1240, 840)]
        self.assertEqual(len(upgrade_taps), 0)
        self.assertEqual(len(confirm_taps), 0)

    def test_agile_cycle_limit_and_first_add_tap_skips_redundant_delay(self):
        """Los topes por ciclo permiten tandas amplias (>50) y el primer +1 evita espera redundante."""
        from core.config import SETTINGS

        self.assertGreaterEqual(int(SETTINGS["economy"]["wall_max_upgrades_per_cycle"]), 100)
        self.assertGreaterEqual(int(SETTINGS["economy"]["wall_max_upgrades_upper_limit"]), 80)
        self.assertGreaterEqual(self.upgrader.resolve_max_walls_per_cycle(), 100)

        self._configure_standard_wall_ui()
        self.upgrader._session_filters = {"gold": True, "elixir": False, "perm": True}
        called_keys = []
        orig_pause = self.upgrader._controlled_pause

        def _spy_pause(config_key, default_sec, min_safe_sec=0.04, spread=0.15):
            called_keys.append(config_key)
            return 0.0

        with patch.object(self.upgrader, "_controlled_pause", side_effect=_spy_pause), \
             patch.object(self.upgrader, "_is_cost_affordable", return_value=True), \
             patch.object(self.upgrader, "_find_upgrade_buttons_left_to_right", return_value=[(1030, 842), (1240, 840)]):
            ok = self.upgrader.upgrade_wall("gold", max_walls=3, source_level=6, target_level=7)

        self.assertTrue(ok)
        self.assertEqual(self.upgrader.last_upgraded_count, 3)
        # 3 muros = 2 taps de '+1': el primero omite wall_add_tap_delay_sec y solo el segundo lo usa
        self.assertEqual(called_keys.count("wall_add_tap_delay_sec"), 1)
        self.assertEqual(called_keys.count("wall_add_settle_sec"), 2)

        # Secuencia completa con muros de nivel medio puede superar 50 en un ciclo entre Gold + Elixir (ej. 55 + 60 = 115)
        pass_idx = {"gold": 0, "elixir": 0}
        with patch.object(self.upgrader, "upgrade_wall") as mock_uw:
            def _pass_done(*args, **kwargs):
                res_k = kwargs.get("resource_type", "gold")
                pass_idx[res_k] = pass_idx.get(res_k, 0) + 1
                if res_k == "gold" and pass_idx[res_k] == 2:
                    self.upgrader.last_upgraded_count = 25
                    self.upgrader.last_stop_reason = "insufficient_resources"
                else:
                    self.upgrader.last_upgraded_count = kwargs.get("max_walls", 30)
                    self.upgrader.last_stop_reason = "pass_limit_reached"
                return True
            mock_uw.side_effect = _pass_done
            res = self.upgrader.upgrade_walls_sequence(resources=["gold", "elixir"], source_level=6, target_level=7)
        self.assertEqual(res, {"gold": True, "elixir": True})
        self.assertGreaterEqual(mock_uw.call_count, 4)


if __name__ == "__main__":
    unittest.main()


class TestComparisonAndSortingSystem(unittest.TestCase):
    """
    Suite de pruebas para el mini sistema de comparación y ordenamiento:
    1. Comparación en WallUpgradeStrategy (niveles 1-4 solo devuelven ['gold']).
    2. Comparación en WallUpgradeStrategy (niveles >= 5 ordenan según recurso más alto).
    3. Comparación en WallUpgrader delegando a la estrategia.
    4. Secuencia de mejora en WallUpgrader ejecutando en orden de prioridad.
    """

    def setUp(self):
        self.strategy = WallUpgradeStrategy()

    def test_strategy_compare_and_order_levels_1_to_4_only_gold(self):
        """Niveles destino 2 a 4 solo permiten Oro; Elixir debe ser excluido aun con saldo mayor."""
        for src in (1, 2, 3):
            order = self.strategy.compare_and_order_resources(
                available_gold=100_000,
                available_elixir=10_000_000,
                source_level=src,
            )
            self.assertEqual(order, ["gold"], f"Transición {src}->{src+1} solo debe admitir Oro")

    def test_strategy_compare_and_order_level_5_plus_gold_higher(self):
        """Nivel >= 5 con Oro > Elixir debe ordenar ['gold', 'elixir']."""
        order = self.strategy.compare_and_order_resources(
            available_gold=15_000_000,
            available_elixir=8_000_000,
            source_level=10,
        )
        self.assertEqual(order, ["gold", "elixir"])

    def test_strategy_compare_and_order_level_5_plus_elixir_higher(self):
        """Nivel >= 5 con Elixir > Oro debe ordenar ['elixir', 'gold']."""
        order = self.strategy.compare_and_order_resources(
            available_gold=5_000_000,
            available_elixir=18_000_000,
            source_level=18,
        )
        self.assertEqual(order, ["elixir", "gold"])

    def test_wall_upgrader_delegates_comparison(self):
        """WallUpgrader delega la comparación correctamente a la estrategia."""
        mock_device = MagicMock()
        mock_vision = MagicMock()
        upgrader = WallUpgrader(device=mock_device, vision=mock_vision, source_level=18)
        order = upgrader.compare_and_order_resources(available_gold=20_000_000, available_elixir=10_000_000)
        self.assertEqual(order, ["gold", "elixir"])

        order_e = upgrader.compare_and_order_resources(available_gold=5_000_000, available_elixir=15_000_000)
        self.assertEqual(order_e, ["elixir", "gold"])

    def test_wall_upgrader_sequence_without_resources_arg(self):
        """upgrade_walls_sequence sin resources explícito ordena automáticamente y ejecuta."""
        mock_device = MagicMock()
        mock_vision = MagicMock()
        upgrader = WallUpgrader(device=mock_device, vision=mock_vision, source_level=18)
        with patch.object(upgrader, "upgrade_wall", return_value=True) as mock_upgrade:
            results = upgrader.upgrade_walls_sequence(
                available_gold=22_000_000,
                available_elixir=10_000_000,
            )
            self.assertEqual(mock_upgrade.call_count, 2)
            first_call_res = mock_upgrade.call_args_list[0][1]["resource_type"]
            second_call_res = mock_upgrade.call_args_list[1][1]["resource_type"]
            self.assertEqual(first_call_res, "gold", "Oro debe ejecutarse primero por ser mayor")
            self.assertEqual(second_call_res, "elixir")

    def test_require_both_flag(self):
        """require_both=True permite forzar validación estricta de ambos recursos si fuera necesario."""
        self.assertFalse(can_afford(19, 10_000_000, 0, require_both=True))
        self.assertTrue(can_afford(19, 10_000_000, 10_000_000, require_both=True))

    def test_wall_upgrade_strategy_delegates_require_both(self):
        """WallUpgradeStrategy.can_afford acepta y propaga require_both correctamente."""
        strat = WallUpgradeStrategy()
        self.assertFalse(strat.can_afford(19, 10_000_000, 0, require_both=True))
        self.assertTrue(strat.can_afford(19, 10_000_000, 10_000_000, require_both=True))
        self.assertTrue(strat.can_afford(19, 10_000_000, 0, require_both=False))


class TestWallUpgraderSequenceAndNoWalls(unittest.TestCase):
    """Valida upgrade_walls_sequence y comportamiento ante ausencia de muros pendientes."""

    def test_upgrade_walls_sequence_double_run(self):
        """Verifica la ejecución secuencial doble de elixir y luego oro."""
        mock_dev = MagicMock()
        mock_vis = MagicMock()
        upgrader = WallUpgrader(mock_dev, mock_vis)

        expected_pass_limit = upgrader.resolve_max_walls_per_pass()
        with patch.object(upgrader, "upgrade_wall", side_effect=[True, True]) as mock_upg:
            results = upgrader.upgrade_walls_sequence(["elixir", "gold"])

        self.assertEqual(results, {"elixir": True, "gold": True})
        self.assertEqual(mock_upg.call_count, 2)
        mock_upg.assert_any_call(resource_type="elixir", max_walls=expected_pass_limit, source_level=None, target_level=None)
        mock_upg.assert_any_call(resource_type="gold", max_walls=expected_pass_limit, source_level=None, target_level=None)

    def test_no_walls_pending_logs_and_returns_false_safely(self):
        """Verifica que si no hay muros pendientes, se cierre el menú y retorne False sin error."""
        mock_dev = MagicMock()
        mock_dev.width = 2400
        mock_dev.height = 1080
        mock_vis = MagicMock()
        mock_vis.find_template.side_effect = [(2300, 950), None, None]
        upgrader = WallUpgrader(mock_dev, mock_vis)

        with patch.object(upgrader, "_apply_filter"):
            with patch.object(upgrader, "_find_and_tap_wall_in_list", return_value=False):
                success = upgrader.upgrade_wall("gold")

        self.assertFalse(success)
        mock_dev.tap.assert_called_with(int(2400 * 0.25), int(1080 * 0.50))
