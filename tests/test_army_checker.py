"""
tests/test_army_checker.py
Pruebas unitarias para la detección de tropas y Súper Rompemuros en la barra inferior.
"""
import os
import unittest
import numpy as np
import cv2
from core.vision import Vision
from vision.army_checker import ArmyChecker, BattleBarSlots


class TestArmyChecker(unittest.TestCase):
    def setUp(self):
        self.vision = Vision()
        self.checker = ArmyChecker(self.vision)

    def test_find_super_wall_breaker_success(self):
        """Verifica que un frame con el icono de SWB en la mitad inferior se detecte correctamente."""
        tpl = cv2.imread(self.checker.tpl_swb_slot)
        if tpl is None:
            self.skipTest("No se encontró el template super_wall_breaker_slot.png")

        th, tw = tpl.shape[:2]
        frame = np.zeros((1080, 2400, 3), dtype=np.uint8)
        # Pegar el template en una posición realista de la barra de batalla
        target_x, target_y = 520, 930
        frame[target_y:target_y+th, target_x:target_x+tw] = tpl

        pos = self.checker.find_super_wall_breaker_in_battle_bar(frame)
        self.assertIsNotNone(pos, "Debe detectar el icono de Súper Rompemuros")
        # El punto retornado es el centro del match
        self.assertAlmostEqual(pos[0], target_x + tw // 2, delta=5)
        self.assertAlmostEqual(pos[1], target_y + th // 2, delta=5)

    def test_find_super_wall_breaker_absent(self):
        """Verifica que si no hay SWB en el frame retorne None sin lanzar excepción."""
        empty_frame = np.zeros((1080, 2400, 3), dtype=np.uint8)
        pos = self.checker.find_super_wall_breaker_in_battle_bar(empty_frame)
        self.assertIsNone(pos, "No debe detectar SWB en una imagen vacía")

    def test_find_super_wall_breaker_ignores_upper_half(self):
        """Verifica que si el icono está en la mitad superior (ej. en menús o aldea) se ignore."""
        tpl = cv2.imread(self.checker.tpl_swb_slot)
        if tpl is None:
            self.skipTest("No se encontró el template super_wall_breaker_slot.png")

        th, tw = tpl.shape[:2]
        frame = np.zeros((1080, 2400, 3), dtype=np.uint8)
        # Pegar en la mitad superior (y = 200)
        frame[200:200+th, 1000:1000+tw] = tpl

        pos = self.checker.find_super_wall_breaker_in_battle_bar(frame)
        self.assertIsNone(pos, "No debe detectar en la mitad superior por zona='MITAD_INFERIOR'")

    def test_find_royal_champion_and_minion_prince(self):
        """Verifica la detección específica de Royal Champion y Minion Prince."""
        rc_tpl = cv2.imread(self.checker.tpl_hero_champion)
        mp_tpl = cv2.imread(self.checker.tpl_hero_minion_prince)
        if rc_tpl is None or mp_tpl is None:
            self.skipTest("Plantillas de Champion o Minion Prince no encontradas.")

        frame = np.zeros((1080, 2400, 3), dtype=np.uint8)
        # Pegar Champion en x=725 y Minion Prince en x=880 (zona inferior y=940)
        frame[920:920+rc_tpl.shape[0], 690:690+rc_tpl.shape[1]] = rc_tpl
        frame[920:920+mp_tpl.shape[0], 845:845+mp_tpl.shape[1]] = mp_tpl

        rc_pos = self.checker.find_hero_champion_in_battle_bar(frame)
        mp_pos = self.checker.find_minion_prince_in_battle_bar(frame)

        self.assertIsNotNone(rc_pos, "Debe detectar a Royal Champion")
        self.assertIsNotNone(mp_pos, "Debe detectar a Minion Prince")
        self.assertAlmostEqual(rc_pos[0], 725, delta=10)
        self.assertAlmostEqual(mp_pos[0], 880, delta=10)

    def test_find_all_heroes_sorted_and_deduplicated(self):
        """Verifica que find_all_heroes desduplica plantillas en la misma ranura y las ordena de izq a der."""
        rc_tpl = cv2.imread(self.checker.tpl_hero_champion)
        mp_tpl = cv2.imread(self.checker.tpl_hero_minion_prince)
        w_tpl = cv2.imread(self.checker.tpl_hero_warden)
        if any(t is None for t in [rc_tpl, mp_tpl, w_tpl]):
            self.skipTest("Plantillas no encontradas")

        frame = np.zeros((1080, 2400, 3), dtype=np.uint8)
        # Pegar en orden inverso en X: Warden en x=1100, Prince en x=880, Champion en x=700
        frame[920:920+w_tpl.shape[0], 1100:1100+w_tpl.shape[1]] = w_tpl
        frame[920:920+mp_tpl.shape[0], 880:880+mp_tpl.shape[1]] = mp_tpl
        frame[920:920+rc_tpl.shape[0], 700:700+rc_tpl.shape[1]] = rc_tpl

        heroes = self.checker.find_all_heroes_in_battle_bar(frame)
        self.assertIn("champion", heroes)
        self.assertIn("minion_prince", heroes)
        self.assertIn("warden", heroes)

        # Verificar ordenamiento estricto de izquierda a derecha
        hero_x_coords = list(heroes.values())
        x_positions = [pt[0] for pt in hero_x_coords]
        self.assertEqual(x_positions, sorted(x_positions), "Las ranuras deben estar ordenadas de izq a der")
        hero_keys = list(heroes.keys())
        self.assertEqual(hero_keys, ["champion", "minion_prince", "warden"])

    def test_scan_battle_bar_simultaneous_detection(self):
        """
        Verifica que scan_battle_bar detecte simultáneamente tropas, hechizos y héroes
        en un único frame sintético sin múltiples lecturas de disco.
        """
        templates = [
            ("goblin", self.checker.tpl_goblin_slot, 300),
            ("swb", self.checker.tpl_swb_slot, 460),
            ("edrag", self.checker.tpl_edrag_slot, 620),
            ("jump", self.checker.tpl_spell_jump, 780),
            ("rage", self.checker.tpl_spell_rage, 940),
            ("haste", self.checker.tpl_spell_haste, 1100),
            ("champion", self.checker.tpl_hero_champion, 1260),
            ("minion_prince", self.checker.tpl_hero_minion_prince, 1420),
            ("warden", self.checker.tpl_hero_warden, 1580),
        ]

        frame = np.zeros((1080, 2400, 3), dtype=np.uint8)
        y_pos = 920
        expected_centers = {}

        for name, tpl_path, x_pos in templates:
            tpl = cv2.imread(tpl_path)
            if tpl is not None:
                th, tw = tpl.shape[:2]
                frame[y_pos:y_pos+th, x_pos:x_pos+tw] = tpl
                expected_centers[name] = (x_pos + tw // 2, y_pos + th // 2)

        slots = self.checker.scan_battle_bar(frame)
        self.assertIsInstance(slots, BattleBarSlots)

        # Verificar detección de cada componente en su centroide exacto
        self.assertIsNotNone(slots.goblin, "Debe detectar ranura de duendes")
        self.assertAlmostEqual(slots.goblin[0], expected_centers["goblin"][0], delta=5)
        self.assertAlmostEqual(slots.goblin[1], expected_centers["goblin"][1], delta=5)

        self.assertIsNotNone(slots.swb, "Debe detectar ranura de SWB")
        self.assertAlmostEqual(slots.swb[0], expected_centers["swb"][0], delta=5)

        self.assertIsNotNone(slots.edrag, "Debe detectar ranura de E-Drag")
        self.assertAlmostEqual(slots.edrag[0], expected_centers["edrag"][0], delta=5)

        self.assertIsNotNone(slots.jump, "Debe detectar hechizo de Salto")
        self.assertAlmostEqual(slots.jump[0], expected_centers["jump"][0], delta=5)

        self.assertIsNotNone(slots.rage, "Debe detectar hechizo de Furia")
        self.assertAlmostEqual(slots.rage[0], expected_centers["rage"][0], delta=5)

        self.assertIsNotNone(slots.haste, "Debe detectar hechizo de Aceleración")
        self.assertAlmostEqual(slots.haste[0], expected_centers["haste"][0], delta=5)

        # Héroes simultáneos
        self.assertIn("champion", slots.heroes)
        self.assertIn("minion_prince", slots.heroes)
        self.assertIn("warden", slots.heroes)
        self.assertEqual(len(slots.heroes), 3)

    def test_scan_battle_bar_none_or_empty(self):
        """Verifica que un screenshot nulo o vacío retorne BattleBarSlots vacío de forma segura."""
        slots_none = self.checker.scan_battle_bar(None)
        self.assertIsInstance(slots_none, BattleBarSlots)
        self.assertIsNone(slots_none.goblin)
        self.assertEqual(slots_none.heroes, {})

        empty_frame = np.zeros((1080, 2400, 3), dtype=np.uint8)
        slots_empty = self.checker.scan_battle_bar(empty_frame)
        self.assertIsInstance(slots_empty, BattleBarSlots)
        self.assertIsNone(slots_empty.goblin)
        self.assertEqual(slots_empty.heroes, {})

    def test_find_royal_champion_without_pet_badge_uses_face_crop_fallback(self):
        """Verifica detección de 4 héroes cuando Royal Champion no lleva la mascota de la plantilla."""
        rc_tpl = cv2.imread(self.checker.tpl_hero_champion)
        mp_tpl = cv2.imread(self.checker.tpl_hero_minion_prince)
        w_tpl = cv2.imread(self.checker.tpl_hero_warden)
        dd_tpl = cv2.imread(self.checker.tpl_hero_duke_dragon)
        if any(t is None for t in [rc_tpl, mp_tpl, w_tpl, dd_tpl]):
            self.skipTest("Plantillas de héroes no encontradas")

        # Simular tarjeta de Royal Champion SIN el badge de mascota (cubrir esquina superior izq)
        rc_no_pet = rc_tpl.copy()
        rc_no_pet[0:32, 0:55] = (180, 60, 40)

        frame = np.zeros((1080, 2400, 3), dtype=np.uint8)
        frame[920:920+rc_no_pet.shape[0], 990:990+rc_no_pet.shape[1]] = rc_no_pet
        frame[920:920+mp_tpl.shape[0], 1146:1146+mp_tpl.shape[1]] = mp_tpl
        frame[920:920+w_tpl.shape[0], 1306:1306+w_tpl.shape[1]] = w_tpl
        frame[920:920+dd_tpl.shape[0], 1466:1466+dd_tpl.shape[1]] = dd_tpl

        rc_pos = self.checker.find_hero_champion_in_battle_bar(frame)
        self.assertIsNotNone(rc_pos, "Debe detectar Royal Champion sin mascota")
        self.assertAlmostEqual(rc_pos[0], 990 + rc_tpl.shape[1] // 2, delta=5)

        heroes = self.checker.find_all_heroes_in_battle_bar(frame)
        self.assertEqual(list(heroes.keys()), ["champion", "minion_prince", "warden", "duke_dragon"])

        slots = self.checker.scan_battle_bar(frame)
        self.assertEqual(list(slots.heroes.keys()), ["champion", "minion_prince", "warden", "duke_dragon"])

    def test_read_goblin_count_in_battle_bar_and_scan_slots(self):
        """Verifica la lectura real de 'x85' en la tarjeta de duendes de la barra de batalla."""
        gob_tpl = cv2.imread(self.checker.tpl_goblin_slot)
        d8, _ = self.vision._load_template("assets/digits/8.png")
        d5, _ = self.vision._load_template("assets/digits/5.png")
        if gob_tpl is None or d8 is None or d5 is None:
            self.skipTest("Plantilla de duende o dígitos no encontrada")

        frame = np.zeros((1080, 2400, 3), dtype=np.uint8)
        gx, gy = 310, 916
        gh, gw = gob_tpl.shape[:2]
        frame[gy:gy+gh, gx:gx+gw] = gob_tpl

        # Dibujar 'x' minúscula más pequeña a la izquierda + dígitos '85' blancos arriba a la derecha
        # Colocamos la etiqueta en la esquina superior derecha dentro del ROI de lectura
        badge_y = gy - 8
        badge_x = gx + gw // 2 + 2
        cv2.line(frame, (badge_x, badge_y + 8), (badge_x + 9, badge_y + 18), (255, 255, 255), 2)
        cv2.line(frame, (badge_x + 9, badge_y + 8), (badge_x, badge_y + 18), (255, 255, 255), 2)

        cur_x = badge_x + 13
        for dg in (d8, d5):
            # Binarizar plantilla de dígito al 85% de escala para simular badge de carta
            sdg = cv2.resize(dg, (max(1, int(dg.shape[1] * 0.85)), max(1, int(dg.shape[0] * 0.85))), interpolation=cv2.INTER_AREA)
            _, bdg = cv2.threshold(sdg, 190, 255, cv2.THRESH_BINARY)
            dh, dw = bdg.shape[:2]
            patch = frame[badge_y:badge_y+dh, cur_x:cur_x+dw]
            patch[bdg > 0] = (255, 255, 255)
            cur_x += dw + 1

        slots = self.checker.scan_battle_bar(frame)
        self.assertIsNotNone(slots.goblin)
        self.assertEqual(slots.goblin_count, 85)

    def test_read_goblin_count_real_top_badge_offset(self):
        """Verifica lectura de 'x85' cuando la etiqueta está en el borde superior real de la tarjeta (~th arriba del centro)."""
        gob_tpl = cv2.imread(self.checker.tpl_goblin_slot)
        d8, _ = self.vision._load_template("assets/digits/8.png")
        d5, _ = self.vision._load_template("assets/digits/5.png")
        if gob_tpl is None or d8 is None or d5 is None:
            self.skipTest("Plantilla de duende o dígitos no encontrada")

        frame = np.zeros((1080, 2400, 3), dtype=np.uint8)
        gx, gy = 336, 928
        gh, gw = gob_tpl.shape[:2]
        frame[gy:gy+gh, gx:gx+gw] = gob_tpl

        # En captura real (pos cy=967), 'x85' se dibuja ~77px arriba del centro (y=890..916)
        badge_y = gy - 38
        badge_x = gx + gw // 2 - 2
        cv2.line(frame, (badge_x, badge_y + 5), (badge_x + 14, badge_y + 21), (255, 255, 255), 3)
        cv2.line(frame, (badge_x + 14, badge_y + 5), (badge_x, badge_y + 21), (255, 255, 255), 3)

        cur_x = badge_x + 20
        for dg in (d8, d5):
            sdg = cv2.resize(dg, (max(1, int(dg.shape[1] * 1.05)), max(1, int(dg.shape[0] * 1.05))), interpolation=cv2.INTER_AREA)
            _, bdg = cv2.threshold(sdg, 190, 255, cv2.THRESH_BINARY)
            dh, dw = bdg.shape[:2]
            patch = frame[badge_y:badge_y+dh, cur_x:cur_x+dw]
            patch[bdg > 0] = (255, 255, 255)
            cur_x += dw + 2

        slots = self.checker.scan_battle_bar(frame)
        self.assertIsNotNone(slots.goblin)
        self.assertEqual(slots.goblin_count, 85)


class TestHeroesAndHasteDetection(unittest.TestCase):
    def setUp(self):
        self.vision = Vision()
        self.checker = ArmyChecker(self.vision)
        self.frame_path = os.path.join("logs", "frame_25s.png")

    def test_heroes_templates_exist(self):
        """Verifica que existen los archivos de plantilla de todos los héroes."""
        self.assertTrue(os.path.exists("assets/buttons/hero_king_slot.png"))
        self.assertTrue(os.path.exists("assets/buttons/hero_queen_slot.png"))
        self.assertTrue(os.path.exists("assets/buttons/hero_warden_slot.png"))
        self.assertTrue(os.path.exists("assets/buttons/hero_champion_slot.png"))
        self.assertTrue(os.path.exists("assets/buttons/hero_minion_prince_slot.png"))
        self.assertTrue(os.path.exists("assets/buttons/hero_duke_dragon_slot.png"))

    def test_haste_template_exists(self):
        """Verifica que existe la plantilla del hechizo de aceleración."""
        self.assertTrue(os.path.exists("assets/buttons/spell_haste.png"))

    def test_detect_all_heroes_on_battle_frame(self):
        """Verifica que los héroes se detectan con precisión en los frames de batalla."""
        if not os.path.exists(self.frame_path):
            self.skipTest(f"Frame no encontrado: {self.frame_path}")

        img = cv2.imread(self.frame_path)
        heroes = self.checker.find_all_heroes_in_battle_bar(img)
        self.assertIn("king", heroes)
        self.assertIn("queen", heroes)
        self.assertIn("warden", heroes)

        edrag_frame = os.path.join("logs", "yolo", "edrag_attack_start_20261111_184514.png")
        if os.path.exists(edrag_frame):
            e_img = cv2.imread(edrag_frame)
            e_heroes = self.checker.find_all_heroes_in_battle_bar(e_img)
            self.assertIn("champion", e_heroes)
            self.assertIn("minion_prince", e_heroes)
            self.assertIn("warden", e_heroes)
            self.assertTrue("duke_dragon" in e_heroes or "king" in e_heroes)

        for h_name, pos in heroes.items():
            self.assertGreater(pos[1], 800, f"Posición Y de {h_name} debe estar en la barra")
            self.assertGreater(pos[0], 500, f"Posición X de {h_name} debe estar en la barra")

    def test_detect_haste_spell_on_battle_frame(self):
        """Verifica que el hechizo de aceleración se detecta en el frame de batalla."""
        if not os.path.exists(self.frame_path):
            self.skipTest(f"Frame no encontrado: {self.frame_path}")

        img = cv2.imread(self.frame_path)
        haste_pos = self.checker.find_haste_spell_in_battle_bar(img)
        self.assertIsNotNone(haste_pos)
        self.assertGreater(haste_pos[1], 800)
        self.assertGreater(haste_pos[0], 1400)


if __name__ == "__main__":
    unittest.main()
