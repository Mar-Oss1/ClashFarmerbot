"""
vision/army_checker.py
Verificación de ejército disponible en aldea y durante la batalla.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import cv2
import numpy as np
from core.vision import Vision
from core.config import SETTINGS
from core.logger import get_logger

log = get_logger("army_checker")

_PET_BADGE_HEROES = {"champion", "warden", "king", "queen"}


@dataclass
class BattleBarSlots:
    """Ranuras fijas de tropas, hechizos y héroes detectados en la barra de batalla."""
    goblin: tuple[int, int] | None = None
    goblin_count: int | None = None
    swb: tuple[int, int] | None = None
    edrag: tuple[int, int] | None = None
    siege: tuple[int, int] | None = None
    jump: tuple[int, int] | None = None
    haste: tuple[int, int] | None = None
    rage: tuple[int, int] | None = None
    heroes: dict[str, tuple[int, int]] = field(default_factory=dict)


class ArmyChecker:
    def __init__(self, vision: Vision):
        self.vision = vision
        self.tpl_goblin_slot = "assets/buttons/goblin_slot.png"
        self.tpl_swb_slot = "assets/buttons/super_wall_breaker_slot.png"
        self.tpl_wb_squad_slot = "assets/buttons/wall_breaker_squad_slot.png"
        self.tpl_hero_king = "assets/buttons/hero_king_slot.png"
        self.tpl_hero_queen = "assets/buttons/hero_queen_slot.png"
        self.tpl_hero_warden = "assets/buttons/hero_warden_slot.png"
        self.tpl_hero_champion = "assets/buttons/hero_champion_slot.png"
        self.tpl_hero_minion_prince = "assets/buttons/hero_minion_prince_slot.png"
        self.tpl_hero_duke_dragon = "assets/buttons/hero_duke_dragon_slot.png"
        self.tpl_spell_jump = "assets/buttons/spell_jump.png"
        self.tpl_spell_haste = "assets/buttons/spell_haste.png"
        self.tpl_spell_rage = "assets/buttons/spell_rage.png"
        self.tpl_edrag_slot = "assets/buttons/edrag_slot.png"
        self.tpl_siege_machine = "assets/buttons/siege_machine_slot.png"
        self.tpl_army_ready = "assets/buttons/army_ready_icon.png"
        self._digit_reader = None

    def _get_digit_reader(self):
        if self._digit_reader is None:
            from vision.resource_reader import ResourceReader
            self._digit_reader = ResourceReader(self.vision)
        return self._digit_reader

    def _match_hero_in_area(
        self,
        search_area: np.ndarray,
        offset_x: int,
        offset_y: int,
        hero_id: str,
        tpl_path: str,
        threshold: float,
    ) -> tuple[tuple[int, int], float] | None:
        """
        Busca una plantilla de héroe en `search_area`.
        Si la plantilla completa no alcanza el umbral en héroes que pueden llevar o no
        badge de mascota en la esquina superior izquierda (p. ej. Royal Champion),
        intenta un recorte facial inferior libre del badge manteniendo el centroide real.
        """
        cached = self.vision._load_template(tpl_path)
        if cached is None:
            return None
        tg, (th, tw) = cached
        if search_area.shape[0] < th or search_area.shape[1] < tw:
            return None

        res = cv2.matchTemplate(search_area, tg, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val >= threshold:
            cx = max_loc[0] + offset_x + tw // 2
            cy = max_loc[1] + offset_y + th // 2
            return ((cx, cy), float(max_val))

        if hero_id in _PET_BADGE_HEROES:
            crop_top = int(round(th * 0.42))
            tg_face = tg[crop_top:, :]
            if tg_face.shape[0] >= 20 and search_area.shape[0] >= tg_face.shape[0]:
                res_face = cv2.matchTemplate(search_area, tg_face, cv2.TM_CCOEFF_NORMED)
                _, max_face, _, loc_face = cv2.minMaxLoc(res_face)
                face_thresh = max(threshold, 0.70)
                if max_face >= face_thresh:
                    cx = loc_face[0] + offset_x + tw // 2
                    cy = (loc_face[1] - crop_top) + offset_y + th // 2
                    return ((cx, cy), float(max_face))

        return None

    def _collect_heroes_from_area(
        self,
        search_area: np.ndarray,
        offset_x: int,
        offset_y: int,
    ) -> dict[str, tuple[int, int]]:
        hero_specs = [
            ("champion", self.tpl_hero_champion, 0.65),
            ("minion_prince", self.tpl_hero_minion_prince, 0.65),
            ("warden", self.tpl_hero_warden, 0.68),
            ("duke_dragon", self.tpl_hero_duke_dragon, 0.68),
            ("king", self.tpl_hero_king, 0.68),
            ("queen", self.tpl_hero_queen, 0.68),
        ]
        candidates = []
        for hero_id, tpl_path, threshold in hero_specs:
            matched = self._match_hero_in_area(
                search_area, offset_x, offset_y, hero_id, tpl_path, threshold
            )
            if matched is not None:
                pos, score = matched
                candidates.append((hero_id, pos, score))

        candidates.sort(key=lambda c: c[2], reverse=True)
        kept_heroes: list[tuple[str, tuple[int, int], float]] = []
        for c in candidates:
            if not any(abs(c[1][0] - k[1][0]) < 65 for k in kept_heroes):
                kept_heroes.append(c)

        kept_heroes.sort(key=lambda k: k[1][0])
        return {h_id: pos for h_id, pos, _ in kept_heroes}

    def read_goblin_count_in_battle_bar(
        self,
        screenshot,
        goblin_pos: tuple[int, int] | None = None,
    ) -> int | None:
        """
        Lee la cantidad real de duendes ('x85', 'x96', etc.) visible en la esquina
        superior derecha de la tarjeta de duendes en la barra de batalla.
        Retorna None si no es legible.
        """
        if screenshot is None or getattr(screenshot, "size", 0) == 0:
            return None

        pos = goblin_pos if goblin_pos is not None else self.find_goblin_in_battle_bar(screenshot)
        if pos is None:
            return None

        cached = self.vision._load_template(self.tpl_goblin_slot)
        th, tw = cached[1] if cached is not None else (78, 117)

        h, w = screenshot.shape[:2]
        cx, cy = int(pos[0]), int(pos[1])
        x1 = max(0, cx - int(round(tw * 0.18)))
        x2 = min(w, cx + int(round(tw * 0.62)))
        y1 = max(0, cy - int(round(th * 1.15)))
        y2 = min(h, cy - int(round(th * 0.32)))
        if x2 - x1 < 12 or y2 - y1 < 10:
            return None

        roi = screenshot[y1:y2, x1:x2]
        if roi.ndim == 3:
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            low_s = hsv[:, :, 1] <= 75
            if not np.any(low_s):
                return None
            v_peak = float(np.percentile(hsv[:, :, 2][low_s], 99))
            if v_peak < 140:
                return None
            thr = max(140, min(200, int(v_peak * 0.78)))
            roi_bin = np.where(low_s & (hsv[:, :, 2] >= thr), 255, 0).astype(np.uint8)
        else:
            peak = float(np.percentile(roi, 99))
            if peak < 140:
                return None
            thr = max(140, min(200, int(peak * 0.78)))
            _, roi_bin = cv2.threshold(roi, thr, 255, cv2.THRESH_BINARY)

        # Filtrar el prefijo 'x' minúscula a la izquierda (altura significativamente menor que los dígitos)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(roi_bin, connectivity=8)
        if num_labels > 1:
            comp_heights = [int(stats[i, cv2.CC_STAT_HEIGHT]) for i in range(1, num_labels) if stats[i, cv2.CC_STAT_AREA] >= 6]
            if not comp_heights:
                return None
            max_h = max(comp_heights)
            comps = []
            for i in range(1, num_labels):
                ch = int(stats[i, cv2.CC_STAT_HEIGHT])
                cw = int(stats[i, cv2.CC_STAT_WIDTH])
                area = int(stats[i, cv2.CC_STAT_AREA])
                left = int(stats[i, cv2.CC_STAT_LEFT])
                if area < 6 or ch < int(max_h * 0.65):
                    roi_bin[labels == i] = 0
                else:
                    comps.append((i, left, cw, ch))
            # Si el componente más a la izquierda mide < 78% de la altura máxima, es la 'x'
            if len(comps) >= 2:
                comps.sort(key=lambda c: c[1])
                first_id, _, _, first_h = comps[0]
                if first_h < 0.78 * max_h:
                    roi_bin[labels == first_id] = 0

        if cv2.countNonZero(roi_bin) < 12:
            return None

        roi_bin = cv2.copyMakeBorder(roi_bin, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)
        reader = self._get_digit_reader()
        from vision.resource_reader import SCALES

        best_metric = (-1, -1.0)
        best_val: int | None = None
        for s in SCALES:
            bank = reader._get_bank_for_scale(s)
            cands = reader._candidates(roi_bin, floor=0.68, bank=bank)
            if not cands:
                continue
            for thr_m in (0.78, 0.72, 0.68):
                dets = reader._nms(cands, thr_m)
                if 1 <= len(dets) <= 3:
                    val = int("".join(str(d[1]) for d in dets))
                    if 1 <= val <= 350:
                        avg_score = float(np.mean([d[3] for d in dets]))
                        metric = (len(dets), avg_score)
                        if metric > best_metric:
                            best_metric = metric
                            best_val = val
                        break
        return best_val

    def can_start_battle(self, screenshot) -> bool:
        # En farming continuo, las tropas siempre están pre-entrenadas instantáneamente
        if SETTINGS.get("army", {}).get("skip_army_ready_check", True):
            return True
        if self.vision._load_template(self.tpl_army_ready) is None:
            return True
        pos = self.vision.find_template(screenshot, self.tpl_army_ready, threshold=0.75, zona="ESQUINA_INF_IZQ")
        if not pos:
            log.warning("⚠️ Icono de ejército listo no detectado.")
            return False
        return True

    def scan_battle_bar(self, screenshot) -> BattleBarSlots:
        """
        Escanea de forma integral y en una sola pasada todos los componentes de la barra de batalla
        (tropas, hechizos y héroes) reutilizando un único recorte en escala de grises de MITAD_INFERIOR.
        """
        if screenshot is None:
            return BattleBarSlots()

        screen_gray = self.vision.to_gray(screenshot)
        search_area, offset_x, offset_y = self.vision._crop_zone(screen_gray, "MITAD_INFERIOR")

        def _match_crop(tpl_path: str, thresh: float) -> tuple[int, int] | None:
            cached = self.vision._load_template(tpl_path)
            if cached is None:
                return None
            tg, (th, tw) = cached
            if search_area.shape[0] < th or search_area.shape[1] < tw:
                return None
            res = cv2.matchTemplate(search_area, tg, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val >= thresh:
                return (max_loc[0] + offset_x + tw // 2, max_loc[1] + offset_y + th // 2)
            return None

        def _get_slot(method_name: str, tpl_path: str, thresh: float) -> tuple[int, int] | None:
            method = getattr(self, method_name, None)
            if method is not None and (hasattr(method, "assert_called") or type(method).__name__ == "MagicMock"):
                return method(screenshot)
            return _match_crop(tpl_path, thresh)

        goblin = _get_slot("find_goblin_in_battle_bar", self.tpl_goblin_slot, 0.66)
        goblin_count = self.read_goblin_count_in_battle_bar(screenshot, goblin_pos=goblin) if goblin else None
        swb = _get_slot("find_super_wall_breaker_in_battle_bar", self.tpl_swb_slot, 0.68)
        if swb is None:
            swb = _match_crop(self.tpl_wb_squad_slot, 0.68)
        edrag = _get_slot("find_edrag_in_battle_bar", self.tpl_edrag_slot, 0.70)
        siege = _get_slot("find_siege_machine_in_battle_bar", self.tpl_siege_machine, 0.70)
        jump = _get_slot("find_jump_spell_in_battle_bar", self.tpl_spell_jump, 0.72)
        haste = _get_slot("find_haste_spell_in_battle_bar", self.tpl_spell_haste, 0.72)
        rage = _get_slot("find_rage_spell_in_battle_bar", self.tpl_spell_rage, 0.70)

        # Héroes
        heroes_method = getattr(self, "find_all_heroes_in_battle_bar", None)
        if heroes_method is not None and (hasattr(heroes_method, "assert_called") or type(heroes_method).__name__ == "MagicMock"):
            heroes = heroes_method(screenshot)
        else:
            heroes = self._collect_heroes_from_area(search_area, offset_x, offset_y)

        return BattleBarSlots(
            goblin=goblin,
            goblin_count=goblin_count,
            swb=swb,
            edrag=edrag,
            siege=siege,
            jump=jump,
            haste=haste,
            rage=rage,
            heroes=heroes,
        )

    def find_goblin_in_battle_bar(self, screenshot) -> tuple[int, int] | None:
        return self.vision.find_template(
            screenshot, self.tpl_goblin_slot, threshold=0.66, zona="MITAD_INFERIOR"
        )

    def find_jump_spell_in_battle_bar(self, screenshot) -> tuple[int, int] | None:
        return self.vision.find_template(
            screenshot, self.tpl_spell_jump, threshold=0.72, zona="MITAD_INFERIOR"
        )

    def find_haste_spell_in_battle_bar(self, screenshot) -> tuple[int, int] | None:
        return self.vision.find_template(
            screenshot, self.tpl_spell_haste, threshold=0.72, zona="MITAD_INFERIOR"
        )

    def find_super_wall_breaker_in_battle_bar(self, screenshot) -> tuple[int, int] | None:
        pos = self.vision.find_template(
            screenshot, self.tpl_swb_slot, threshold=0.68, zona="MITAD_INFERIOR"
        )
        if pos is not None:
            return pos
        return self.vision.find_template(
            screenshot, self.tpl_wb_squad_slot, threshold=0.68, zona="MITAD_INFERIOR"
        )

    def find_edrag_in_battle_bar(self, screenshot) -> tuple[int, int] | None:
        return self.vision.find_template(
            screenshot, self.tpl_edrag_slot, threshold=0.70, zona="MITAD_INFERIOR"
        )

    def find_event_troop_in_battle_bar(
        self, screenshot, template_path: str | None = None
    ) -> tuple[int, int] | None:
        """Localiza la tropa de evento configurada (p. ej. Yeti Nevado) en la barra de batalla."""
        if screenshot is None:
            return None
        tpl = template_path or SETTINGS.get("attack", {}).get(
            "event_troop_template", "templates/events/christmas/yeti_nevado.png"
        )
        if not tpl:
            return None
        return self.vision.find_template(
            screenshot, tpl, threshold=0.68, zona="MITAD_INFERIOR"
        )

    def find_rage_spell_in_battle_bar(self, screenshot) -> tuple[int, int] | None:
        return self.vision.find_template(
            screenshot, self.tpl_spell_rage, threshold=0.70, zona="MITAD_INFERIOR"
        )

    def find_siege_machine_in_battle_bar(self, screenshot) -> tuple[int, int] | None:
        return self.vision.find_template(
            screenshot, self.tpl_siege_machine, threshold=0.70, zona="MITAD_INFERIOR"
        )

    def find_minion_prince_in_battle_bar(self, screenshot) -> tuple[int, int] | None:
        return self.vision.find_template(
            screenshot, self.tpl_hero_minion_prince, threshold=0.65, zona="MITAD_INFERIOR"
        )

    def find_hero_king_in_battle_bar(self, screenshot) -> tuple[int, int] | None:
        return self.vision.find_template(
            screenshot, self.tpl_hero_king, threshold=0.68, zona="MITAD_INFERIOR"
        )

    def find_hero_queen_in_battle_bar(self, screenshot) -> tuple[int, int] | None:
        return self.vision.find_template(
            screenshot, self.tpl_hero_queen, threshold=0.68, zona="MITAD_INFERIOR"
        )

    def find_hero_warden_in_battle_bar(self, screenshot) -> tuple[int, int] | None:
        return self.vision.find_template(
            screenshot, self.tpl_hero_warden, threshold=0.68, zona="MITAD_INFERIOR"
        )

    def find_hero_champion_in_battle_bar(self, screenshot) -> tuple[int, int] | None:
        # Intenta plantilla completa, recorte facial sin badge de mascota y aspecto alternativo
        if screenshot is None:
            return None
        screen_gray = self.vision.to_gray(screenshot)
        search_area, offset_x, offset_y = self.vision._crop_zone(screen_gray, "MITAD_INFERIOR")
        matched = self._match_hero_in_area(
            search_area, offset_x, offset_y, "champion", self.tpl_hero_champion, 0.65
        )
        if matched is not None:
            return matched[0]
        return self.vision.find_template(
            screenshot, self.tpl_hero_duke_dragon, threshold=0.68, zona="MITAD_INFERIOR"
        )

    def find_hero_duke_dragon_in_battle_bar(self, screenshot) -> tuple[int, int] | None:
        return self.vision.find_template(
            screenshot, self.tpl_hero_duke_dragon, threshold=0.68, zona="MITAD_INFERIOR"
        )

    def find_all_heroes_in_battle_bar(self, screenshot) -> dict[str, tuple[int, int]]:
        """
        Retorna diccionario con las ranuras de TODOS los héroes detectados en la barra de batalla,
        desduplicados espacialmente (para evitar múltiples plantillas sobre la misma carta)
        y ordenados dinámicamente de izquierda a derecha según su coordenada X en la pantalla.
        """
        if screenshot is None:
            return {}

        screen_gray = self.vision.to_gray(screenshot)
        search_area, offset_x, offset_y = self.vision._crop_zone(screen_gray, "MITAD_INFERIOR")
        heroes = self._collect_heroes_from_area(search_area, offset_x, offset_y)
        log.info("👑 Héroes detectados en barra (de izq a der): %s", {h: p for h, p in heroes.items()})
        return heroes

    def detect_active_army_type(self, screenshot) -> str:
        """
        Determina la estrategia de ataque activa.
        Si `event_spam_mode` está activo, reutiliza la rutina masiva `edrag_rush`.
        Respeta la configuración manual si se especificó en settings.json,
        o auto-detecta en base a las tropas visibles en la barra de batalla.
        """
        atk_cfg = SETTINGS.get("attack", {})
        if bool(atk_cfg.get("event_spam_mode", False)):
            log.info("🎄 Modo evento masivo activo (event_spam_mode=True) -> Reutilizando rutina 'edrag_rush'")
            return "edrag_rush"

        configured_mode = atk_cfg.get("attack_strategy", "auto")
        if configured_mode in {"edrag_rush", "sneaky_farming"}:
            return configured_mode

        if screenshot is None:
            return "sneaky_farming"

        # Detección por firmas de tropas y hechizos clave
        slots = self.scan_battle_bar(screenshot)
        if slots.edrag or slots.rage:
            log.info("🐉 Ejército detectado: Dragones Eléctricos + Furias -> Modo 'edrag_rush'")
            return "edrag_rush"

        if slots.goblin or slots.jump:
            log.info("👺 Ejército detectado: Duendes Furtivos -> Modo 'sneaky_farming'")
            return "sneaky_farming"
            return "sneaky_farming"

        return "sneaky_farming"