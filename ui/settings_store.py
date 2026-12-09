"""
ui/settings_store.py
Lectura, validación de tipos y escritura segura sobre config/settings.json
sin borrar ni alterar llaves no modificadas desde la UI.
"""
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "settings.json")

VALID_TARGET_RESOURCES = ("all", "gold", "elixir", "dark")
VALID_STRATEGIES = ("sneaky_farming", "edrag_rush")
PERF_FLAG_KEYS = (
    "cache_cv_ops",
    "fast_select",
    "dz_reuse_mask",
    "shift_pyramid",
    "parallel_perception",
)


def load_settings_dict(config_path: str = CONFIG_PATH) -> dict:
    """Carga el archivo settings.json o devuelve un dict vacío si no existe."""
    if not os.path.exists(config_path):
        return {}
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception as e:
        print(f"Error cargando settings desde {config_path}: {e}", file=sys.stderr)
        return {}


def parse_non_negative_int(value: Any, default: int, *, minimum: int = 0, maximum: Optional[int] = None) -> int:
    """Convierte entradas de texto/número a entero válido dentro de rango."""
    try:
        if isinstance(value, bool):
            parsed = int(value)
        elif isinstance(value, (int, float)):
            parsed = int(value)
        else:
            cleaned = "".join(ch for ch in str(value) if ch.isdigit())
            parsed = int(cleaned) if cleaned else int(default)
    except Exception:
        parsed = int(default)

    if parsed < minimum:
        parsed = minimum
    if maximum is not None and parsed > maximum:
        parsed = maximum
    return parsed


def _atomic_write_json(config_path: str, payload: dict) -> None:
    """Guarda JSON de forma atómica preservando formato legible."""
    parent_dir = os.path.dirname(os.path.abspath(config_path))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        fd, tmp_path = tempfile.mkstemp(prefix=".settings_", suffix=".tmp", dir=parent_dir or ".")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, config_path)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)


def sync_settings(
    config_path: str,
    wall_upgrade_enabled: bool,
    target_resource: str,
    include_town_hall: bool,
    min_gold: int,
    min_elixir: int,
    min_dark: int,
    attack_strategy: str,
    event_spam_mode: Optional[bool] = None,
    *,
    conditions_required: Optional[int] = None,
    search_only: Optional[bool] = None,
    max_attacks: Optional[int] = None,
    max_duration_min: Optional[int] = None,
    use_heroes: Optional[bool] = None,
    use_super_wall_breakers: Optional[bool] = None,
    use_spells: Optional[bool] = None,
    enable_camera_pan: Optional[bool] = None,
    perf_flags: Optional[dict[str, bool]] = None,
) -> dict:
    """
    Sincroniza los valores ingresados en la GUI dentro de settings.json,
    actualizando únicamente las llaves gestionadas sin perder ni alterar el resto.
    """
    settings = load_settings_dict(config_path)

    safe_gold = parse_non_negative_int(min_gold, 700000, minimum=0)
    safe_elixir = parse_non_negative_int(min_elixir, 700000, minimum=0)
    safe_dark = parse_non_negative_int(min_dark, 7000, minimum=0)

    norm_res = str(target_resource or "all").strip().lower()
    if norm_res not in VALID_TARGET_RESOURCES:
        norm_res = "all"

    norm_strat = str(attack_strategy or "sneaky_farming").strip()
    if norm_strat not in VALID_STRATEGIES:
        norm_strat = "sneaky_farming"

    # 1. Economy
    econ = settings.setdefault("economy", {})
    econ["wall_upgrade_enabled"] = bool(wall_upgrade_enabled)
    econ["enable_wall_upgrade"] = bool(wall_upgrade_enabled)

    # 2. Loot Criteria
    loot = settings.setdefault("loot_criteria", {})
    loot["target_resource"] = norm_res
    loot["include_town_hall"] = bool(include_town_hall)
    loot["min_gold"] = safe_gold
    loot["min_elixir"] = safe_elixir
    loot["min_dark_elixir"] = safe_dark
    if conditions_required is not None:
        loot["conditions_required"] = parse_non_negative_int(conditions_required, 2, minimum=1, maximum=3)
    min_loot = loot.get("min_loot")
    if not isinstance(min_loot, dict):
        min_loot = {}
    min_loot["gold"] = safe_gold
    min_loot["elixir"] = safe_elixir
    min_loot["dark"] = safe_dark
    if "dark_elixir" in min_loot:
        min_loot["dark_elixir"] = safe_dark
    loot["min_loot"] = min_loot

    # 3. Attack
    atk = settings.setdefault("attack", {})
    atk["target_resource"] = norm_res
    atk["include_town_hall"] = bool(include_town_hall)
    atk["attack_strategy"] = norm_strat
    if event_spam_mode is not None:
        atk["event_spam_mode"] = bool(event_spam_mode)
    if use_heroes is not None:
        atk["use_heroes"] = bool(use_heroes)
    if use_super_wall_breakers is not None:
        atk["use_super_wall_breakers"] = bool(use_super_wall_breakers)
    if use_spells is not None:
        atk["use_spells"] = bool(use_spells)
    if enable_camera_pan is not None:
        atk["enable_camera_pan"] = bool(enable_camera_pan)

    # 4. Debug (search_only)
    if search_only is not None:
        dbg = settings.setdefault("debug", {})
        dbg["search_only"] = bool(search_only)

    # 5. Session limits
    if max_attacks is not None or max_duration_min is not None:
        limits = settings.setdefault("session_limits", {})
        if max_attacks is not None:
            limits["max_attacks"] = parse_non_negative_int(max_attacks, 0, minimum=0)
        if max_duration_min is not None:
            limits["max_duration_min"] = parse_non_negative_int(max_duration_min, 0, minimum=0)

    # 6. Performance flags (perf.*)
    if perf_flags is not None:
        perf = settings.setdefault("perf", {})
        for key in PERF_FLAG_KEYS:
            if key in perf_flags:
                perf[key] = bool(perf_flags[key])

    _atomic_write_json(config_path, settings)
    return settings
