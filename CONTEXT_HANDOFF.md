# ClashFarmerbot — Context Handoff

## 1. Últimos 10 commits y `git status`
```text
c68a447 fix(combat): omitir Tier 1/2 sin brecha, evaluar dLoot/dt entre zonas y añadir resumen de ataque
0ef26f4 feat(attack): integrar accesibilidad por Tiers, anti-duplicado de hechizos y cuota wb_per_breach
0faee5b feat(combat): añadir corte temprano por tasa de botín (dLoot/dt)
fa6e231 feat(vision): añadir clasificador de accesibilidad por raycast (accessibility.py) y tests
7ff0bcf fix(yolo): detectar imgsz dinámico desde ONNX y scripts de empaquetado Colab
f916d0b Organize attack/audit debug captures by date (YYYY-MM-DD)
a3f1e05 feat(attack): add conditional south rescue pan for hidden loot behind troop bar
8de6d41 feat(state_machine,attack): add goblins_exhausted_stalled early exit and configurable saturation threshold
b2d97d9 feat(gui,telemetry): add read-only telemetry aggregations and Statistics tab (Block 3)
486a99c feat(attack): stop goblin deployment when battle bar slot turns grayscale
```
**`git status -s`:**
- **Modificados (`M`):** `attack/jump_planner.py`, `config/settings.json`, `core/logger.py`, `tests/test_army_checker.py`, `tests/test_core_stability.py`, `tests/test_deploy_zone_detector.py`, `tests/test_jump_planner_integration.py`, `tests/test_storage_trigger.py`, `tests/test_wall_upgrader.py`
- **Eliminados (`D`):** `ejemplos/img/{Screenshot_20261127-120938_Clash_of_Clans.png,bonus.png,cofre.png,event_cofre.png,gift.png,jump_ref.jpg}`, `gu_a_maestra_de_prompts_para_agy.md`, `tests/{test_deep_corridor_and_swb.py,test_drop_validation.py,test_heroes_haste_and_cross_pan.py}`
- **Sin seguimiento (`??`):** `AGENTS.md`, `colab_bundle_yolo/`, `ejemplos/img/1000939557..1000939630.png`, `CONTEXT_HANDOFF.md`

## 2. Arquitectura clave actual
- **`core/`**
  - `state_machine.py`: Máquina de estados principal del loop de farmeo, búsqueda, combate y economía.
  - `device.py`: Wrapper ADB/uiautomator2 para capturas, taps, swipes y control del dispositivo.
  - `config.py`: Carga y validación de `config/settings.json`.
  - `telemetry.py`: Registro SQLite (`logs/telemetry.db`) de sesiones, ataques y agregaciones de solo lectura.
  - `vision.py`: Utilidades de captura, templates y guardado asíncrono de debug por fecha (`YYYY-MM-DD`).
  - `circuit_breaker.py`: Protección contra fallos repetidos por componente.
  - `ui_cache.py`: Caché de coordenadas de botones UI con micro-verificación.
  - `wall_upgrader.py` / `wall_cost_table.py` / `storage_cost_table.py`: Mejora automática de muros y disparador de almacenes.
  - `ledger.py` / `logger.py` / `process_manager.py`: Contabilidad de sesión, logging y gestión de procesos.
- **`vision/`**
  - `accessibility.py`: Clasificador de accesibilidad por raycast (`Tier 0/1/2`) sobre mapa de muros.
  - `yolo_detector.py`: Inferencia ONNX YOLOv8 para estructuras y recursos (con `imgsz` dinámico).
  - `deploy_zone_detector.py`: Detección de zona de despliegue válida vía `deploy_zone_finder.onnx`.
  - `wall_seg_detector.py` / `wall_compartments.py` / `wall_raycast.py`: Segmentación U-Net de muros, compartimentos y raycast.
  - `resource_reader.py` / `damage_reader.py` / `army_checker.py` / `hud.py`: OCR de botín, % daño, barra de tropas/héroes y HUD.
  - `storage_detector.py` / `village_analyzer.py`: Detección de almacenes y análisis de aldea.
- **`attack/`**
  - `deployment_strategy.py`: Estrategia `sneaky_farming` (Tiers, cuotas `wb_per_breach`, hechizos, `dLoot/dt`, rescate sur).
  - `jump_planner.py`: Planificación de saltos por compartimentos y exclusión espacial.
  - `edrag_strategy.py`: Estrategia alternativa `edrag_rush`.

## 3. Parámetros activos (`config/settings.json`)
- **Estrategia activa:** `sneaky_farming` (`deployment_mode: structure_quota_deployment`, `boundary_detection_mode: deploy_zone_finder`)
- **Botín mínimo (`loot_criteria`):** `min_gold: 800000`, `min_elixir: 800000`, `min_dark_elixir: 7000`, `conditions_required: 2`
- **Corte temprano `dLoot/dt`:** `enable_dloot_exit: true`, `min_loot_rate_6s: 35000`
- **Rompemuros:** `wb_per_breach: 2` (`use_super_wall_breakers: true`, `swb_per_entry: 2`)
- **Radios de exclusión de hechizos/brechas:** `wb_breach_exclusion_radius_px: 160.0`, `jump_exclusion_radius_px: 220.0`, `haste_exclusion_radius_px: 180.0` (`jump_memory_radius_px: 90`)

## 4. Métricas de última sesión (`logs/telemetry.db`, `session_id = 34`)
*(Nota: `session_id = 36` tiene `total_attacks = 0`; última sesión con ataques es `session_id = 34`, 13 ataques en ~0.4607 h).*
- **Ataques:** 13 | **Duración promedio:** `99.19 s`
- **Oro/h:** ~26,677,780 (`12,291,209` total) | **Elixir/h:** ~27,761,763 (`12,790,642` total) | **Oscuro/h:** ~21,442 (`9,879` total)
- **Desglose `end_reason`:** `goblins_exhausted_stalled`: 5, `completed`: 5, `low_loot_rate_exit`: 2, `low_loot_stalled`: 1

## 5. Pendientes conocidos
- **Tests:** Fallo preexistente en `test_all_4_jumps_deployed` (`tests/test_jump_planner_integration.py`). Suite completa en `tests/` lanzada en segundo plano para verificación.
- **TODOs / Ajustes:** Sin `TODO`/`FIXME` activos en `core/`, `vision/`, `attack/`. Pendiente revisar/limpiar archivos modificados y eliminados en working tree antes de commitear.
