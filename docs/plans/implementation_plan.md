# Plan: rendimiento y refactorización limpia (ClashFarmerbot)

> [!IMPORTANT]
> Alcance: **solo rendimiento y estructura**. No cambia ninguna regla de negocio: cuotas, umbrales `max_deploy_dist_*`, tiers, presupuesto de saltos, `exterior_settle_sec`, orden de flancos ni retornos recíprocos. Todo cambio que pueda alterar decisiones va detrás de un flag `perf.*` (por defecto `false` hasta validarlo).

## 1. Flujo actual (modo activo `structure_quota_deployment`)

```mermaid
flowchart TD
    SM["state_machine._tick ATTACKING"] -->|"if army == edrag_rush"| ED["EDragStrategy.execute_attack"]
    SM --> DS["DeploymentStrategy.execute_attack"]
    DS --> SV["_survey_and_analyze_village: zoom_out, screenshot, YOLO, DeployZone"]
    SV --> BB["army.scan_battle_bar"]
    BB --> Q["_deploy_by_structure_quotas"]
    Q --> Z1["_execute_single_zone_quota_deploy CENTRO (fase 1 exterior + fase 2 núcleo)"]
    Q --> FL["por flanco: _pan_flank, _wait_after_pan, _execute_single_zone_quota_deploy, pan de regreso, _check_interzone_dloot_exit (OCR)"]
    FL --> ZD["por zona: screenshot, YOLO, get_boundary_polygons (DeployZone), freeze/resolve mask, camera_shift xN, WallSeg, accessibility, drops"]
    ZD --> DV["Device: fast_tap / hold_burst / tap (d.click) / screenshot vía HTTP jsonrpc de u2"]
```

**Tiempos medidos** (`logs/clash_bot.log.1`, ataque de las 20:47:47):

| Tramo | Duración |
|---|---|
| `zoom_out` | ~3 s |
| Reconocimiento (screenshot + YOLO + DeployZone + debug) | ~3 s |
| Fin del reconocimiento → inicio del pipeline (`scan_battle_bar` y otros) | ~2 s |
| **Paneo de flanco → "Accesibilidad raycast"** | **6–7 s por flanco** (N: 7 s, S: 6 s) |
| Drop de recolector (2 duendes) | ~0.6–0.9 s cada uno |
| Drop de almacén (6 duendes, `hold_burst`) | ~2–3 s cada uno |
| Pipeline completo | ~80 s |

## 2. Los 5 cuellos de botella principales (CPU/ADB)

| # | Cuello de botella | Evidencia en el código | Ahorro estimado* |
|---|---|---|---|
| 1 | **Re-percepción secuencial por flanco**: YOLO (imgsz 1280) → DeployZone (UNet + resize del mapa de probabilidad a 2400×1080 + `connectedComponents` + `distanceTransform` completo) → WallSeg (UNet + N cierres morfológicos a resolución completa) | `_execute_single_zone_quota_deploy` L3251/3275/3317. `get_boundary_polygons` siempre llama a `predict_mask` sin revisar `matches_frame` (deploy_zone_detector L313). Las 3 sesiones ORT usan `intra_op=4` y corren en serie | 0.8–2.0 s/flanco |
| 2 | **Post-proceso OpenCV/NumPy redundante**: `_compute_exact_camera_shift` (`matchTemplate` sobre ~2400×864 en escala de grises) se llama **3–4 veces con el mismo par de frames** por zona, sin memoizar. `np.where(mask==0,0,1)` sobre 2.6 M px **en cada llamada** a `_is_legal_drop`, que también actúa como validador de `enforce_min_separation`. `np.array_equal` sobre frames de 7.7 MB | L2165/2218/2249/2283/3308/4024; L3524; L2214 | 0.3–1.0 s/flanco |
| 3 | **RPC por toque en ADB/u2**: `tap()` usa `d.click` (con `waitForIdle`) en cada selección de slot (`_ensure_*_selected` + sleeps fijos de 0.18–0.35 s). `fast_tap` hace 2 HTTP + sleep. Los paneos usan `d.shell("input swipe")`, que crea un proceso nuevo cada vez | device.py L136/L153; deployment_strategy L1341/1456/1486/2425–2445 | 1.5–4 s/ataque |
| 4 | **Screenshots y OCR redundantes**: 18 llamadas a `screenshot()`. Hay capturas extra cada 4 drops, al final de cada zona y en verificaciones de slot agotado. `_check_interzone_dloot_exit` lee el botín por OCR tras cada flanco | L4113, L4128, L1266 | 0.5–1.5 s/ataque |
| 5 | **Arranque del reconocimiento en serie**: zoom (pinch de 40 pasos + settle), luego YOLO, luego DeployZone y luego `scan_battle_bar`, sin solapar la inferencia con las esperas del dispositivo | L2370–2413, L4672 | 0.5–1.5 s/ataque |

\* Estimaciones, no mediciones. La Fase 0 mide la línea base real antes de tocar nada; si algún tramo no cumple el umbral, se recalibra el plan.

**Ahorro total esperado: ~5–12 s por ataque (~6–15 % del pipeline)**, sin cambiar decisiones.

## 3. Principales puntos de acoplamiento

1. **God-class**: `attack/deployment_strategy.py` tiene 4 856 líneas y mezcla percepción, geometría, planificación, actuación, cámara, inventario y debug. Hace 68 lecturas de `SETTINGS.get` en rutas calientes.
2. **La state machine conoce detalles internos de las estrategias**: escribe `_exterior_only_exit`, `_dloot_early_exit`, `_offered_loot` y `_yolo_circuit_open`; lee `_last_yolo_ok`, `_early_exit_triggered` y `_combat_deploy_start_ts`. Además ramifica con `if active_army_type == "edrag_rush"` en `ATTACKING` y `WAITING_BATTLE_END` (state_machine L824–905).
3. **Las estrategias se saltan `Device`**: usan `self.device.d.shell(...)`, `self.device.d.click` y coordenadas fijas de 2400×1080. El código productivo comprueba `is_mock` y `type(...).__name__ == "MagicMock"`.
4. **Singletons ocultos y llamadas cruzadas**: `get_detector()`, `get_deploy_zone_detector()` y `get_wall_seg_detector()` se llaman inline. WallSeg y `wall_compartments` disparan DeployZone por su cuenta si no reciben la máscara.
5. **Lógica duplicada** entre `EDragStrategy` y `DeploymentStrategy`: detección + máscara, validación de puntos legales, lectura de botín y despliegue de héroes.

## 4. Objetivo medible (Definition of Done)

- [ ] **Línea base registrada** (F0): línea `⏱️ perf` por ataque con los tramos `zoom`, `recon`, `zone[X].perception`, `zone[X].drops`, `pan`, `ocr` y `total`, en 5 ataques reales.
- [ ] **p50 "paneo → primer drop" por flanco ≤ 4.0 s** (hoy son 6–7 s).
- [ ] **Tiempo total del pipeline −10 % o mejor** (p50 sobre 5 ataques) frente a la línea base.
- [ ] **Equivalencia de decisiones**: sobre los frames fijados en los tests, mismos objetivos, tiers y cuotas, y drops con una diferencia de ±2 px o menos con los flags `perf.*` activados frente a desactivados.
- [ ] `state_machine.py` sin ramas `edrag_rush` en `ATTACKING`/`WAITING_BATTLE_END` y sin acceso a atributos privados de las estrategias.
- [ ] `deployment_strategy.py` ≤ 3 000 líneas, con re-exports compatibles.
- [ ] Todos los tests afectados en verde y `logs/telemetry.db*` sin tocar.

## 5. Fases (pequeñas, reversibles, un commit cada una)

```mermaid
flowchart LR
    F0["F0 Instrumentación"] --> F1["F1 Memoizar shift y máscaras"]
    F0 --> F3["F3 Fast paths ADB"]
    F1 --> F2["F2 Percepción por frame"]
    F2 --> F4["F4 FrameProvider"]
    F0 --> F5["F5 Interfaz AttackStrategy"]
    F5 --> F6["F6 Extraer módulos de DeploymentStrategy"]
    F2 --> F6
```

| Fase | Cambio | Riesgo | Reversión | Impacto estimado |
|---|---|---|---|---|
| **F0** | `core/perf.py`: context manager `perf_span(name)` + resumen por ataque en el log (no en `telemetry.db`) | Nulo | Quitar spans | 0 ms (habilita medir) |
| **F1** | Memoizar `_compute_exact_camera_shift` con LRU(8) indexada por fingerprint de ambos frames. Binarizar `clean_mask` una sola vez por zona y pasarla a `_is_legal_drop`. Cachear `_sanitize_deploy_mask` por id/fingerprint de máscara. Reemplazar `np.array_equal` por comparación de fingerprint | Bajo: mismo resultado exacto | `perf.cache_cv_ops=false` | −0.3–1.0 s/flanco |
| **F2** | `get_boundary_polygons` reutiliza `last_mask` si `matches_frame`. Opcional: `matchTemplate` a escala 0.5× + refinamiento de ±2 px a resolución completa. ORT: `intra_op` = núcleos físicos, `execution_mode` secuencial y prefetch de YOLO ∥ DeployZone en `ThreadPoolExecutor(2)` (ORT libera el GIL), con hilos repartidos para no sobresuscribir la CPU | Medio: el shift a 0.5× puede variar ±1 px | `perf.dz_reuse_mask`, `perf.shift_pyramid`, `perf.parallel_perception` | −0.8–2.0 s/flanco |
| **F3** | `Device.select_slot(x,y)` vía `fast_tap` (sin `waitForIdle`) para elegir cartas/hechizos. `Device.swipe_abs()` y `pan_flank` reemplazan los `d.shell("input swipe")` del survey y del fallback. Sin cambiar coordenadas ni duraciones de paneo | Medio: verificar que la carta queda seleccionada | `perf.fast_select=false` | −1.5–4 s/ataque |
| **F4** | `FrameProvider.latest(max_age_ms)`: reutiliza el frame post-burst para el chequeo de slot agotado y la sincronización al final de la zona. La verificación de rebote sigue usando **captura fresca** | Bajo-medio | `perf.frame_reuse_ms=0` | −0.5–1.5 s/ataque |
| **F5** | `attack/base.py`: `AttackStrategy` (Protocol) con `name`, `army_types`, `execute(ctx) -> AttackResult` y `wait_battle_end(ctx) -> AttackResult` (con default). `AttackContext` contiene device, perception, settings y offered_loot. `AttackResult` es un dataclass con success, end_reason, early_exit, allow_surrender, destruction_pct, usage y detector_health. `attack/registry.py` resuelve por `army_type`. Adaptadores finos sobre las dos estrategias actuales; la state machine solo consume `AttackResult` | Bajo: los adaptadores no tocan la lógica interna | Volver al `if/else` (un commit) | 0 ms, desacople |
| **F6** | Extraer sin reescribir: (a) funciones de geometría de nivel módulo → `attack/geometry/drop_geometry.py`; (b) `FlankNavigator` (paneo, espera, retorno); (c) `ZoneQuotaExecutor` (`_execute_single_zone_quota_deploy` + helpers); (d) `PerceptionService` (`core/perception.py`) con `FrameAnalysis` lazy (detections, deploy_mask, binary_mask, dist_map, wall_mask) compartido por las dos estrategias. Re-exports en `deployment_strategy.py` para no romper imports ni tests | Medio: tamaño del diff | Re-exports permiten revertir por sub-paso | 0 ms, deja la interfaz lista para nuevos ejércitos |

**Añadir un ejército nuevo después de F5/F6** = crear `attack/strategies/<ejercito>.py` que implemente `AttackStrategy` usando `PerceptionService` + `Device` + `FlankNavigator`, y registrarlo en `registry.py`. No hace falta tocar la state machine.

## 6. Inventario de archivos

**Nuevos**
- `core/perf.py` (F0)
- `core/frame_provider.py` (F4)
- `core/perception.py` (F2/F6)
- `attack/base.py`, `attack/registry.py` (F5)
- `attack/geometry/__init__.py`, `attack/geometry/drop_geometry.py`, `attack/flank_navigator.py`, `attack/zone_quota_executor.py` (F6)

**Modificados**
- `attack/deployment_strategy.py`: spans, caches, uso de `Device`/FrameProvider, extracción con re-exports.
- `attack/edrag_strategy.py`: adaptador `AttackStrategy` y uso de `PerceptionService` (F5/F6).
- `core/state_machine.py`: consumir el registry y `AttackResult` (F5).
- `core/device.py`: `select_slot`, `swipe_abs`, spans (F0/F3).
- `vision/deploy_zone_detector.py`: reutilizar la máscara en `get_boundary_polygons` (F2).
- `vision/yolo_detector.py`, `vision/wall_seg_detector.py`: opciones de sesión ORT y spans (F0/F2).
- `config/settings.json`: **solo** se añade el bloque `perf.*` (flags), sin cambiar valores existentes.

**Congelados (no se tocan)**
- `logs/telemetry.db`, `-shm`, `-wal`
- `models/*.onnx`
- `attack/jump_planner.py` (reglas)
- `vision/accessibility.py` (lógica de tiers)
- `vision/wall_compartments.py`
- Constantes `_GOBLIN_QUOTA` y `_QUOTA_PRIORITY`
- `backups/`, `colab_bundle/`, `tools/`, `scripts/`

## 7. Estrategia de pruebas (extender antes de crear, según AGENTS.md)

| Fase | Tests a extender |
|---|---|
| F0 | `tests/test_vision_performance.py`: `perf_span` acumula y resume, sin I/O a `telemetry.db` |
| F1 | `tests/test_camera_survey.py`: shift memoizado = shift sin caché; invalidación al cambiar de frame. `tests/test_quota_drop_and_inventory.py`: `_is_legal_drop` produce el mismo veredicto con la máscara precomputada |
| F2 | `tests/test_deploy_zone_detector.py`: `get_boundary_polygons` no re-infiere si `matches_frame`. `tests/test_vision_performance.py`: shift piramidal dentro de ±1 px frente al de resolución completa; percepción en paralelo = resultado secuencial |
| F3 | `tests/test_device.py`: `select_slot` usa `touch.down/up` y hace fallback a `tap`; `swipe_abs` sin `d.shell` |
| F4 | `tests/test_quota_drop_and_inventory.py`: la verificación de rebote siempre pide captura fresca; el chequeo de slot reutiliza el frame |
| F5 | `tests/test_core_stability.py`: registry y dispatch por `army_type`; la state machine usa `AttackResult`. `tests/test_edrag_strategy.py`: el adaptador conserva early-exit y surrender |
| F6 | `tests/test_boundary_detection.py`, `tests/test_quota_drop_and_inventory.py`, `tests/test_e2e_village_analysis.py`: imports antiguos siguen funcionando; decisiones golden sobre frames fijados |

**Comandos de validación** (selectivos por fase):
```powershell
.\.venv\Scripts\python.exe -m unittest -v tests.test_vision_performance tests.test_camera_survey
.\.venv\Scripts\python.exe -m unittest -v tests.test_deploy_zone_detector tests.test_device
.\.venv\Scripts\python.exe -m unittest -v tests.test_quota_drop_and_inventory tests.test_boundary_detection
.\.venv\Scripts\python.exe -m unittest -v tests.test_core_stability tests.test_edrag_strategy tests.test_e2e_village_analysis
```

**Validación en vivo** (tras F1, F2, F3 y F4): 5 ataques con flags en `false` y 5 con flags en `true`, comparando los resúmenes `⏱️ perf` con los criterios de la sección 4.

> [!WARNING]
> Varios tests dependen de detalles de implementación: strings legacy `input swipe ...` en el docstring del survey, el fallback `d.shell` en `_pan_flank` y los chequeos de `MagicMock`. F3 y F6 deben conservar esa compatibilidad o actualizar los tests en el mismo commit.
