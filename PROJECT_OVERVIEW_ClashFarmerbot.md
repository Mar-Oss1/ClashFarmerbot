# PROJECT_OVERVIEW — ClashFarmerbot

Documento técnico de referencia basado exclusivamente en el código fuente, configuración y activos reales del repositorio `ClashFarmerbot`.

---

## 1. Resumen ejecutivo

### Propósito y problema que resuelve
**ClashFarmerbot** es un bot de automatización para **Clash of Clans** (Aldea Principal en Android vía ADB) diseñado para farmear recursos (Oro, Elixir y Elixir Oscuro) de forma autónoma, segura y configurable sin intervención manual.

El problema central que resuelve es ejecutar el ciclo completo de farmeo —gestión de sesión, lectura de recursos propios y enemigos, filtrado de aldeas, despliegue táctico de tropas/hechizos/héroes, salida anticipada de batalla, telemetría y gasto automático de excedentes en muros— evitando patrones robóticos rígidos y minimizando latencias por captura o inferencia redundante.

### Flujo principal de principio a fin
1. **Arranque y validación**: se inicia desde la interfaz gráfica (`gui.py`, lanzable vía `Iniciar_Bot.bat` o `Iniciar_Bot.vbs`) o por CLI (`main.py`). Se valida `config/settings.json` (`core.config.validate_settings`), se conecta al dispositivo Android por ADB (`core.device.Device.connect`) y se precargan plantillas en RAM (`core.vision.Vision.preload_templates`).
2. **Preparación en aldea (`ENSURE_GAME_READY` -> `MAIN_VILLAGE`)**: se cierran popups/cofres/modales (`core.process_manager.ProcessManager.handle_popup`), se leen los tooltips de capacidad real de almacenes una vez por sesión (`core.state_machine.ClashStateMachine.ensure_tooltip_cached`), se leen los recursos propios (`vision.resource_reader.ResourceReader.read_own_resources`) y, si algún recurso supera el umbral configurado (`storage_upgrade_trigger_threshold = 0.90`), se ejecutan mejoras automáticas de muros (`core.wall_upgrader.WallUpgrader.upgrade_walls_sequence`).
3. **Búsqueda y evaluación (`SEARCHING_MATCH` -> `EVALUATING_LOOT`)**: se verifica disponibilidad de ejército (`vision.army_checker.ArmyChecker.can_start_battle`), se inicia búsqueda multijugador, se espera el botón `Next` y se lee el botín enemigo de forma estable (`read_enemy_loot_stable`). Si no cumple `loot_criteria`, se pulsa `Next` usando coordenadas en caché (`core.ui_cache.UICache`).
4. **Ataque (`ATTACKING`)**: según el ejército detectado (`sneaky_farming` o `edrag_rush`), `attack.registry.StrategyRegistry` despacha a:
   - `attack.deployment_strategy.DeploymentStrategy` (Duendes Furtivos + Super Rompemuros + Salto/Aceleración + Héroes, con visión YOLO + DeployZone + U-Net de muros).
   - `attack.edrag_strategy.EDragStrategy` (Dragones Eléctricos + Haste/Rage + Héroes en barrido por borde óptimo del diamante).
5. **Monitoreo y cierre (`WAITING_BATTLE_END` -> `COLLECTING_LOOT`)**: se vigila porcentaje de destrucción (`vision.damage_reader.DamageReader`), botín restante, tasa de extracción (`dLoot/6s`) y fin natural; se ejecuta rendición controlada o retorno a casa, se calcula la ganancia neta (`core.ledger.Ledger.record_post_attack`) y se persiste en SQLite (`core.telemetry.Telemetry` en `logs/telemetry.db`).

---

## 2. Arquitectura y cómo está hecho

### Stack tecnológico y dependencias clave
- **Lenguaje**: Python (entorno virtual `.venv` con Python 3.11/3.14 según `__pycache__`; versión exacta en `.venv` *por verificar*).
- **Automatización Android**: `uiautomator2>=3.0.0` (sobre ADB) encapsulado en `core/device.py`.
- **Visión por computadora**: `opencv-python>=4.8.0`, `numpy>=1.24.0`, `Pillow>=10.0.0`.
- **Inferencia Deep Learning en runtime**: `onnxruntime>=1.17.0` (modelos `.onnx` en `models/`).
- **Entrenamiento / herramientas offline** (`requirements-train.txt`): `torch>=2.0.0`, `torchvision>=0.15.0`, `ultralytics>=8.0.0`, `segmentation-models-pytorch>=0.3.0`, `onnx>=1.15.0`.
- **UI de escritorio**: `customtkinter` (importado en `gui.py`, `ui/components.py`, `ui/theme.py`; *nota: no figura en `requirements-runtime.txt`, se asume instalado en `.venv` — por verificar*).
- **OCR secundario (opcional)**: `pytesseract` y binario configurado en `TESSERACT_CMD` (solo usado como fallback secundario al leer tooltips en `vision/resource_reader.py`; la lectura principal de botín y daño usa template matching nativo con banco de escalas).
- **Persistencia**: SQLite en modo WAL (`logs/telemetry.db`) y configuración JSON (`config/settings.json`).

### Modelos de IA en `models/`
| Modelo | Tamaño aprox. | Rol en el sistema | Módulo consumidor |
|---|---:|---|---|
| `models/yolov8s.onnx` | 42.68 MB | Detección de estructuras de botín (`storage_*`, `collector_*`, `town_hall`) | `vision/yolo_detector.py` (`YoloDetector`) |
| `models/deploy_zone_finder.onnx` | 73.91 MB | Segmentación U-Net (EfficientNet-B4) de zona prohibida/desplegable | `vision/deploy_zone_detector.py` (`DeployZoneDetector`) |
| `models/wall_seg.onnx` | 25.27 MB | Segmentación U-Net (MobileNetV2, 768x352) de muros para planificar saltos | `vision/wall_seg_detector.py` (`WallSegDetector`) |
| `models/yolov8s.pt`, `yolov8n-seg.pt`, `wall_seg_prev.onnx`, `yolov8s_v1_backup.onnx` | — | Pesos de entrenamiento/respaldo | `tools/` |

### Patrones de diseño principales
- **Máquina de estados finita (`BotState` + `ClashStateMachine`)**: en `core/state_machine.py`, gobierna todo el ciclo de vida (`ENSURE_GAME_READY`, `MAIN_VILLAGE`, `SEARCHING_MATCH`, `EVALUATING_LOOT`, `ATTACKING`, `WAITING_BATTLE_END`, `COLLECTING_LOOT`, `ERROR_RECOVERY`).
- **Strategy + Protocol + Adapter + Registry**:
  - `attack/base.py` define el contrato `AttackStrategy` (`Protocol`), `AttackContext` y `AttackResult`.
  - `attack/registry.py` expone `StrategyRegistry` y los adaptadores `SneakyGoblinStrategyAdapter` y `EDragStrategyAdapter`, desacoplando `ClashStateMachine` de la implementación concreta de cada ejército.
- **Desacoplamiento por servicios en ataque**: `DeploymentStrategy` delega la percepción a `attack/perception_service.py` (`PerceptionService`), la navegación de cámara a `attack/flank_navigator.py` (`FlankNavigator`), el despliegue por cuotas a `attack/zone_quota_executor.py` (`ZoneQuotaExecutor`), la geometría pura a `attack/geometry.py` y la planificación de saltos a `attack/jump_planner.py`.
- **Circuit Breaker (`core/circuit_breaker.py`)**: rastrea fallos consecutivos por componente (`attack`, `next`, `yolo`, `wall_seg`), guarda 1 captura diagnóstica en `logs/fails/` y abre el circuito para activar fallbacks (ej. desactivar YOLO temporalmente) o pausas seguras (`_activate_safe_pause`).
- **Caché de UI con auto-aprendizaje (`core/ui_cache.py`)**: mantiene coordenadas normalizadas `(x/2400, y/1080)` y actualiza posiciones con promedio móvil exponencial (EMA, `alpha=0.35`) cuando un template coincide, habilitando clics de latencia cero y micro-verificación en ROIs pequeñas.
- **Escritura asíncrona de imágenes (`core/vision.py`)**: `save_debug_image_async` usa un `ThreadPoolExecutor(max_workers=1)` para guardar capturas debug sin bloquear el hilo de ataque (y síncrono bajo `unittest`).

### Manejo de estado y datos
- **Estado de sesión en memoria**: `core/ledger.py` (`Ledger`) lleva saldo inicial, saldo actual, ganancia acumulada, ataques completados, aldeas saltadas, capacidades reales de almacenes (`max_capacities`) y secuencia de mejora de muros.
- **Telemetría histórica**: `core/telemetry.py` (`Telemetry`) registra tablas `sessions` y `attacks` en `logs/telemetry.db` con `PRAGMA journal_mode=WAL` y tolerancia a fallos de E/S. La GUI abre esta base en modo solo lectura (`read_only=True`).
- **Instrumentación de latencia**: `core/perf.py` (`PerfCollector`, `perf_span`) mide tramos clave por ataque en memoria y emite un resumen `⏱️ perf | total=...` en el log (parseado en vivo por `ui/components.py`).

### Configuración, entorno y puntos de entrada
- **Variables de entorno (`.env` / `.env.example`)**: cargadas en `core/config.py` (`_load_env_file()`). Claves: `COC_DEVICE_SERIAL` (sobrescribe `device.serial` de `settings.json`) y `TESSERACT_CMD`.
- **Configuración principal (`config/settings.json`)**: controla dispositivo, `ui_cache`, `loot_criteria`, `economy` (muros y almacenes), `attack` (estrategias, YOLO, `deploy_zone_ai`, `jump_optimizer`, `jump_budget`, `edrag_rush`), `humanizer`, `rois` (porcentuales), `loot`, `camera`, `debug`, `session_limits`, `human_breaks`, `circuit_breaker` y flags `perf.*`.
- **Puntos de entrada**:
  - `gui.py`: lanzador CustomTkinter que edita `config/settings.json` vía `ui/settings_store.py` (escritura atómica con `tempfile` + `os.replace`) y lanza `main.py` como subproceso (`BotProcessController`).
  - `Iniciar_Bot.bat` / `Iniciar_Bot.vbs`: lanzadores en Windows para abrir `gui.py` usando `.venv\Scripts\pythonw.exe` (el `.vbs` es completamente sin consola).
  - `main.py`: punto de entrada headless/CLI (`python main.py [--attacks N]`).

---

## 3. Estructura de carpetas y archivos

```text
ClashFarmerbot/
├── main.py                         # CLI runner: valida config, conecta ADB, precarga templates y arranca ClashStateMachine
├── gui.py                          # Interfaz CustomTkinter: controles, settings, KPIs en vivo y subproceso main.py
├── Iniciar_Bot.bat / Iniciar_Bot.vbs # Lanzadores Windows de gui.py (.venv\Scripts\pythonw.exe)
├── .env.example                    # Plantilla de variables COC_DEVICE_SERIAL y TESSERACT_CMD
├── requirements*.txt               # Dependencias runtime (requirements-runtime.txt) y entrenamiento (requirements-train.txt)
├── AGENTS.md                       # Reglas de desarrollo, pruebas selectivas y manejo de telemetry.db / capturas
├── config/
│   └── settings.json               # Configuración integral del bot (criterios, ataque, economía, ROIs, perf, límites)
├── core/
│   ├── config.py                   # Carga .env y settings.json, expone constantes y validate_settings()
│   ├── device.py                   # Wrapper uiautomator2: connect, screenshot, tap, fast_tap, swipe_abs, pan_flank, restart_app
│   ├── state_machine.py            # Máquina de estados BotState y bucle principal ClashStateMachine
│   ├── process_manager.py          # Detección/cierre de popups, cofres, modales y verificación de juego listo
│   ├── vision.py                   # Template matching con caché RAM, ROIs por zona y save_debug_image_async()
│   ├── ui_cache.py                 # Coordenadas UI normalizadas con auto-aprendizaje EMA y micro-verificación
│   ├── ledger.py                   # Contabilidad de botín, capacidades de almacén y trigger del 90% para muros
│   ├── wall_upgrader.py            # Automatización de mejora de muros multi-nivel con filtros RSS + permanente
│   ├── wall_cost_table.py          # Tabla canónica de costos de muros (niveles 1..19 y extrapolación >=20)
│   ├── storage_cost_table.py       # Tabla canónica de capacidad de almacenes (fallback TH18: 24M / 420k)
│   ├── telemetry.py                # Persistencia SQLite (WAL) de sesiones y ataques en logs/telemetry.db
│   ├── circuit_breaker.py          # Protección ante fallos consecutivos + capturas en logs/fails/
│   ├── perf.py                     # Medición de spans de latencia por ataque en memoria
│   └── logger.py                   # Logger rotativo (logs/clash_bot.log) tolerante a bloqueos WinError 32
├── attack/
│   ├── base.py                     # Protocol AttackStrategy, AttackContext y AttackResult
│   ├── registry.py                 # StrategyRegistry y adaptadores para sneaky_farming y edrag_rush
│   ├── deployment_strategy.py      # Orquestador de ataque Sneaky Goblins + SWB + Saltos + Héroes
│   ├── edrag_strategy.py           # Orquestador de ataque E-Drag Rush (barrido por borde + Haste/Rage)
│   ├── perception_service.py       # Inferencia compartida (DeployZone, YOLO, WallSeg), máscaras congeladas y shift
│   ├── zone_quota_executor.py      # Despliegue por cuotas, validación is_legal_drop() y uso de hechizos/SWB por zona
│   ├── flank_navigator.py          # Paneos de cámara entre flancos, esperas de estabilización y retorno al centro
│   ├── jump_planner.py             # Despachador de saltos: compartments (U-Net+Beam), wall_raycast, cluster, legacy
│   └── geometry.py                 # Geometría isométrica, splines Catmull-Rom, sanitización de máscaras y caché CV
├── vision/
│   ├── yolo_detector.py            # Inferencia YOLOv8 (ONNX / .pt) filtrada por HUD para estructuras de botín
│   ├── deploy_zone_detector.py     # Inferencia ONNX de zona prohibida/desplegable y proyección O(1) al borde
│   ├── wall_seg_detector.py        # Inferencia U-Net ONNX de muros + overlay cian de auditoría
│   ├── wall_compartments.py        # Grafo topológico de compartimentos cerrados + Beam Search para saltos óptimos
│   ├── wall_raycast.py             # Raycasting OpenCV (segmentos Hough isométricos) y cruces de muros
│   ├── accessibility.py            # Clasificación de objetivos por Tiers (0/1/2) según capas de muro desde drop
│   ├── resource_reader.py          # Lectura OCR de botín enemigo, recursos propios y tooltips de almacenes
│   ├── damage_reader.py            # Lectura ultrarrápida (<0.5ms) de porcentaje de destrucción por plantillas
│   ├── army_checker.py             # Detección de ejército listo, slots de batalla (BattleBarSlots) y héroes/pets
│   ├── storage_detector.py         # Detección HSV de almacenes y verificación interactiva de rótulos
│   ├── village_analyzer.py         # Fachada VillageAnalyzer / VillageScene que agrupa percepción de escena
│   └── hud.py                      # Máscara centralizada de exclusión del HUD de batalla (get_battle_hud_mask)
├── humanizer/
│   └── behavior.py                 # Delays gaussianos (reaction_delay, burst_tap_delay) y jitter espacial
├── ui/
│   ├── settings_store.py           # Lectura/validación y guardado atómico sobre config/settings.json
│   ├── components.py               # Widgets CustomTkinter (KpiCard, SectionCard, ToggleRow) y parser de ⏱️ perf
│   └── theme.py                    # Tokens de tema oscuro (paleta, tipografía y espaciado)
├── assets/                         # Plantillas PNG: buttons/, digits/, digits_damage/
├── templates/                      # Plantillas de eventos (ej. events/christmas/yeti_nevado.png)
├── models/                         # Pesos ONNX de producción y respaldos PyTorch (.pt)
├── tests/                          # 27 archivos de pruebas unitarias e integración + fixtures/
├── tools/                          # Scripts de diagnóstico, calibración offline, etiquetado y entrenamiento Colab/YOLO/U-Net
├── scripts/                        # Utilidades de mantenimiento (safe_purge.py, pack_for_colab.py, dataset/)
└── logs/                           # Runtime: clash_bot.log, telemetry.db, fails/, runs/, yolo/, gui_error.log
```

---

## 4. Flujo de funcionamiento paso a paso

### Diagrama de la máquina de estados (`core/state_machine.py`)

```mermaid
stateDiagram-v2
    [*] --> ENSURE_GAME_READY
    ENSURE_GAME_READY --> MAIN_VILLAGE : Juego listo
    ENSURE_GAME_READY --> ERROR_RECOVERY : Fallo arranque

    MAIN_VILLAGE --> MAIN_VILLAGE : Pausa humana / Mejora de muros / Ejército incompleto
    MAIN_VILLAGE --> SEARCHING_MATCH : Click Attack -> Find Match -> Confirm
    MAIN_VILLAGE --> ENSURE_GAME_READY : No encuentra Attack/FindMatch (CircuitBreaker)

    SEARCHING_MATCH --> EVALUATING_LOOT : Detecta Next (espera post-Next)
    SEARCHING_MATCH --> ERROR_RECOVERY : Timeout Next (CircuitBreaker)

    EVALUATING_LOOT --> ATTACKING : Cumple loot_criteria
    EVALUATING_LOOT --> SEARCHING_MATCH : No cumple -> Click Next (UICache)

    ATTACKING --> WAITING_BATTLE_END : Despliegue normal exitoso
    ATTACKING --> COLLECTING_LOOT : Early exit o despliegue fallido (clean_surrender)

    WAITING_BATTLE_END --> COLLECTING_LOOT : Fin natural / Meta % / Estancamiento / dLoot bajo / Timeout
    COLLECTING_LOOT --> MAIN_VILLAGE : Lee recursos post-ataque, actualiza Ledger y Telemetry

    ERROR_RECOVERY --> ENSURE_GAME_READY : Reinicia app y espera 6s
```

### Detalle del flujo completo
1. **Entradas**:
   - `config/settings.json` + `.env` (`COC_DEVICE_SERIAL`).
   - Capturas en vivo del dispositivo vía `Device.screenshot(format="opencv")` (resolución base de referencia `2400x1080`, escalada dinámicamente si difiere).
   - Plantillas en `assets/` y modelos `.onnx` en `models/`.
2. **Bucle principal (`ClashStateMachine.run_forever`)**:
   - Inicia sesión en `Telemetry.start_session()`.
   - En cada iteración evalúa `_stop_requested` y `check_session_limits()` (máximo de ataques, duración o meta de oro/elixir/oscuro, solo fuera de combate activo).
   - En `ENSURE_GAME_READY`, `MAIN_VILLAGE` y `ERROR_RECOVERY`, llama antes a `proc_mgr.handle_popup()` para cerrar anuncios, cofres (`claim_reward_btn` / `chest_tap_text`), menús con X roja/azul o modal de entrenamiento.
3. **Aldea principal (`MAIN_VILLAGE`)**:
   - Evalúa pausas humanas configuradas (`maybe_take_human_break`).
   - Si `ledger.tooltip_cached` es `False`, ejecuta `ensure_tooltip_cached()` (toca indicadores de recursos para leer capacidad real, o aplica fallback TH18: 24M oro/elixir, 420k oscuro).
   - Lee recursos propios (`read_own_resources`) y verifica si `wall_upgrade_enabled` + algún recurso supera el 90% (`get_wall_upgrade_resources_sequence()`). Si aplica, `WallUpgrader` mejora lotes de muros y retorna para reevaluar.
   - Verifica `army.can_start_battle(screen)`; si no está listo, duerme 30s.
   - Pulsa `Attack` -> `Find Match` -> `Confirm Attack` (combinando template matching con `UICache`).
4. **Búsqueda y evaluación (`SEARCHING_MATCH` -> `EVALUATING_LOOT`)**:
   - Espera `next_btn` (timeout 25s) y aguarda `LOOT_WAIT_AFTER_NEXT_MIN..MAX` para que disipen las nubes.
   - Detecta tipo de ejército activo (`detect_active_army_type`: `edrag_rush` o `sneaky_farming`) y lee botín con `read_enemy_loot_stable` (múltiples frames consecutivos para evitar lecturas a medio conteo).
   - Si `meets_attack_criteria(loot)` es verdadero (y `debug.search_only` es falso), pasa a `ATTACKING`. Si no, pulsa `Next` con `ui_cache.get_pos("next_btn")` y vuelve a `SEARCHING_MATCH`.
5. **Ejecución de ataque (`ATTACKING`)**:
   - `StrategyRegistry.get(active_army_type).execute(ctx)`:
     - **`sneaky_farming` (`DeploymentStrategy`)**:
       1. Zoom out y detección de barra de batalla (`BattleBarSlots`).
       2. Percepción del encuadre (`PerceptionService`): congela máscara limpia de `DeployZoneDetector` (antes de lanzar hechizos que alteran colores), corre `YoloDetector` (estructuras de botín) y `WallSegDetector` (muros).
       3. Clasificación por accesibilidad (`vision/accessibility.py` -> Tier 0/1/2) y planificación de saltos (`attack/jump_planner.py` usando `wall_compartments` U-Net + Beam Search o `wall_raycast`).
       4. `ZoneQuotaExecutor` valida cada punto con `is_legal_drop()` (fuera de HUD, zona roja y bboxes), despliega Duendes Furtivos por cuotas, SWB en brechas, Hechizos de Salto/Haste y Héroes; `FlankNavigator` panea a flancos pendientes si queda botín suficiente.
     - **`edrag_rush` (`EDragStrategy`)**:
       1. Evalúa los 4 bordes del diamante (`NO`, `NE`, `SE`, `SO`) según cercanía a objetivos YOLO.
       2. Despliega funnel, barrido de Dragones Eléctricos, Héroes (y habilidades) y oleadas escalonadas de Haste/Rage evitando solapamiento (`min_haste_separation_px`).
6. **Monitoreo de batalla y recolección (`WAITING_BATTLE_END` -> `COLLECTING_LOOT`)**:
   - En `WAITING_BATTLE_END`, vigila: aparición de `Return Home` / `Claim Reward`, porcentaje de destrucción (`DamageReader`), botín en 0, botín bajo + destrucción estancada (`low_loot_stalled`), duendes agotados sin caída de botín (`goblins_exhausted_stalled`), tasa de extracción marginal (`dLoot/6s < min_loot_rate_6s` si `enable_dloot_exit=True`), o meta/estancamiento en E-Drag.
   - Ejecuta `finish_battle_sequence(allow_surrender=...)` y en `COLLECTING_LOOT` espera la aldea principal, lee recursos finales (con guard anti-glitch si lee `<1000` tras saldo alto), registra ganancia en `Ledger` y guarda fila en `Telemetry`.
7. **Manejo de errores**:
   - Excepciones en `ATTACKING` o `WAITING_BATTLE_END` disparan `clean_surrender()` y telemetría `aborted:<Excepcion>`, pasando a `ERROR_RECOVERY` (reinicia la app vía `device.restart_app()` y vuelve a `ENSURE_GAME_READY`).
   - Errores de ADB en `Device` reintentan `_reconnect()` hasta 3 veces antes de lanzar `RuntimeError`.
   - Fallos consecutivos de templates/detectores disparan `CircuitBreaker` (`max_consecutive_failures=3`), guardando captura en `logs/fails/` y activando fallback o pausa segura.

---

## 5. Guía rápida para defenderlo o explicarlo

### Decisiones técnicas notables y trade-offs
- **ONNX Runtime en CPU vs. PyTorch en runtime**: se separó `requirements-runtime.txt` de `requirements-train.txt`. En producción el bot corre YOLOv8s, DeployZoneFinder (EfficientNet-B4) y WallSeg (MobileNetV2) sobre `onnxruntime`, evitando cargar `torch`/`ultralytics` durante el farmeo y reduciendo consumo de memoria/arranque.
- **Template matching con banco de escalas vs. Tesseract OCR**: `ResourceReader` y `DamageReader` precalculan plantillas binarizadas en múltiples escalas (`SCALES = 0.78..1.08`), logrando lecturas en sub-milisegundos sin depender de procesos externos de Tesseract (que queda solo como fallback en tooltips). *Trade-off*: si Supercell cambia la tipografía o colores del HUD, hay que regenerar plantillas en `assets/digits*`.
- **Congelamiento de máscaras (`freeze_clean_deploy_mask`)**: los hechizos de Salto/Aceleración y tropas generan brillos verdes/morados que corrompen la detección de la zona roja de no-despliegue. Congelar la máscara limpia al entrar a cada zona (y propagarla entre flancos usando el desplazamiento real de cámara) evita drops ilegales durante el combate.
- **UICache con EMA + micro-verificación**: en lugar de buscar botones en pantalla completa en cada ciclo, se usan coordenadas normalizadas escalables a cualquier resolución con suavizado exponencial (`alpha=0.35`). Reduce drásticamente el tiempo entre `Next` y `Next` durante la búsqueda.
- **Calibración dependiente de 2400x1080 en constantes geométricas**: aunque las ROIs y `UICache` están normalizadas, varias constantes de `attack/geometry.py`, `attack/edrag_strategy.py` y `settings.json` (`canonical_center_x=1220`, `safe_drop_y_max=880`, radios en píxeles de `jump_optimizer`) están calibradas sobre relación de aspecto `2400x1080`. En dispositivos con aspect ratio muy distinto podría requerir recalibración (*por verificar* en dispositivos distintos).
- **Escritura asíncrona de imágenes debug y telemetría tolerante a fallos**: el guardado de PNGs corre en un `ThreadPoolExecutor(max_workers=1)` y SQLite usa modo WAL con `try/except` no bloqueantes, priorizando no perder milisegundos críticos durante la ventana de despliegue de 3 minutos.

### Preguntas típicas (respuestas cortas y directas)
- **¿Cómo evita el bot que lo detecten por patrones fijos?**
  `humanizer/behavior.py` aplica pausas con distribución gaussiana truncada (`sleep_range`), tiempos de reacción aleatorios y `tap_jitter_px` en los toques, además de pausas humanas programadas entre ataques (`human_breaks` en `settings.json`).
- **¿Cómo decide dónde tirar los Hechizos de Salto sin desperdiciarlos?**
  `vision/wall_seg_detector.py` segmenta los muros con una U-Net ONNX; `vision/wall_compartments.py` construye el grafo de compartimentos cerrados y calcula mediante Beam Search los puntos de salto (elipse calibrada `rx=85, ry=63`) que maximizan la reducción de capas de muro hacia los objetivos YOLO ponderados (`jump_loot_weights`).
- **¿Qué pasa si falla un modelo ONNX o cambia la pantalla inesperadamente?**
  `CircuitBreaker` contabiliza fallos consecutivos; al llegar al umbral (3 por defecto) guarda una captura en `logs/fails/` y activa fallback (por ejemplo, operar sin YOLO o hacer pausa segura), mientras que excepciones graves en batalla disparan `clean_surrender()` y `ERROR_RECOVERY` con reinicio de app.
- **¿Cómo sabe cuándo salir de una batalla antes de que acabe el tiempo?**
  `WAITING_BATTLE_END` evalúa en cada ciclo: botín enemigo en 0, botín restante bajo con destrucción estancada, duendes agotados sin caída de botín, o tasa marginal `dLoot/6s` por debajo de `min_loot_rate_6s` (en E-Drag además vigila meta de destrucción ≥ 70% o estancamiento de daño).
- **¿Cómo se evita que se desperdicien recursos cuando los almacenes se llenan?**
  Al iniciar sesión `Ledger` lee los tooltips de capacidad máxima real (o usa el fallback TH18: 24M Oro/Elixir, 420k Oscuro). En `MAIN_VILLAGE`, si un recurso alcanza el 90% (`storage_upgrade_trigger_threshold`), `WallUpgrader` entra automáticamente a gastar excedentes en muros antes de buscar otro ataque.
- **¿Cómo está probada la base de código?**
  Cuenta con 27 módulos de pruebas en `tests/` (`unittest`) que cubren máquina de estados, lectores OCR, detectores ONNX, compartimentos/raycast de muros, estrategias de ataque, telemetría SQLite en directorios temporales y GUI.
