# AGENTS.md — Reglas del Repositorio ClashFarmerbot

## Convenciones de Pruebas (`tests/`)
- **Extender antes de crear:** Antes de crear un archivo `test_*.py` nuevo, busca el archivo de tests existente del módulo correspondiente y agrega allí los casos nuevos.
- **Cero duplicación de cobertura:** Evita duplicar pruebas unitarias que validen exactamente el mismo método y escenario en múltiples archivos. Mantén separados únicamente los niveles distintos (unitario aislado vs. integración vs. E2E).
- **Ejecución selectiva:** Ejecuta únicamente los tests afectados usando el entorno virtual del proyecto:
  ```powershell
  .\.venv\Scripts\python.exe -m unittest -v tests.<modulo_afectado>
  ```

## Seguridad y Datos Operativos
- **No modificar ni borrar `logs/telemetry.db`** (ni `telemetry.db-shm` / `telemetry.db-wal`) durante desarrollo o pruebas; las pruebas unitarias que usen SQLite o archivos de salida deben operar en directorios temporales (`tempfile.TemporaryDirectory`).
- **No realizar llamadas síncronas a `cv2.imwrite` en `attack/`:** Usar `save_debug_image_async` y `build_dated_capture_path` de `core/vision.py` para organizar capturas bajo subdirectorios `YYYY-MM-DD`.
