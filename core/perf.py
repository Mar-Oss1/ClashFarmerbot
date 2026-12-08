"""
core/perf.py
Instrumentación ligera de latencia por ataque (en memoria, sin I/O a telemetry.db).
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
import threading
import time
from typing import Iterator

from core.config import SETTINGS
from core.logger import get_logger

log = get_logger("perf")


@dataclass
class SpanStats:
    """Estadísticas acumuladas para un tramo medido."""

    count: int = 0
    total_ms: float = 0.0
    max_ms: float = 0.0

    def record(self, elapsed_ms: float) -> None:
        self.count += 1
        self.total_ms += elapsed_ms
        if elapsed_ms > self.max_ms:
            self.max_ms = elapsed_ms


class PerfCollector:
    """Recolector de spans de latencia por ataque, seguro para múltiples hilos."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._spans: dict[str, SpanStats] = {}
        self._started_at: float = time.perf_counter()

    def record(self, name: str, elapsed_ms: float) -> None:
        if elapsed_ms < 0.0:
            elapsed_ms = 0.0
        with self._lock:
            stats = self._spans.get(name)
            if stats is None:
                stats = SpanStats()
                self._spans[name] = stats
            stats.record(elapsed_ms)

    def snapshot(self) -> dict[str, dict[str, float]]:
        with self._lock:
            return {
                k: {
                    "count": s.count,
                    "total_ms": round(s.total_ms, 2),
                    "max_ms": round(s.max_ms, 2),
                    "avg_ms": round(s.total_ms / s.count, 2) if s.count > 0 else 0.0,
                }
                for k, s in self._spans.items()
            }

    def format_summary(self, wall_total_ms: float | None = None) -> str:
        snap = self.snapshot()
        total_ms = (
            wall_total_ms
            if wall_total_ms is not None
            else (time.perf_counter() - self._started_at) * 1000.0
        )
        parts = [f"total={total_ms / 1000.0:.2f}s"]
        ordered = sorted(snap.items(), key=lambda kv: kv[1]["total_ms"], reverse=True)
        for name, data in ordered:
            ms = data["total_ms"]
            cnt = int(data["count"])
            if ms >= 1000.0:
                parts.append(f"{name}={ms / 1000.0:.2f}s({cnt})")
            else:
                parts.append(f"{name}={ms:.0f}ms({cnt})")
        return "⏱️ perf | " + " | ".join(parts)


_ACTIVE_LOCK = threading.Lock()
_ACTIVE_COLLECTOR: PerfCollector | None = None


def begin_attack_perf() -> PerfCollector:
    """Inicia un recolector nuevo para el ataque en curso."""
    global _ACTIVE_COLLECTOR
    collector = PerfCollector()
    with _ACTIVE_LOCK:
        _ACTIVE_COLLECTOR = collector
    return collector


def get_active_perf() -> PerfCollector | None:
    """Retorna el recolector activo si hay un ataque en curso."""
    with _ACTIVE_LOCK:
        return _ACTIVE_COLLECTOR


def end_attack_perf(
    collector: PerfCollector | None = None,
    *,
    emit_log: bool = True,
) -> dict[str, dict[str, float]]:
    """Finaliza el recolector activo, emite el resumen por log y retorna las métricas."""
    global _ACTIVE_COLLECTOR
    with _ACTIVE_LOCK:
        target = collector if collector is not None else _ACTIVE_COLLECTOR
        if target is _ACTIVE_COLLECTOR:
            _ACTIVE_COLLECTOR = None
    if target is None:
        return {}
    wall_ms = (time.perf_counter() - target._started_at) * 1000.0
    snap = target.snapshot()
    if emit_log:
        log.info("%s", target.format_summary(wall_total_ms=wall_ms))
    return snap


@contextmanager
def perf_span(name: str, collector: PerfCollector | None = None) -> Iterator[None]:
    """Context manager ligero para medir duración de un bloque en milisegundos."""
    target = collector if collector is not None else get_active_perf()
    if target is None:
        yield
        return
    t0 = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        target.record(name, elapsed_ms)


def build_ort_session_options(ort_module, intra_op_threads: int | None = None):
    """
    Construye `ort.SessionOptions` afinado para CPU Intel híbrida (e.g. i5-1235U):
    ejecución secuencial (`ORT_SEQUENTIAL`, `inter_op=1`) y `intra_op` acotado a P-cores.
    """
    opts = ort_module.SessionOptions()
    perf_cfg = SETTINGS.get("perf", {}) if isinstance(SETTINGS, dict) else {}
    cfg_threads = perf_cfg.get("ort_intra_op_threads") if isinstance(perf_cfg, dict) else None
    if intra_op_threads is not None:
        threads = max(1, int(intra_op_threads))
    elif isinstance(cfg_threads, int) and not isinstance(cfg_threads, bool) and cfg_threads > 0:
        threads = int(cfg_threads)
    else:
        cpu_n = os.cpu_count() or 4
        threads = min(4, max(2, cpu_n // 2))

    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    if hasattr(ort_module, "ExecutionMode") and hasattr(ort_module.ExecutionMode, "ORT_SEQUENTIAL"):
        opts.execution_mode = ort_module.ExecutionMode.ORT_SEQUENTIAL
    if hasattr(ort_module, "GraphOptimizationLevel") and hasattr(ort_module.GraphOptimizationLevel, "ORT_ENABLE_ALL"):
        opts.graph_optimization_level = ort_module.GraphOptimizationLevel.ORT_ENABLE_ALL
    if hasattr(opts, "add_session_config_entry"):
        try:
            opts.add_session_config_entry("session.intra_op.allow_spinning", "1")
        except Exception:
            pass
    return opts
