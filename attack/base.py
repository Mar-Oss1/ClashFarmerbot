"""
attack/base.py
Contratos desacoplados para estrategias de ataque (Protocol + AttackContext + AttackResult).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class AttackContext:
    """Dependencias y contexto de batalla entregados a una estrategia de ataque."""

    device: Any
    vision: Any
    army: Any
    settings: dict[str, Any] = field(default_factory=dict)
    offered_loot: dict[str, int] | None = None
    yolo_circuit_open: bool = False
    attack_num: int = 1
    runs_dir: str | None = None


@dataclass
class AttackResult:
    """Resultado normalizado de la ejecución de una estrategia de ataque."""

    success: bool
    end_reason: str = "completed"
    early_exit: bool = False
    allow_surrender: bool = True
    destruction_pct: float | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    yolo_ok: bool | None = None
    wall_seg_ok: bool | None = None
    battle_deploy_start_ts: float | None = None
    last_damage_increase_ts: float | None = None
    battle_early_exit: bool = False
    troops_exhausted: bool = False


@runtime_checkable
class AttackStrategy(Protocol):
    """Interfaz común para estrategias de ataque registradas por tipo de ejército."""

    name: str
    army_types: tuple[str, ...]

    def execute(self, ctx: AttackContext) -> AttackResult:
        """Ejecuta la fase de despliegue de la estrategia y retorna AttackResult."""
        ...

    def get_usage_summary(self) -> dict[str, Any]:
        """Retorna el resumen de recursos/tropas consumidos en el último ataque."""
        ...

    def snapshot_result(self) -> AttackResult:
        """Construye un AttackResult con el estado actual de la estrategia (sin ejecutarla)."""
        ...
