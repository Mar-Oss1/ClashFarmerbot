"""
attack/registry.py
Registro de estrategias por army_type y adaptadores finos sobre las estrategias existentes.
"""
from __future__ import annotations

from typing import Any

from attack.base import AttackContext, AttackResult, AttackStrategy
from attack.deployment_strategy import DeploymentStrategy
from attack.edrag_strategy import EDragStrategy


class SneakyGoblinStrategyAdapter:
    """Adaptador AttackStrategy sobre DeploymentStrategy sin alterar su lógica interna."""

    name: str = "sneaky_farming"
    army_types: tuple[str, ...] = ("sneaky_farming",)

    def __init__(self, impl: DeploymentStrategy) -> None:
        self._impl = impl

    def execute(self, ctx: AttackContext) -> AttackResult:
        if ctx.yolo_circuit_open:
            self._impl._yolo_circuit_open = True
        self._impl._exterior_only_exit = False
        self._impl._dloot_early_exit = False
        self._impl._early_exit_reason = ""
        self._impl._offered_loot = ctx.offered_loot

        success = bool(self._impl.execute_attack())

        return self._build_result(success=success)

    def snapshot_result(self) -> AttackResult:
        return self._build_result(success=True)

    def _build_result(self, *, success: bool) -> AttackResult:
        immediate_early_exit = bool(getattr(self._impl, "_dloot_early_exit", False))
        if getattr(self._impl, "_exterior_only_exit", False):
            end_reason = (
                getattr(self._impl, "_early_exit_reason", "exterior_clear_only")
                or "exterior_clear_only"
            )
        elif immediate_early_exit:
            end_reason = (
                getattr(self._impl, "_early_exit_reason", "low_loot_rate_exit")
                or "low_loot_rate_exit"
            )
        else:
            end_reason = "completed"

        usage = self.get_usage_summary()
        troops_exhausted = bool(
            self._impl.are_goblins_exhausted()
            if hasattr(self._impl, "are_goblins_exhausted")
            else getattr(self._impl, "_troop_inventory", {}).get("goblins", 1) <= 0
        )

        return AttackResult(
            success=success,
            end_reason=end_reason,
            early_exit=immediate_early_exit,
            allow_surrender=True,
            usage=usage,
            yolo_ok=getattr(self._impl, "_last_yolo_ok", None),
            wall_seg_ok=getattr(self._impl, "_last_wall_seg_ok", None),
            troops_exhausted=troops_exhausted,
        )

    def get_usage_summary(self) -> dict[str, Any]:
        if hasattr(self._impl, "get_attack_usage_summary"):
            return self._impl.get_attack_usage_summary()
        return {}


class EDragStrategyAdapter:
    """Adaptador AttackStrategy sobre EDragStrategy sin alterar su lógica interna."""

    name: str = "edrag_rush"
    army_types: tuple[str, ...] = ("edrag_rush",)

    def __init__(self, impl: EDragStrategy) -> None:
        self._impl = impl

    def execute(self, ctx: AttackContext) -> AttackResult:
        if ctx.yolo_circuit_open:
            self._impl._yolo_circuit_open = True

        success = bool(self._impl.execute_attack())
        return self._build_result(success=success)

    def snapshot_result(self) -> AttackResult:
        return self._build_result(success=True)

    def _build_result(self, *, success: bool) -> AttackResult:
        early_triggered = bool(getattr(self._impl, "_early_exit_triggered", False))
        end_reason = (
            str(getattr(self._impl, "_early_exit_reason", "early_exit") or "early_exit")
            if early_triggered
            else "completed"
        )
        return AttackResult(
            success=success,
            end_reason=end_reason,
            # EDragStrategy cierra la batalla en WAITING_BATTLE_END (conserva captura battle_end_edrag)
            early_exit=False,
            allow_surrender=bool(getattr(self._impl, "_allow_early_surrender", True)),
            destruction_pct=getattr(self._impl, "_last_damage_pct", None),
            usage=self.get_usage_summary(),
            yolo_ok=getattr(self._impl, "_last_yolo_ok", None),
            wall_seg_ok=getattr(self._impl, "_last_wall_seg_ok", None),
            battle_deploy_start_ts=getattr(self._impl, "_combat_deploy_start_ts", None),
            last_damage_increase_ts=getattr(self._impl, "_last_damage_increase_ts", None),
            battle_early_exit=early_triggered,
        )

    def get_usage_summary(self) -> dict[str, Any]:
        if hasattr(self._impl, "get_attack_usage_summary"):
            return self._impl.get_attack_usage_summary()
        return {}


class StrategyRegistry:
    """Registro de estrategias indexado por army_type con estrategia por defecto."""

    def __init__(self, default_strategy: AttackStrategy | None = None) -> None:
        self._strategies: dict[str, AttackStrategy] = {}
        self._default: AttackStrategy | None = default_strategy

    def register(self, strategy: AttackStrategy, *, default: bool = False) -> None:
        for army_type in strategy.army_types:
            self._strategies[str(army_type).strip().lower()] = strategy
        if default or self._default is None:
            self._default = strategy

    def get(self, army_type: str | None) -> AttackStrategy:
        key = str(army_type or "").strip().lower()
        if key in self._strategies:
            return self._strategies[key]
        if self._default is not None:
            return self._default
        raise KeyError(f"No hay estrategia registrada para army_type={army_type!r}")

    def list_army_types(self) -> tuple[str, ...]:
        return tuple(self._strategies.keys())


def build_default_registry(
    device: Any,
    vision: Any,
    army_checker: Any,
    *,
    sneaky_strategy: DeploymentStrategy | None = None,
    edrag_strategy: EDragStrategy | None = None,
) -> StrategyRegistry:
    """Construye el registro por defecto con las estrategias existentes."""
    sneaky_impl = sneaky_strategy or DeploymentStrategy(device, vision, army_checker)
    edrag_impl = edrag_strategy or EDragStrategy(device, vision, army_checker=army_checker)

    registry = StrategyRegistry()
    registry.register(SneakyGoblinStrategyAdapter(sneaky_impl), default=True)
    registry.register(EDragStrategyAdapter(edrag_impl))
    return registry
