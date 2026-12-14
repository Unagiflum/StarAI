"""Baseline controllers: per-frame strategy runner, trainee phase mixer,
and a simulation-driven opponent adapter."""

from __future__ import annotations

from typing import Any, Sequence

from src.training.baseline.behaviours import ShipBehaviour
from src.training.baseline.engine import BaselineContext, BaselineMemory
from src.training.baseline.observation_view import ObservationView
from src.training.baseline.strategies import idle, may_evade, shared, strategy_for
from src.training.contracts import TrainingAction, action_for_index


class BaselineController:
    """Choose one action per frame from a ship's baseline strategy.

    With ``entry``, the ship flies ``strategies.shared`` from that table
    entry instead of its own (candidate settings in the arena).
    """

    # Read-only deployment trials can substitute a decision rule without
    # changing perception, movement priority or the other player's pilot.
    context_type = BaselineContext

    def __init__(
        self,
        ship_name: str,
        variant: str | None = None,
        *,
        entry: ShipBehaviour | None = None,
    ):
        self.ship_name = str(ship_name)
        self.variant = variant
        self.entry = entry
        self._strategy = shared if entry is not None else strategy_for(self.ship_name, variant)
        self.memory = BaselineMemory()

    def reset(self) -> None:
        """Forget episode state; keep learned turning estimates."""

        self.memory.reset_episode()

    def begin_phase(self) -> None:
        """Start a fresh run of baseline control after other control."""

        self.memory.reset_episode()

    def interrupt(self) -> None:
        """Note that other control flew the ship since the last decision."""

        self.memory.forget_previous_frame()

    def decide(self, observation: Sequence[float]) -> int:
        view = ObservationView(observation)
        self.memory.begin_decision(view)
        context = self.context_type(
            ship_name=self.ship_name,
            view=view,
            memory=self.memory,
            entry=self.entry,
        )
        context.avoid_planet()
        if may_evade(context):
            context.evade_threats()
        if view.enemy is not None:
            self._strategy(context)
            context.keep_moving()
            context.hold_thrust_while_confused()
        else:
            idle(context)
        context.skirt_planet()
        if self.ship_name == "Utwig":
            context.resolve_utwig_controls()
        self.memory.end_decision(view)
        return context.plan.action_index()




class BaselineOpponentController:
    """Drive an opponent ship from its baseline strategy, deciding every
    frame from the opponent's own observation."""

    def __init__(self) -> None:
        self._controller: BaselineController | None = None

    def reset(self) -> None:
        if self._controller is not None:
            self._controller.reset()

    def direct_controls_for_frame(self, simulation) -> TrainingAction:
        from src.Battle.battle_ai import BaselineBattleController, PilotPressure
        from src.Battle.computer_control import guard_computer_controls
        from src.training.observation import pilot_observation

        ship = simulation.player2
        if BaselineBattleController.needs_clock(ship, simulation.player1):
            PilotPressure.of(simulation).update(simulation, 2)
        ship_name = str(getattr(ship, "name", ""))
        if self._controller is None or self._controller.ship_name != ship_name:
            self._controller = BaselineController(ship_name)
        observation = pilot_observation(
            ship,
            simulation.player1,
            frame_id=getattr(simulation, "frame_id", None),
            game_objects=getattr(simulation, "world", None),
        )
        action_index = self._controller.decide(observation)
        return guard_computer_controls(
            action_for_index(action_index),
            ship,
            simulation.player1,
        )

    def controls_for_frame(self, simulation) -> dict[str, bool]:
        action = self.direct_controls_for_frame(simulation)
        return {
            "forward": action.thrust,
            "left": action.turn_left,
            "right": action.turn_right,
            "action1": action.a1,
            "action2": action.a2,
        }
