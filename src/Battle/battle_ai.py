"""Optional trained-AI runtime for battle mode."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

import src.const as const
from src.Battle.computer_control import (
    guard_computer_controls,
    prepare_computer_controlled_ship,
)
from src.configuration import (
    CONTROLLER_CODED,
    CONTROLLER_HUMAN,
    CONTROLLER_ORIGINAL,
    PILOT_CONTROLLERS,
    controller_chain,
    normalize_controller,
)
from src.training.contracts import action_for_index
from src.training.observation import pilot_observation

if TYPE_CHECKING:
    from src.training.model_loader import InferenceModelCache, LoadedInferenceModel
    from src.training.model_registry import PilotRepository


# What flies each AI player's ship this round, as its HUD badge shows it:
# the controller after any fallback.
CONTROLLER_LABELS = {
    "default": "Default",
    "user": "User-Trained",
    CONTROLLER_CODED: "Coded",
    CONTROLLER_ORIGINAL: "Original",
}


@dataclass(frozen=True)
class BattleControllerStatus:
    """``kind`` is ``"human"`` or the controller flying the ship."""

    kind: str


class ModelLoadFailure(RuntimeError):
    """Raised when a stored battle AI model cannot be loaded."""


IDLE_CONTROLS = {
    "forward": False,
    "left": False,
    "right": False,
    "action1": False,
    "action2": False,
}


def controls_for_action_index(action_index: int) -> dict[str, bool]:
    action = action_for_index(int(action_index))
    return {
        "forward": action.thrust,
        "left": action.turn_left,
        "right": action.turn_right,
        "action1": action.a1,
        "action2": action.a2,
    }


class PilotPressure:
    """The quiet clocks of the ships pilots fly in one battle (spec D11).

    A pilot reads how long its ship has gone without pressing the opponent,
    as it did in training, so the battle gets the training's event ledger
    and a ``PressureWatch`` per piloted side. When the battle had no ledger
    before, only the watches read it, so it keeps no events they have read.
    """

    ATTRIBUTE = "_pilot_pressure"

    def __init__(self, ledger, *, owned: bool):
        self.ledger = ledger
        self.owned = owned
        self.watches: dict[int, Any] = {}
        self.frame_id = None

    @classmethod
    def of(cls, simulation) -> "PilotPressure":
        pressure = getattr(simulation, cls.ATTRIBUTE, None)
        if pressure is None:
            ledger = getattr(simulation, "training_event_ledger", None)
            owned = ledger is None
            if owned:
                from src.training.event_ledger import BattleEventLedger

                ledger = BattleEventLedger()
                simulation.training_event_ledger = ledger
                world = getattr(simulation, "world", None)
                if world is not None and hasattr(world, "set_training_event_ledger"):
                    world.set_training_event_ledger(ledger)
            pressure = cls(ledger, owned=owned)
            setattr(simulation, cls.ATTRIBUTE, pressure)
        return pressure

    def update(self, simulation, player: int) -> None:
        """Judge the frame just flown for every watch, once per frame, then
        start watching ``player`` if no watch does yet."""

        from src.training.baseline.deployment import PressureWatch

        frame_id = getattr(simulation, "frame_id", None)
        if frame_id != self.frame_id:
            self.frame_id = frame_id
            for watch in self.watches.values():
                watch.on_step(simulation)
            read = len(self.ledger.events) if self.owned else 0
            if read:
                del self.ledger.events[:read]
                for watch in self.watches.values():
                    watch.events_trimmed(read)
        if int(player) not in self.watches:
            watch = PressureWatch(int(player))
            watch.snapshot(simulation)
            self.watches[int(player)] = watch


def reads_quiet_clock(model) -> bool:
    """The quiet clock is within every playable pilot's input prefix."""

    from src.training.contracts import QUIET_CLOCK_INDEX
    from src.training.pilot_network import is_pilot_network

    if is_pilot_network(model):
        return model.input_mean.numel() > QUIET_CLOCK_INDEX
    # model_loader wraps legacy pilots so only their original inputs reach them.
    return is_pilot_network(getattr(model, "inner", None)) and model.size > QUIET_CLOCK_INDEX


class TrainedModelController:
    """Play a trained model, deciding afresh every frame."""

    def __init__(self, player: int, model):
        self.player = int(player)
        self.model = model
        self.reads_quiet_clock = reads_quiet_clock(model)

    def actions_for_frame(self, simulation) -> dict[str, bool]:
        from src.training.checkpoint import best_action_index

        if self.reads_quiet_clock:
            PilotPressure.of(simulation).update(simulation, self.player)
        self_ship, enemy_ship = _ships_for_player(simulation, self.player)
        observation = pilot_observation(
            self_ship,
            enemy_ship,
            frame_id=getattr(simulation, "frame_id", None),
            game_objects=getattr(simulation, "world", None),
        )
        return controls_for_action_index(best_action_index(self.model, observation))


class BaselineBattleController:
    """Fly a ship with its scripted baseline strategy, deciding every frame."""

    def __init__(self, player: int):
        self.player = int(player)
        self._controller = None
        self._ship = None

    @staticmethod
    def needs_clock(ship, enemy) -> bool:
        from src.training.baseline.behaviours import REENGAGE_AFTER

        return (getattr(ship, "name", None), getattr(enemy, "name", None)) in REENGAGE_AFTER

    def actions_for_frame(self, simulation) -> dict[str, bool]:
        from src.training.baseline import BaselineController

        self_ship, enemy_ship = _ships_for_player(simulation, self.player)
        if self.needs_clock(self_ship, enemy_ship):
            PilotPressure.of(simulation).update(simulation, self.player)
        ship_name = str(getattr(self_ship, "name", ""))
        if self._controller is None or self._controller.ship_name != ship_name:
            self._controller = BaselineController(ship_name)
        elif self._ship is not self_ship:
            self._controller.reset()
        self._ship = self_ship
        observation = pilot_observation(
            self_ship,
            enemy_ship,
            frame_id=getattr(simulation, "frame_id", None),
            game_objects=getattr(simulation, "world", None),
        )
        return controls_for_action_index(int(self._controller.decide(observation)))


class OriginalBattleController:
    """An Awesome pilot with immediate perception and private randomness."""

    def __init__(self, player, simulation):
        self.player = player
        self._ship = None
        self._controller = None
        self._seed = getattr(simulation, "pilot_seed", None)
        if self._seed is None:
            # A live round can supply an RNG instead of a seed. Snapshot it
            # once without changing subsequent physics or spawn draws.
            import random

            rng = getattr(simulation, "rng", random)
            self._seed = rng.getstate() if hasattr(rng, "getstate") else random.getstate()

    def actions_for_frame(self, simulation):
        from src.training.original import OriginalController

        ship, enemy = _ships_for_player(simulation, self.player)
        if self._controller is None or self._controller.ship_name != ship.name:
            factory = getattr(ship, "original_pilot", OriginalController.for_player)
            self._controller = factory(ship.name, self._seed, self.player)
        elif self._ship is not ship:
            self._controller.reset()
        self._ship = ship
        observation = self._controller.observe(
            ship, enemy, frame_id=simulation.frame_id, game_objects=simulation.world,
        )
        controls = controls_for_action_index(self._controller.decide(observation))
        if getattr(ship, "suppress_original_special", False):
            controls["action2"] = False
        return controls


class BattleAIManager:
    """Flies the AI players' ships (spec D12). Each player's controller picks
    who flies, falling back ship by ship: the player's own pilot to the
    Default pilot, the Default pilot to the coded AI."""

    def __init__(
        self,
        ai_enabled: Mapping[int, Any],
        repository: PilotRepository | None = None,
        model_cache: InferenceModelCache | None = None,
        model_inference_available: bool = True,
    ):
        self.controllers = {
            player: normalize_controller(
                ai_enabled.get(player, ai_enabled.get(str(player), False))
            )
            for player in (1, 2)
        }
        self.model_inference_available = bool(model_inference_available)
        if self.model_inference_available:
            if repository is None:
                from src.training.model_registry import PilotRepository

                repository = PilotRepository(
                    const.DEFAULT_PILOTS_PATH,
                    const.MODELS_PATH,
                )
            if model_cache is None:
                from src.training.model_loader import game_pilot_cache

                model_cache = game_pilot_cache()
        self.repository = repository
        self.model_cache = model_cache
        self._controllers: dict[int, Any] = {}
        self._statuses: dict[int, BattleControllerStatus] = {}
        self.load_failures: dict[int, tuple[str, ...]] = {}

    def pilot_sources(self) -> tuple[str, ...]:
        """The pilots this battle's AI players can fly, in catalog order."""

        wanted = {
            source
            for controller in self.controllers.values()
            if controller != CONTROLLER_HUMAN
            for source in controller_chain(controller)
            if source in PILOT_CONTROLLERS
        }
        return tuple(source for source in PILOT_CONTROLLERS if source in wanted)

    def bind_round(self, simulation) -> None:
        self._controllers.clear()
        self._statuses.clear()
        self.load_failures.clear()
        for player in (1, 2):
            if not self.is_ai_player(player):
                continue
            ship, _ = _ships_for_player(simulation, player)
            prepare_computer_controlled_ship(ship)
            if self.controllers[player] == CONTROLLER_ORIGINAL:
                self._controllers[player] = OriginalBattleController(player, simulation)
                self._statuses[player] = BattleControllerStatus(CONTROLLER_ORIGINAL)
                self.load_failures[player] = ()
                continue
            loaded, failures = self.resolve_pilot(player, str(getattr(ship, "name", "")))
            self.load_failures[player] = tuple(failures)
            if loaded is None:
                self._use_coded(player)
            else:
                self._controllers[player] = TrainedModelController(player, loaded.model)
                self._statuses[player] = BattleControllerStatus(loaded.pilot.source)

    def actions_for_frame(self, simulation) -> dict[int, dict[str, bool]]:
        actions = {}
        for player, controller in self._controllers.items():
            ship, enemy = _ships_for_player(simulation, player)
            if getattr(ship, "entry_frames_left", 0) or not getattr(ship, "currently_alive", True):
                if getattr(controller, "reads_quiet_clock", False) or (
                    isinstance(controller, BaselineBattleController) and controller.needs_clock(ship, enemy)
                ):
                    PilotPressure.of(simulation).update(simulation, player)
                continue
            try:
                controls = controller.actions_for_frame(simulation)
            except Exception:
                # A pilot that fails hands the ship to the coded AI; coded AI
                # that fails starts afresh next frame, idle for this one.
                self._use_coded(player)
                controls = dict(IDLE_CONTROLS)
                if not isinstance(controller, BaselineBattleController):
                    try:
                        controls = self._controllers[player].actions_for_frame(simulation)
                    except Exception:
                        self._use_coded(player)
            actions[player] = guard_computer_controls(controls, ship, enemy)
        return actions

    def _use_coded(self, player: int) -> None:
        self._controllers[player] = BaselineBattleController(player)
        self._statuses[player] = BattleControllerStatus(CONTROLLER_CODED)

    def is_ai_player(self, player: int) -> bool:
        return self.controllers.get(int(player), CONTROLLER_HUMAN) != CONTROLLER_HUMAN

    def label_for_player(self, player: int) -> str | None:
        if not self.is_ai_player(int(player)):
            return None
        return CONTROLLER_LABELS.get(self.status_for_player(player).kind)

    def status_for_player(self, player: int) -> BattleControllerStatus:
        player = int(player)
        if not self.is_ai_player(player):
            return BattleControllerStatus(CONTROLLER_HUMAN)
        return self._statuses.get(player, BattleControllerStatus(CONTROLLER_CODED))

    def resolve_pilot(self, player: int, ship_name: str) -> tuple[LoadedInferenceModel | None, list[str]]:
        """The ship picker and the battle fly the same cached pilot."""
        controller = self.controllers[player]
        if not self.model_inference_available or controller not in PILOT_CONTROLLERS:
            return None, []
        return self._resolve_pilot(ship_name, controller)

    def _resolve_pilot(self, ship_name, controller):
        """The first loaded pilot along the fallback chain and any failures."""
        from src.training.model_registry import model_basename

        failures = []
        for source in controller_chain(controller):
            if source not in PILOT_CONTROLLERS:
                break
            loaded = self.model_cache.entry_for(ship_name, source)
            if loaded is None:
                error = self.model_cache.error_for(ship_name, source)
                if error:
                    failures.append(f"{CONTROLLER_LABELS[source]} {model_basename(ship_name)}: {error}")
                continue
            return loaded, failures
        return None, failures


def _ships_for_player(simulation, player: int):
    if int(player) == 1:
        return simulation.player1, simulation.player2
    return simulation.player2, simulation.player1
