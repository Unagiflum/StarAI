"""Optional trained-AI runtime for battle mode."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import random
from typing import Any, TYPE_CHECKING

import src.const as const
from src.Battle.computer_control import (
    guard_computer_controls,
    prepare_computer_controlled_ship,
)
from src.toroidal import wrapped_delta
from src.training.contracts import action_for_index
from src.training.observation import encode_observation

if TYPE_CHECKING:
    from src.training.model_loader import InferenceModelCache
    from src.training.model_registry import TrainingModelRepository, TrainingModelSlot


# Per-player AI choice in battle mode: a trained model when one exists, or the
# ship's scripted baseline strategy.
AI_MODE_TRAINED = "trained"
AI_MODE_BASELINE = "baseline"
AI_MODES = (AI_MODE_TRAINED, AI_MODE_BASELINE)


def normalize_ai_setting(value) -> str | None:
    """Return ``None`` for a human player, otherwise the player's AI mode.

    Accepts the legacy boolean AI flag (``True`` means a trained model) and
    the explicit mode strings.
    """

    if value is None or value is False:
        return None
    if isinstance(value, str):
        return value if value in AI_MODES else None
    return AI_MODE_TRAINED if bool(value) else None


@dataclass(frozen=True)
class BattleAIModel:
    model: Any
    slot: TrainingModelSlot
    label: str


@dataclass(frozen=True)
class BattleControllerStatus:
    kind: str
    slot: int | None = None


class ModelLoadFailure(RuntimeError):
    """Raised when a stored battle AI model cannot be loaded."""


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
    """Whether ``model`` reads the quiet clock: a pilot of the current
    observation schema (older models read only their first inputs)."""

    from src.training.pilot_network import is_pilot_network

    return is_pilot_network(model)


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
        observation = encode_observation(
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

    def actions_for_frame(self, simulation) -> dict[str, bool]:
        from src.training.baseline import BaselineController

        self_ship, enemy_ship = _ships_for_player(simulation, self.player)
        ship_name = str(getattr(self_ship, "name", ""))
        if self._controller is None or self._controller.ship_name != ship_name:
            self._controller = BaselineController(ship_name)
        elif self._ship is not self_ship:
            self._controller.reset()
        self._ship = self_ship
        observation = encode_observation(
            self_ship,
            enemy_ship,
            frame_id=getattr(simulation, "frame_id", None),
            game_objects=getattr(simulation, "world", None),
        )
        return controls_for_action_index(int(self._controller.decide(observation)))


class FallbackController:
    """Last-resort controller if the baseline cannot run."""

    def __init__(self, player: int, *, rng=None):
        self.player = int(player)
        self.rng = rng or random
        self.action1_held = False
        self.action2_held = False

    def actions_for_frame(self, simulation) -> dict[str, bool]:
        self_ship, enemy_ship = _ships_for_player(simulation, self.player)
        if not _ship_is_alive(enemy_ship):
            self.action1_held = False
            self.action2_held = False
            return {
                "forward": False,
                "left": False,
                "right": False,
                "action1": False,
                "action2": False,
            }
        left, right = _turn_toward_target(self_ship, enemy_ship)
        self._update_button_state("action1_held", 1.0 / const.FPS)
        self._update_button_state("action2_held", 1.0 / (2.0 * const.FPS))
        return {
            "forward": True,
            "left": left,
            "right": right,
            "action1": self.action1_held,
            "action2": self.action2_held,
        }

    def _update_button_state(self, attribute: str, probability: float) -> None:
        if self.rng.random() < probability:
            setattr(self, attribute, not getattr(self, attribute))


class BattleAIManager:
    def __init__(
        self,
        ai_enabled: Mapping[int, bool],
        repository: TrainingModelRepository | None = None,
        rng=None,
        model_cache: InferenceModelCache | None = None,
        model_inference_available: bool = True,
    ):
        self.ai_modes = {
            player: normalize_ai_setting(
                ai_enabled.get(player, ai_enabled.get(str(player), False))
            )
            for player in (1, 2)
        }
        self.ai_enabled = {
            player: mode is not None for player, mode in self.ai_modes.items()
        }
        self.rng = rng or random
        self.model_inference_available = bool(model_inference_available)
        if self.model_inference_available:
            if repository is None:
                from src.training.model_registry import TrainingModelRepository

                repository = TrainingModelRepository(
                    const.DEFAULT_MODELS_PATH,
                    const.MODELS_PATH,
                )
            if model_cache is None:
                from src.training.model_loader import InferenceModelCache

                model_cache = InferenceModelCache()
        self.repository = repository
        self.model_cache = model_cache
        self._controllers: dict[int, Any] = {}
        self._labels: dict[int, str] = {}
        self._statuses: dict[int, BattleControllerStatus] = {}
        self.load_failures: dict[int, tuple[str, ...]] = {}

    def bind_round(self, simulation) -> None:
        self._controllers.clear()
        self._labels.clear()
        self._statuses.clear()
        self.load_failures.clear()
        for player in (1, 2):
            if not self.is_ai_player(player):
                continue
            ship, _ = _ships_for_player(simulation, player)
            prepare_computer_controlled_ship(ship)
            if self.ai_modes.get(player) == AI_MODE_BASELINE:
                self.load_failures[player] = ()
                self._use_baseline(player, label="Baseline")
                continue
            if self.model_inference_available:
                loaded, failures = self._resolve_model(
                    str(getattr(ship, "name", ""))
                )
            else:
                loaded, failures = None, []
            self.load_failures[player] = tuple(failures)
            if loaded is None:
                # No trained model: fly the baseline strategy instead.
                self._use_baseline(player, label="None found")
            else:
                self._controllers[player] = TrainedModelController(
                    player,
                    loaded.model,
                )
                self._labels[player] = loaded.label
                self._statuses[player] = BattleControllerStatus(
                    "ai",
                    int(loaded.slot.slot),
                )

    def actions_for_frame(self, simulation) -> dict[int, dict[str, bool]]:
        actions = {}
        for player, controller in self._controllers.items():
            try:
                controls = controller.actions_for_frame(simulation)
            except Exception:
                if isinstance(controller, BaselineBattleController):
                    fallback = FallbackController(player, rng=self.rng)
                    self._controllers[player] = fallback
                    self._labels[player] = "None found"
                    self._statuses[player] = BattleControllerStatus("simple")
                    controls = fallback.actions_for_frame(simulation)
                else:
                    self._use_baseline(player, label="None found")
                    controls = self._controllers[player].actions_for_frame(simulation)
            ship, enemy = _ships_for_player(simulation, player)
            actions[player] = guard_computer_controls(controls, ship, enemy)
        return actions

    def _use_baseline(self, player: int, *, label: str) -> None:
        self._controllers[player] = BaselineBattleController(player)
        self._labels[player] = label
        self._statuses[player] = BattleControllerStatus("baseline")

    def is_ai_player(self, player: int) -> bool:
        return bool(self.ai_enabled.get(int(player), False))

    def label_for_player(self, player: int) -> str | None:
        return self._labels.get(int(player)) if self.is_ai_player(int(player)) else None

    def status_for_player(self, player: int) -> BattleControllerStatus:
        player = int(player)
        if not self.is_ai_player(player):
            return BattleControllerStatus("human")
        return self._statuses.get(player, BattleControllerStatus("baseline"))

    def _resolve_model(self, ship_name: str) -> tuple[BattleAIModel | None, list[str]]:
        from src.training.model_registry import model_basename

        slots = self.repository.slots_for_ship(ship_name)
        default_slots = [slot for slot in slots if _is_default_slot(slot)]
        remaining_slots = [slot for slot in slots if slot not in default_slots]
        failures = []
        for slot in (*default_slots, *remaining_slots):
            if not _slot_has_candidate_weights(slot):
                continue
            loaded = self.model_cache.entry_for(slot.ship, slot.slot)
            if loaded is None:
                error = self.model_cache.error_for(slot.ship, slot.slot)
                if error:
                    failures.append(f"{slot.ship}-{slot.slot:02d}: {error}")
                continue
            return BattleAIModel(
                model=loaded.model,
                slot=loaded.slot,
                label=model_basename(loaded.slot.ship, loaded.slot.slot),
            ), failures
        return None, failures


def load_battle_ai_model(slot: TrainingModelSlot) -> BattleAIModel:
    from src.training.model_loader import load_inference_model
    from src.training.model_registry import model_basename

    try:
        loaded = load_inference_model(slot)
    except Exception as exc:
        raise ModelLoadFailure(str(exc)) from exc
    return BattleAIModel(
        model=loaded.model,
        slot=slot,
        label=model_basename(slot.ship, slot.slot),
    )


def _is_default_slot(slot: TrainingModelSlot) -> bool:
    return bool(slot.is_bundled or slot.description.strip().lower() == "default")


def _slot_has_candidate_weights(slot: TrainingModelSlot) -> bool:
    from src.training.model_registry import model_slot_has_checkpoint

    return model_slot_has_checkpoint(slot)


def _ships_for_player(simulation, player: int):
    if int(player) == 1:
        return simulation.player1, simulation.player2
    return simulation.player2, simulation.player1


def _turn_toward_target(ship, target) -> tuple[bool, bool]:
    if not _ship_is_alive(target):
        return False, False
    dx, dy = wrapped_delta(_position(ship), _position(target))
    if dx == 0 and dy == 0:
        return False, False
    target_angle = math.degrees(math.atan2(dx, -dy)) % 360.0
    rotation = float(getattr(ship, "rotation", 0.0)) % 360.0
    diff = (target_angle - rotation + 540.0) % 360.0 - 180.0
    if abs(diff) <= const.TURN_ANGLE / 2.0:
        return False, False
    return diff < 0.0, diff > 0.0


def _position(obj) -> tuple[float, float]:
    value = getattr(obj, "position", (0.0, 0.0))
    return float(value[0]), float(value[1])


def _ship_is_alive(ship) -> bool:
    return bool(
        ship is not None
        and getattr(ship, "currently_alive", True)
        and getattr(ship, "current_hp", 1) > 0
    )
