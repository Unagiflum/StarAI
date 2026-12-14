"""Typed codecs and repositories for StarAI's persisted configuration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pygame

from src.persistence import (
    EXPECTED_READ_ERRORS,
    PersistenceValidationError,
    atomic_write_json,
    merge_validated_defaults,
    read_json,
    require_object,
)

# The perception delay slider's range (``const.PERCEPTION_DELAY_MAX_FRAMES``),
# and its earlier top.
PERCEPTION_DELAY_MAX_FRAMES = 10
LEGACY_PERCEPTION_DELAY_MAX_FRAMES = 24


@dataclass(frozen=True)
class GameSettings:
    bindings: Mapping[str, int]
    asteroid_count: int = 5
    repeat_key_delay: int = 3
    perception_delay_frames: int = 5

    def __post_init__(self) -> None:
        object.__setattr__(self, "bindings", MappingProxyType(dict(self.bindings)))

    def key_codes(self) -> dict[str, int]:
        return dict(self.bindings)

    def key_names(self) -> dict[str, str]:
        return {label: pygame.key.name(code) for label, code in self.bindings.items()}


class GameSettingsCodec:
    DEFAULT_GAMEPLAY = {
        "asteroid_count": 5,
        "repeat_key_delay": 3,
        "perception_delay_frames": 5,
    }

    def __init__(
        self,
        defaults: Mapping[str, int],
        gameplay_defaults: Mapping[str, int] | None = None,
    ):
        self.defaults = dict(defaults)
        self.gameplay_defaults = dict(gameplay_defaults or self.DEFAULT_GAMEPLAY)

    @staticmethod
    def _key_code(label: str, value: Any) -> int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise PersistenceValidationError(f"{label} must be a Pygame key code")
        if not pygame.key.name(value):
            raise PersistenceValidationError(f"{label} has an unknown Pygame key code")
        return value

    def decode(self, value: Any) -> GameSettings:
        loaded = require_object(value, "Game settings")
        bindings = merge_validated_defaults(self.defaults, loaded, self._key_code)
        gameplay = merge_validated_defaults(
            self.gameplay_defaults, self._upgraded(loaded), self._gameplay_value
        )
        return GameSettings(bindings, **gameplay)

    @staticmethod
    def _upgraded(loaded: Mapping[str, Any]) -> Mapping[str, Any]:
        """Saved settings brought up to date: a perception delay saved when
        the slider went to 24 becomes the new top of the range. (A saved
        ``ship_directions`` is ignored: ships always have 64 directions.)"""

        delay = loaded.get("perception_delay_frames")
        if (
            isinstance(delay, int)
            and not isinstance(delay, bool)
            and PERCEPTION_DELAY_MAX_FRAMES < delay <= LEGACY_PERCEPTION_DELAY_MAX_FRAMES
        ):
            return {**loaded, "perception_delay_frames": PERCEPTION_DELAY_MAX_FRAMES}
        return loaded

    @staticmethod
    def _gameplay_value(name: str, value: Any) -> int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise PersistenceValidationError(f"{name} must be an integer")
        if name == "asteroid_count" and 1 <= value <= 20:
            return value
        if name == "repeat_key_delay" and 0 <= value <= 10:
            return value
        if name == "perception_delay_frames" and 0 <= value <= PERCEPTION_DELAY_MAX_FRAMES:
            return value
        if name == "asteroid_count":
            raise PersistenceValidationError("asteroid_count must be from 1 to 20")
        if name == "repeat_key_delay":
            raise PersistenceValidationError("repeat_key_delay must be from 0 to 10")
        if name == "perception_delay_frames":
            raise PersistenceValidationError(
                f"perception_delay_frames must be from 0 to {PERCEPTION_DELAY_MAX_FRAMES}"
            )
        raise PersistenceValidationError(f"Unknown game setting {name}")

    def from_key_names(
        self,
        values: Mapping[str, Any],
        current: GameSettings | None = None,
    ) -> GameSettings:
        loaded: dict[str, Any] = {}
        for label in self.defaults:
            value = values.get(label, self.defaults[label])
            if isinstance(value, str):
                try:
                    value = pygame.key.key_code(value)
                except ValueError as error:
                    raise PersistenceValidationError(
                        f"{label} has an unknown Pygame key name"
                    ) from error
            loaded[label] = value
        current = current or self.decode({})
        bindings = self.decode(loaded).bindings
        return GameSettings(
            bindings,
            asteroid_count=current.asteroid_count,
            repeat_key_delay=current.repeat_key_delay,
            perception_delay_frames=current.perception_delay_frames,
        )

    def encode(self, settings: GameSettings) -> dict[str, int]:
        loaded = require_object(settings.bindings, "Game settings")
        encoded = {}
        for label in self.defaults:
            if label not in loaded:
                raise PersistenceValidationError(f"Game settings is missing {label}")
            encoded[label] = self._key_code(label, loaded[label])
        encoded["asteroid_count"] = self._gameplay_value(
            "asteroid_count", settings.asteroid_count
        )
        encoded["repeat_key_delay"] = self._gameplay_value(
            "repeat_key_delay", settings.repeat_key_delay
        )
        encoded["perception_delay_frames"] = self._gameplay_value(
            "perception_delay_frames", settings.perception_delay_frames
        )
        return encoded


class GameSettingsRepository:
    def __init__(
        self,
        path: Path,
        defaults: Mapping[str, int],
        gameplay_defaults: Mapping[str, int] | None = None,
    ):
        self.path = Path(path)
        self.codec = GameSettingsCodec(defaults, gameplay_defaults)

    def default(self) -> GameSettings:
        return self.codec.decode({})

    def load(self) -> GameSettings:
        try:
            return self.codec.decode(read_json(self.path))
        except EXPECTED_READ_ERRORS:
            return self.default()

    def save(self, settings: GameSettings) -> None:
        atomic_write_json(self.path, self.codec.encode(settings))


@dataclass(frozen=True)
class DisplaySettings:
    video_frame_rate: int
    ship_crosshairs: str
    show_planet_gravity_marker: bool

    def to_dict(self) -> dict[str, int | str | bool]:
        return {
            "video_frame_rate": self.video_frame_rate,
            "ship_crosshairs": self.ship_crosshairs,
            "show_planet_gravity_marker": self.show_planet_gravity_marker,
        }


class DisplaySettingsCodec:
    VIDEO_FRAME_RATES = (24, 48, 72, 96, 120)
    CROSSHAIR_MODES = ("never", "mirror_match_only", "always")

    def __init__(self, defaults: Mapping[str, Any]):
        self.defaults = dict(defaults)

    def _value(self, name: str, value: Any) -> int | str | bool:
        if name == "video_frame_rate":
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value not in self.VIDEO_FRAME_RATES
            ):
                raise PersistenceValidationError(
                    "video_frame_rate must be one of 24, 48, 72, 96, or 120"
                )
            return value
        if name == "ship_crosshairs":
            if value not in self.CROSSHAIR_MODES:
                raise PersistenceValidationError(
                    "ship_crosshairs must be never, mirror_match_only, or always"
                )
            return value
        if name == "show_planet_gravity_marker":
            if not isinstance(value, bool):
                raise PersistenceValidationError(
                    "show_planet_gravity_marker must be a boolean"
                )
            return value
        raise PersistenceValidationError(f"Unknown display setting {name}")

    def decode(self, value: Any) -> DisplaySettings:
        loaded = require_object(value, "Display settings")
        values = merge_validated_defaults(self.defaults, loaded, self._value)
        return DisplaySettings(**values)

    def encode(self, settings: DisplaySettings) -> dict[str, int | str | bool]:
        return {
            name: self._value(name, value)
            for name, value in settings.to_dict().items()
        }


class DisplaySettingsRepository:
    def __init__(self, path: Path, defaults: Mapping[str, Any]):
        self.path = Path(path)
        self.codec = DisplaySettingsCodec(defaults)

    def default(self) -> DisplaySettings:
        return self.codec.decode({})

    def load(self) -> DisplaySettings:
        try:
            return self.codec.decode(read_json(self.path))
        except EXPECTED_READ_ERRORS:
            return self.default()

    def save(self, settings: DisplaySettings) -> None:
        atomic_write_json(self.path, self.codec.encode(settings))


# Who flies a player's fleet (spec D12): the pilot released with the game,
# the player's own trained pilot, Coded, Original (UQM Awesome), or the
# player. A pilot choice falls back, ship by ship, when the ship has no such
# pilot: the player's pilot to the Default one, the Default one to Coded.
CONTROLLER_DEFAULT = "default"
CONTROLLER_USER = "user"
CONTROLLER_CODED = "coded"
CONTROLLER_ORIGINAL = "original"
CONTROLLER_HUMAN = "human"
CONTROLLERS = (CONTROLLER_DEFAULT, CONTROLLER_USER, CONTROLLER_CODED, CONTROLLER_ORIGINAL, CONTROLLER_HUMAN)
PILOT_CONTROLLERS = (CONTROLLER_DEFAULT, CONTROLLER_USER)
CONTROLLER_FALLBACK = {
    CONTROLLER_USER: CONTROLLER_DEFAULT,
    CONTROLLER_DEFAULT: CONTROLLER_CODED,
}
# A new fleet's AI: the best pilot each ship has.
DEFAULT_AI_CONTROLLER = CONTROLLER_USER
# The AI modes saved before the four controllers: every trained model was
# the player's own then.
_LEGACY_AI_MODES = {"trained": CONTROLLER_USER, "baseline": CONTROLLER_CODED}


def normalize_controller(value: Any) -> str:
    """A controller from any form it has been passed or saved in: a
    controller name, a legacy AI mode, or the legacy flag (``True`` for a
    trained AI, ``False``/``None`` for a human). Anything else is a human."""

    if isinstance(value, bool):
        return DEFAULT_AI_CONTROLLER if value else CONTROLLER_HUMAN
    if isinstance(value, str):
        if value in CONTROLLERS:
            return value
        return _LEGACY_AI_MODES.get(value, CONTROLLER_HUMAN)
    return CONTROLLER_HUMAN


def is_ai_controller(value: Any) -> bool:
    return normalize_controller(value) != CONTROLLER_HUMAN


def controller_chain(controller: Any) -> tuple[str, ...]:
    """``controller`` and what it falls back to, in order: ``"user"`` gives
    ``("user", "default", "coded")``."""

    chain = [normalize_controller(controller)]
    while chain[-1] in CONTROLLER_FALLBACK:
        chain.append(CONTROLLER_FALLBACK[chain[-1]])
    return tuple(chain)


def controller_from_json(value: Any) -> str:
    """A saved player's controller: ``"controller"``, or the older ``"ai"``
    flag with its ``"ai_mode"``."""

    if not isinstance(value, Mapping):
        return CONTROLLER_HUMAN
    saved = value.get("controller")
    if isinstance(saved, str) and saved in CONTROLLERS:
        return saved
    if value.get("ai") is not True:
        return CONTROLLER_HUMAN
    mode = value.get("ai_mode", "trained")
    return _LEGACY_AI_MODES.get(mode, mode if mode in CONTROLLERS else DEFAULT_AI_CONTROLLER)


@dataclass(frozen=True)
class PlayerFleet:
    ships: tuple[str | None, ...] = ()
    controller: str = CONTROLLER_HUMAN

    @property
    def ai(self) -> bool:
        return self.controller != CONTROLLER_HUMAN


@dataclass(frozen=True)
class Fleets:
    player1: PlayerFleet = PlayerFleet()
    player2: PlayerFleet = PlayerFleet()

    def to_json_dict(self) -> dict[str, dict[str, Any]]:
        return {
            f"Player{index}": {
                "ships": list(player.ships),
                "controller": player.controller,
            }
            for index, player in ((1, self.player1), (2, self.player2))
        }


class FleetsCodec:
    def __init__(self, ship_catalog: Mapping[str, Any]):
        self.ship_names = frozenset(ship_catalog)

    def _player(self, value: Any) -> PlayerFleet:
        if not isinstance(value, Mapping):
            return PlayerFleet()
        raw_ships = value.get("ships", [])
        if not isinstance(raw_ships, list):
            raw_ships = []
        ships = tuple(
            name
            for name in raw_ships
            if name is None or (isinstance(name, str) and name in self.ship_names)
        )
        return PlayerFleet(ships, controller_from_json(value))

    def decode(self, value: Any) -> Fleets:
        loaded = require_object(value, "Fleets")
        return Fleets(
            self._player(loaded.get("Player1", {})),
            self._player(loaded.get("Player2", {})),
        )

    def encode(self, fleets: Fleets) -> dict[str, dict[str, Any]]:
        for player in (fleets.player1, fleets.player2):
            if player.controller not in CONTROLLERS:
                raise PersistenceValidationError(
                    f"Fleet controller must be one of {CONTROLLERS}"
                )
            for ship_name in player.ships:
                if ship_name is not None and (
                    not isinstance(ship_name, str) or ship_name not in self.ship_names
                ):
                    raise PersistenceValidationError(
                        f"Fleet contains unknown ship {ship_name!r}"
                    )
        return fleets.to_json_dict()


class FleetsRepository:
    def __init__(self, path: Path, ship_catalog: Mapping[str, Any]):
        self.path = Path(path)
        self.codec = FleetsCodec(ship_catalog)

    def load(self) -> Fleets:
        try:
            return self.codec.decode(read_json(self.path))
        except EXPECTED_READ_ERRORS:
            return Fleets()

    def save(self, fleets: Fleets) -> None:
        atomic_write_json(self.path, self.codec.encode(fleets))
