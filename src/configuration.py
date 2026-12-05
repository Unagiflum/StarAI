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


FLEET_AI_MODE_TRAINED = "trained"
FLEET_AI_MODE_BASELINE = "baseline"
FLEET_AI_MODES = (FLEET_AI_MODE_TRAINED, FLEET_AI_MODE_BASELINE)


@dataclass(frozen=True)
class PlayerFleet:
    ships: tuple[str | None, ...] = ()
    ai: bool = False
    # Which AI flies the fleet when ``ai`` is on.
    ai_mode: str = FLEET_AI_MODE_TRAINED

    @property
    def ai_setting(self) -> bool | str:
        """``False`` for a human, ``True`` for trained AI, or ``"baseline"``."""

        if not self.ai:
            return False
        return FLEET_AI_MODE_BASELINE if self.ai_mode == FLEET_AI_MODE_BASELINE else True


@dataclass(frozen=True)
class Fleets:
    player1: PlayerFleet = PlayerFleet()
    player2: PlayerFleet = PlayerFleet()

    def to_json_dict(self) -> dict[str, dict[str, Any]]:
        return {
            f"Player{index}": {
                "ships": list(player.ships),
                "ai": player.ai,
                "ai_mode": player.ai_mode,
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
        ai = value.get("ai", False)
        if not isinstance(ai, bool):
            ai = False
        ai_mode = value.get("ai_mode", FLEET_AI_MODE_TRAINED)
        if ai_mode not in FLEET_AI_MODES:
            ai_mode = FLEET_AI_MODE_TRAINED
        return PlayerFleet(ships, ai, ai_mode)

    def decode(self, value: Any) -> Fleets:
        loaded = require_object(value, "Fleets")
        return Fleets(
            self._player(loaded.get("Player1", {})),
            self._player(loaded.get("Player2", {})),
        )

    def encode(self, fleets: Fleets) -> dict[str, dict[str, Any]]:
        for player in (fleets.player1, fleets.player2):
            if not isinstance(player.ai, bool):
                raise PersistenceValidationError("Fleet AI flags must be booleans")
            if player.ai_mode not in FLEET_AI_MODES:
                raise PersistenceValidationError(
                    f"Fleet AI mode must be one of {FLEET_AI_MODES}"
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
