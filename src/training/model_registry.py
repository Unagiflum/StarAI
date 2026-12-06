"""Where pilots live and what their metadata says (spec D6, D12).

A ship has at most two pilots the game can fly: the Default pilot released
with the game (``const.DEFAULT_PILOTS_PATH``, read-only) and the player's own
trained pilot (``const.MODELS_PATH``). Each is a pair of files,
``<Ship>-01.pth`` (the network) and ``<Ship>-01.json`` (its metadata); the
``-01`` is from when a ship had four model slots. Which one flies is the
player's choice (``configuration.CONTROLLERS``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import src.const as const
from src.persistence import EXPECTED_READ_ERRORS, read_json
from src.training.contracts import (
    ACTION_SCHEMA_METADATA,
    ACTION_SCHEMA_VERSION,
    OBSERVATION_INPUT_SIZE,
    OBSERVATION_SCHEMA_VERSION,
    SHIP_TYPE_CATALOG_ORDER,
)
from src.training.pilot_network import is_pilot_architecture, normalize_pilot_architecture


MODEL_METADATA_VERSION = 2
# The number in every pilot's file names.
PILOT_FILE_NUMBER = 1
SOURCE_EMPTY = "empty"
SOURCE_DEFAULT = "default"
SOURCE_USER = "user"
PILOT_SOURCES = (SOURCE_DEFAULT, SOURCE_USER)


@dataclass(frozen=True)
class StoredPilot:
    """One of a ship's pilots on disk, or ``SOURCE_EMPTY`` if it has none."""

    ship: str
    source: str
    description: str = ""
    pth_path: Path | None = None
    metadata_path: Path | None = None
    metadata: Mapping[str, Any] | None = None

    @property
    def exists(self) -> bool:
        return self.source in PILOT_SOURCES

    @property
    def is_default(self) -> bool:
        return self.source == SOURCE_DEFAULT

    @property
    def is_user(self) -> bool:
        return self.source == SOURCE_USER


def model_basename(ship: str) -> str:
    """The pilot's file name without its extension, such as ``Arilou-01``."""
    return f"{ship.replace(' ', '')}-{PILOT_FILE_NUMBER:02d}"


def model_paths(directory: Path, ship: str) -> tuple[Path, Path]:
    base = Path(directory) / model_basename(ship)
    return base.with_suffix(".pth"), base.with_suffix(".json")


def previous_save_path(path: Path) -> Path:
    """Return the underscore-prefixed backup path for one model artifact."""
    path = Path(path)
    return path.with_name(f"_{path.name}")


def previous_model_paths(directory: Path, ship: str) -> tuple[Path, Path]:
    pth_path, metadata_path = model_paths(directory, ship)
    return previous_save_path(pth_path), previous_save_path(metadata_path)


def pilot_training_state_path(model_path: Path) -> Path:
    """Where a PPO pilot's critic and optimizer state live, beside the model
    the game plays (spec D6)."""

    return Path(model_path).with_suffix(".ppo.pth")


def training_game_settings() -> dict[str, Any]:
    """The game settings pilots train under, which their metadata records:
    the default asteroids (``arena.apply_arena_settings``), the AI's own
    key-repeat delay and a perception delay that varies over its range,
    whatever the player has chosen in Game Settings."""
    return {
        "ship_directions": const.SHIP_DIRECTIONS,
        "asteroid_count": const.DEFAULT_GAMEPLAY["asteroid_count"],
        "ai_repeat_key_delay": const.AI_INPUT_REPEAT_DELAY_FRAMES,
        "perception_delay_range": [0, const.PERCEPTION_DELAY_MAX_FRAMES],
        "fps": const.FPS,
    }


def _description_from_metadata(path: Path) -> tuple[str, Mapping[str, Any] | None]:
    if not path.exists():
        return "", None
    try:
        metadata = read_json(path)
    except EXPECTED_READ_ERRORS:
        return "", None
    if not isinstance(metadata, Mapping):
        return "", None
    description = metadata.get("description", "")
    return (description if isinstance(description, str) else ""), metadata


def metadata_from_state(
    *,
    ship: str,
    description: str,
    architecture: Mapping[str, Any],
    training: Mapping[str, Any],
    game_settings: Mapping[str, Any] | None = None,
    progress: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    game_settings_metadata = (
        dict(game_settings) if game_settings is not None else training_game_settings()
    )
    return {
        "schema_version": MODEL_METADATA_VERSION,
        "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
        "observation_input_size": OBSERVATION_INPUT_SIZE,
        "ship_type_catalog_order": list(SHIP_TYPE_CATALOG_ORDER),
        "action_schema_version": ACTION_SCHEMA_VERSION,
        "action_ordering": [dict(action) for action in ACTION_SCHEMA_METADATA],
        "ship": ship,
        "description": description,
        "architecture": (
            normalize_pilot_architecture(architecture)
            if is_pilot_architecture(architecture)
            else dict(architecture)
        ),
        "training": dict(training),
        "game_settings": game_settings_metadata,
        "progress": {"completed_batches": 0, **dict(progress or {})},
    }


class PilotRepository:
    """A ship's Default pilot (read-only) and the player's own pilot."""

    def __init__(self, default_dir: Path, user_dir: Path):
        self.default_dir = Path(default_dir)
        self.user_dir = Path(user_dir)

    def default_pilot(self, ship: str) -> StoredPilot:
        pth_path, metadata_path = model_paths(self.default_dir, ship)
        if not pth_path.exists():
            return StoredPilot(ship=ship, source=SOURCE_EMPTY)
        _description, metadata = _description_from_metadata(metadata_path)
        return StoredPilot(
            ship=ship,
            source=SOURCE_DEFAULT,
            description="Default",
            pth_path=pth_path,
            metadata_path=metadata_path if metadata_path.exists() else None,
            metadata=metadata,
        )

    def user_pilot(self, ship: str) -> StoredPilot:
        """The player's pilot, or its previous save if the pilot's own files
        are gone (a save cut short)."""

        pth_path, metadata_path = model_paths(self.user_dir, ship)
        if not pth_path.exists():
            pth_path, metadata_path = previous_model_paths(self.user_dir, ship)
        if not pth_path.exists():
            return StoredPilot(ship=ship, source=SOURCE_EMPTY)
        description, metadata = _description_from_metadata(metadata_path)
        return StoredPilot(
            ship=ship,
            source=SOURCE_USER,
            description=description,
            pth_path=pth_path,
            metadata_path=metadata_path if metadata_path.exists() else None,
            metadata=metadata,
        )

    def pilot(self, ship: str, source: str) -> StoredPilot:
        if source == SOURCE_DEFAULT:
            return self.default_pilot(ship)
        if source == SOURCE_USER:
            return self.user_pilot(ship)
        raise ValueError(f"unknown pilot source {source!r}")


def has_weights(pilot: StoredPilot) -> bool:
    """Whether a stored pilot has a non-empty network file."""
    if not pilot.exists or pilot.pth_path is None:
        return False
    try:
        return pilot.pth_path.exists() and pilot.pth_path.stat().st_size > 0
    except OSError:
        return False
