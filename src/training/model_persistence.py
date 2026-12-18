"""Paired model checkpoint and metadata backup handling."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from src.persistence import EXPECTED_READ_ERRORS, atomic_copy_file, read_json
from src.training import torch_backend
from src.training.model_registry import (
    SOURCE_USER,
    StoredPilot,
    model_paths,
    previous_model_paths,
    previous_save_path,
)
from src.training.checkpoint import (
    TrainingCheckpointError,
    training_checkpoint_extra_state,
)


def rotate_previous_model_save(
    checkpoint_path: Path,
    metadata_path: Path,
) -> bool:
    """Atomically preserve a valid current pair before its next replacement."""
    checkpoint_path = Path(checkpoint_path)
    metadata_path = Path(metadata_path)
    if load_model_save_pair(checkpoint_path, metadata_path) is None:
        return False

    previous_checkpoint = previous_save_path(checkpoint_path)
    previous_metadata = previous_save_path(metadata_path)
    atomic_copy_file(checkpoint_path, previous_checkpoint)
    atomic_copy_file(metadata_path, previous_metadata)
    return True


def resolve_model_save(pilot: StoredPilot) -> StoredPilot:
    """Use the previous save when the player's current checkpoint/metadata
    pair is bad."""
    if (
        pilot.source != SOURCE_USER
        or pilot.pth_path is None
        or torch_backend.get_torch() is None
    ):
        return pilot

    directory = pilot.pth_path.parent
    current_checkpoint, current_metadata = model_paths(directory, pilot.ship)
    previous_checkpoint, previous_metadata = previous_model_paths(directory, pilot.ship)
    if not previous_checkpoint.exists() or not previous_metadata.exists():
        return pilot

    current = load_model_save_pair(current_checkpoint, current_metadata)
    if current is not None:
        return _pilot_for_pair(pilot, current_checkpoint, current_metadata, current)

    previous = load_model_save_pair(previous_checkpoint, previous_metadata)
    if previous is not None:
        return _pilot_for_pair(
            pilot,
            previous_checkpoint,
            previous_metadata,
            previous,
        )
    return pilot


def _pilot_for_pair(
    pilot: StoredPilot,
    checkpoint_path: Path,
    metadata_path: Path,
    metadata: Mapping[str, Any],
) -> StoredPilot:
    description = metadata.get("description", "")
    return replace(
        pilot,
        description=description if isinstance(description, str) else "",
        pth_path=checkpoint_path,
        metadata_path=metadata_path,
        metadata=metadata,
    )


def load_model_save_pair(
    checkpoint_path: Path,
    metadata_path: Path,
) -> Mapping[str, Any] | None:
    """The metadata of a checkpoint and metadata pair from the same save, or
    None if they don't match or can't be read."""
    try:
        if checkpoint_path.stat().st_size <= 0:
            return None
        metadata = read_json(metadata_path)
        if not isinstance(metadata, Mapping):
            return None
        extra_state = training_checkpoint_extra_state(
            checkpoint_path,
            map_location="cpu",
        )
        if not _completed_batches_match(extra_state, metadata):
            return None
        if "weights_key" in extra_state:
            training = metadata.get("training")
            if not isinstance(training, Mapping) or training.get("weights_key") != extra_state["weights_key"]:
                return None
        return metadata
    except EXPECTED_READ_ERRORS + (TrainingCheckpointError,):
        return None


def _completed_batches_match(
    extra_state: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> bool:
    if "completed_batches" not in extra_state:
        # Checkpoints predating embedded progress remain compatible. Every new
        # application save supplies the value in both files.
        return True
    try:
        checkpoint_batches = int(extra_state["completed_batches"])
    except (TypeError, ValueError):
        return False

    progress = metadata.get("progress", {})
    if not isinstance(progress, Mapping) or "completed_batches" not in progress:
        return False
    try:
        metadata_batches = int(progress["completed_batches"])
    except (TypeError, ValueError):
        return False
    return checkpoint_batches == metadata_batches
