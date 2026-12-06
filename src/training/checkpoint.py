"""Model files the game plays: save and load a network with its progress.

A checkpoint is a torch file holding the network's weights and a small
``extra_state`` mapping (``completed_batches``, which must match the model's
metadata). Value networks from the Monte Carlo trainer and PPO pilots share
the format, so both load through ``model_loader``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from typing import Any

from src.persistence import replace_file
from src.training import torch_backend


CHECKPOINT_FORMAT_VERSION = 2


class TrainingCheckpointError(RuntimeError):
    """Raised when a checkpoint cannot be read or applied."""


@dataclass(frozen=True)
class LoadedTrainingCheckpoint:
    format_version: int
    extra_state: Mapping[str, Any]


def save_training_checkpoint(
    path: Path,
    model,
    *,
    extra_state: Mapping[str, Any] | None = None,
) -> None:
    torch = torch_backend.require_torch()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_state_dict": model.state_dict(),
        # Kept for files older builds read; nothing restores an optimizer
        # from here.
        "optimizer_state_dict": None,
        "extra_state": dict(extra_state or {}),
    }
    _atomic_torch_save(torch, payload, path)


def _atomic_torch_save(torch, payload: Mapping[str, Any], path: Path) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            torch.save(payload, file)
            file.flush()
            os.fsync(file.fileno())
        replace_file(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except OSError:
                pass


def load_training_checkpoint(
    path: Path,
    model,
    *,
    map_location: Any | None = None,
) -> LoadedTrainingCheckpoint:
    payload = _load_payload(path, map_location=map_location)
    try:
        model.load_state_dict(payload["model_state_dict"])
    except Exception as exc:
        raise TrainingCheckpointError(f"Training checkpoint is incompatible: {exc}") from exc
    return LoadedTrainingCheckpoint(
        format_version=int(payload["format_version"]),
        extra_state=_extra_state(payload),
    )


def training_checkpoint_extra_state(
    path: Path,
    *,
    map_location: Any | None = None,
) -> Mapping[str, Any]:
    """Read validated checkpoint progress without applying model weights."""

    return _extra_state(_load_payload(path, map_location=map_location))


def _extra_state(payload: Mapping[str, Any]) -> dict[str, Any]:
    extra_state = payload.get("extra_state", {})
    return dict(extra_state) if isinstance(extra_state, Mapping) else {}


def _load_payload(path: Path, *, map_location: Any | None = None) -> Mapping[str, Any]:
    torch = torch_backend.require_torch()
    try:
        try:
            payload = torch.load(Path(path), map_location=map_location, weights_only=False)
        except TypeError:
            payload = torch.load(Path(path), map_location=map_location)
    except Exception as exc:
        raise TrainingCheckpointError(f"Could not load training checkpoint: {exc}") from exc

    if not isinstance(payload, Mapping):
        raise TrainingCheckpointError("Training checkpoint must contain a mapping")
    if payload.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise TrainingCheckpointError("Unsupported training checkpoint format")
    if not isinstance(payload.get("model_state_dict"), Mapping):
        raise TrainingCheckpointError("Training checkpoint is missing model weights")
    return payload


def best_action_index(model, observation: Sequence[float]) -> int:
    """The action a model plays for one observation: its highest output
    (a value network's best action value, or a pilot's most likely action)."""

    from src.training.value_network import predict_action_values

    values = predict_action_values(model, [observation])
    return int(values[0].argmax().item())
