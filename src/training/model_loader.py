"""Shared read-only inference loading for the pilots battles fly."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import Any

from src.persistence import EXPECTED_READ_ERRORS, read_json
from src.training import torch_backend
from src.training.contracts import (
    ACTION_SCHEMA_METADATA,
    ACTION_SCHEMA_VERSION,
    OBSERVATION_INPUT_SIZES,
    PLAYABLE_OBSERVATION_SCHEMA_VERSIONS,
    OBSERVATION_INPUT_SIZE,
    SHIP_TYPE_CATALOG_ORDER,
)
from src.training.pilot_network import (
    PilotWeights,
    build_pilot_network,
    is_pilot_architecture,
    is_pilot_network,
    normalize_pilot_architecture,
)
from src.training.model_registry import (
    PILOT_SOURCES,
    PilotRepository,
    StoredPilot,
    has_weights,
)
from src.training.model_persistence import resolve_model_save
from src.training.checkpoint import load_training_checkpoint


@dataclass(frozen=True)
class InferenceModelKey:
    ship: str
    source: str
    device: str = torch_backend.DEVICE_AUTO


@dataclass(frozen=True)
class LoadedInferenceModel:
    key: InferenceModelKey
    model: Any
    pilot: StoredPilot
    description: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    completed_batches: int | None = None
    checkpoint_size: int | None = None
    checkpoint_mtime_ns: int | None = None
    matchup_key: str | None = None


@dataclass(frozen=True)
class InferenceModelCacheDiagnostics:
    loaded_keys: tuple[InferenceModelKey, ...]
    last_errors: Mapping[InferenceModelKey, str]
    entries: Mapping[InferenceModelKey, LoadedInferenceModel] = field(default_factory=dict)


# Each of a pilot's two files (weights, metadata) as path, size and
# modification time; None for what is missing.
PilotFilesStamp = tuple[tuple[str | None, int | None, int | None], ...]


def pilot_files_stamp(pilot: StoredPilot) -> PilotFilesStamp:
    """What tells whether a pilot's files changed since it was read."""

    return tuple(
        (
            None if path is None else str(path),
            checkpoint_size(path),
            checkpoint_mtime_ns(path),
        )
        for path in (pilot.pth_path, pilot.metadata_path)
    )


class InferenceModelLoadError(RuntimeError):
    """Raised when a pilot cannot be loaded for read-only inference."""


class InferenceModelCache:
    """Process-local cache of loaded read-only pilots, by ship and source.

    ``refresh`` loads the pilots whose files changed since it last read
    them; nothing else loads, so a battle flies the pilots its start found
    however often training saves meanwhile."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[InferenceModelKey, LoadedInferenceModel] = {}
        self._last_errors: dict[InferenceModelKey, str] = {}
        # Each pilot's files as they were just before it was last read.
        self._stamps: dict[InferenceModelKey, PilotFilesStamp] = {}

    def refresh(
        self,
        repository: PilotRepository,
        *,
        sources: Iterable[str] = PILOT_SOURCES,
        ships: Iterable[str] = SHIP_TYPE_CATALOG_ORDER,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> int:
        """Load each stored pilot of ``ships`` and ``sources`` that is new
        or whose files changed, and forget those now gone; return how many
        it loaded. ``progress_callback`` gets ``(loaded, to_load)``."""

        changed: list[tuple[InferenceModelKey, PilotFilesStamp]] = []
        for ship_name in ships:
            for source in tuple(sources):
                key = InferenceModelKey(str(ship_name), source)
                pilot = repository.pilot(key.ship, source)
                if not has_weights(pilot):
                    self._forget(key)
                    continue
                stamp = pilot_files_stamp(pilot)
                with self._lock:
                    if self._stamps.get(key) == stamp:
                        continue
                changed.append((key, stamp))

        for loaded, (key, stamp) in enumerate(changed, start=1):
            # Read the pilot again after stamping its files: training saves
            # the weights, then the metadata, so a save landing from here
            # on changes the stamp and the next refresh loads it again.
            self._load(repository.pilot(key.ship, key.source), stamp)
            if progress_callback is not None:
                progress_callback(loaded, len(changed))
        return len(changed)

    def _load(self, pilot: StoredPilot, stamp: PilotFilesStamp) -> None:
        """Load ``pilot``. A pilot that fails keeps the copy loaded before,
        if any, and isn't tried again until its files change."""

        key = InferenceModelKey(str(pilot.ship), pilot.source)
        try:
            loaded = load_inference_model(pilot)
        except Exception as exc:
            with self._lock:
                self._last_errors[key] = str(exc)
                self._stamps[key] = stamp
            return

        with self._lock:
            self._entries[key] = loaded
            self._last_errors.pop(key, None)
            self._stamps[key] = stamp

    def _forget(self, key: InferenceModelKey) -> None:
        with self._lock:
            self._entries.pop(key, None)
            self._last_errors.pop(key, None)
            self._stamps.pop(key, None)

    def entry_for(self, ship: str, source: str) -> LoadedInferenceModel | None:
        key = InferenceModelKey(str(ship), source)
        with self._lock:
            return self._entries.get(key)

    def error_for(self, ship: str, source: str) -> str | None:
        key = InferenceModelKey(str(ship), source)
        with self._lock:
            return self._last_errors.get(key)

    def diagnostics(self) -> InferenceModelCacheDiagnostics:
        with self._lock:
            return InferenceModelCacheDiagnostics(
                loaded_keys=tuple(
                    sorted(self._entries, key=lambda item: (item.ship, item.source))
                ),
                last_errors=dict(self._last_errors),
                entries=dict(self._entries),
            )


_game_cache: InferenceModelCache | None = None


def game_pilot_cache() -> InferenceModelCache:
    """The pilots the game's battles fly: loaded behind the startup loading
    screen and refreshed as each battle begins, so loading never pauses a
    battle and later battles reload only what training saved since."""

    global _game_cache
    if _game_cache is None:
        _game_cache = InferenceModelCache()
    return _game_cache


def load_inference_model(
    pilot: StoredPilot,
    *,
    device_choice: str | None = torch_backend.DEVICE_AUTO,
) -> LoadedInferenceModel:
    """Build, load, and freeze one pilot for read-only inference."""

    pilot = resolve_model_save(pilot)
    if pilot.pth_path is None or not pilot.pth_path.exists():
        raise InferenceModelLoadError("missing weights")
    if pilot.pth_path.stat().st_size <= 0:
        raise InferenceModelLoadError("empty weights")
    if torch_backend.get_torch() is None:
        raise InferenceModelLoadError("PyTorch unavailable")

    metadata = metadata_for_pilot(pilot)
    validate_schema_metadata(metadata)
    architecture = metadata.get("architecture")
    if not is_pilot_architecture(architecture):
        raise InferenceModelLoadError("not a pilot")
    architecture = normalize_pilot_architecture(architecture)
    matchup_key = None
    try:
        device = torch_backend.training_device(device_choice)
        model = build_pilot_network(architecture, device=device)
        load_training_checkpoint(pilot.pth_path, model, map_location=device)
        # Older pilots have offline matchup rows. Identify the actual
        # weights once while loading, before wrapping legacy inputs.
        training = metadata.get("training")
        playable = training.get("playable") if isinstance(training, Mapping) else None
        if is_pilot_network(model) and not (isinstance(playable, Mapping) and playable.get("matchups")):
            matchup_key = PilotWeights.from_network(model).matchup_key(pilot.ship)
        input_size = int(architecture["input_size"])
        if input_size != OBSERVATION_INPUT_SIZE:
            model = _reading_first_inputs(model, input_size)
        model.eval()
    except Exception as exc:
        raise InferenceModelLoadError(str(exc)) from exc

    return LoadedInferenceModel(
        key=InferenceModelKey(
            str(pilot.ship),
            pilot.source,
            torch_backend.training_device_key(device_choice),
        ),
        model=model,
        pilot=pilot,
        description=pilot.description,
        metadata=metadata,
        completed_batches=completed_batches_from_metadata(metadata),
        checkpoint_size=checkpoint_size(pilot.pth_path),
        checkpoint_mtime_ns=checkpoint_mtime_ns(pilot.pth_path),
        matchup_key=matchup_key,
    )


def is_playable(pilot: StoredPilot) -> bool:
    """Whether the game can fly a stored pilot, judged from its files without
    loading it: weights, pilot metadata and observations and actions the
    game still reads. Loading can still fail on a damaged file."""

    if not has_weights(pilot):
        return False
    metadata = metadata_for_pilot(pilot)
    if not is_pilot_architecture(metadata.get("architecture")):
        return False
    try:
        validate_schema_metadata(metadata)
    except (InferenceModelLoadError, TypeError, ValueError):
        return False
    return True


def _reading_first_inputs(model, input_size: int):
    """``model`` fed only the first ``input_size`` observation inputs: a
    model saved before later inputs were appended."""

    torch = torch_backend.require_torch()

    class FirstInputs(torch.nn.Module):
        def __init__(self, inner, size):
            super().__init__()
            self.inner = inner
            self.size = int(size)

        def forward(self, observations):
            return self.inner(observations[..., : self.size])

    return FirstInputs(model, input_size)


def metadata_for_pilot(pilot: StoredPilot) -> Mapping[str, Any]:
    if isinstance(pilot.metadata, Mapping):
        return pilot.metadata
    if pilot.metadata_path is None or not pilot.metadata_path.exists():
        return {}
    try:
        metadata = read_json(pilot.metadata_path)
    except EXPECTED_READ_ERRORS:
        return {}
    return metadata if isinstance(metadata, Mapping) else {}


def validate_schema_metadata(metadata: Mapping[str, Any]) -> None:
    if not metadata:
        return
    observation_version = metadata.get("observation_schema_version")
    if (
        observation_version is not None
        and int(observation_version)
        not in PLAYABLE_OBSERVATION_SCHEMA_VERSIONS
    ):
        raise InferenceModelLoadError("incompatible observation_schema_version")
    expected = {
        "observation_input_size": (
            OBSERVATION_INPUT_SIZES[int(observation_version)]
            if observation_version is not None
            else OBSERVATION_INPUT_SIZE
        ),
        "action_schema_version": ACTION_SCHEMA_VERSION,
    }
    for key, value in expected.items():
        if key in metadata and int(metadata[key]) != int(value):
            raise InferenceModelLoadError(f"incompatible {key}")
    ordering = metadata.get("action_ordering")
    if ordering is not None and list(ordering) != [
        dict(action) for action in ACTION_SCHEMA_METADATA
    ]:
        raise InferenceModelLoadError("incompatible action_ordering")
    # The enemy ship type inputs follow the ships' order.
    ships = metadata.get("ship_type_catalog_order")
    if ships is not None and list(ships) != list(SHIP_TYPE_CATALOG_ORDER):
        raise InferenceModelLoadError("incompatible ship_type_catalog_order")


def completed_batches_from_metadata(metadata: Mapping[str, Any]) -> int | None:
    progress = metadata.get("progress", {})
    if not isinstance(progress, Mapping):
        return None
    completed = progress.get("training_iteration", progress.get("completed_batches"))
    return int(completed) if completed is not None else None


def checkpoint_size(path: Path | None) -> int | None:
    if path is None:
        return None
    try:
        return int(path.stat().st_size)
    except OSError:
        return None


def checkpoint_mtime_ns(path: Path | None) -> int | None:
    if path is None:
        return None
    try:
        return int(path.stat().st_mtime_ns)
    except OSError:
        return None
