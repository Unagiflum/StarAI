"""Clearing history and deleting trained pilots from the training screen (spec D7).

A ship's trained pilot is its files in the user's models (the pilot, its
metadata, its training state and the previous save the game falls back to)
and its folder in the opponent pool (its snapshots, its exploiter and the
exploiters' checks). Deleting them leaves User-Trained flying the ship's
Default pilot, if it has one (spec D12), and its next training starts again
from a copy of the baseline. Pilots installed by hand, which have no training
state, are left alone.
"""

from __future__ import annotations

from pathlib import Path
import shutil

from src.persistence import atomic_write_json, read_json
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER
from src.training.model_registry import model_basename, model_paths, pilot_training_state_path
from src.training.ppo.league import OpponentPool


# Earlier version 4 saves may include a game identifier. It is ignored.
STATE_VERSION = 4
# The learner schema is unchanged. Version 5 on disk uses external records.
STORAGE_VERSION = 5


def check_schedule(schedule) -> None:
    from src.training.ppo.schedule import SCHEDULE_VERSION

    if schedule.in_run and schedule.version != SCHEDULE_VERSION:
        raise RuntimeError("Incompatible paused training schedule. Clear Schedule before starting a new run.")


def check_training_files(schedule, user_dir: Path) -> None:
    """Check the schedule and readable metadata without importing Torch in the game."""

    check_schedule(schedule)
    OpponentPool.beside(user_dir).check_compatible()
    for ship in schedule.ships:
        model, metadata = model_paths(user_dir, ship)
        if pilot_training_state_path(model).exists():
            saved = read_json(metadata) if metadata.exists() else {}
            training = saved.get("training") if isinstance(saved, dict) else None
            if not metadata.exists() and model.with_suffix(".history.db").exists():
                # First checkpoint committed before its pilot could be published.
                continue
            if not isinstance(training, dict) or training.get("state_version") not in (STATE_VERSION, STORAGE_VERSION):
                raise RuntimeError(f"Incompatible PPO save for {ship}. Start with a fresh training directory.")


def _pilot_files(user_dir: Path, ship: str) -> list[Path]:
    base = model_basename(ship)
    directory = Path(user_dir)
    if not directory.is_dir():
        return []
    return [
        path
        for path in directory.iterdir()
        if path.is_file() and (path.name.startswith(base + ".") or path.name.startswith("_" + base + "."))
    ]


def is_trained(user_dir: Path, ship: str) -> bool:
    """Whether ``ship`` has training of its own: a training state, or a
    folder in the opponent pool."""

    model_path, _metadata = model_paths(Path(user_dir), ship)
    return pilot_training_state_path(model_path).exists() or OpponentPool.beside(user_dir).ship_directory(ship).exists()


def clear_history(user_dir: Path, ship: str) -> None:
    """Start a fresh chart without rewriting either the pilot or its PPO state."""

    from src.training.harm import HARM_VERSION
    from src.training.ppo.schedule import read_progress, recorded_limit

    model, path = model_paths(user_dir, ship)
    if not pilot_training_state_path(model).exists():
        raise ValueError(f"{ship} has no training state.")
    metadata = read_json(path)
    progress = read_progress(ship, user_dir)
    if (not progress.copied or not isinstance(metadata.get("training"), dict)
            or not isinstance(metadata.get("progress"), dict)):
        raise ValueError(f"{ship} has no saved training progress.")
    training = metadata["training"]
    start = {
        "iteration": progress.history_start + progress.iteration,
        "seconds": metadata["progress"].get("seconds", 0.0),
    }
    # Freeze the champion's point so it survives a later promotion.
    if progress.playable_mean is not None and progress.playable_iteration is not None:
        point = next((p for p in progress.dealt_history if p[0] == progress.playable_iteration), ())
        start["champion"] = {
            "harm": HARM_VERSION, "frame_limit": recorded_limit(training["playable"]),
            "dealt_mean": progress.playable_mean, "dealt_mean_half_width": point[2] if len(point) > 2 else None,
        }
    training.update(
        history_start=start, history={"checks": [], "panels": []}, latest_evaluation=None, latest_panel=None,
    )
    atomic_write_json(path, metadata)


def delete_pilot(user_dir: Path, ship: str) -> None:
    """Delete ``ship``'s trained pilot, its training and its pool folder."""

    if not is_trained(user_dir, ship):
        return
    model_path, _metadata = model_paths(Path(user_dir), ship)
    if pilot_training_state_path(model_path).exists():
        for path in _pilot_files(user_dir, ship):
            path.unlink(missing_ok=True)
    shutil.rmtree(OpponentPool.beside(user_dir).ship_directory(ship), ignore_errors=True)


def delete_all_pilots(user_dir: Path) -> None:
    """Delete every ship's trained pilot and the whole opponent pool."""

    for ship in SHIP_TYPE_CATALOG_ORDER:
        delete_pilot(user_dir, ship)
    shutil.rmtree(OpponentPool.beside(user_dir).directory, ignore_errors=True)


def latest_exploiter_check(user_dir: Path) -> tuple[str, dict, float] | None:
    """The newest check and the largest absolute net gain among ships' latest checks."""

    from src.persistence import EXPECTED_READ_ERRORS
    from src.training.ppo.league import EXPLOITER_CHECKS_FILE

    newest = None
    largest = 0.0
    pool = OpponentPool.beside(user_dir)
    for ship in SHIP_TYPE_CATALOG_ORDER:
        path = pool.ship_directory(ship) / EXPLOITER_CHECKS_FILE
        if not path.exists():
            continue
        try:
            checks = read_json(path)
        except EXPECTED_READ_ERRORS:
            continue
        if not isinstance(checks, list):
            continue
        latest = max((row for row in checks if isinstance(row, dict)),
                     key=lambda row: float(row.get("created") or 0.0), default=None)
        if latest is None:
            continue
        largest = max(largest, abs(float(latest.get("net_difference") or 0.0)))
        created = float(latest.get("created") or 0.0)
        if newest is None or created > newest[0]:
            newest = (created, ship, latest)
    return None if newest is None else (newest[1], newest[2], largest)
