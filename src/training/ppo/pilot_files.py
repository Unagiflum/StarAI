"""Deleting trained pilots from the training screen (spec D7).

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

from src.training.contracts import SHIP_TYPE_CATALOG_ORDER
from src.training.model_registry import model_basename, model_paths, pilot_training_state_path
from src.training.ppo import identity
from src.training.ppo.league import OpponentPool


# 4 binds the version 3 deterministic streams and scores to the game that flew them.
STATE_VERSION = 4


def check_schedule(schedule) -> None:
    from src.training.ppo.schedule import SCHEDULE_VERSION

    if schedule.in_run and (schedule.version != SCHEDULE_VERSION or schedule.game != identity.game_fingerprint()):
        raise RuntimeError("Incompatible paused training schedule. Clear Schedule before starting a new run.")


def check_training_files(schedule, user_dir: Path) -> None:
    """Check the schedule and readable metadata without importing Torch in the game."""
    from src.persistence import read_json

    identity.require_current()
    check_schedule(schedule)
    OpponentPool.beside(user_dir).check_compatible()
    for ship in schedule.ships:
        model, metadata = model_paths(user_dir, ship)
        if pilot_training_state_path(model).exists():
            saved = read_json(metadata) if metadata.exists() else {}
            training = saved.get("training") if isinstance(saved, dict) else None
            if (not isinstance(training, dict) or training.get("state_version") != STATE_VERSION
                    or training.get("game") != identity.game_fingerprint()):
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


def latest_exploiter_check(user_dir: Path) -> tuple[str, dict] | None:
    """The newest finished exploiter's check and its ship, if any."""

    from src.persistence import EXPECTED_READ_ERRORS, read_json
    from src.training.ppo.league import EXPLOITER_CHECKS_FILE

    newest = None
    pool = OpponentPool.beside(user_dir)
    for ship in SHIP_TYPE_CATALOG_ORDER:
        path = pool.ship_directory(ship) / EXPLOITER_CHECKS_FILE
        if not path.exists():
            continue
        try:
            checks = read_json(path)
        except EXPECTED_READ_ERRORS:
            continue
        for check in checks if isinstance(checks, list) else ():
            if not isinstance(check, dict):
                continue
            created = float(check.get("created", 0.0) or 0.0)
            if newest is None or created > newest[0]:
                newest = (created, ship, check)
    return None if newest is None else (newest[1], newest[2])
