"""Choose the game's Default pilots for an AI build (spec D12).

``build.ps1`` runs ``python -m src.training.release_pilots`` before it
packages an AI build. The Default pilots live in ``pilots/release`` beside
``src`` (git-ignored); source runs fly them and the AI builds package them.
Training never reads them.

Each ship's Default pilot is its User-Trained pilot (the one User-Trained
flies, which a check chose) if that pilot's check clearly beat the baseline:
its harm dealt difference, less its margin of error, is above zero, scored
under the current harm. Otherwise the ship has no Default pilot, and the
game flies the Coded pilot for it. The folder is made afresh every time, so
it holds no pilot the user's pilots don't.

Every pilot is read back from its copy, and the choice is made from the
copy, so a pair split by a save landing part-way through the copy (training
can run meanwhile) is copied again rather than shipped. Anything wrong stops
the build and leaves the folder as it was. ``manifest.json`` in the folder
says how each ship's choice went, and each pilot's file's SHA-256: the
Default pilots depend on this machine's pilots, not on the commit.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import src.const as const
from src.persistence import EXPECTED_READ_ERRORS, atomic_write_json, read_json
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER
from src.training.harm import HARM_VERSION


MANIFEST_FILE = "manifest.json"
# A pilot whose files change while they are copied is copied again, this
# many times at most.
COPY_ATTEMPTS = 3
COPY_RETRY_SECONDS = 1.0
NO_USER_PILOT = "there is no pilot of your own"


class ReleaseError(RuntimeError):
    """The Default pilots can't be chosen; the folder is left as it was."""


@dataclass(frozen=True)
class ReleasedPilot:
    ship: str
    iteration: int | None
    playable_iteration: int | None
    dealt_difference: float
    dealt_half_width: float
    size: int
    sha256: str


def unreleasable(metadata: Any) -> str | None:
    """Why a pilot with ``metadata`` can't be a Default pilot, or None if
    it can: the game must fly it, and its check must have clearly beaten
    the baseline."""

    from src.training.model_loader import InferenceModelLoadError, validate_schema_metadata
    from src.training.pilot_network import is_pilot_architecture

    if not isinstance(metadata, Mapping):
        return "its metadata can't be read"
    if not is_pilot_architecture(metadata.get("architecture")):
        return "it isn't a pilot"
    try:
        validate_schema_metadata(metadata)
    except InferenceModelLoadError as exc:
        return f"the game can't fly it ({exc})"
    training = metadata.get("training")
    if not isinstance(training, Mapping) or not isinstance(training.get("playable"), Mapping):
        return "no check has chosen it yet"
    if training.get("harm") != HARM_VERSION:
        return "it was checked under an earlier harm; train it on to check it again"
    from src.training.ppo.trainer import evaluation_fingerprint

    if training["playable"].get("fingerprint") != evaluation_fingerprint(metadata.get("ship")):
        return "its check is missing or from a different game or evaluation panel"
    difference, half_width = _margin(training["playable"])
    if difference is None or half_width is None:
        return "its check has no result"
    if difference - half_width <= 0:
        return f"its check didn't clearly beat the baseline ({difference:+.3f} ±{half_width:.3f})"
    return None


def _margin(playable: Mapping[str, Any]) -> tuple[float | None, float | None]:
    """Require a measured output difference and a valid 95% half-width."""

    difference = _optional_float(playable.get("dealt_difference"))
    half = _optional_float(playable.get("dealt_half_width"))
    if difference is None or half is None or not math.isfinite(difference) or not math.isfinite(half) or half < 0:
        return None, None
    return difference, half


def _file_state(path: Path) -> tuple[int, int]:
    found = path.stat()
    return found.st_size, found.st_mtime_ns


def _pair_matches(pth_path: Path, metadata_path: Path) -> bool:
    """Whether the weights and metadata are from the same save."""

    from src.training.model_persistence import load_model_save_pair

    return load_model_save_pair(pth_path, metadata_path) is not None


def _copy_pair(pth_path: Path, metadata_path: Path, target: Path) -> Mapping[str, Any]:
    """Copy a pilot's two files into ``target``; return the metadata copied.
    Copies again while either file changes under it."""

    copied_pth = target / pth_path.name
    copied_metadata = target / metadata_path.name
    for attempt in range(COPY_ATTEMPTS):
        if attempt:
            time.sleep(COPY_RETRY_SECONDS)
        try:
            before = (_file_state(pth_path), _file_state(metadata_path))
            shutil.copy2(pth_path, copied_pth)
            shutil.copy2(metadata_path, copied_metadata)
            after = (_file_state(pth_path), _file_state(metadata_path))
        except OSError:
            continue
        if before != after or not _pair_matches(copied_pth, copied_metadata):
            continue
        try:
            metadata = read_json(copied_metadata)
        except EXPECTED_READ_ERRORS:
            continue
        if isinstance(metadata, Mapping):
            return metadata
    _remove_pair(copied_pth, copied_metadata)
    raise ReleaseError(
        f"{pth_path.stem}: its files kept changing or don't match; pause training and build again"
    )


def _remove_pair(pth_path: Path, metadata_path: Path) -> None:
    pth_path.unlink(missing_ok=True)
    metadata_path.unlink(missing_ok=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _optional_int(value) -> int | None:
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _released(ship: str, pth_path: Path, metadata: Mapping[str, Any]) -> ReleasedPilot:
    """A pilot ``unreleasable`` passed, as the manifest records it."""

    progress = metadata.get("progress") if isinstance(metadata.get("progress"), Mapping) else {}
    playable = metadata["training"]["playable"]
    difference, half_width = _margin(playable)
    return ReleasedPilot(
        ship=ship,
        iteration=_optional_int(progress.get("completed_batches")),
        playable_iteration=_optional_int(playable.get("iteration")),
        dealt_difference=float(difference),
        dealt_half_width=float(half_width),
        size=pth_path.stat().st_size,
        sha256=_sha256(pth_path),
    )


@dataclass(frozen=True)
class Release:
    """The Default pilots chosen, and why each other ship flies Coded."""

    pilots: list[ReleasedPilot]
    coded: dict[str, str]


def comparison_identity():
    """The portable part of a release, independent of the selected pilot files."""
    from src.training.ppo import identity

    game = identity.loaded()
    return dict(source_fingerprint=game.fingerprint, assets=game.assets, simulation=game.simulation)


def identity_hook(work_dir: Path) -> str:
    """Bind the source comparison to the AI executable during analysis.

    Generate a literal in the build directory. A loose manifest copied from
    a different build must never confer that build's check identity.
    """
    from src.training.ppo import identity

    manifest = read_json(Path(const.DEFAULT_PILOTS_PATH) / MANIFEST_FILE)
    expected = comparison_identity()
    if any(manifest.get(k) != v for k, v in expected.items()) or identity.game_changed():
        raise ReleaseError("Game changed since Default pilot selection. Repeat selection before packaging.")
    hook = Path(work_dir) / "starai_identity.py"
    hook.write_text(f"import sys\nsys._starai_release_identity = {identity.digest(expected)!r}\n", encoding="utf-8")
    return str(hook)


def release_pilots(
    user_dir: Path, release_dir: Path, *, log: Callable[[str], None] = print
) -> Release:
    """Make ``release_dir`` afresh from the user's pilots in ``user_dir``:
    each ship's pilot that clearly beat the baseline, and no other."""

    from src.training.model_registry import model_paths

    from src.training.ppo import identity

    user_dir, release_dir = Path(user_dir), Path(release_dir)
    comparison = comparison_identity()
    staging = release_dir.with_name(release_dir.name + ".new")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    released: list[ReleasedPilot] = []
    coded: dict[str, str] = {}
    try:
        for ship in SHIP_TYPE_CATALOG_ORDER:
            pth_path, metadata_path = model_paths(user_dir, ship)
            if not (pth_path.exists() and metadata_path.exists()):
                coded[ship] = NO_USER_PILOT
                continue
            metadata = _copy_pair(pth_path, metadata_path, staging)
            reason = unreleasable(metadata) if metadata.get("ship") == ship else "its check is for another ship"
            if reason is not None:
                _remove_pair(staging / pth_path.name, staging / metadata_path.name)
                coded[ship] = reason
                log(f"{ship} flies Coded: {reason}")
                continue
            released.append(_released(ship, staging / pth_path.name, metadata))
        atomic_write_json(
            staging / MANIFEST_FILE,
            {
                "created": time.time(),
                **comparison,
                "pilots": [asdict(pilot) for pilot in released],
                "coded": coded,
            },
        )
        if identity.game_changed():
            raise ReleaseError("Game changed during Default pilot selection. Repeat selection.")
        _replace_folder(staging, release_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return Release(released, coded)


def _replace_folder(new: Path, target: Path) -> None:
    """Put ``new`` in place of ``target``."""

    old = target.with_name(target.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if target.exists():
        target.rename(old)
    new.rename(target)
    shutil.rmtree(old, ignore_errors=True)


def manifest_lines(release: Release) -> list[str]:
    lines = [f"{'Ship':<11} {'Iter':>5} {'Plays':>5} {'vs baseline':>15}  SHA-256"]
    for pilot in release.pilots:
        margin = f"{pilot.dealt_difference:+.3f} ±{pilot.dealt_half_width:.3f}"
        iteration = pilot.iteration if pilot.iteration is not None else "-"
        plays = pilot.playable_iteration if pilot.playable_iteration is not None else "-"
        lines.append(f"{pilot.ship:<11} {iteration:>5} {plays:>5} {margin:>15}  {pilot.sha256[:12]}")
    if release.coded:
        lines.append(f"Coded: {', '.join(release.coded)}")
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.training.release_pilots", description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", type=Path, default=const.MODELS_PATH, help="The user's pilots.")
    parser.add_argument("--target", type=Path, default=const.DEFAULT_PILOTS_PATH, help="The Default pilots.")
    arguments = parser.parse_args(argv)
    try:
        release = release_pilots(arguments.source, arguments.target)
    except ReleaseError as exc:
        print(f"Choosing the Default pilots failed:\n{exc}", file=sys.stderr)
        return 1
    print(f"{len(release.pilots)} Default pilot(s) in {arguments.target}; every other ship flies Coded")
    for line in manifest_lines(release):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
