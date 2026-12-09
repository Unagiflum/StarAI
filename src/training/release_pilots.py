"""Release the user's selected pilots as the game's Default pilots (spec D12).

The Default pilots live in ``pilots/release`` beside ``src`` (git-ignored);
source runs fly them and the AI builds package them. Training never reads
them: releasing is a developer's step of its own, which copies the pilot
User-Trained flies (the one its checks selected) for each ship asked for, and
keeps the earlier Default pilot of every other ship::

    python -m src.training.release_pilots               # every ship that qualifies
    python -m src.training.release_pilots Yehat Vux     # just these ships
    python -m src.training.release_pilots --keep        # check what is there
    python -m src.training.release_pilots --undo        # back to the last Defaults

A pilot qualifies once training has checked it (its metadata names the
playable pilot) and the game can still read its observations and actions.
Releasing every ship leaves out, with a note, those whose pilot doesn't
qualify; a ship named that doesn't qualify stops the release. Every pilot
released is read back from its copy, so a pair split by a save landing
part-way through the copy (training can run meanwhile) is copied again
rather than shipped. Anything wrong stops the release and leaves the folder
as it was.

A release keeps the Default pilots it replaced in ``pilots/release.previous``
(only the last release's), and ``--undo`` swaps them back, so an undo can be
undone too.

``manifest.json`` in the folder says where each pilot came from, how far it
was trained, how its check went and its file's SHA-256: the release depends
on this machine's pilots, not on the commit.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
import hashlib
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
ORIGIN_USER = "user"
ORIGIN_KEPT = "kept"
# Beside the release folder: the Default pilots the last release replaced.
PREVIOUS_SUFFIX = ".previous"


class ReleaseError(RuntimeError):
    """The release can't go ahead; the folder is left as it was."""


@dataclass(frozen=True)
class ReleasedPilot:
    ship: str
    # ORIGIN_USER (copied from the user's pilots now) or ORIGIN_KEPT (the
    # Default pilot already released).
    origin: str
    iteration: int | None
    playable_iteration: int | None
    net_difference: float | None
    net_half_width: float | None
    size: int
    sha256: str


def unreleasable(metadata: Any) -> str | None:
    """Why a pilot with ``metadata`` can't be released, or None if it can."""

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
    return None


NO_USER_PILOT = "there is no pilot of your own"


def _user_pilot_problem(pth_path: Path, metadata_path: Path) -> str | None:
    """Why the user's pilot at these paths can't be released
    (``NO_USER_PILOT`` if there is none), or None if it can."""

    if not (pth_path.exists() and metadata_path.exists()):
        return NO_USER_PILOT
    try:
        return unreleasable(read_json(metadata_path))
    except EXPECTED_READ_ERRORS:
        return "its metadata can't be read"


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
    copied_pth.unlink(missing_ok=True)
    copied_metadata.unlink(missing_ok=True)
    raise ReleaseError(
        f"{pth_path.stem}: its files kept changing or don't match; pause training and release again"
    )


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


def _released(ship: str, origin: str, pth_path: Path, metadata: Mapping[str, Any]) -> ReleasedPilot:
    progress = metadata.get("progress") if isinstance(metadata.get("progress"), Mapping) else {}
    training = metadata.get("training") if isinstance(metadata.get("training"), Mapping) else {}
    playable = training.get("playable") if isinstance(training.get("playable"), Mapping) else {}
    if training.get("harm") != HARM_VERSION:
        # Its margin was scored under another harm: blank until checked again.
        playable = {key: value for key, value in playable.items() if key not in ("net_difference", "net_half_width")}
    return ReleasedPilot(
        ship=ship,
        origin=origin,
        iteration=_optional_int(progress.get("completed_batches")),
        playable_iteration=_optional_int(playable.get("iteration")),
        net_difference=_optional_float(playable.get("net_difference")),
        net_half_width=_optional_float(playable.get("net_half_width")),
        size=pth_path.stat().st_size,
        sha256=_sha256(pth_path),
    )


def ship_names(names) -> tuple[str, ...]:
    """``names`` as the catalog spells them, in catalog order, whatever
    their case; ``ReleaseError`` for a name that isn't a ship."""

    known = {ship.lower(): ship for ship in SHIP_TYPE_CATALOG_ORDER}
    unknown = [name for name in names if str(name).lower() not in known]
    if unknown:
        raise ReleaseError(f"Not a ship: {', '.join(unknown)}. Ships: {', '.join(SHIP_TYPE_CATALOG_ORDER)}")
    wanted = {known[str(name).lower()] for name in names}
    return tuple(ship for ship in SHIP_TYPE_CATALOG_ORDER if ship in wanted)


def previous_dir(release_dir: Path) -> Path:
    release_dir = Path(release_dir)
    return release_dir.with_name(release_dir.name + PREVIOUS_SUFFIX)


def release_pilots(
    user_dir: Path,
    release_dir: Path,
    *,
    keep: bool = False,
    ships=None,
    log: Callable[[str], None] = print,
) -> list[ReleasedPilot]:
    """Refresh ``release_dir`` from the user's pilots in ``user_dir``: those
    of ``ships``, or every ship whose pilot qualifies (with ``keep``, only
    check what is there). The Default pilots replaced go to
    ``previous_dir``. Returns what the folder holds."""

    from src.training.model_registry import model_paths

    user_dir, release_dir = Path(user_dir), Path(release_dir)
    named = None if ships is None else ship_names(ships)
    if keep and named:
        raise ReleaseError("Checking the Default pilots releases none: name no ships with --keep.")
    staging = release_dir.with_name(release_dir.name + ".new")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    released: list[ReleasedPilot] = []
    problems: list[str] = []
    try:
        for ship in SHIP_TYPE_CATALOG_ORDER:
            origin = None
            if not keep and (named is None or ship in named):
                pth_path, metadata_path = model_paths(user_dir, ship)
                reason = _user_pilot_problem(pth_path, metadata_path)
                if reason is None:
                    origin = ORIGIN_USER
                elif named is not None:
                    # A ship asked for by name is released, or nothing is.
                    problems.append(f"{ship}: your pilot can't be released: {reason}")
                    continue
                elif reason != NO_USER_PILOT:
                    log(f"{ship}: your pilot stays out of the release: {reason}")
            if origin is None:
                pth_path, metadata_path = model_paths(release_dir, ship)
                if not pth_path.exists():
                    continue
                origin = ORIGIN_KEPT
            try:
                metadata = _copy_pair(pth_path, metadata_path, staging)
            except ReleaseError as exc:
                problems.append(str(exc))
                continue
            reason = unreleasable(metadata)
            if reason is not None:
                problems.append(f"{ship}: the released Default pilot can't stay: {reason}")
                continue
            released.append(_released(ship, origin, staging / pth_path.name, metadata))
        if problems:
            raise ReleaseError("\n".join(problems))
        atomic_write_json(
            staging / MANIFEST_FILE,
            {"created": time.time(), "pilots": [asdict(pilot) for pilot in released]},
        )
        if keep:
            shutil.rmtree(staging, ignore_errors=True)
        else:
            _replace_folder(staging, release_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return released


def _replace_folder(new: Path, target: Path) -> None:
    """Put ``new`` in place of ``target``, which becomes the previous
    release (``previous_dir``) in place of the one before."""

    previous = previous_dir(target)
    if target.exists():
        shutil.rmtree(previous, ignore_errors=True)
        target.rename(previous)
    new.rename(target)


def undo_release(release_dir: Path) -> None:
    """Swap the Default pilots with those the last release replaced, so
    undoing twice puts them back."""

    release_dir = Path(release_dir)
    previous = previous_dir(release_dir)
    if not previous.is_dir():
        raise ReleaseError(f"No earlier release to go back to: {previous} doesn't exist.")
    swap = release_dir.with_name(release_dir.name + ".swap")
    shutil.rmtree(swap, ignore_errors=True)
    if release_dir.exists():
        release_dir.rename(swap)
    previous.rename(release_dir)
    if swap.exists():
        swap.rename(previous)


def manifest_lines(released: list[ReleasedPilot]) -> list[str]:
    lines = [f"{'Ship':<11} {'From':<5} {'Iter':>5} {'Plays':>5} {'vs baseline':>15}  SHA-256"]
    for pilot in released:
        margin = (
            "-" if pilot.net_difference is None
            else f"{pilot.net_difference:+.3f} ±{pilot.net_half_width or 0.0:.3f}"
        )
        lines.append(
            f"{pilot.ship:<11} {pilot.origin:<5} {pilot.iteration if pilot.iteration is not None else '-':>5} "
            f"{pilot.playable_iteration if pilot.playable_iteration is not None else '-':>5} "
            f"{margin:>15}  {pilot.sha256[:12]}"
        )
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.training.release_pilots", description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "ships", nargs="*", metavar="SHIP",
        help="Release these ships' pilots and keep the other Default pilots (default: every ship whose pilot qualifies).",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--keep", action="store_true", help="Check the released pilots without refreshing them.")
    action.add_argument("--undo", action="store_true", help="Go back to the Default pilots the last release replaced.")
    parser.add_argument("--source", type=Path, default=const.MODELS_PATH, help="The user's pilots.")
    parser.add_argument("--target", type=Path, default=const.DEFAULT_PILOTS_PATH, help="The Default pilots.")
    arguments = parser.parse_args(argv)
    if arguments.ships and (arguments.keep or arguments.undo):
        parser.error("name no ships with --keep or --undo")
    try:
        if arguments.undo:
            undo_release(arguments.target)
        released = release_pilots(
            arguments.source, arguments.target,
            keep=arguments.keep or arguments.undo, ships=arguments.ships or None,
        )
    except ReleaseError as exc:
        print(f"Pilot release failed:\n{exc}", file=sys.stderr)
        return 1
    action = "Restored" if arguments.undo else "Checked" if arguments.keep else "Released"
    print(f"{action} {len(released)} Default pilot(s) in {arguments.target}")
    for line in manifest_lines(released):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
