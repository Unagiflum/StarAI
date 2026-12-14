"""The opponent pool (spec D8): saved pilots that later pilots train against.

Each ship keeps its ``POOL_VERSIONS`` newest saved pilots: snapshots of its
main pilot taken after its turns, and finished exploiters. It also keeps up
to ``KEPT_VERSIONS`` older main snapshots, spaced at least ``KEPT_SPACING``
iterations apart, so its pool reaches back through its history and later
pilots can't forget how to beat what it used to do. A pilot's training
fights are about half against scripted opponents and half against pool
versions of the opponent ship, drawn with harder ones (where the pilot has been doing
worst) more often. Every few turns (``schedule.PANEL_EVERY``) the pilot
also flies a fixed panel: every newest version, and in every few panels the
kept older versions too, so going in circles shows up as beating recent
versions while losing to older ones. The baselines are left to the check
that ends every turn.

Files live in ``<models>/pilot_pool/<Ship>/``: one ``.npz`` per version and
``index.json`` listing them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

import src.const as const
from src.persistence import atomic_write_json
from src.training.baseline import arena, deployment
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER
from src.training.pilot_network import PilotWeights
from src.training.ppo import identity
from src.training.ppo.rollout import BASELINE, ORIGINAL, Fight, Opponent


POOL_DIRECTORY_NAME = "pilot_pool"
# Each finished exploiter's check, in its ship's folder (spec D8).
EXPLOITER_CHECKS_FILE = "exploiter_checks.json"
POOL_VERSIONS = 5
# Older main snapshots kept beyond the newest versions: a version leaving the
# newest is kept if it is at least KEPT_SPACING iterations past the last one
# kept, and the oldest kept goes beyond KEPT_VERSIONS.
KEPT_VERSIONS = 2
KEPT_SPACING = 50
# Half of main training is scripted when pool versions exist. Split
# scripted fights 70% Coded and 30% Original with or without a pool.
BASELINE_SHARE = 0.5
ORIGINAL_FRACTION = 0.3
# Pool picks: a share drawn evenly, the rest weighted towards opponents the
# pilot does worst against (softmax of minus its recent net harm).
EVEN_SHARE = 0.25
DIFFICULTY_TEMPERATURE = 0.5
# Recent net harm against an opponent: an exponential average per fight.
SCORE_SMOOTHING = 0.2
# A ship's main pilot joins the pool after at least this many iterations
# since its last snapshot.
SNAPSHOT_EVERY = 10
MAIN = "main"
EXPLOITER = "exploiter"
BASELINE_NAME = "baseline"
# The panel's fights per pairing: these seeds in each of the 4 starting
# conditions.
PANEL_SEEDS = (3000, 3001)
# The panel flies the kept older versions in every this many of a ship's
# panels (the first included), which keeps the rest short.
PANEL_KEPT_EVERY = 3


@dataclass(frozen=True)
class PoolEntry:
    ship: str
    name: str
    kind: str
    iteration: int
    created: float
    file: str
    game: str
    # Kept beyond the newest versions (``KEPT_VERSIONS``).
    kept: bool = False
    # Globally ordered across hulls, even when two saves share a clock tick.
    sequence: int = 0

    def path(self, pool: "OpponentPool") -> Path:
        return pool.ship_directory(self.ship) / self.file


def baseline_name(ship: str) -> str:
    return f"{ship}:{BASELINE_NAME}"


def original_name(ship: str) -> str:
    return f"{ship}:original"


class OpponentPool:
    def __init__(self, directory: Path):
        self.directory = Path(directory)

    @classmethod
    def beside(cls, models_directory: Path) -> "OpponentPool":
        return cls(Path(models_directory) / POOL_DIRECTORY_NAME)

    def ship_directory(self, ship: str) -> Path:
        return self.directory / ship

    def _index_path(self, ship: str) -> Path:
        return self.ship_directory(ship) / "index.json"

    def next_sequence(self) -> int:
        """One writer (D7). Deleting a hull must not recycle its score keys."""
        path = self.directory / "sequence.json"
        if not path.exists():
            return 1
        saved = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(saved, Mapping) or saved.get("game") != identity.game_fingerprint():
            raise RuntimeError(f"Incompatible opponent pool in {path}. Start with a fresh training directory.")
        value = saved.get("sequence")
        if type(value) is not int or value < 1:
            raise RuntimeError(f"Invalid opponent pool sequence in {path}")
        return value + 1

    def entries(self, ship: str) -> list[PoolEntry]:
        """The ship's saved versions, oldest first."""

        path = self._index_path(ship)
        if not path.exists():
            return []
        rows = json.loads(path.read_text(encoding="utf-8"))
        game = identity.game_fingerprint()
        if not isinstance(rows, list) or any(
            not isinstance(row, Mapping) or "sequence" not in row or row.get("game") != game for row in rows
        ):
            raise RuntimeError(f"Incompatible opponent pool in {path}. Start with a fresh training directory.")
        try:
            entries = [PoolEntry(**row) for row in rows]
        except TypeError as error:
            raise RuntimeError(f"Invalid opponent pool in {path}") from error
        if any(entry.ship != ship or type(entry.sequence) is not int or entry.sequence < 0
               or not entry.path(self).is_file() for entry in entries):
            raise RuntimeError(f"Incomplete opponent pool in {path}")
        return entries

    def check_compatible(self) -> None:
        """Check every hull before touching a pilot, schedule or old pool."""
        entries = self.all_entries()
        following = self.next_sequence()
        if any(entry.sequence >= following for entry in entries):
            raise RuntimeError(f"Missing or stale opponent pool sequence in {self.directory}")

    def all_entries(self) -> list[PoolEntry]:
        return [entry for ship in SHIP_TYPE_CATALOG_ORDER for entry in self.entries(ship)]

    def newest(self, ship: str, kind: str = MAIN) -> PoolEntry | None:
        matching = [entry for entry in self.entries(ship) if entry.kind == kind]
        return matching[-1] if matching else None

    def add(self, ship: str, pilot: PilotWeights, *, kind: str, iteration: int) -> PoolEntry:
        """Save ``pilot`` as the ship's newest version. A version leaving
        the newest ``POOL_VERSIONS`` is kept if it is worth keeping
        (``KEPT_VERSIONS``), else deleted."""

        identity.require_current()
        self.check_compatible()
        entries = self.entries(ship)
        sequence = self.next_sequence()
        directory = self.ship_directory(ship)
        directory.mkdir(parents=True, exist_ok=True)
        created = time.time()
        name = f"{ship}:{kind}:{iteration:04d}:{sequence}"
        file = f"{kind}_{iteration:04d}_{sequence}.npz"
        game = identity.game_fingerprint()
        atomic_write_json(self.directory / "sequence.json", {"game": game, "sequence": sequence})
        pilot.save(directory / file)
        entry = PoolEntry(ship=ship, name=name, kind=kind, iteration=int(iteration), created=created,
                          file=file, sequence=sequence, game=game)
        entries.append(entry)
        kept = [item for item in entries if item.kept]
        recent = [item for item in entries if not item.kept]
        dropped = []
        for old in recent[:-POOL_VERSIONS]:
            if _worth_keeping(old, kept):
                kept.append(replace(old, kept=True))
            else:
                dropped.append(old)
        dropped.extend(kept[:-KEPT_VERSIONS])
        kept = kept[-KEPT_VERSIONS:]
        rows = [*kept, *recent[-POOL_VERSIONS:]]
        atomic_write_json(self._index_path(ship), [asdict(item) for item in rows])
        for old in dropped:
            old.path(self).unlink(missing_ok=True)
        return entry


def _worth_keeping(entry: PoolEntry, kept: Sequence[PoolEntry]) -> bool:
    """A main snapshot far enough past the last one kept (or from a pilot
    trained afresh, whose iterations started again)."""

    if entry.kind != MAIN:
        return False
    if not kept:
        return True
    last = kept[-1].iteration
    return entry.iteration >= last + KEPT_SPACING or entry.iteration < last


def choose_opponents(
    matches: Sequence[arena.ArenaMatch],
    pool: OpponentPool | None,
    scores: Mapping[str, float],
    rng: random.Random,
    *,
    baseline_share: float = BASELINE_SHARE,
    only: Mapping[str, PoolEntry] | None = None,
) -> list[tuple[Opponent, str]]:
    """Each match's opponent and its name.

    ``baseline_share`` includes both scripted families. With ``only``
    (an exploiter's training), each opponent ship flies the
    given entry, or its baseline if it has none.
    """

    chosen = []
    entries_by_ship: dict[str, list[PoolEntry]] = {}
    for match in matches:
        ship = match.opponent
        if only is not None:
            entry = only.get(ship)
            chosen.append(_entry_opponent(entry, pool) if entry else (BASELINE, baseline_name(ship)))
            continue
        if ship not in entries_by_ship:
            entries_by_ship[ship] = pool.entries(ship) if pool is not None else []
        entries = entries_by_ship[ship]
        scripted = baseline_share if entries else 1.0
        draw = rng.random()
        if draw < scripted * ORIGINAL_FRACTION:
            chosen.append((ORIGINAL, original_name(ship)))
        elif draw < scripted:
            chosen.append((BASELINE, baseline_name(ship)))
        else:
            chosen.append(_entry_opponent(_pick(entries, scores, rng), pool))
    return chosen


def _entry_opponent(entry: PoolEntry, pool: OpponentPool) -> tuple[Opponent, str]:
    return Opponent(pilot_path=str(entry.path(pool)), greedy=False), entry.name


def _pick(entries: Sequence[PoolEntry], scores: Mapping[str, float], rng: random.Random) -> PoolEntry:
    if rng.random() < EVEN_SHARE:
        return entries[rng.randrange(len(entries))]
    nets = np.array([float(scores.get(entry.name, 0.0)) for entry in entries])
    weights = np.exp(-(nets - nets.min()) / DIFFICULTY_TEMPERATURE)
    weights /= weights.sum()
    return entries[int(np.searchsorted(np.cumsum(weights), rng.random() * 0.999999))]


def update_scores(scores: dict[str, float], names: Sequence[str], fights: Sequence[Fight]) -> None:
    """Fold each fight's net harm into the pilot's recent score against its
    opponent."""

    for name, fight in zip(names, fights):
        net = fight.net_harm
        previous = scores.get(name)
        scores[name] = net if previous is None else (1 - SCORE_SMOOTHING) * previous + SCORE_SMOOTHING * net


def panel_jobs(ship: str, pilot_path: str, pool: OpponentPool, *, include_kept: bool = True):
    """The panel's fights: (job, opponent name) for every pool version (the
    kept older ones only with ``include_kept``). The baselines are left to
    the check that ends every turn."""

    from src.training.ppo.rollout import EvaluationJob

    jobs = []
    for opponent_ship in SHIP_TYPE_CATALOG_ORDER:
        entries = [entry for entry in pool.entries(opponent_ship) if include_kept or not entry.kept]
        if not entries:
            continue
        matches = arena.build_matches([ship], [opponent_ship], list(PANEL_SEEDS))
        for entry in entries:
            opponent = Opponent(pilot_path=str(entry.path(pool)), greedy=True)
            for match in matches:
                jobs.append((EvaluationJob(match, pilot_path, opponent=opponent), entry.name))
    return jobs


def summarize_panel(
    names: Sequence[str], rows, pool: OpponentPool, ship: str | None = None
) -> dict[str, Any]:
    """Mean net harm per opponent, and across the older and the newer halves
    of the newest versions, and the kept older versions (``None`` where
    there is nothing to average); and the P90 of the pilot's longest quiet
    spells, in seconds."""

    per_name: dict[str, list[float]] = {}
    for name, row in zip(names, rows):
        per_name.setdefault(name, []).append(float(row.net))
    results = {name: [float(np.mean(values)), len(values)] for name, values in per_name.items()}
    entries = sorted(pool.all_entries(), key=lambda entry: entry.sequence)
    entries = [entry for entry in entries if entry.name in per_name]
    recent = [entry for entry in entries if not entry.kept]
    half = len(recent) // 2
    older = [value for entry in recent[:half] for value in per_name[entry.name]]
    newer = [value for entry in recent[half:] for value in per_name[entry.name]]
    kept = [value for entry in entries if entry.kept for value in per_name[entry.name]]

    def mean(values):
        return float(np.mean(values)) if values else None

    return {
        "results": results,
        "pool_older": mean(older),
        "pool_newer": mean(newer),
        "pool_kept": mean(kept),
        "pool_versions": len(entries),
        "pace_p90": deployment.p90_gap(rows) / const.FPS if rows else None,
    }
