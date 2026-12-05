"""The opponent pool (spec D8): saved pilots that later pilots train against.

Each ship keeps up to ``POOL_VERSIONS`` saved pilots: snapshots of its main
pilot taken after its turns, and finished exploiters. A pilot's training
fights are about half against baselines and half against pool versions of
the opponent ship, drawn with harder ones (where the pilot has been doing
worst) more often. After each turn the pilot also flies a fixed panel: every
baseline and every pool version, so going in circles shows up as beating
recent versions while losing to older ones.

Files live in ``<models>/pilot_pool/<Ship>/``: one ``.npz`` per version and
``index.json`` listing them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

from src.persistence import atomic_write_json
from src.training.baseline import arena
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER
from src.training.pilot_network import PilotWeights
from src.training.ppo.rollout import BASELINE, Fight, Opponent


POOL_DIRECTORY_NAME = "pilot_pool"
POOL_VERSIONS = 5
# Share of training fights against baselines; the rest meet pool versions
# when the opponent ship has any.
BASELINE_SHARE = 0.5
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


@dataclass(frozen=True)
class PoolEntry:
    ship: str
    name: str
    kind: str
    iteration: int
    created: float
    file: str

    def path(self, pool: "OpponentPool") -> Path:
        return pool.ship_directory(self.ship) / self.file


def baseline_name(ship: str) -> str:
    return f"{ship}:{BASELINE_NAME}"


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

    def entries(self, ship: str) -> list[PoolEntry]:
        """The ship's saved versions, oldest first."""

        path = self._index_path(ship)
        if not path.exists():
            return []
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        entries = [PoolEntry(**row) for row in rows if isinstance(row, Mapping)]
        return [entry for entry in entries if entry.path(self).exists()]

    def all_entries(self) -> list[PoolEntry]:
        return [entry for ship in SHIP_TYPE_CATALOG_ORDER for entry in self.entries(ship)]

    def newest(self, ship: str, kind: str = MAIN) -> PoolEntry | None:
        matching = [entry for entry in self.entries(ship) if entry.kind == kind]
        return matching[-1] if matching else None

    def add(self, ship: str, pilot: PilotWeights, *, kind: str, iteration: int) -> PoolEntry:
        """Save ``pilot`` as the ship's newest version, dropping the oldest
        beyond ``POOL_VERSIONS``."""

        directory = self.ship_directory(ship)
        directory.mkdir(parents=True, exist_ok=True)
        created = time.time()
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(created))
        name = f"{ship}:{kind}:{iteration:04d}:{stamp}"
        file = f"{kind}_{iteration:04d}_{stamp}.npz"
        pilot.save(directory / file)
        entry = PoolEntry(ship=ship, name=name, kind=kind, iteration=int(iteration), created=created, file=file)
        entries = [*self.entries(ship), entry]
        dropped, kept = entries[:-POOL_VERSIONS], entries[-POOL_VERSIONS:]
        atomic_write_json(self._index_path(ship), [asdict(item) for item in kept])
        for old in dropped:
            old.path(self).unlink(missing_ok=True)
        return entry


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

    With ``only`` (an exploiter's training), each opponent ship flies the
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
        if pool is None:
            chosen.append((BASELINE, baseline_name(ship)))
            continue
        entries = entries_by_ship.setdefault(ship, pool.entries(ship))
        if not entries or rng.random() < baseline_share:
            chosen.append((BASELINE, baseline_name(ship)))
            continue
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
        net = float(fight.rewards.sum())
        previous = scores.get(name)
        scores[name] = net if previous is None else (1 - SCORE_SMOOTHING) * previous + SCORE_SMOOTHING * net


def panel_jobs(ship: str, pilot_path: str, pool: OpponentPool):
    """The panel's fights: (job, opponent name) for every baseline and every
    pool version."""

    from src.training.ppo.rollout import EvaluationJob

    jobs = []
    for opponent_ship in SHIP_TYPE_CATALOG_ORDER:
        matches = arena.build_matches([ship], [opponent_ship], list(PANEL_SEEDS))
        for match in matches:
            jobs.append((EvaluationJob(match, pilot_path), baseline_name(opponent_ship)))
        for entry in pool.entries(opponent_ship):
            opponent = Opponent(pilot_path=str(entry.path(pool)), greedy=True)
            for match in matches:
                jobs.append((EvaluationJob(match, pilot_path, opponent=opponent), entry.name))
    return jobs


def summarize_panel(
    names: Sequence[str], rows, pool: OpponentPool, ship: str | None = None
) -> dict[str, Any]:
    """Mean net harm per opponent, and across baselines, the older and the
    newer halves of the pool (``None`` where there is nothing to average)."""

    per_name: dict[str, list[float]] = {}
    for name, row in zip(names, rows):
        per_name.setdefault(name, []).append(float(row.net))
    results = {name: [float(np.mean(values)), len(values)] for name, values in per_name.items()}
    baselines = [value for name, values in per_name.items() if name.endswith(f":{BASELINE_NAME}") for value in values]
    entries = sorted(pool.all_entries(), key=lambda entry: entry.created)
    entries = [entry for entry in entries if entry.name in per_name]
    half = len(entries) // 2
    older = [value for entry in entries[:half] for value in per_name[entry.name]]
    newer = [value for entry in entries[half:] for value in per_name[entry.name]]

    def mean(values):
        return float(np.mean(values)) if values else None

    return {
        "results": results,
        "baselines": mean(baselines),
        "pool_older": mean(older),
        "pool_newer": mean(newer),
        "pool_versions": len(entries),
    }
