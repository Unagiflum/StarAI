"""Frozen fight inputs. Import only after selecting a private data directory."""

from contextlib import closing
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np

from src.training import contracts, pilot_network
from src.training.baseline import arena
from src.training.model_registry import PilotRepository
from src.training.ppo import league, rollout, trainer
from work.ppo.probe_environment import digest


CATALOG = contracts.SHIP_TYPE_CATALOG_ORDER
QUICK_OPPONENTS = ("Earthling", "Chmmr", "KzerZa", "Orz")
PANELS = {"quick": ("Yehat", "Orz"), "mixed": ("Yehat", "Orz", "Slylandro"), "empty": ("Yehat",)}
SHIPS = {**PANELS, "long": PANELS["quick"], "coverage": CATALOG}
SEED_BASE = 131700
ITERATION = 0


def identity(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def fixture_pilot(ship):
    """Use PCG64 integer draws and binary scales, independent of BLAS and Torch."""
    rng = np.random.Generator(np.random.PCG64(rollout.stable_seed("fixture-v1", ship)))

    def uniform(shape):
        return rng.integers(-32768, 32768, size=shape, dtype=np.int32).astype(np.float32) / 32768

    size = contracts.OBSERVATION_INPUT_SIZE
    widths = [size, *[pilot_network.PILOT_HIDDEN_WIDTH] * pilot_network.PILOT_HIDDEN_COUNT,
              contracts.ACTION_OUTPUT_SIZE]
    return pilot_network.PilotWeights(
        mean=uniform(size) / 8, scale=1 + uniform(size) / 2,
        layers=tuple((uniform((out, inputs)) / 16, uniform(out) / 16)
                     for inputs, out in zip(widths, widths[1:])),
    )


def _pool(root, pilots, populated):
    """Materialize one snapshot per hull with stable logical names, no wall clock."""
    pool = league.OpponentPool(root / "pool")
    pool.directory.mkdir()
    if populated:
        for ship in CATALOG:
            entry = league.PoolEntry(ship, f"{ship}:main:fixture", league.MAIN, 0, 0, "pilot.npz",
                                     game=trainer.game_fingerprint())
            directory = pool.ship_directory(ship)
            directory.mkdir()
            shutil.copyfile(pilots / f"{ship}.npz", entry.path(pool))
            (directory / "index.json").write_text(json.dumps([asdict(entry)]), encoding="utf-8")
    return pool


def _rotation(index, ship, pool):
    if index % 3 == 0:
        return rollout.BASELINE, league.baseline_name(ship)
    if index % 3 == 1:
        return rollout.ORIGINAL, league.original_name(ship)
    entry = pool.newest(ship)
    return rollout.Opponent(str(entry.path(pool))), entry.name


def _row(match, opponent, name):
    delayed = rollout.with_training_delays(match)
    return dict(
        ship=match.ship, opponent=match.opponent, seed=match.seed,
        cell=[match.ship_condition, match.opponent_condition],
        delays=[delayed.ship_perception_delay, delayed.opponent_perception_delay],
        opponent_id=name, greedy=opponent.greedy,
        controller="original" if opponent.original else "neural" if opponent.pilot_path else "coded",
    )


def panel_for(frozen, name, ships):
    """Derive the extra panels without rewriting or changing the E0 input digest."""
    if name == "coverage":
        rows = []
        for i, ship in enumerate(CATALOG):
            if ship not in ships:
                continue
            matches = rollout.training_matches(ship, CATALOG, [112345])
            for j, enemy in enumerate(CATALOG):
                index = i * len(CATALOG) + j
                cell = index % len(arena.CELLS)
                match = matches[j * len(arena.CELLS) + cell]
                rows.append(_row(match, rollout.BASELINE, league.baseline_name(enemy)))
            # Two separate cyclic pairings cover every hull on both sides.
            for offset in (1, 2):
                j = (i + offset) % len(CATALOG)
                match = matches[j * len(arena.CELLS) + i % len(arena.CELLS)]
                if offset == 1:
                    rows.append(_row(match, rollout.ORIGINAL, league.original_name(match.opponent)))
                else:
                    entry = f"{match.opponent}:main:fixture"
                    rows.append(_row(match, rollout.Opponent(entry), entry))
        return dict(rows=rows, frames=arena.DEFAULT_FRAMES, pool=frozen["panels"]["mixed"]["pool"])
    panel = frozen["panels"]["quick" if name == "long" else name]
    return {**panel, "frames": 4800 if name == "long" else panel["frames"],
            "rows": [row for row in panel["rows"] if row["ship"] in ships]}


def sample(root, pilots):
    """Regenerate the entire ordered plan even when replaying a single batch."""
    plan, selection = {}, {}
    for panel, ships in PANELS.items():
        directory = root / panel
        directory.mkdir(parents=True)
        pool = _pool(directory, pilots, panel != "empty")
        repository = PilotRepository(directory / "default", directory / "user")
        quick = panel == "quick"
        seeds = [SEED_BASE + ITERATION * 10 + k for k in range(1 if quick else trainer.SEEDS_PER_ITERATION)]
        rows = []
        for ship in ships:
            matches = rollout.training_matches(ship, QUICK_OPPONENTS if quick else CATALOG, seeds)
            with closing(trainer.ShipTraining(ship, repository=repository, pool=pool, device="cpu")) as training:
                training.state.update(seed_base=SEED_BASE, iteration=ITERATION)
                start = perf_counter()
                if quick:
                    choices = [_rotation(i, match.opponent, pool)
                               for i, match in enumerate(matches, len(rows))]
                else:
                    choices = training.opponents_for(matches)
                selection[f"{panel}/{ship}"] = perf_counter() - start
            for match, (opponent, name) in zip(matches, choices, strict=True):
                rows.append(_row(match, opponent, name))
        plan[panel] = dict(rows=rows, frames=240 if quick else arena.DEFAULT_FRAMES,
                           pool=[entry.name for entry in pool.all_entries()])
    return dict(panels=plan, role=trainer.ROLE_MAIN, iteration=ITERATION, seed_base=SEED_BASE,
                scores={}, pace=rollout.DEFAULT_PACE.to_json()), selection


def prepare(run, fixtures):
    """Generate once or verify and copy to fresh local paths for each arm."""
    pilots = run / "pilots"
    pilots.mkdir()
    generate = fixtures is None
    if generate:
        fixtures = run / "fixtures"
        fixtures.mkdir()
        for ship in CATALOG:
            fixture_pilot(ship).save(fixtures / f"{ship}.npz")
    hashes = {}
    for ship in CATALOG:
        path = pilots / f"{ship}.npz"
        shutil.copyfile(fixtures / path.name, path)
        pilot = pilot_network.PilotWeights.load(path)
        hashes[ship] = dict(file=digest(path), arrays=pilot.matchup_key(ship))
    plan, seconds = sample(run / "sampler", pilots)
    generated = dict(generator="fixture-v1", pilots=hashes, **plan)
    index = fixtures / "inputs.json"
    if generate:
        index.write_text(json.dumps(generated, indent=2), encoding="utf-8")
    frozen = json.loads(index.read_text(encoding="utf-8"))
    if frozen != generated:
        raise ValueError("Pilot bytes or seeded opponents differ from frozen inputs")
    return fixtures, frozen, seconds


def replay_jobs(pilots: Path, panel):
    jobs = []
    for row in panel["rows"]:
        ship = row["ship"]
        mine, theirs = row["cell"]
        match = arena.ArenaMatch(ship, row["opponent"], row["seed"],
                                 ship_condition=mine, opponent_condition=theirs)
        path = pilots / f"{match.opponent}.npz" if row["controller"] == "neural" else None
        opponent = rollout.Opponent(str(path) if path else None, row["greedy"], row["controller"] == "original")
        jobs.append(rollout.RolloutJob(match, str(pilots / f"{ship}.npz"), opponent, frames=panel["frames"]))
    return jobs
