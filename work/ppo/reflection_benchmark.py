"""Read-only combat reference for the fleet reflection audit."""

import argparse
from dataclasses import asdict
from pathlib import Path
import time

from src.persistence import atomic_write_json
from src.training.baseline import arena
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER
from src.training.harm import HARM_VERSION
from src.training.model_registry import PilotRepository
from src.training.ppo import rollout, trainer
from work.ppo.stage6 import compare, log


ROOT = Path(__file__).resolve().parents[1] / "measurements" / "ppo" / "reflection"
SHIPS = ("Yehat", "Vux", "Pkunk", "Chmmr")
SEEDS = (78900, 78901)


def panel(pool, directory, ship, label, pilot):
    """Evaluate on the same 25 opponents, four strength cells and held-out starts."""
    matches = rollout.training_matches(ship, SHIP_TYPE_CATALOG_ORDER, SEEDS)
    path = None
    if pilot is not None:
        path = str(directory / f"{label}.npz")
        pilot.save(Path(path))
    jobs = [rollout.EvaluationJob(m, path, frame_limit=arena.DEFAULT_FRAMES) for m in matches]
    start = time.monotonic()
    rows = list(pool.map(rollout.evaluate, jobs))
    result = dict(ship=ship, pilot=pilot.matchup_key(ship) if pilot else "coded",
                  game=trainer.game_fingerprint(), harm=HARM_VERSION, frames=arena.DEFAULT_FRAMES,
                  seconds=time.monotonic() - start, rows=[asdict(row) for row in rows],
                  summary=trainer.summarize(rows))
    atomic_write_json(directory / f"{label}.json", result)
    log(f"{ship} {label}: {len(rows)} starts, harm {result['summary']['dealt']:.4f}, "
        f"{result['seconds']:.1f}s")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    root = ROOT / "benchmark" / trainer.game_fingerprint()[:16]
    repo = PilotRepository(Path("pilots/release"), root / "unused")
    with trainer.open_pool(args.workers) as pool:
        for ship in SHIPS:
            directory = root / ship
            directory.mkdir(parents=True, exist_ok=True)
            coded = panel(pool, directory, ship, "coded", None)
            pilot = trainer.flyable_pilot(repo.default_pilot(ship))
            released = panel(pool, directory, ship, "released", pilot)
            delta = compare(coded, released, SEEDS)
            atomic_write_json(directory / "paired.json", delta)
            log(f"{ship} release vs coded {delta['dealt']}")


if __name__ == "__main__":
    main()
