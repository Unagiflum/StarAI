"""Untimed secondary greedy panel on saved study pilots, without more learning."""
import argparse
from dataclasses import asdict
import json

from .bf16_quality import SHIPS, compare
from .native_combat import directory, start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--training-paused", action="store_true", required=True)
    args = parser.parse_args()
    root, study = start(), directory(args.study)
    print(root.name, flush=True)
    from src.training.ppo import identity, rollout, trainer
    from .native_combat.window import affinity, pin, write

    seeds = list(range(152700, 152708))
    manifest = json.loads((study / "manifest.json").read_text())
    runs = json.loads((study / "runs.json").read_text())
    if set(runs) != set(SHIPS) or any(set(blocks) != set(map(str, manifest["streams"])) for blocks in runs.values()):
        raise ValueError("Incomplete training study")
    if manifest["game"] != identity.game_fingerprint() or set(seeds).intersection(manifest["checks"]):
        raise ValueError("Changed game or repeated evaluation seed")
    workers = pin(affinity())
    write(root / "manifest.json", dict(study=args.study, seeds=seeds, game=manifest["game"]))
    result = {}
    with trainer.open_pool(workers) as pool:
        if pool.accelerator is None:
            raise ValueError("Missing accelerator")
        for ship, blocks in runs.items():
            matches = rollout.training_matches(ship, trainer.SHIP_TYPE_CATALOG_ORDER, seeds)
            result[ship] = {}
            for base, arms in blocks.items():
                if list(arms) != manifest["arms"]:
                    raise ValueError("Precision modes differ from training study")
                block = result[ship][base] = {}
                for name in arms:
                    path = study / f"{ship}-{base}" / f"{name}-greedy.npz"
                    if not path.resolve().is_relative_to(study) or path.resolve() != path:
                        raise ValueError(path)
                    jobs = [rollout.EvaluationJob(m, str(path), greedy=True, frame_limit=1200) for m in matches]
                    rows = pool.fly(rollout.evaluate, jobs, lambda: False)
                    if len(rows) != len(matches):
                        raise ValueError("Incomplete panel")
                    write(root / f"{ship}-{base}-{name}.json", [asdict(r) for r in rows])
                    block[name] = dict(greedy=trainer.summarize(rows))
            print(ship, flush=True)
    identity.require_current()
    write(root / "runs.json", result)
    write(root / "summary.json", {k: compare(result, k, "greedy") for k in ("dealt", "net", "early_empty_loss")})


if __name__ == "__main__":
    main()
