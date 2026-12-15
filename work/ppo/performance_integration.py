"""Compare the selected Python simulation with R in a separate phase 7 checkout."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from work.ppo import performance_records as records
from work.ppo.performance_learning import paired_times
from work.ppo.probe_environment import ROOT, OUTPUT, digest, new_run
from work.ppo.training_performance import environment, write_json


REFERENCE = "92864bba3bf0d8f4a64a428b094baee10c6ca050"
HELD_OUT = 141700
ARMS = ("reference", "selected")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def held_out(root, fixtures):
    """Keep the E0 arrays, generate a new plan once, then verify it in both arms."""
    from work.ppo import performance_inputs as inputs

    target = root / "held-out"
    target.mkdir()
    frozen = read(fixtures / "inputs.json")
    for ship in inputs.CATALOG:
        path = target / f"{ship}.npz"
        shutil.copyfile(fixtures / path.name, path)
        if digest(path) != frozen["pilots"][ship]["file"]:
            raise ValueError(f"Pilot changed for {ship}")
    with patch.object(inputs, "SEED_BASE", HELD_OUT):
        plan, _ = inputs.sample(root / "sampler", target)
    write_json(target / "inputs.json", {**frozen, **plan})
    return target


def run_arm():
    """Executed with the working directory and import path of just one checkout."""
    from work.ppo import performance_learn, training_performance

    root = Path(sys.argv[2])
    args = SimpleNamespace(**json.loads(sys.argv[3]))
    if ROOT != Path.cwd() or root.resolve() != root:
        raise ValueError("Wrong checkout or indirect run directory")
    with patch.dict(os.environ, environment(root)), patch.object(tempfile, "tempdir", str(root)):
        # R predates creation of the shared worker directory before Windows spawn.
        if args.panel == "learn":
            (root / "workers").mkdir()
            args.input = Path(args.input)
            args.reference = Path(args.reference)
            performance_learn.benchmark(root, args)
        else:
            from work.ppo import performance_inputs as inputs

            args.fixtures = Path(args.fixtures)
            if args.panel == "held":
                args.panel = "mixed"
                inputs.SEED_BASE = HELD_OUT
            training_performance.benchmark(root, args)


def result(manifest, rows, full):
    """Require equal work, ordering and outputs. Check IDs include the local game."""
    from work.ppo.performance_inputs import identity

    common = {key: manifest[key] for key in (
        "packages", "python", "abi", "device", "settings", "workers", "backend", "precision", "hardware",
        "torch_threads", "workload", "pilots", "jobs",
    )}
    if manifest["panel"] == "learn":
        common.update(runtime=manifest["runtime"], exploiter=manifest["exploiter"])
        phases = ["main", "uncached", "cached", "exploiter"] if full else ["main"]
        if [r["phase"] for r in rows] != phases:
            raise RuntimeError("Missing or reordered Learn measurements")
        signature = identity([common, rows[0]["digest"]])
        side = None
        if full:
            side = identity([[b["digest"] for row in rows[1:3] for b in row["batches"]], rows[3]["digest"]])
        seconds = {"iterate": rows[0]["seconds"]["iterate"], "dispatch": rows[0]["seconds"]["dispatch"]}
    else:
        if [r["ship"] for r in rows] != manifest["ships"]:
            raise RuntimeError("Missing or reordered fight batches")
        signature = identity([common, [(r["ship"], r["frames"], r["samples"], r["digest"]) for r in rows]])
        side = None
        seconds = {r["ship"]: r["seconds"] for r in rows}
        seconds["total"] = sum(seconds.values())
    return dict(signature=signature, side=side, seconds=seconds)


def compare(root, args):
    info = records.base_manifest(root)
    info.update(panel=args.panel, pairs=args.pairs, workers=args.workers, reference_revision=REFERENCE,
                runner_sha256=digest(Path(__file__)))
    write_json(root / "manifest.json", info)
    fixtures = held_out(root, args.fixtures) if args.panel == "held" else args.fixtures
    trials = []
    signatures = {}
    games = {}
    sources = {}
    with (root / "runs.jsonl").open("x", encoding="utf-8") as log:
        for i in range(args.pairs):
            times = {}
            for arm in ARMS if i % 2 == 0 else reversed(ARMS):
                ref = arm == "reference"
                checkout = args.reference_root if ref else ROOT
                run = root / f"{i + 1}-{arm}"
                run.mkdir()
                options = dict(panel=args.panel, workers=args.workers, backend="python", verify=False,
                               repeats=1, ship=None, fixtures=fixtures, device=args.device)
                if args.panel == "learn":
                    index = 0 if ref else 1
                    options.update(input=args.input[index], reference=args.warmup[index], iteration_only=i > 0)
                # Load this driver by path. All work.ppo and src imports come from cwd,
                # including in the spawned children. Neither checkout sees the other's pool.
                print(run.name, flush=True)
                subprocess.run([sys.executable, "-B", "-c",
                                "import runpy, sys; runpy.run_path(sys.argv[1])['run_arm']()",
                                str(Path(__file__).resolve()), str(run), json.dumps(options, default=str)],
                               cwd=checkout, check=True)
                manifest = read(run / "manifest.json")
                revision = REFERENCE if ref else info["source"]["revision"]
                game = manifest["game_and_assets"]
                if (manifest["source"]["revision"] != revision or games.setdefault(arm, game) != game
                        or sources.setdefault(arm, manifest["source"]) != manifest["source"]
                        or not ref and game != info["game_and_assets"]):
                    raise RuntimeError(f"Changed game or source in {run.name}")
                rows = [json.loads(s) for s in (run / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
                record = result(manifest, rows, i == 0)
                log.write(json.dumps(dict(pair=i + 1, arm=arm, game=game, manifest=digest(run / "manifest.json"),
                                          **record)) + "\n")
                log.flush()
                for key in ("signature", "side"):
                    value = record[key]
                    if value is not None and signatures.setdefault(key, value) != value:
                        raise RuntimeError(f"Different inputs or results in {run.name} ({key})")
                times[arm] = record["seconds"]
            trials.append(times)
    timings = {}
    for key in trials[0]["reference"]:
        pairs = [(t["reference"][key], t["selected"][key]) for t in trials]
        timings[key] = paired_times(pairs) if len(pairs) > 1 else dict(pairs=pairs)
    write_json(root / "timing.json", timings)
    lines = [f"# {args.panel} against R", "", f"Matched `{signatures['signature']}`.", ""]
    for key, timing in timings.items():
        if len(trials) == 1:
            lines.append(f"- {key} single comparison, R and selected seconds {timing['pairs'][0]}.")
        else:
            lines.append(f"- {key} selected / R {timing['median']:.4f}, 95% interval {timing['interval']}.")
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(*lines, sep="\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--panel", choices=("mixed", "held", "empty", "learn"), required=True)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--input", nargs=2, type=Path, metavar=ARMS)
    parser.add_argument("--warmup", nargs=2, type=Path, metavar=ARMS)
    args = parser.parse_args()
    if args.workers < 1 or args.pairs < 1:
        parser.error("Use positive workers and pairs")
    args.reference_root = args.reference_root.resolve(strict=True)
    if (subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.reference_root, text=True).strip() != REFERENCE
            or subprocess.call(["git", "diff", "--quiet", "HEAD"], cwd=args.reference_root)):
        parser.error("Use a clean R checkout at " + REFERENCE)

    def private(path):
        directory = path.resolve(strict=True)
        if not directory.is_relative_to(OUTPUT) or not directory.is_dir():
            parser.error("Expected a private input directory under " + str(OUTPUT))
        return directory

    if args.panel == "learn":
        if not (args.device and args.input and args.warmup):
            parser.error("Learn needs --device, --input and --warmup in reference, selected order")
        args.input = list(map(private, args.input))
        args.warmup = list(map(private, args.warmup))
        if len(set(args.input + args.warmup)) != 4:
            parser.error("Keep the four checkpoint trees separate")
    elif args.fixtures:
        args.fixtures = private(args.fixtures)
    else:
        parser.error("Fight panels need --fixtures")
    root = new_run(args.run_id)
    with patch.dict(os.environ, environment(root)), patch.object(tempfile, "tempdir", str(root)):
        compare(root, args)


if __name__ == "__main__":
    main()
