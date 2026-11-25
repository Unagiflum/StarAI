"""Screen a list of pairings one after another. Launch as
python -m work.measurements.deployment_batch --out DIR --first-block K SHIP:OPPONENT ...

Each pairing gets the next seed block (``deployment_screen.block_seeds``).
A pairing whose report already exists in DIR is skipped, so a batch can be
rerun after an interruption. ``--names`` limits the challengers to those
named (the incumbent always flies). Pairings in one batch must be independent: a
batch never holds both a pairing and its reverse, because the reverse is
the reciprocal recheck of a promotion.
"""

import argparse
import json
from pathlib import Path
import traceback

from src.training.baseline import deployment_screen as screen
from src.training.windows_qos import request_current_process_below_normal_priority


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first-block", type=int, required=True)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--names", default=None, help="comma-separated challengers")
    args = parser.parse_args()
    request_current_process_below_normal_priority()
    # SHIP:OPPONENT screens; SHIP:OPPONENT:NAME only confirms NAME.
    jobs = [tuple(text.strip().split(":")) for text in args.pairs]
    pairs = [job[:2] for job in jobs]
    seen = set()
    for ship, opponent in pairs:
        if (opponent, ship) in seen:
            parser.error(f"{ship}:{opponent} and its reverse are in one batch")
        seen.add((ship, opponent))
    args.out.mkdir(parents=True, exist_ok=True)
    for index, job in enumerate(jobs):
        ship, opponent = job[:2]
        block = args.first_block + index
        suffix = f"_confirm_{job[2]}" if len(job) > 2 else ""
        if (args.out / f"{ship}_vs_{opponent}_b{block}{suffix}.json").exists():
            continue
        print(f"\n=== {ship} vs {opponent}, block {block} ===", flush=True)
        try:
            if len(job) > 2:
                report = screen.confirm_only(ship, opponent, block, job[2], args.out, args.workers)
                print(json.dumps({"pair": f"{ship}:{opponent}", "block": block, "confirm": job[2],
                                  "decision": report["confirmation"][job[2]]["decision"]}), flush=True)
                continue
            names = None
            if args.names:
                offered = screen.candidates(ship, opponent)
                names = [screen.INCUMBENT, *(name for name in args.names.split(",") if name in offered)]
            report = screen.screen(ship, opponent, block, args.out, args.workers, names)
            print(json.dumps({"pair": f"{ship}:{opponent}", "block": block,
                              "result": report["result"], "selected": report["selected"]}), flush=True)
        except Exception:
            print(f"FAILED {ship}:{opponent}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    main()
