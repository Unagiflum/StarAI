"""Audit a Stage 15 panel and list ordered matchups to repeat on fresh seeds."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import math
from pathlib import Path

from src.Objects.Ships.catalog import SHIP_DEFINITIONS
from src.training.baseline import arena, deployment
from src.training.contracts import OBSERVATION_SCHEMA_VERSION
from src.training.harm import HARM_VERSION

CELLS = deployment.CELL_ORDER
IDENTITY = ("game", "seconds", "profile", "delay", "schema", "harm_version", "first", "seeds")


@dataclass
class Pair:
    control: dict
    joint: dict

    def losses(self):
        for cell in CELLS:
            field = cell + "_dealt"
            old, new = float(self.control[field]), float(self.joint[field])
            if (float(self.joint[cell + "_high"]) < 0
                    and old - new > arena.CLEAR_LEAD_FRACTION * max(old, new)):
                yield cell

    def flags(self):
        row = self.joint
        if float(row["dealt_low"]) > 0:
            yield "gain"
        if float(row["dealt_high"]) < 0:
            yield "loss"
        if float(row["early_low"]) > 0:
            yield "early"
        yield from self.losses()

    def check(self):
        for row in (self.control, self.joint):
            if (int(row["n"]) != 4 * int(row["seeds"]) or int(row["seeds"]) < 2
                    or int(row["schema"]) != OBSERVATION_SCHEMA_VERSION
                    or int(row["harm_version"]) != HARM_VERSION or row["reference"] != "control"):
                raise ValueError("Incompatible starts, schema, score or reference")
            if not (0 <= float(row["pressure_s"]) <= float(row["active_s"]) <= int(row["n"]) * int(row["seconds"])
                    and int(row["early"]) + int(row["empty_survived"]) <= int(row["empty"]) <= int(row["n"])
                    and int(row["empty_survived"]) <= int(row["survived"]) <= int(row["n"])):
                raise ValueError("Inconsistent exposure or deployment counts")
            mean = sum(float(row[c + "_dealt"]) for c in CELLS) / len(CELLS)
            if not math.isclose(mean, float(row["dealt"]), abs_tol=2e-8):
                raise ValueError("Inconsistent cell weights")
            for field in ("dealt", "taken", "early", *CELLS):
                value = field + "_dealt" if field in CELLS else field
                delta = float(row[value]) - float(self.control[value])
                if field == "early":
                    delta /= int(row["n"])
                if field not in CELLS and not math.isclose(delta, float(row[field + "_mean"]), abs_tol=2e-8):
                    raise ValueError(f"Inconsistent paired difference for {field}")
                low, high = float(row[field + "_low"]), float(row[field + "_high"])
                if low > high or not math.isclose(delta, (low + high) / 2, abs_tol=2e-8):
                    raise ValueError(f"Inconsistent paired bounds for {field}")
        if self.joint["gate"] == "promote" and set(self.flags()) != {"gain"}:
            raise ValueError("Inconsistent promotion gate")


def read_pairs(path, *, full=False, panel=None):
    groups = defaultdict(dict)
    panels, pilots, sources = set(), defaultdict(set), defaultdict(set)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("panel") != panel:
                continue
            ship, enemy, roster, rule = (row[k] for k in ("ship", "opponent", "roster", "rule"))
            panels.add(tuple(row[k] for k in IDENTITY))
            pilots[enemy, roster].add(row["pilot"])
            sources[roster, rule].add(row["trial"])
            group = groups[ship, enemy, roster]
            if rule in group:
                raise ValueError(f"Duplicate row for {ship}/{enemy} {roster} {rule}")
            group[rule] = row
    if not panels:
        raise ValueError("No matching comparisons. Select a single --panel from a combined file.")
    if len(panels) != 1 or any(len(keys) != 1 for keys in (*pilots.values(), *sources.values())):
        raise ValueError("Mixed settings, pilots or trial sources")
    if full:
        expected = {(s, o, r) for s in SHIP_DEFINITIONS for o in SHIP_DEFINITIONS for r in ("coded", "user")}
        if set(groups) != expected:
            raise ValueError("Incomplete fleet screen")
    pairs = {}
    for key, rows in groups.items():
        if set(rows) != {"control", "joint"}:
            raise ValueError(f"Missing comparison for {key}")
        pairs[key] = Pair(**rows)
        pairs[key].check()
    return pairs


def repeat(pairs):
    """Screening priorities only. Confirmation still requires deployment.decide."""
    deltas = defaultdict(list)
    selected = set()
    for (ship, enemy, roster), pair in pairs.items():
        if roster in ("coded", "user"):
            deltas[ship, enemy].append(float(pair.joint["dealt_mean"]))
        if any(pair.flags()):
            selected.add((ship, enemy))
    # Include large effects in the same direction across both fixed rosters,
    # even when the two-seed screen could not resolve them individually.
    for key, changes in deltas.items():
        if len(changes) == 2 and (min(changes) >= .2 or max(changes) <= -.2):
            selected.add(key)
    return sorted(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--panel", dest="label", help="Select one named panel from a combined file")
    parser.add_argument("--full", action="store_true", help="Require both fixed 25 by 25 rosters")
    parser.add_argument("--repeat", action="store_true", help="Print just the --pairs arguments")
    args = parser.parse_args()
    pairs = read_pairs(args.panel, full=args.full, panel=args.label)
    if args.repeat:
        print(" ".join(f"{s}/{o}" for s, o in repeat(pairs)))
        return
    for roster in sorted({k[2] for k in pairs}):
        group = [p for k, p in pairs.items() if k[2] == roster]
        print(roster, len(group), Counter(f for p in group for f in p.flags()))
        for rule in ("control", "joint"):
            totals = Counter()
            for pair in group:
                row = getattr(pair, rule)
                totals.update({k: float(row[k]) for k in (
                    "dealt", "taken", "survived", "early", "active_s", "decisions",
                    "decision_ns", "frames", "elapsed_ns")})
            print(rule, f"dealt {totals['dealt']/len(group):.5f}, taken {totals['taken']/len(group):.5f},",
                  f"survived {totals['survived']:.0f}, early {totals['early']:.0f},",
                  f"{totals['active_s']:.1f} active s, {totals['decision_ns']/totals['decisions']/1000:.1f} us,",
                  f"{totals['frames']*1e9/totals['elapsed_ns']:.1f} frames/s per worker")
    for key, pair in pairs.items():
        if flags := list(pair.flags()):
            row = pair.joint
            print(*key, row["dealt_mean"], row["dealt_low"], row["dealt_high"], *flags, row["gate"])


if __name__ == "__main__":
    main()
