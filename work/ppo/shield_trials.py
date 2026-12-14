"""Paired shield trials. Run python -m work.ppo.shield_trials --help.

Only the trial controllers read observations. The observer follows committed
actions and contacts separately, including the last frame of a lost hull.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from src import const
from src.Objects.Ships.catalog import ABILITY_DEFINITIONS, SHIP_DEFINITIONS
from src.Objects.Ships.KzerZa.A2.KzerZaA2 import KzerZaA2
from src.training import event_ledger as events
from src.training.baseline import arena, deployment
from src.training.baseline.controller import BaselineController
from src.training.baseline.engine import BaselineContext
from src.training.contracts import OBSERVATION_SCHEMA_VERSION
from src.training.harm import HARM_VERSION
from src.training.model_registry import PilotRepository
from src.training.ppo import rollout
from work.ppo import utwig_trials as utwig


class OldYehat(BaselineContext):
    """Reproduce 07506607's paid-time and first-claim rules."""

    @property
    def yehat_protected(self):
        return self.me.damage_shield_active

    @property
    def shield_battery(self):
        return self.me.battery

    def reserve_yehat_shield(self):
        if self.plan.a2 and self.me.battery < self.spec.a1_cost + self.spec.a2_cost:
            self.a1(False)


class TwoTicks(BaselineContext):
    def fighter_due(self, obj, frames):
        return super().fighter_due(obj, min(2, frames))


def fighter_shot(ctx, obj, horizon):
    """First plausible firing tick in a short coasting projection.

    Readiness combines flight and reload. Use it as the earliest stationary
    shot. Without formation indices or future jitter, aim for the nearer
    flank and estimate the remaining off-station wait from the visible delay.
    A passing fighter follows the visible carrier instead.
    """
    delay = obj.unit_attack_seconds * const.FPS
    if not math.isfinite(delay):
        return math.inf
    fighter = ABILITY_DEFINITIONS["KzerZaA2"]
    speed = fighter.speed * const.SPEED_SCALE
    reach = ABILITY_DEFINITIONS["KzerZaA2Laser"].range
    wait = KzerZaA2.OFF_STATION_WAIT
    x, y = obj.forward, obj.right
    vx, vy = ctx.me.velocity_forward, ctx.me.velocity_right
    # A cooldown longer than the stationary approach remains binding.
    approach = max(0, (obj.distance - reach) / speed)
    flank = math.hypot(x, abs(y) - reach) / speed
    travel = approach if obj.heading_home else min(flank, approach + wait)
    ready = math.ceil(delay - 1e-5)
    if delay <= travel + 1e-5 and delay <= fighter.weapon_wait:
        ready = 1
    if not obj.heading_home and obj.distance <= reach and delay < flank:
        # Away from the flank the reported delay already includes waiting.
        # A ready fighter at wait=0 fires on its third in-range movement.
        ready = max(1, math.ceil(delay - wait - 1e-5))
        if delay < wait:
            wait = max(0, math.ceil(delay - 1e-5))
    if obj.expires:
        horizon = min(horizon, round(obj.remaining_seconds * const.FPS))
    for tick in range(1, horizon + 1):
        x, y = x - vx, y - vy
        if obj.heading_home:
            carrier = ctx.enemy
            if carrier is None:
                return math.inf
            dx = carrier.forward + tick * carrier.velocity_forward - x
            dy = carrier.right + tick * carrier.velocity_right - y
        else:
            dx, dy = -x, math.copysign(reach, y) - y
        distance = math.hypot(dx, dy)
        step = min(1, speed / distance) if distance else 0
        x, y = x + step * dx, y + step * dy
        if math.hypot(x, y) > reach + 1e-5:
            wait = KzerZaA2.OFF_STATION_WAIT
        elif tick >= ready:
            if obj.heading_home or distance <= speed + .5 or wait == 0:
                return tick
            wait -= 1
        if obj.heading_home and distance <= speed:
            break
    return math.inf


class Motion(BaselineContext):
    def fighter_due(self, obj, frames):
        horizon = min(2, int(frames))
        return fighter_shot(self, obj, horizon) <= horizon


YEHAT = {"control": OldYehat, "renew": BaselineContext, "two": TwoTicks, "motion": Motion}


def coded(ship, context):
    controller = BaselineController(ship)
    controller.context_type = context
    return controller


class Observer:
    def __init__(self, tracker, trace=None):
        self.tracker = tracker
        self.trace = trace
        self.counts = Counter()
        self.offset = 0
        self.expiring = False
        self.used = set()

    def watch_hits(self, ship):
        original = ship.take_damage

        def take_damage(damage, *, shieldable=True, non_lethal=False, source=None):
            if damage > 0 and ship.current_hp > 0 and shieldable and ship.damage_shield_is_active():
                self.used.add(ship._active_damage_shield)
                self.counts["blocked"] += damage
            return original(damage, shieldable=shieldable, non_lethal=non_lethal, source=source)

        ship.take_damage = take_damage

    def step(self, sim):
        ship = self.tracker.ship
        if not self.tracker.frames:
            self.watch_hits(ship)
        ledger = sim.training_event_ledger.events
        c = self.counts
        frame = ledger[self.offset:]
        if self.trace:
            self.trace.measure(ship, frame, c)
        for event in frame:
            if event.event_type == events.EVENT_CREW_CHANGED and event.magnitude < 0:
                if event.target is ship:
                    c["damage_" + (event.ability_name or type(event.obj).__name__)] -= event.magnitude
                    if self.expiring:
                        c["expiry_hits"] += 1
                elif (event.metadata.get("launched_crew_loss")
                      and event.ability_name == ship.name + "A1"
                      and events.damage_source_owner(event.obj) is ship):
                    c["interceptions"] += 1
            if event.target is not ship:
                continue
            if event.event_type == events.EVENT_ACTION_USED:
                c[event.action] += 1
            if event.event_type == events.EVENT_BATTERY_CHANGED:
                c["spent" if event.magnitude < 0 else "gained"] += abs(event.magnitude)
        self.offset = len(ledger)
        shield = ship._active_damage_shield
        self.expiring = shield is not None and shield.expiration_timer == 1
        c["unused"] = c["A2"] - len(self.used)
        watch = self.tracker.watch
        if watch.frames and watch.frames <= watch.pressure_until:
            c["credible_fire_frames"] += 1


def neural(match, directory, key):
    weights = rollout.load_pilot(str(directory / (key + ".npz")))
    return rollout.PilotController(weights, seed=rollout.battle_key(match), greedy=True)


def fly(job):
    match, seconds, key, directory, own = job
    if key == "control":
        enemy = coded(match.opponent, OldYehat if match.opponent == "Yehat" else utwig.OldUtwig)
    elif key == "coded":
        enemy = BaselineController(match.opponent)
    else:
        enemy = neural(match, directory, key)
    tracker = deployment.Deployment()
    if match.ship == "Utwig":
        pilot = (neural(match, directory, own) if match.variant in utwig.NEURAL
                 else coded(match.ship, utwig.RULES[match.variant]))
        pilot = utwig.Trace(pilot, match.variant)
        observer = Observer(tracker, pilot)
    else:
        pilot = coded(match.ship, YEHAT[match.variant])
        observer = Observer(tracker)
    result = deployment.measure(
        match, full=False, frames=seconds * const.FPS, controllers={1: pilot, 2: enemy},
        tracker=tracker, on_step=observer.step,
    )
    return result, observer.counts


def report(rows, base):
    results = [r for r, _ in rows]
    summary = asdict(deployment.summarise(results))
    del summary["legacy_harm"]
    comparison = deployment.compare(base, results)
    summary.update(
        dealt_delta=asdict(comparison.pooled),
        taken_delta=asdict(deployment.pooled_difference(base, results, value=lambda r: r.harm_taken)),
        early_delta=asdict(deployment.pooled_difference(base, results, value=lambda r: r.early_empty_loss)),
        cells=[asdict(cell) for cell in comparison.cells],
        decision=deployment.decide(base, results),
        totals=dict(sum((counts for _, counts in rows), Counter())),
        active_frames=sum(r.active_frames for r in results),
    )
    return summary


def freeze(directory, names):
    from src.training.ppo.trainer import flyable_pilot

    repo = PilotRepository(const.DEFAULT_PILOTS_PATH, const.MODELS_PATH)
    keys = {}
    for name in sorted(names):
        stored = repo.user_pilot(name)
        if not stored.exists:
            raise ValueError(f"No installed User-Trained pilot for {name}")
        weights = flyable_pilot(stored)
        key = weights.matchup_key(name)
        weights.save(directory / (key + ".npz"))
        keys[name] = key
    return keys


def make_match(args, seed, variant, mine, theirs):
    starts = None
    if args.energy is not None:
        def crew(cell):
            return 1 if cell == arena.STRONG else arena.WEAK_CREW_FRACTION

        fraction = args.energy / SHIP_DEFINITIONS[args.ship].start_energy
        starts = (arena.ChallengeStart(crew(mine), fraction), arena.ChallengeStart(crew(theirs), 1))
    return arena.ArenaMatch(args.ship, args.opponent, seed, variant, mine, theirs, challenge_starts=starts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ship", choices=("Yehat", "Utwig"), default="Yehat")
    parser.add_argument("--energy", type=int, help="Starting battery points, default normal")
    parser.add_argument("--opponent", default="KzerZa")
    parser.add_argument("--rosters", nargs="+", choices=("coded", "user", "control"), default=["coded", "user"])
    parser.add_argument("--variants", nargs="+", choices=(*YEHAT, "teacher", "gap", "late", "absorb", *utwig.NEURAL),
                        help="First setting is the statistical reference")
    parser.add_argument("--seconds", type=int, choices=(50, 100), default=50)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--seeds", type=int, required=True)
    parser.add_argument("--workers", type=int, default=arena.DEFAULT_WORKERS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.variants:
        args.variants = (["renew", "control", "two", "motion"] if args.ship == "Yehat"
                         else ["teacher", "control", "late", "gap", "absorb", "trained", "override"])
    rules = YEHAT if args.ship == "Yehat" else (*utwig.RULES, *utwig.NEURAL)
    if any(v not in rules for v in args.variants):
        parser.error("Use variants for the chosen ship.")
    if args.output.exists() or args.seeds < 2 or len(set(args.variants)) != len(args.variants):
        parser.error("Use a new file, distinct variants and at least two seeds per cell.")
    if "control" in args.rosters and args.opponent not in ("Yehat", "Utwig"):
        parser.error("The former controller is only available for Yehat and Utwig.")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    from src.training.ppo.trainer import game_fingerprint

    trial = Path(__file__).read_bytes() + Path(utwig.__file__).read_bytes()
    identity = dict(game=game_fingerprint(), trial=hashlib.sha256(trial).hexdigest(),
                    harm=HARM_VERSION, schema=OBSERVATION_SCHEMA_VERSION, delay=arena.DEFAULT_PERCEPTION_DELAY)
    data = dict(identity=identity, settings=vars(args), results={})
    with TemporaryDirectory() as temp:
        directory = Path(temp)
        names = {args.opponent} if "user" in args.rosters else set()
        if set(args.variants).intersection(utwig.NEURAL):
            names.add(args.ship)
        keys = freeze(directory, names)
        data["user_pilots"] = keys
        with ProcessPoolExecutor(args.workers, initializer=arena._worker_init,
                                 initargs=(arena.DEFAULT_PERCEPTION_DELAY, None, True)) as pool:
            for roster in args.rosters:
                key = keys[args.opponent] if roster == "user" else roster
                jobs = [
                    (make_match(args, seed, variant, mine, theirs), args.seconds, key, directory, keys.get(args.ship))
                    for seed in range(args.first, args.first + args.seeds)
                    for mine, theirs in arena.CELLS for variant in args.variants
                ]
                groups = {name: [] for name in args.variants}
                for result, counts in pool.map(fly, jobs):
                    groups[result.variant].append((result, counts))
                base = [r for r, _ in groups[args.variants[0]]]
                data["results"][roster] = {name: report(rows, base) for name, rows in groups.items()}
                for name, rows in data["results"][roster].items():
                    print(roster, name, round(rows["harm"], 3), rows["decision"], rows["totals"], flush=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(data, output, indent=2, default=str, allow_nan=False)


if __name__ == "__main__":
    main()
