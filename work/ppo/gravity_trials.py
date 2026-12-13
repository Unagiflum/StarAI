"""Read-only paired gravity trials. Run python -m work.ppo.gravity_trials --help."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import cache
import json
import math
import os
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
import time

import src.const as const
from src.training import event_ledger as events
from src.training.baseline import arena, deployment
from src.training.baseline.behaviours import FIRE_LAUNCH, WeaponUse, ship_behaviour
from src.training.baseline.controller import BaselineController
from src.training.baseline.observation_view import bearing_of, wrap_degrees
from src.training.contracts import OBSERVATION_SCHEMA_VERSION
from src.training.harm import HARM_DAMAGE_ENEMY, HARM_KILL_ENEMY, HARM_VERSION
from src.training.model_registry import PilotRepository
from src.training.ppo import rollout
from work.ppo import challenge, gravity


# Exercise full-reserve openings too. None of the usual challenge profiles
# gives either side a full battery. Keep challenge geometry and roster order.
PROFILES = {
    **challenge.PROFILES,
    "full": (challenge.Start(1, 1), challenge.Start(1, 1), 5, 5),
    "finish": (challenge.Start(1, 1), challenge.Start(.25, 1), 5, 5),
}


def rotating_match(ship, opponent, seed, profile):
    mine, theirs, delay, other_delay = PROFILES[profile]
    base = challenge.challenge_match(ship, opponent, seed, "partial")
    return replace(base, challenge_starts=(mine, theirs), ship_perception_delay=delay,
                   opponent_perception_delay=other_delay)


@cache
def reference_entry(ship, *, crossing=False):
    """Keep the original Mycon crossing and VUX limpet trials reproducible."""
    if ship == "Vux":
        # The defensive sweep used the same VUX steering across all opponents.
        return replace(ship_behaviour(ship), opponents={})
    if ship == "Mycon":
        entry = ship_behaviour(ship)
        versus = dict(entry.opponents)
        specials = ("mycon_save_regenerate_out_of_reach_below_12",)
        if crossing:
            specials = ("mycon_crossing", *specials)
        versus["Yehat"] = dict(versus["Yehat"], specials=specials)
        return replace(entry, opponents=versus)
    return None


@cache
def launch_entry(ship, opponent):
    """Expose hulls the usual coded opponent declines to send units after."""
    entry = replace(ship_behaviour(ship, opponent), opponents={})
    if ship == "KzerZa":
        return replace(entry, specials=("kzer_za_fighters_always",))
    if ship == "Vux":
        return replace(entry, weapons=(entry.weapon_use(1), WeaponUse(FIRE_LAUNCH)))
    raise ValueError("The launch roster is for KzerZa and Vux only.")


class Probe(BaselineController):
    """Use the normal decision sequence and expose its observations for measurement."""

    def __init__(self, ship, policy, opponent):
        super().__init__(ship, entry=reference_entry(ship, crossing=policy in ("pair", "pair_pass")))
        self.trial = gravity.Trial(policy, opponent)
        self.standard = self._strategy
        self._strategy = self.strategy
        self.decision_ns = self.decisions = 0
        self.context = None

    def strategy(self, ctx):
        self.trial.steer(ctx)
        self.standard(ctx)
        self.context = ctx

    def decide(self, observation):
        self.context = None
        start = time.perf_counter_ns()
        action = super().decide(observation)
        self.decision_ns += time.perf_counter_ns() - start
        self.decisions += 1
        return action


class Metrics:
    """Observer only. The pilot never sees the ledger or the outcome of a pass."""

    def __init__(self, probe, tracker):
        self.probe, self.tracker = probe, tracker
        self.counts = Counter()
        self.exits = []
        self.start = {}
        self.inside = self.hit = self.close = False
        self.seeking_until = self.offset = self.attempts = 0
        self.approach = self.clear = self.last_hit = self.drain = None
        self.after_pass = self.after_clear = None
        self.fighter_gaps, self.shot_delays = [], []

    def observe(self, ctx, frame, harm):
        p, e = ctx.planet, ctx.enemy
        if not self.start:
            self.start = dict(planet=p.distance, offset=abs(wrap_degrees(p.bearing - e.bearing)),
                              distance=e.distance, limpets=ctx.me.limpets)
        n = self.counts
        if ctx.seeking_planet:
            if frame > self.seeking_until:
                n["attempts"] += 1
            self.seeking_until = frame + 6 * const.FPS
        if p.distance <= gravity.WELL:
            self.inside = True
        elif self.inside:
            if not self.hit:
                deliberate = frame <= self.seeking_until
                self.exits.append(dict(frame=frame, speed=ctx.me.speed, deliberate=deliberate,
                                       direction=wrap_degrees(bearing_of(ctx.me.velocity_forward,
                                                                         ctx.me.velocity_right) - e.bearing)))
                if deliberate and self.after_pass is None:
                    self.after_pass = harm
            self.seeking_until = 0
            self.inside = self.hit = False
        close = e.distance <= ctx.enemy_reach() + ctx.spec.shot_reach
        n["close_encounters"] += close and not self.close
        self.close = close
        n["close_frames"] += close
        useful = not close and ctx.in_range(1)
        n["range_frames"] += useful
        n["ready_frames"] += useful and ctx.me.a1_ready and ctx.me.battery >= ctx.spec.a1_cost
        n["overrun_frames"] += ctx.weapon(1).speed > 0 and ctx.me.velocity_forward >= ctx.weapon(1).speed
        if self.after_pass is not None:
            n["pass_range_frames"] += useful

        seen = gravity.units(ctx)
        n["max_units"] = max(n["max_units"], len(seen))
        n["unit_frames"] += bool(seen)
        n["multiple_frames"] += len(seen) > 1
        n["returning_frames"] += any(u.heading_home for u in ctx.view.objects("enemy_non_a1"))
        near = min((u.distance for u in seen), default=math.inf)
        if near < 1000 and self.approach is None:
            self.approach = frame
        if self.approach is not None and self.clear is None and near > 1250:
            self.clear = frame - self.approach
            self.after_clear = harm
        if self.approach is not None:
            n["below_primary"] += ctx.me.battery < ctx.spec.a1_cost
            n["below_secondary"] += ctx.me.battery < ctx.spec.a2_cost
        n["thrust_retained"] = ctx.spec.max_thrust / gravity.ship_spec(ctx.ship_name, ctx.form).max_thrust
        n["turn_wait"] = ctx.spec.turn_wait

    def step(self, simulation):
        d = self.tracker
        if not d.frames:
            self.offset = len(simulation.training_event_ledger.events)
            return
        n = self.counts
        gain = sum(effect.amount for effect in d.watch.effects
                   if effect.component in (HARM_DAMAGE_ENEMY, HARM_KILL_ENEMY))
        total = d.harm.totals[HARM_DAMAGE_ENEMY] + d.harm.totals[HARM_KILL_ENEMY]
        ctx = self.probe.context
        self.probe.context = None
        if ctx:
            self.observe(ctx, d.frames, total - gain)
        ledger = simulation.training_event_ledger.events
        for i in range(self.offset, len(ledger)):
            event = ledger[i]
            if event.target is not d.ship:
                continue
            if event.event_type == events.EVENT_CREW_CHANGED and event.magnitude < 0:
                if type(event.obj).__name__ == "Planet":
                    n["planet_hits"] += 1
                    self.hit = True
                if (event.ability_name == "KzerZaA2Laser"
                        and deployment.root_owner(event.obj) is not d.ship):
                    n["fighter_hits"] += 1
                    n["fighter_crew"] -= event.magnitude
                    if self.last_hit is not None:
                        self.fighter_gaps.append(d.frames - self.last_hit)
                    self.last_hit = d.frames
            if event.event_type == events.EVENT_DEBUFF_APPLIED:
                debuff = event.metadata["debuff_type"]
                if debuff == events.DEBUFF_LIMPET:
                    n["attachments"] += 1
                if debuff == events.DEBUFF_DOGI_DRAIN:
                    n["contacts"] += 1
                    self.drain = d.frames if self.drain is None else self.drain
                    # A DOGI changes energy immediately before its debuff.
                    prev = ledger[i - 1]
                    if (prev.target is d.ship and prev.event_type == events.EVENT_BATTERY_CHANGED
                            and prev.frame_id == event.frame_id and prev.magnitude < 0):
                        n["drained"] -= prev.magnitude
            if (event.event_type == events.EVENT_ACTION_USED and ctx
                    and ctx.enemy_name == "KzerZa" and gravity.units(ctx)):
                if ctx.ship_name == "Earthling" and event.action == "A2":
                    n["point_defense_uses"] += 1
                if (event.action == "A2" and ctx.ship_name in ("Earthling", "Yehat", "Utwig")
                        or event.action == "A1" and "evade" in ctx.memory.sides):
                    n["defense_energy"] += ctx.spec.a1_cost if event.action == "A1" else ctx.spec.a2_cost
        self.offset = len(ledger)
        attack = d.attempts > self.attempts or gain > 0
        self.attempts = d.attempts
        n["productive_frames"] += gain > 0
        if self.after_pass is not None:
            n["pass_productive"] += gain > 0
            n["pass_harm"] = total - self.after_pass
        if self.after_clear is not None:
            n["reengaged"] |= int(attack)
            n["clear_harm"] = total - self.after_clear
        if self.drain is not None and attack and self.drain < d.frames:
            self.shot_delays.append(d.frames - self.drain)
            self.drain = None

    def report(self):
        return dict(start=self.start, counts=dict(self.counts), exits=self.exits, clear_frames=self.clear,
                    fighter_gaps=self.fighter_gaps, shot_delays=self.shot_delays,
                    decisions=self.probe.decisions, decision_ns=self.probe.decision_ns,
                    routes=[dict(side=r.side, speed=r.speed, exit=r.exit_frame, blocked=r.blocked,
                                 contact=r.contact if math.isfinite(r.contact) else None,
                                 open_contact=r.open_contact if math.isfinite(r.open_contact) else None)
                            for r in self.probe.trial.chosen])


def fly(job):
    match, policy, frames, directory, roster, keys, profile = job
    flown = []

    def opponent(name):
        flown.append(name)
        key = keys[name]
        if key == "launch":
            return BaselineController(name, entry=launch_entry(name, match.ship))
        if key == "coded":
            return BaselineController(name, entry=reference_entry(name))
        weights = rollout.load_pilot(str(directory / (key + ".npz")))
        return rollout.PilotController(weights, seed=rollout.battle_key(match), greedy=True)

    probe = Probe(match.ship, policy, match.opponent)
    tracker = deployment.Deployment()
    metrics = Metrics(probe, tracker)
    result = deployment.measure(match, full=False, frames=frames, controllers={1: probe},
                                opponent_factory=opponent, tracker=tracker, on_step=metrics.step)
    row = asdict(result)
    del row["legacy_harm"], row["legacy_score"]
    return dict(policy=policy, profile=profile, roster=roster, opponents=flown,
                result=row, **metrics.report())


def summarize(rows):
    """Paired deployment statistics, keeping each matchup and roster fixed."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        result = deployment.DeploymentResult(**row["result"], legacy_harm=math.nan, legacy_score=math.nan)
        key = result.ship, result.opponent, row["roster"], row["profile"]
        groups[key][row["policy"]].append((result, row))
    reports = []
    for (ship, opponent, roster, profile), policies in groups.items():
        base = [result for result, _ in policies["control"]]
        for policy, flights in policies.items():
            results, samples = zip(*flights)
            comparison = deployment.compare(base, results)
            stats = asdict(deployment.summarise(results))
            del stats["legacy_harm"]
            if profile:
                # The placeholder SS on custom starts has no strength meaning.
                for key in ("cell_harm", "cell_pressure", "cell_seconds"):
                    del stats[key]
            exits = [e for s in samples for e in s["exits"] if e["deliberate"]]
            counts = Counter()
            for s in samples:
                counts.update(s["counts"])
            decision = "diagnostic"
            if not profile and results[0].frame_limit == deployment.CONFIRMATION_FRAMES:
                decision = deployment.decide(base, results)
                if decision == "promote" and ship == opponent:
                    decision = "review"  # A mirror also needs a fixed proposed opponent.
            reports.append(dict(
                ship=ship, opponent=opponent, roster=roster, profile=profile, policy=policy,
                stats=stats, comparison=asdict(comparison),
                early_change=asdict(deployment.pooled_difference(base, results, value=lambda r: r.early_empty_loss)),
                decision=decision,
                means={k: v / len(samples) for k, v in counts.items()},
                exits=len(exits), mean_exit_speed=fmean(e["speed"] for e in exits) if exits else None,
                decision_us=sum(s["decision_ns"] for s in samples) / max(1, sum(s["decisions"] for s in samples)) / 1000,
            ))
    return reports


def rotating_gains(rows):
    """Group profiles and rosters sharing the opening geometry before pairing."""
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        r = row["result"]
        key = r["seed"], row["roster"], row["profile"]
        groups[r["ship"], r["opponent"]][row["policy"]][key] = r["deployment_harm"]
    gains = []
    for (ship, opponent), policies in groups.items():
        base = policies["control"]
        for policy, values in policies.items():
            if values.keys() != base.keys():
                raise ValueError("Unmatched challenge profiles.")
            by_seed = defaultdict(list)
            for key in base:
                by_seed[key[0]].append((base[key], values[key]))
            means = [tuple(map(fmean, zip(*pairs))) for pairs in by_seed.values()]
            gains.append(dict(ship=ship, opponent=opponent, policy=policy,
                              output=asdict(arena.paired_difference(*zip(*means)))))
    return gains


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ships", nargs="+", choices=challenge.SHIPS, default=gravity.OFFENSE)
    parser.add_argument("--opponents", nargs="+", choices=challenge.SHIPS, default=["Yehat"])
    parser.add_argument("--policies", nargs="+", default=["control", "off", "opening", "opportunity"],
                        choices=("control", "off", "opening", "opportunity", "pair", "pair_pass", "no_pd",
                                 *gravity.ESCAPES),
                        help="pair uses the Mycon crossing, pair_pass also plans opportunistic passes")
    parser.add_argument("--rosters", nargs="+", choices=("coded", "user", "launch"), default=["coded"],
                        help="launch encourages coded KzerZa or Vux to deploy units against counters")
    parser.add_argument("--profiles", nargs="+", choices=PROFILES,
                        help="Rotate successors on challenge starts instead of the four standard cells")
    parser.add_argument("--seeds", type=int, required=True, nargs=2, metavar=("FIRST", "COUNT"))
    parser.add_argument("--seconds", type=int, choices=(50, 100), default=50)
    parser.add_argument("--workers", type=int, default=arena.DEFAULT_WORKERS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    first, count = args.seeds
    if count < 2 or args.output.exists() or "control" not in args.policies:
        parser.error("Include the control, at least two seeds and a new output path.")
    for names in (args.ships, args.opponents, args.policies, args.rosters, args.profiles or ()):
        if len(set(names)) != len(names):
            parser.error("Repeated starts are not independent. Supply distinct names.")
    if set(args.policies) & {"pair", "pair_pass"} and (args.ships != ["Mycon"] or args.opponents != ["Yehat"]):
        parser.error("The crossing trial applies only to Mycon against Yehat.")
    if "launch" in args.rosters and (args.profiles or set(args.opponents) - {"KzerZa", "Vux"}):
        parser.error("Use the launch roster with fixed KzerZa or Vux only.")
    if "no_pd" in args.policies and (args.ships != ["Earthling"] or args.opponents != ["KzerZa"]):
        parser.error("The point defence check applies only to Earthling against KzerZa.")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    started = time.monotonic()
    seeds = range(first, first + count)
    if args.profiles:
        starts = [(rotating_match(s, o, seed, p), p)
                  for s in args.ships for o in args.opponents for seed in seeds for p in args.profiles]
    else:
        starts = [(m, None) for m in arena.build_matches(args.ships, args.opponents, seeds)]
    with TemporaryDirectory() as directory:
        root = Path(directory)
        repo = PilotRepository(const.DEFAULT_PILOTS_PATH, const.MODELS_PATH)
        sources = [s for s in args.rosters if s != "launch"]
        keys = challenge.freeze(root, repo, args.ships[0], "coded", "coded", sources)
        if "launch" in args.rosters:
            keys["launch"] = dict.fromkeys(args.opponents, "launch")
        jobs = [(m, policy, args.seconds * const.FPS, root, roster, keys[roster], profile)
                for m, profile in starts for roster in args.rosters for policy in args.policies]
        print(f"{len(jobs)} flights", flush=True)
        with ProcessPoolExecutor(args.workers, initializer=arena._worker_init,
                                 initargs=(arena.DEFAULT_PERCEPTION_DELAY, None, True)) as pool:
            rows = list(pool.map(fly, jobs))
    elapsed = time.monotonic() - started
    reports = summarize(rows)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(dict(harm_version=HARM_VERSION, observation_schema=OBSERVATION_SCHEMA_VERSION,
                       pilots=keys, seconds=args.seconds, elapsed=elapsed, rows=rows, reports=reports,
                       workers=args.workers, default_delay=arena.DEFAULT_PERCEPTION_DELAY,
                       rotating=rotating_gains(rows) if args.profiles else [],
                       profiles={p: [asdict(a), asdict(b), da, db] for p, (a, b, da, db)
                                 in PROFILES.items() if args.profiles and p in args.profiles}),
                  file, allow_nan=False)
    print(f"{len(rows)} flights, {sum(r['result']['frames'] for r in rows)} frames, {elapsed:.1f}s")


if __name__ == "__main__":
    main()
