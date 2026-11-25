"""Fleet-deployment measurement for every ship and opponent (D12).

A ship's score is the lasting harm one starting ship deals before it is
destroyed for good. Natural Pkunk rebirths, on either side, are the same
ship. Harm uses the Phase 5 formulas (``src/training/harm.py``). A survivor
keeps its condition when the next opponent enters with its side's starting
condition. Pace is each deployment's longest stretch of active frames
without a credible attack.

Credible attack, by weapon kind (``attack_kind``). A frame is under
pressure when any of these holds for the evaluated ship's original hull:

- **harm**: the step credited it with damage or kill harm, which covers
  every weapon that connects, including lasers, area weapons, the Syreen
  song, limpets, ramming and satellite damage;
- **defended**: a hit from it reached the opponent and a shield or the
  Arilou teleport took it to nothing (``take_damage`` returned 0);
- **aimed**: a damaging, non-homing projectile is on course to touch the
  opponent's hull or a live Chmmr satellite within ``PRESSURE_LOOKAHEAD``
  frames of its remaining flight, by wrapped relative motion;
- **homing**: a homing launch (or a Vux limpet) can reach the opponent's
  hull or a live satellite within the lookahead at its speed, so a launch
  out of reach earns nothing;
- **boarding**: an Orz marine is aboard the opponent, or outbound and on
  course to touch it;
- **fighter**: a Kzer-Za fighter is attacking and within its laser range of
  the opponent;
- **ramming**: the Androsynth blazer is on course to touch the opponent or a
  live satellite.

Lasers and area weapons strike in the frame they fire, so only the harm and
defended tests apply to them. Effects that cause no Phase 5 harm (Chenjesu
Dogi battery drain, Melnorme confusion, the Chmmr tractor) are not attacks.

The quiet clock pauses while either side is out of play: dead, awaiting a
rebirth, entering, or the forced wait for the next opponent.

Decisions, by cell (``compare``, ``decide``):

- each starting cell is compared separately; the pooled mean weighs the
  four cells equally whatever their seed counts;
- in a cell where both settings deal near-zero harm (``NEAR_ZERO_HARM``),
  pressure frames per deployment decide it, so dying fast cannot beat a
  ship that survives and attacks;
- cells whose deployments are short fly more seeds (``seeds_for_cell``),
  stopped at the deployment's end.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
import statistics
from types import SimpleNamespace
from typing import Iterable, Mapping, Sequence

import src.const as const
from src.Battle.collision_geometry import distance_from_segment_to_point, radius
from src.toroidal import wrapped_distance
from src.training.baseline import arena
from src.training.harm import HARM_DAMAGE_ENEMY, HARM_KILL_ENEMY, HarmTracker

PRESSURE_LOOKAHEAD = const.FPS / 2
PACE_LIMIT = 10 * const.FPS
PACE_QUANTILE = 0.9
# Harm per deployment below which a cell counts as near zero for both
# settings; there, pressure frames per deployment decide the cell. About 8%
# of a full kill of the cheapest ship.
NEAR_ZERO_HARM = 0.05
# Cells whose opponent starts strong.
HARD_CELLS = ("SS", "WS")
CELL_ORDER = tuple(arena.CELL_CODES.values())
# Short-deployment cells fly up to this many times the base seeds.
MAX_SEED_FACTOR = 8

AIMED = "aimed"
HOMING = "homing"
BOARDING = "boarding"
FIGHTER = "fighter"
RAMMING = "ramming"
ATTACK_OBJECT_TYPES = ("projectile", "special_object")


def root_owner(obj):
    owner = None
    parent = getattr(obj, "parent", None)
    seen = set()
    while parent is not None and id(parent) not in seen:
        seen.add(id(parent))
        owner = parent
        parent = getattr(parent, "parent", None)
    return owner


def attack_kind(obj) -> str | None:
    """How an object of the evaluated ship can put pressure on the opponent
    before it connects, or None if only its harm or a defence counts."""

    name = getattr(obj, "name", None)
    if name == "OrzA3":
        return BOARDING
    if name == "KzerZaA2":
        return FIGHTER
    if name == "VuxA2":
        return HOMING
    if getattr(obj, "type", None) not in ATTACK_OBJECT_TYPES:
        return None
    damage = getattr(obj, "current_damage", 0) or 0
    if not isinstance(damage, (int, float)) or damage <= 0:
        return None
    return HOMING if getattr(obj, "tracking", False) else AIMED


def _closes(position, velocity, reach_radius, target, frames) -> bool:
    if frames <= 0:
        return False
    x, y = position
    vx, vy = velocity
    tx, ty = getattr(target, "velocity", (0.0, 0.0))
    end = (x + (vx - tx) * frames, y + (vy - ty) * frames)
    separation = distance_from_segment_to_point(position, end, target.position)
    return separation <= reach_radius + radius(target)


def on_intercept(shot, target) -> bool:
    """Could these moving collision circles touch within the remaining flight?"""

    frames = min(PRESSURE_LOOKAHEAD, max(0.0, shot.expiration_timer))
    return _closes(shot.position, shot.velocity, radius(shot), target, frames)


def within_reach(shot, target) -> bool:
    """Could a homing shot reach the target within the lookahead?"""

    frames = min(PRESSURE_LOOKAHEAD, max(0.0, getattr(shot, "expiration_timer", math.inf)))
    speed = max(math.hypot(*shot.velocity), float(getattr(shot, "speed", 0.0) or 0.0))
    gap = wrapped_distance(shot.position, target.position) - radius(shot) - radius(target)
    return gap <= speed * frames


def live_satellites(world, enemy):
    return [
        obj for obj in world.objects
        if getattr(obj, "name", None) == "ChmmrSatellite"
        and getattr(obj, "parent", None) is enemy
        and getattr(obj, "current_hp", 0) > 0
    ]


def threatens(world, ship, enemy) -> bool:
    """Whether the ship has an attack under way that could force a response."""

    targets = [enemy]
    if getattr(enemy, "name", None) == "Chmmr":
        targets.extend(live_satellites(world, enemy))
    if getattr(ship, "is_blazer", False):
        if any(_closes(ship.position, ship.velocity, radius(ship), t, PRESSURE_LOOKAHEAD) for t in targets):
            return True
    for obj in world.objects:
        if obj is ship or not getattr(obj, "currently_alive", False):
            continue
        kind = attack_kind(obj)
        if kind is None or root_owner(obj) is not ship:
            continue
        if kind == BOARDING:
            if obj.is_boarded:
                if obj.boarded_ship is enemy:
                    return True
            elif not obj.is_returning and on_intercept(obj, enemy):
                return True
        elif kind == FIGHTER:
            if obj.mode != obj.RETURNING and (
                wrapped_distance(obj.position, enemy.position) <= obj.laser_range + radius(enemy)
            ):
                return True
        elif kind == HOMING:
            if any(within_reach(obj, t) for t in targets):
                return True
        elif any(on_intercept(obj, t) for t in targets):
            return True
    return False


@dataclass
class Pace:
    active: int = 0
    pressure: int = 0
    quiet: int = 0
    longest: int = 0

    def step(self, can_fight, under_pressure):
        if can_fight:
            self.active += 1
            if under_pressure:
                self.pressure += 1
                self.quiet = 0
            else:
                self.quiet += 1
                self.longest = max(self.longest, self.quiet)


def _in_play(simulation, ship, player) -> bool:
    if not getattr(ship, "currently_alive", False):
        return False
    absent = getattr(simulation, "training_ship_absent", None)
    if absent is not None and absent(player):
        return False
    return getattr(simulation, "entry", None) is None


class Deployment:
    """Follow the initial player-1 ship, through its rebirths, until an
    ordinary replacement takes its place. Pass ``on_step`` to
    ``arena.run_match``."""

    def __init__(self):
        self.harm = HarmTracker()
        self.pace = Pace()
        self.ship = None
        self.before = None
        self.event_offset = 0
        self.can_fight = False
        self.threat = False
        self.defended = False
        self.lost = False
        self.frames = 0
        self.kills = 0
        self.lingering = 0
        self._start_rebirths = 0
        self._guarded = {}

    @property
    def rebirths(self) -> int:
        return int(getattr(self.ship, "rebirth_count", 0) or 0) - self._start_rebirths

    def _from_ship(self, source) -> bool:
        return source is not None and (source is self.ship or root_owner(source) is self.ship)

    def _guard(self, enemy):
        """Note hits from the ship that a defence took to nothing."""

        if id(enemy) in self._guarded or not hasattr(enemy, "take_damage"):
            return
        self._guarded[id(enemy)] = enemy
        original = enemy.take_damage
        observer = self

        # The battle passes ``source`` only to a handler that names it
        # (collision_responses._take_damage), so the signature is spelled out.
        def take_damage(damage, *, shieldable=True, non_lethal=False, source=None):
            alive = enemy.current_hp > 0
            applied = original(damage, shieldable=shieldable, non_lethal=non_lethal, source=source)
            if alive and damage > 0 and applied <= 0 and observer._from_ship(source):
                observer.defended = True
            return applied

        enemy.take_damage = take_damage

    def on_step(self, simulation):
        if self.lost:
            return
        ledger = simulation.training_event_ledger
        if self.before is not None:
            events = ledger.events[self.event_offset:]
            effects = self.harm.contributions(self.before, SimpleNamespace(events=events))
            dealt = any(effect.component in (HARM_DAMAGE_ENEMY, HARM_KILL_ENEMY) for effect in effects)
            self.pace.step(self.can_fight, self.threat or self.defended or dealt)
            self.frames += 1
            if 2 in simulation.training_episode_deaths and 1 in simulation.training_episode_kills:
                self.kills += 1
            if simulation.player1 is not self.ship:
                self.lost = True
                self.lingering = sum(
                    1 for obj in simulation.world.objects
                    if obj is self.ship or root_owner(obj) is self.ship
                )
                return

        ship, enemy = simulation.player1, simulation.player2
        if self.ship is None:
            self.ship = ship
            self._start_rebirths = int(getattr(ship, "rebirth_count", 0) or 0)
        self._guard(enemy)
        self.defended = False
        self.event_offset = len(ledger.events)
        self.before = SimpleNamespace(
            self_ship=ship, enemy_ship=enemy,
            self_crew=ship.current_hp, enemy_crew=enemy.current_hp,
            self_limpets=ship.limpets_attached, enemy_limpets=enemy.limpets_attached,
        )
        self.can_fight = _in_play(simulation, ship, 1) and _in_play(simulation, enemy, 2)
        self.threat = self.can_fight and threatens(simulation.world, ship, enemy)


@dataclass(frozen=True)
class DeploymentResult:
    ship: str
    opponent: str
    variant: str
    seed: int
    cell: str
    legacy_harm: float
    legacy_score: float
    deployment_harm: float
    deployment_kills: int
    frames: int
    active_frames: int
    pressure_frames: int
    longest_gap: int
    survived_cap: bool
    # False for a fight stopped at the deployment's end: its respawn score
    # (legacy_*) is then NaN.
    full_fight: bool = True
    rebirths: int = 0
    # Objects of the lost hull still in the world when it was replaced;
    # their later harm would go unscored.
    lingering: int = 0


def measure(match, full=True):
    """Fly one fight with rebirth on; with ``full`` False, stop when the
    deployment ends."""

    deployment = Deployment()
    stop = None if full else (lambda: deployment.lost)
    legacy = arena.run_match(match, on_step=deployment.on_step, rebirth=True, stop=stop)
    totals = deployment.harm.totals
    full_fight = full or not deployment.lost
    return DeploymentResult(
        ship=match.ship, opponent=match.opponent, variant=match.variant,
        seed=match.seed, cell=legacy.cell,
        legacy_harm=legacy.harm_dealt if full_fight else math.nan,
        legacy_score=legacy.score if full_fight else math.nan,
        deployment_harm=totals[HARM_DAMAGE_ENEMY] + totals[HARM_KILL_ENEMY],
        deployment_kills=deployment.kills, frames=deployment.frames,
        active_frames=deployment.pace.active, pressure_frames=deployment.pace.pressure,
        longest_gap=deployment.pace.longest, survived_cap=not deployment.lost,
        full_fight=full_fight, rebirths=deployment.rebirths, lingering=deployment.lingering,
    )


def measure_job(job):
    """``measure`` for ``ProcessPoolExecutor.map``: ``(match, full)``."""

    match, full = job
    return measure(match, full)


# ----- statistics --------------------------------------------------------


def by_cell(rows: Iterable) -> dict[str, list]:
    cells = defaultdict(list)
    for row in rows:
        cells[row.cell].append(row)
    return {cell: sorted(cells[cell], key=lambda r: r.seed) for cell in CELL_ORDER if cell in cells}


def _cell_weights(rows):
    counts = defaultdict(int)
    for row in rows:
        counts[row.cell] += 1
    return {cell: 1.0 / count for cell, count in counts.items()}


def p90_gap(rows) -> float:
    """The nearest-rank 90th percentile of the longest quiet spells, each
    cell weighing the same whatever its seed count."""

    rows = list(rows)
    if not rows:
        return 0
    weights = _cell_weights(rows)
    ordered = sorted(rows, key=lambda r: r.longest_gap)
    total = sum(weights[r.cell] for r in ordered)
    cumulative = 0.0
    for row in ordered:
        cumulative += weights[row.cell]
        if cumulative >= PACE_QUANTILE * total - 1e-9:
            return row.longest_gap
    return ordered[-1].longest_gap


def cell_share(rows, test) -> float:
    """Share of deployments passing ``test``, cells weighed equally."""

    rows = list(rows)
    if not rows:
        return 0.0
    weights = _cell_weights(rows)
    total = sum(weights[r.cell] for r in rows)
    return sum(weights[r.cell] for r in rows if test(r)) / total


def cell_mean(rows, value) -> float:
    """Mean of ``value`` over the cells' means."""

    cells = by_cell(rows)
    if not cells:
        return 0.0
    return statistics.fmean(statistics.fmean(value(r) for r in group) for group in cells.values())


def mean_harm(rows) -> float:
    return cell_mean(rows, lambda r: r.deployment_harm)


def _paired(base, other, value):
    if [r.seed for r in base] != [r.seed for r in other]:
        raise ValueError("A paired comparison requires the same ordered seeds in each cell.")
    return arena.paired_difference([value(r) for r in base], [value(r) for r in other])


@dataclass(frozen=True)
class CellVerdict:
    cell: str
    harm: arena.PairedDifference
    pressure: arena.PairedDifference
    # Both settings below NEAR_ZERO_HARM: pressure frames decided.
    near_zero: bool
    # +1: the other setting is clearly ahead in this cell; -1: behind.
    lead: int


@dataclass(frozen=True)
class Verdict:
    cells: tuple[CellVerdict, ...]
    pooled: arena.PairedDifference

    @property
    def ahead(self) -> tuple[str, ...]:
        return tuple(c.cell for c in self.cells if c.lead > 0)

    @property
    def behind(self) -> tuple[str, ...]:
        return tuple(c.cell for c in self.cells if c.lead < 0)

    @property
    def outcome(self) -> str:
        """better, worse, tied or mixed (ahead in one cell, behind in another)."""

        if self.ahead and self.behind:
            return "mixed"
        if self.ahead:
            return "better"
        if self.behind:
            return "worse"
        return "tied"


def pooled_difference(base, other) -> arena.PairedDifference:
    """The equal-cell-weight mean harm difference with its 95% interval."""

    base_cells, other_cells = by_cell(base), by_cell(other)
    if set(base_cells) != set(other_cells):
        raise ValueError("Both settings must fly the same cells.")
    means, variance, base_mean, other_mean, count = [], 0.0, [], [], 0
    for cell, b in base_cells.items():
        o = other_cells[cell]
        delta = _paired(b, o, lambda r: r.deployment_harm)
        diffs = [y.deployment_harm - x.deployment_harm for x, y in zip(b, o)]
        means.append(delta.mean)
        base_mean.append(delta.base_mean)
        other_mean.append(delta.other_mean)
        if len(diffs) > 1:
            variance += statistics.variance(diffs) / len(diffs)
        count += len(diffs)
    k = len(means)
    mean = statistics.fmean(means)
    half = 1.96 * math.sqrt(variance) / k
    return arena.PairedDifference(
        count=count, base_mean=statistics.fmean(base_mean), other_mean=statistics.fmean(other_mean),
        mean=mean, low=mean - half, high=mean + half,
    )


def compare(base, other) -> Verdict:
    """Compare ``other`` with ``base`` cell by cell, paired by seed."""

    base_cells, other_cells = by_cell(base), by_cell(other)
    verdicts = []
    for cell, b in base_cells.items():
        o = other_cells.get(cell)
        if o is None:
            raise ValueError("Both settings must fly the same cells.")
        harm = _paired(b, o, lambda r: r.deployment_harm)
        pressure = _paired(b, o, lambda r: r.pressure_frames)
        near_zero = max(harm.base_mean, harm.other_mean) < NEAR_ZERO_HARM
        lead = pressure.lead if near_zero else harm.lead
        verdicts.append(CellVerdict(cell, harm, pressure, near_zero, lead))
    return Verdict(tuple(verdicts), pooled_difference(base, other))


def decide(incumbent, challenger) -> str:
    """``promote``, ``keep`` or ``review`` for a challenger on one seed block.

    The challenger must meet the pace limit. Against an incumbent that also
    meets it, the challenger must be clearly ahead in a cell and behind in
    none. Against one that misses it, being behind in no cell is enough.
    Ahead in one cell and behind in another is left for review.
    """

    verdict = compare(incumbent, challenger)
    if p90_gap(challenger) > PACE_LIMIT:
        return "keep"
    if verdict.outcome == "mixed":
        return "review"
    if verdict.outcome == "better":
        return "promote"
    if verdict.outcome == "tied" and p90_gap(incumbent) > PACE_LIMIT:
        return "promote"
    return "keep"


def seeds_for_cell(mean_frames: float, base_seeds: int, frames: int = arena.DEFAULT_FRAMES) -> int:
    """Seeds to fly in a cell whose deployments last ``mean_frames`` on
    average: enough to observe about as many deployment frames as
    ``base_seeds`` full-length deployments, up to MAX_SEED_FACTOR times."""

    factor = math.floor(frames / max(1.0, float(mean_frames)))
    return int(base_seeds) * max(1, min(MAX_SEED_FACTOR, factor))


def cell_seed_counts(rows: Iterable, base_seeds: int) -> dict[str, int]:
    """Seeds per cell from the base rows of every setting flown in one
    pairing, so all settings fly the same extra seeds."""

    frames = defaultdict(list)
    for row in rows:
        frames[row.cell].append(row.frames)
    return {cell: seeds_for_cell(statistics.fmean(values), base_seeds) for cell, values in frames.items()}


@dataclass(frozen=True)
class Summary:
    deployments: int
    harm: float
    cell_harm: Mapping[str, float]
    cell_pressure: Mapping[str, float]
    cell_seconds: Mapping[str, float]
    p90_gap_seconds: float
    over_limit: float
    no_threat: float
    alive_at_cap: float
    seconds: float
    kills: float
    rebirths: int
    lingering: int
    # Mean respawn-score harm over full-length fights, NaN without any.
    legacy_harm: float


def summarise(rows: Sequence) -> Summary:
    cells = by_cell(rows)
    full = [r for r in rows if r.full_fight and not math.isnan(r.legacy_harm)]
    return Summary(
        deployments=len(rows),
        harm=mean_harm(rows),
        cell_harm={c: statistics.fmean(r.deployment_harm for r in g) for c, g in cells.items()},
        cell_pressure={c: statistics.fmean(r.pressure_frames for r in g) for c, g in cells.items()},
        cell_seconds={c: statistics.fmean(r.frames for r in g) / const.FPS for c, g in cells.items()},
        p90_gap_seconds=p90_gap(rows) / const.FPS,
        over_limit=cell_share(rows, lambda r: r.longest_gap > PACE_LIMIT),
        no_threat=cell_share(rows, lambda r: r.pressure_frames == 0),
        alive_at_cap=cell_share(rows, lambda r: r.survived_cap),
        seconds=cell_mean(rows, lambda r: r.frames) / const.FPS,
        kills=cell_mean(rows, lambda r: r.deployment_kills),
        rebirths=sum(r.rebirths for r in rows),
        lingering=sum(r.lingering for r in rows),
        legacy_harm=cell_mean(full, lambda r: r.legacy_harm) if full else math.nan,
    )
