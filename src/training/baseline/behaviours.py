"""Per-ship parameters for the shared baseline behaviours.

The shared behaviours in ``engine`` read each ship's entry here instead of
naming ships themselves, and ``strategies.shared`` runs a ship's whole
strategy from its entry. A ship missing from ``SHIP_BEHAVIOURS`` takes the
defaults. Ship facts (weapon mechanics, hull sizes) stay in ``ship_specs``;
this table holds only choices the arena tunes.

Behaviours run in priority order, each claiming only the controls it sets
(``engine.ControlPlan``):

0. avoid the planet (rule 0);
1. avoid damage (rule 1): dodge, shoot down, or run from threats;
2. specials: unique abilities, named in ``specials``;
3. mode switch, named in ``form_switch``;
4. recharge: keep out of the opponent's reach while the battery is low;
5. hold the distance band;
6. late specials: unique rules that depend on the movement chosen (a
   turret that turns only while the hull is held on a course);
7. fire each weapon by its ``WeaponUse``;
8. keep moving (last rule).

Specials and mode switches are functions in ``strategies.SPECIAL_RULES`` and
``strategies.FORM_SWITCHES``, named here so this table needs no imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Any, Mapping

from src.training.baseline.ship_specs import weapon_spec

SPIT_RANGE = weapon_spec("ZoqFotPik", 1).range

# What a band does with steering while the opponent is inside it and not
# closing in fast: leave it free (for aiming), face the opponent without
# thrust, fly across the line to the opponent, or fly straight at it.
BAND_INSIDE_FREE = "free"
BAND_INSIDE_FACE = "face"
BAND_INSIDE_ORBIT = "orbit"
BAND_INSIDE_CHASE = "chase"
BAND_INSIDE_POSTURES = (BAND_INSIDE_FREE, BAND_INSIDE_FACE, BAND_INSIDE_ORBIT, BAND_INSIDE_CHASE)
# Close in from beyond the band no faster than this closing speed, in world
# units per frame.
BAND_APPROACH_SPEED = 15.0


@dataclass(frozen=True, slots=True)
class Band:
    """A distance band to hold the opponent in (``engine.hold_band``).

    ``near`` and ``far`` are centre distances. With ``outside_reach_margin``
    set, ``near`` rises to just outside the opponent's own reach (its
    weapons' reach plus a hull plus the margin) when that is farther, and
    ``far`` with it to keep ``min_width``. With ``reach_cap`` set as well,
    that rise is taken only while it leaves ``min_width`` within
    ``reach_cap`` of my weapon 1's reach, and ``far`` rises no farther than
    that cap: against a longer reach the band stays at ``near``-``far``
    rather than holding the ship out of its own range. ``far`` of None never closes in:
    the band is "as far as possible". ``approach_speed`` caps the closing
    speed when coming in from beyond ``far``. ``inside`` is the posture
    within the band (``BAND_INSIDE_POSTURES``). ``run_offset`` is the
    heading, in degrees off the opponent's bearing, it runs from a closer
    on: 180 straight away, less to veer off its line. With ``back_off``
    the near edge works as ``approach_range``'s does: inside it the ship
    steers ``run_offset`` off the bearing whether or not the opponent is
    closing, with no prediction and no release distance. With
    ``intercept``, closing in (from beyond ``far``, or the chase posture)
    steers for where the opponent will be met at top speed, through the
    arena's wrap where that is sooner, in place of its bearing.
    """

    near: float
    far: float | None
    outside_reach_margin: float | None = None
    min_width: float = 150.0
    reach_cap: float | None = None
    approach_speed: float = BAND_APPROACH_SPEED
    inside: str = BAND_INSIDE_FREE
    run_offset: float = 180.0
    back_off: bool = False
    intercept: bool = False

    def __post_init__(self) -> None:
        if self.inside not in BAND_INSIDE_POSTURES:
            raise ValueError(f"Unknown band posture {self.inside!r}")


# How a weapon is fired (``engine.fire_weapon``):
# aimed: turn the gun onto the target, and fire once on it within range;
# launch: a shot that aims itself, fired within range whenever it would
#   outrun my own motion along its gun;
# defend: pressed when a hit is about to land, or after crew was lost
#   (shields, a teleport, an afterburner dodge);
# special: left to the ship's specials.
FIRE_AIMED = "aimed"
FIRE_LAUNCH = "launch"
FIRE_DEFEND = "defend"
FIRE_SPECIAL = "special"
FIRE_KINDS = (FIRE_AIMED, FIRE_LAUNCH, FIRE_DEFEND, FIRE_SPECIAL)


@dataclass(frozen=True, slots=True)
class WeaponUse:
    """When to fire one weapon.

    ``range_fraction`` scales the weapon's reach. ``reserve`` is battery
    that must be left after the shot (for another weapon, say); with 0 an
    aimed shot doesn't check the battery. ``aim`` lets an aimed weapon turn
    the nose; without it, it fires only when already on target.
    ``satellites`` aims at the Chmmr satellite ``satellite_shot`` picks
    while one is in reach. ``tolerance`` overrides the aim tolerance, in
    degrees. A defending weapon presses when an enemy object will touch
    the ship within ``threat_seconds``, or, with ``on_crew_loss``, when crew
    was lost since the last decision. ``fire_share`` below 1 lets an aimed
    or launched shot that would fire go ahead only on that share of
    decisions, chosen by a hash of the distance and bearing to the target
    (``engine.fire_gate_open``) so a shielding opponent can't time its
    shield to the fire; fights stay repeatable.
    """

    kind: str = FIRE_AIMED
    range_fraction: float = 1.0
    reserve: float = 0.0
    aim: bool = True
    satellites: bool = False
    tolerance: float | None = None
    threat_seconds: float = 0.2
    on_crew_loss: bool = False
    fire_share: float = 1.0

    def __post_init__(self) -> None:
        if self.kind not in FIRE_KINDS:
            raise ValueError(f"Unknown fire kind {self.kind!r}")
        if not 0.0 < self.fire_share <= 1.0:
            raise ValueError(f"fire_share must be in (0, 1], not {self.fire_share!r}")


@dataclass(frozen=True, slots=True)
class ShipBehaviour:
    """How the shared behaviours apply to one ship.

    Avoid damage (rule 1):
        ``evade``: rule 1 runs at all. A strategy may still gate it per
        decision (``strategies.EVADE_GATES``).
        ``evade_headings``: rule 1 may fly headings to dodge. The Umgah
        turns and accelerates too slowly, and hops instead.
        ``shoot_down``: rule 1 may turn to shoot a threat down with
        weapon 1. Off for homing, parked or self-aiming weapons, and where
        the arena showed shoot-downs cost more than they saved.
        ``run_from_threats``: rule 1 also weighs flying straight away from
        the threats.
        ``dodge_unseen``: rule 1 also weighs straight shots the perception
        delay may hide, using the visible gun or turret heading, battery
        and cooldown. A recent launch can still hit while separating.
    Avoid the planet (rule 0):
        ``planet_horizon_frames``: how far ahead rule 0 follows the coasting
        path; None derives it from the ship's turn and acceleration.
    Specials and form:
        ``specials``: names of unique rules (``strategies.SPECIAL_RULES``)
        run before movement, in order.
        ``form_switch``: name of the ship's mode-switch rule
        (``strategies.FORM_SWITCHES``).
        ``late_specials``: unique rules run after recharge or the band,
        before the weapons, for rules that depend on whether movement
        claimed the steering.
    Recharge:
        ``recharge_battery``: below this battery, the ship recharges: it
        keeps out of the opponent's weapon range (``recharge_retreat``)
        instead of holding its band. None leaves it off.
        ``recharge_resume``: the battery at which recharging ends; None
        ends it at ``recharge_battery``.
        ``recharge_run_offset``: the heading it runs from a closer on while
        recharging, in degrees off the opponent's bearing (180: straight
        away).
    Distance band:
        ``band``: the ``Band`` ``hold_band`` keeps the opponent in; None
        leaves it off.
        ``satellite_band``: against a Chmmr with more than
        ``satellite_band_above`` satellites left, the band held in place of
        ``band``; once they are shot down, ``band`` again. None holds
        ``band`` throughout.
    Weapons:
        ``weapons``: a ``WeaponUse`` (or None, unused) for weapon 1, then
        weapon 2.
    Keep moving (last rule):
        ``keep_moving``: the rule runs. Off for the Slylandro, at constant
        speed, and the Umgah, whose hops leave it at rest by design.
        ``keep_moving_takes_aim``: with turning claimed only to aim, the
        rule may take it back while weapon 1 could not fire anyway. The
        slow turners that gained in the arena.
    Speed:
        ``coast_above_top_speed``: coast rather than thrust above top
        speed. Across every ship the arena showed no gain, so only the
        afterburner ship uses it.
    Confusion:
        ``confusion_aware``: while confused (by a Melnorme), when the nose
        spins whatever the turn keys say, thrust only while the nose
        points near the bearing the steering wants.
    Evaluation:
        ``harm_taken_weight``: λ, the weight on harm taken in the arena's λ
        score, which only breaks near-ties in harm dealt. Set explicitly
        when a ship moves: low for ships that can escape (so running away
        doesn't pay), higher for ships that can't. Unmoved ships use 0.5.
    Opponents:
        ``opponents``: per-opponent overrides, mapping an opponent's name to
        the fields that differ against it (``ship_behaviour``).
    """

    evade: bool = True
    evade_headings: bool = True
    shoot_down: bool = True
    run_from_threats: bool = False
    dodge_unseen: bool = False
    planet_horizon_frames: int | None = None
    specials: tuple[str, ...] = ()
    form_switch: str | None = None
    late_specials: tuple[str, ...] = ()
    recharge_battery: float | None = None
    recharge_resume: float | None = None
    recharge_run_offset: float = 180.0
    band: Band | None = None
    satellite_band: Band | None = None
    satellite_band_above: int = 0
    weapons: tuple[WeaponUse | None, ...] = ()
    keep_moving: bool = True
    keep_moving_takes_aim: bool = False
    coast_above_top_speed: bool = False
    confusion_aware: bool = False
    harm_taken_weight: float = 0.5
    opponents: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    def weapon_use(self, action: int) -> WeaponUse | None:
        index = int(action) - 1
        return self.weapons[index] if 0 <= index < len(self.weapons) else None


# Collision window from the specification: the Arilou teleports from a hit
# due within this many seconds.
ARILOU_TELEPORT_SECONDS = 0.1

# Active seconds without pressure before changing the approach. The same
# table tells battle and arena which coded sides need a pressure watch.
REENGAGE_AFTER = {
    ("Arilou", "Orz"): 3,
    ("Arilou", "Spathi"): 3,
    ("Arilou", "Thraddash"): 3,
    ("Chmmr", "Thraddash"): 5,
    ("Druuge", "Androsynth"): 6,
    ("Earthling", "Androsynth"): 6,
    ("Ilwrath", "Thraddash"): 3,
    ("Ilwrath", "ZoqFotPik"): 3,
    ("Ilwrath", "Spathi"): 4,
    ("Ilwrath", "Syreen"): 3,
    ("Melnorme", "Utwig"): 6,
    ("Melnorme", "Yehat"): 6,
    ("Melnorme", "Thraddash"): 6,
    ("Umgah", "Druuge"): 5,
}

DEFAULT_BEHAVIOUR = ShipBehaviour()

# Pass 2 (per opponent): against each opponent, the ship's band was flown
# nearer (x0.7), farther (x1.3), switched between back-off and predictive,
# and left off (a ship without a band: a back-off and a predictive band at
# 0.7-1 of weapon 1's reach) on seeds 0-9; a variant clearly ahead was flown
# again on seeds 100-119 and kept only if clearly ahead there too, by the
# harm ranking. The kept variants are the band overrides marked "pass 2".
SHIP_BEHAVIOURS: dict[str, ShipBehaviour] = {
    # Pass 1 at the default perception delay, by the harm ranking: the
    # blazer is the mode switch (blaze in within 1,000 on half a battery,
    # ram while it lasts); bubbles home, so they launch keeping 9 battery
    # back; it keeps the opponent at least 1,000 off, veering 135 degrees
    # from a closer, and below half its 24 battery keeps out of reach.
    # Against a Chmmr it saves a full battery for one ram from close in:
    # bubbles don't get through its satellites (Phase 6 ship checks).
    # Against the Kohr-Ah (user note, 2026-11-24) it fires no bubbles and
    # blazes in whenever the battery is 90% full, from any range, with no
    # band: from far off the bubbles were picked off by the saws. It deals
    # 4.97 harm a fight to 0.09 and takes 7.63 to 0.36, clearly ahead on
    # both measures on seeds 100-119; ramming from 600-2,000 dealt less.
    # λ stays 0.5: slow in its normal form, it escapes only by blazing,
    # which spends the battery the bubbles need.
    "Androsynth": ShipBehaviour(
        harm_taken_weight=0.5,
        shoot_down=False,
        form_switch="androsynth_blazer",
        recharge_battery=12.0,
        band=Band(1000.0, None, run_offset=135.0),
        weapons=(WeaponUse(FIRE_LAUNCH, reserve=9.0), None),
        opponents={
            # Escape screen (play-test notes, 2026-11-28, blocks 12100-12149):
            # blaze through escorts that close in.
            "Chmmr": {"specials": ("androsynth_escort_blaze", "androsynth_chmmr")},
            **dict.fromkeys(("Melnorme", "Vux"), {"specials": ("androsynth_escort_blaze",)}),
            # Against the Kzer-Za and Orz, accepted by the user over the pace
            # limit. Confirmation: +0.116 [+0.068, +0.164], P90 15.1 -> 29.7 s
            # (outrun fighters expire, which neither harm nor pace credits);
            # +0.179 [+0.078, +0.279], P90 12.0 -> 24.8 s.
            **dict.fromkeys(("KzerZa", "Orz"), {"specials": ("androsynth_escort_blaze",)}),
            # Bubbles keep the pressure clock busy even in a stalemate.
            # Save the battery for the intercept from any distance.
            **dict.fromkeys(
                ("KohrAh", "Earthling", "Thraddash"),
                {"specials": ("androsynth_saved_ram",), "band": None},
            ),
            # Keep the normal band state for the next opponent after a ram.
            "Mmrnmrhm": {"specials": ("androsynth_return", "androsynth_saved_ram")},
            # Pass 2: off or back-off.
            "Mycon": {"band": None},
            "Yehat": {"band": Band(1000.0, None, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        },
    ),
    # Pass 1 at the default perception delay, by the harm ranking: close in
    # at full speed beyond the settled band of 400 and, inside 200, steer 110
    # degrees off the bearing (a back-off band, as approach_range did); the
    # laser aims itself, so it launches keeping a teleport's 3 battery; the
    # teleport defends against hits due within 0.1 s. Against a Chmmr it
    # holds outside the laser and fires as satellites cross the beam.
    # λ stays 0.5: it escapes by teleporting, but only from a hit about to
    # land, not by running.
    "Arilou": ShipBehaviour(
        harm_taken_weight=0.5,
        shoot_down=False,
        band=Band(200.0, 400.0, approach_speed=math.inf, run_offset=110.0, back_off=True),
        weapons=(
            WeaponUse(FIRE_LAUNCH, reserve=3.0),
            WeaponUse(FIRE_DEFEND, threat_seconds=ARILOU_TELEPORT_SECONDS),
        ),
        opponents={
            "Chmmr": {
                "specials": ("arilou_chmmr",),
                "band": Band(140.0, 280.0, approach_speed=math.inf, run_offset=110.0, back_off=True),
            },
            # Pass 2 (and the Chmmr's band): nearer, predictive, off or farther.
            "Utwig": {"band": Band(140.0, 280.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
            # Recheck after the tolerance check: farther against the Yehat,
            # no band against the Zoq-Fot-Pik.
            "Yehat": {"band": Band(182.0, 364.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
            **dict.fromkeys(
                ("Androsynth", "KohrAh", "Vux"), {"band": Band(200.0, 400.0, approach_speed=60.0)}
            ),
            # Against the Thraddash, pass 3. Against the Syreen, deployment
            # screen (block 90): +1.388 harm per deployment [+1.273,
            # +1.503], P90 8.0 s against 17.0 s. The mirror keeps the base
            # band: dropping it (block 221) was screened against an
            # opponent still flying the band, and two band-less Arilou
            # dealt almost nothing (recheck, block 277: the base band
            # +1.144 [+1.134, +1.154], P90 6.8 s against 50 s).
            **dict.fromkeys(("Slylandro", "Spathi", "Syreen", "Thraddash"), {"band": None}),
            # Recheck after the user notes: against the Zoq-Fot-Pik, which no
            # longer lunges, retain the measured 280–400 back-off band.
            "ZoqFotPik": {"band": Band(280.0, 400.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        },
    ),
    # Pass 1 at the default perception delay, by the harm ranking: keep up
    # to 4 Dogi out, and aim the crystal at the opponent every decision,
    # holding it while it closes; keep moving does the rest. No band: every
    # band that moved the ship first left the crystal pointing away and
    # dealt far less harm. λ is high: costly and outrunning nothing, it
    # can't stall, so λ only picks the safer of two equally harmful plans.
    "Chenjesu": ShipBehaviour(
        harm_taken_weight=1.0,
        keep_moving_takes_aim=True,
        specials=("chenjesu_dogi", "chenjesu_crystal"),
    ),
    # Pass 1 at the default perception delay, by the harm ranking: no band
    # (keep moving only), the cannon aimed, recoiling away from close
    # escorts and limpets of the ships that send them, and trading crew for
    # battery when a shot can't be afforded; against the Chenjesu it shoots
    # the nearest Dogi first. Every band dealt far less harm: the recoil
    # already keeps its distance. λ is high: slow, it can't outrun anything.
    # Pass 1 at the default perception delay, by the harm ranking: close in
    # at full speed to the laser's 600 reach and inside it face the
    # opponent without thrust (a back-off band that never backs off); the
    # tractor pulls the opponent into reach (a special); the laser is aimed.
    # Tolerance check: the laser fires within 45 degrees of the opponent,
    # in place of half a turn step (22.5), dealing a little more and taking
    # clearly less. λ is high: the costliest ship, it never runs, so λ only
    # picks the safer of two equally harmful plans.
    "Chmmr": ShipBehaviour(
        harm_taken_weight=1.0,
        specials=("chmmr_tractor",),
        band=Band(0.0, 600.0, approach_speed=math.inf, inside=BAND_INSIDE_FACE, back_off=True),
        weapons=(WeaponUse(FIRE_AIMED, tolerance=45.0), None),
        opponents={
            "Spathi": {"specials": ("chmmr_lead", "chmmr_tractor")},
            # Pass 2: farther, predictive or off. Tolerance check: against
            # the Yehat the laser keeps half a turn step (22.5 degrees),
            # against the Mmrnmrhm it fires within 30.
            "Yehat": {
                "band": Band(0.0, 1014.0, approach_speed=math.inf, inside=BAND_INSIDE_FACE, back_off=True),
                "weapons": (WeaponUse(FIRE_AIMED), None),
            },
            "Mmrnmrhm": {"weapons": (WeaponUse(FIRE_AIMED, tolerance=30.0), None)},
            # Pass 3: farther again in the mirror; nearer after the tolerance
            # check (and farther again against the Yehat).
            "Chmmr": {"band": Band(0.0, 709.8, approach_speed=math.inf, inside=BAND_INSIDE_FACE, back_off=True)},
            "Melnorme": {"band": Band(0.0, 600.0, approach_speed=60.0, inside=BAND_INSIDE_FACE)},
            "ZoqFotPik": {"band": None},
        },
    ),
    "Druuge": ShipBehaviour(
        harm_taken_weight=1.0,
        specials=("druuge_recoil_escape", "druuge_crew_battery"),
        weapons=(WeaponUse(FIRE_AIMED), None),
        opponents={
            "Chenjesu": {
                "specials": ("druuge_recoil_escape", "druuge_dogi_targets", "druuge_crew_battery")
            },
            # Pass 2: a back-off band at 0.7-1 of the cannon's 2,160 reach.
            **dict.fromkeys(
                ("Earthling", "Melnorme", "Vux"),
                {"band": Band(1512.0, 2160.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
            ),
            # Recheck round 2: nearer. Escape screen (play-test notes,
            # 2026-11-28, blocks 12100-12149): recoil from any opponent's
            # close objects and its closing hull.
            "Orz": {
                "band": Band(1058.4, 1512.0, approach_speed=math.inf, run_offset=110.0, back_off=True),
                "specials": ("druuge_recoil_escape_close", "druuge_crew_battery"),
            },
            # Escape screen (play-test notes, 2026-11-28, blocks 12100-12149):
            # recoil from any opponent's close objects (the Chmmr), and its
            # closing hull too (the rest).
            "Chmmr": {"specials": ("druuge_recoil_escape_any", "druuge_crew_battery")},
            **dict.fromkeys(
                ("Pkunk", "Slylandro", "Spathi", "ZoqFotPik"),
                {"specials": ("druuge_recoil_escape_close", "druuge_crew_battery")},
            ),
        },
    ),
    # Pass 1 at the default perception delay, by the harm ranking: point
    # defence only at what matters, nukes from a standstill turn, and a
    # planet whip away from the opponent are specials; it holds 1,000-2,160
    # (the settled pursuit band, independent of the accelerated nuke's
    # firing reach), facing the opponent inside, veering 135 degrees
    # from a closer, coasting above top speed. Its Chmmr rule (circling
    # across the bearing, out of the tractor's drag) was dropped after the
    # tolerance check: against the wider-aimed laser the base entry dealt
    # more.
    # λ stays 0.5: slow, it keeps its distance only by turning early.
    "Earthling": ShipBehaviour(
        harm_taken_weight=0.5,
        shoot_down=False,
        coast_above_top_speed=True,
        specials=("earthling_point_defense", "earthling_nuke", "earthling_whip"),
        band=Band(1000.0, 2160.0, inside=BAND_INSIDE_FACE, run_offset=135.0),
        opponents={
            # Pass 2: off or farther.
            **dict.fromkeys(("Chenjesu", "Mmrnmrhm"), {"band": None}),
            # Against the Yehat, deployment screen (block 398): farther,
            # ahead in the weak-Earthling cells; harm stays low (+0.008
            # [-0.003, +0.019] pooled), P90 9.1 s against 8.5 s.
            **dict.fromkeys(
                ("Druuge", "Yehat"), {"band": Band(1300.0, 2808.0, inside=BAND_INSIDE_FACE, run_offset=135.0)}
            ),
        },
    ),
    # Pass 1 at the default perception delay, by the harm ranking: the
    # flame (from the cloak, or on target) and cloaking while the fade can
    # finish out of reach are specials, as are waiting for a faster
    # opponent that isn't coming and following one pulling out of reach;
    # it closes in at full speed to the flame's 300 reach (a back-off band
    # with no near edge, as approach_range did). Equal to the earlier rules.
    # λ stays 0.5: it can't outrun much, but the cloak hides its approach.
    "Ilwrath": ShipBehaviour(
        harm_taken_weight=0.5,
        specials=("ilwrath_flame_cloak", "ilwrath_hang_back", "ilwrath_follow"),
        band=Band(0.0, 300.0, approach_speed=math.inf, run_offset=110.0, back_off=True),
        opponents={
            # Pass 2: predictive or off.
            **dict.fromkeys(("Chenjesu", "Slylandro"), {"band": Band(0.0, 300.0, approach_speed=60.0)}),
            "KzerZa": {"band": None},
            # Against the retuned Pkunk: predictive at 0.7-1 of its 180 reach.
            "Pkunk": {"band": Band(126.0, 180.0, approach_speed=60.0)},
            # Pod screen (play-test notes, 2026-11-28, blocks 12000-12050):
            # collect crew pods below full crew; harm near zero both ways,
            # so pressure decided it.
            "Syreen": {
                "specials": ("collect_crew_pods", "ilwrath_flame_cloak", "ilwrath_hang_back", "ilwrath_follow")
            },
        },
    ),
    # Pass 1 at the default perception delay, by the harm ranking: gas when
    # the opponent or any enemy object is within its reach, and aim the saw
    # every decision, keeping a flying saw moving while it closes (both
    # specials); keep moving does the rest. No band: every band that moved
    # the ship first left the saw aimed away. No shoot-downs: they cut crew
    # lost by 0.9/min but crew dealt by 1.3/min over 30 seeds. λ is high:
    # costly and slow, it can't stall.
    "KohrAh": ShipBehaviour(
        harm_taken_weight=1.0,
        shoot_down=False,
        specials=("kohr_ah_gas", "kohr_ah_saw"),
        opponents={
            "Thraddash": {"specials": ("kohr_ah_pursuit", "kohr_ah_gas", "kohr_ah_saw")},
        },
    ),
    # Pass 1 at the default perception delay, by the harm ranking: fighters
    # (a special) and the gun aimed, as before; a back-off band closes in at
    # full speed to 1,000 and faces the opponent inside it, in place of
    # flying straight at it. Level with the earlier rules on harm dealt (+3%).
    # Pass 2: with no band it dealt clearly more against 16 of the 25
    # opponents (or as much, taking less), so the band is kept only against
    # the other nine; pass 3 dropped it against the Utwig, which had dropped
    # its own band against the Kzer-Za. Tolerance check: the gun fires
    # within 15 degrees, in place of 11.25. Against the Thraddash, listed
    # as a fighter counter since the first baseline, fighters launch after
    # all (user note, 2026-11-24): they deal 0.85 harm a fight to 0.43,
    # clearly ahead on seeds 100-119; against the Earthling they deal
    # clearly less, so it stays a counter. λ is high: the slowest ship
    # with the most crew, it can't stall.
    "KzerZa": ShipBehaviour(
        harm_taken_weight=1.0,
        specials=("kzer_za_fighters",),
        weapons=(WeaponUse(FIRE_AIMED, tolerance=15.0), None),
        opponents={
            **dict.fromkeys(
                ("Arilou", "Chenjesu", "Earthling", "Ilwrath", "KohrAh", "Umgah", "Vux"),
                {
                    "band": Band(
                        0.0, 1000.0, approach_speed=math.inf, inside=BAND_INSIDE_FACE, run_offset=110.0, back_off=True
                    )
                },
            ),
            "Thraddash": {"specials": ("kzer_za_fighters_always",)},
        },
    ),
    # Pass 1 at the default perception delay, by the harm ranking: the
    # charged shot (a special) released on target, aimed late; confusion
    # fired when aimed, without turning the nose. A back-off band closes in
    # at full speed to 1,400 and steers 110 degrees off the bearing inside
    # 800, in place of approach_range to the gun's 1,620. λ is middling: it
    # keeps its range but can't outrun the fast ships.
    "Melnorme": ShipBehaviour(
        harm_taken_weight=0.5,
        specials=("melnorme_charge",),
        late_specials=("melnorme_aim",),
        band=Band(800.0, 1400.0, approach_speed=math.inf, run_offset=110.0, back_off=True),
        weapons=(None, WeaponUse(FIRE_AIMED, aim=False)),
        opponents={
            # Pass 2: off or farther.
            # The Umgah's dropped after the user notes (it caps its runs).
            **dict.fromkeys(("Chmmr", "Pkunk", "Slylandro", "Utwig"), {"band": None}),
            # Decide both actions after choosing the turn for this frame.
            "Arilou": {
                "band": None, "specials": (), "weapons": (),
                "late_specials": ("melnorme_precise_release",),
            },
            # The mirror keeps the base band: it cycled through no band (pass
            # 2) and a band at the gun's reach (pass 3) and back; flown
            # together, the base band ranks best.
            "Vux": {"band": Band(1040.0, 1820.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
            # Pod screen (play-test notes, 2026-11-28, blocks 12000-12050):
            # collect crew pods below full crew, +0.016 [-0.085, +0.117] on
            # confirmation, ahead in a cell and behind in none.
            "Syreen": {"specials": ("collect_crew_pods", "melnorme_charge")},
        },
    ),
    # Pass 1 at the default perception delay, by the harm ranking: the forms
    # as the mode switch (the X-form within its laser's reach, the Y-wing
    # beyond), the X-form lasers flying at the opponent and the Y-wing
    # missiles (a special), facing the opponent late. No band and no
    # fleeing: the earlier Y-wing fled a closing opponent, which kept harm
    # taken down but dealt far less. λ is low: the Y-wing outruns most
    # ships, so running away mustn't pay.
    "Mmrnmrhm": ShipBehaviour(
        harm_taken_weight=0.25,
        keep_moving_takes_aim=True,
        form_switch="mmrnmrhm_forms",
        specials=("mmrnmrhm_attack",),
        late_specials=("face_opponent",),
        # Pass 2: retain the measured back-off band inside the new 580 reach.
        opponents=dict.fromkeys(
            ("Androsynth", "Chenjesu", "KohrAh", "Mmrnmrhm", "Mycon"),
            {"band": Band(394.8, 564.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        ),
    ),
    # Pass 1 at the default perception delay, by the harm ranking:
    # regeneration (a special), the planet whip when slow and the plasmoid
    # aimed late, and no movement rule of its own: keep moving does the
    # rest. The earlier rules also fled a closing opponent within 2,000;
    # without it the ship deals as much and takes less. λ is high: slow,
    # it can't run.
    "Mycon": ShipBehaviour(
        harm_taken_weight=1.0,
        shoot_down=False,
        specials=("mycon_regenerate",),
        late_specials=("gravity_whip_when_slow", "mycon_plasmoid"),
        opponents={
            # Pass 2: a predictive (or back-off) band at 0.7-1 of the
            # plasmoid's 4,118 reach.
            **dict.fromkeys(
                ("Chmmr", "Melnorme", "Orz", "Shofixti"), {"band": Band(2882.88, 4118.4, approach_speed=60.0)}
            ),
            # Regeneration screen (2026-11-25, blocks 9000-9024, confirmed):
            # against the Yehat, break off to regenerate, firing within
            # reach, +0.745 [+0.617, +0.873] and ahead in all four cells.
            "Yehat": {
                "band": Band(2882.88, 4118.4, approach_speed=math.inf, run_offset=110.0, back_off=True),
                "specials": ("mycon_retreat_regenerate_firing",),
            },
            # Against the Spathi, by the user's choice over pace (2026-11-25):
            # a band at 0.5-0.9 of the plasmoid's reach, +1.091 [+0.953,
            # +1.228] and ahead in all four cells (block 163), though the P90
            # slows from 18.8 s to 20.9 s.
            "Spathi": {"band": Band(2059.2, 3706.56)},
            # Regeneration screen, confirmed: break off to regenerate against
            # the Thraddash (holding fire, +0.701 [+0.602, +0.801]), the
            # Druuge and Kohr-Ah (firing within reach, +0.280 [+0.204,
            # +0.355] and +0.013 [+0.005, +0.021], ahead in all four cells),
            # and save for it, firing within reach, against the Ilwrath and
            # in the mirror (+0.155 [+0.089, +0.220] and +0.078 [+0.013,
            # +0.142], ahead in the weak-Mycon cells).
            "Thraddash": {"specials": ("mycon_retreat_regenerate",)},
            **dict.fromkeys(("Druuge", "KohrAh"), {"specials": ("mycon_retreat_regenerate_firing",)}),
            **dict.fromkeys(("Ilwrath", "Mycon"), {"specials": ("mycon_save_regenerate_out_of_reach",)}),
            # Pod screen (play-test notes, 2026-11-28, blocks 12000-12050):
            # collect the crew pods nearer it than the Syreen, below full
            # crew, +0.241 [+0.201, +0.281] on confirmation.
            "Syreen": {"specials": ("collect_near_crew_pods", "mycon_regenerate")},
        },
    ),
    # Pass 1 at the default perception delay, by the harm ranking: marines
    # (a special) and the turret late. A back-off band closes in at full
    # speed to the gun's 1,296 and steers 110 degrees off the bearing inside
    # 907, as approach_range did; kiting opponents are held at 700-1,100.
    # Level with the earlier rules. Against a Chmmr, by the user's choice
    # over the harm ranking: hold 1,250-1,450 off while it has satellites,
    # then 1,085-1,260 (predictive). It deals 0.66 harm a fight to the 0.86
    # of the base band but takes 0.2, not 9.9: its rounds can't clear the
    # satellites, from afar or in dashes, and closing in gets it dragged
    # into the laser. Marines heading home don't count toward the two kept
    # out (user note, 2026-11-24): over every opponent it ranks higher, harm
    # dealt tied (+0.05) and the λ score clearly ahead on seeds 100-119,
    # except against the Arilou and Ilwrath. Flying to meet them ranked
    # lower. λ is middling: it can't outrun the
    # fast ships.
    "Orz": ShipBehaviour(
        harm_taken_weight=0.5,
        specials=("orz_marines_uncounted",),
        late_specials=("orz_turret",),
        band=Band(907.2, 1296.0, approach_speed=math.inf, run_offset=110.0, back_off=True),
        opponents={
            **{
                name: {"band": Band(700.0, 1100.0)}
                # The mirror's dropped after the user notes (marines
                # heading home no longer count).
                for name in ("KzerZa", "Shofixti")
            },
            # Deployment screen (block 1): no band against the Spathi,
            # +0.495 harm per deployment [+0.390, +0.600], P90 6.4 s.
            "Spathi": {"band": None},
            # Against these it counts marines heading home after all: per
            # opponent the counting rule dealt clearly more (seeds 100-119).
            "Arilou": {"band": Band(700.0, 1100.0), "specials": ("orz_marines",)},
            "Ilwrath": {"specials": ("orz_marines",)},
            # Recheck after the tolerance check: nearer against the Yehat.
            "Yehat": {"band": Band(490.0, 770.0)},
            "Chmmr": {"satellite_band": Band(1250.0, 1450.0), "band": Band(1085.0, 1260.0)},
            # Pass 3: the same band, backing off.
            "Druuge": {"band": Band(700.0, 1100.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
            # Pass 2: predictive, off or nearer.
            "KohrAh": {"band": Band(907.2, 1296.0, approach_speed=60.0)},
            # Against the retuned Pkunk and Syreen too.
            **dict.fromkeys(("Pkunk", "Slylandro", "Supox", "Syreen"), {"band": None}),
            "Umgah": {"band": Band(635.04, 907.2, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        },
    ),
    # Deferred item, by the harm ranking: insults (its only battery source)
    # are a special; a back-off band closes in at full speed to 350 and
    # steers 110 degrees off the bearing inside 150; the nearest of its
    # three guns fires whenever it is within 45 degrees of the target (the
    # guns sit 90 apart), with no recharging. Pass 1's rules (passing beside
    # the opponent, firing on a tight aim) held a full battery all fight and
    # fired about 10 presses. λ is low: among the fastest ships, it can
    # always run.
    "Pkunk": ShipBehaviour(
        harm_taken_weight=0.25,
        specials=("pkunk_insult",),
        band=Band(150.0, 350.0, approach_speed=math.inf, run_offset=110.0, back_off=True),
        weapons=(WeaponUse(FIRE_AIMED, tolerance=45.0), None),
        # Per opponent (the pass 2 sweep): farther or nearer. Farther against
        # the Slylandro and Kohr-Ah by deployment screen (blocks 226, 265):
        # +0.191 harm per deployment [+0.141, +0.241] and +0.031 [+0.021,
        # +0.040], ahead in all four cells, both within the pace limit.
        opponents={
            **dict.fromkeys(
                ("Androsynth", "KohrAh", "Slylandro", "Spathi"),
                {"band": Band(195.0, 455.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
            ),
            "Syreen": {"band": Band(105.0, 245.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
            # Confused by the Melnorme, it thrusts only with the spinning
            # nose near its course (user note, 2026-11-24): 2.61 harm dealt
            # a fight to 2.32 on seeds 100-119. No other ship gained.
            "Melnorme": {"confusion_aware": True},
        },
    ),
    # Pass 1 at the default perception delay, by the harm ranking: the
    # glory device a special, the gun aimed; from an empty battery it
    # recharges outside the opponent's reach until 4. A back-off band closes
    # in at full speed to 700 and steers 110 degrees off the bearing inside
    # 400, in place of approach_range to the gun's 864. Level with the
    # earlier rules. λ is low: fast, and its glory blast spends its own crew
    # on purpose.
    "Shofixti": ShipBehaviour(
        harm_taken_weight=0.25,
        specials=("shofixti_glory",),
        recharge_battery=1.0,
        recharge_resume=4.0,
        band=Band(400.0, 700.0, approach_speed=math.inf, run_offset=110.0, back_off=True),
        weapons=(WeaponUse(FIRE_AIMED), None),
        # In the mirror the band went predictive (pass 2), farther in two
        # recheck rounds, then off (round 3): left unsettled at the round
        # cap. Against the Yehat pass 2 went predictive and a recheck went
        # back (a cycle; the base band ranks better flown together).
        # Against the Chenjesu, deployment screen (block 397): no
        # recharging, ahead in both strong-Shofixti cells (+0.006 pooled),
        # P90 7.5 s against 9.5 s.
        opponents={
            "Shofixti": {"band": None},
            "Chenjesu": {"recharge_battery": None, "recharge_resume": None},
        },
    ),
    # Pass 1 at the default perception delay, by the harm ranking: harvest
    # asteroids throughout (a special, flying at the nearest below 10%
    # battery); lightning seeks its target, so it launches within its 1,260
    # reach. A back-off band closes in at full speed to 300 and steers 110
    # degrees off the bearing inside 150, in place of approach_range to the
    # lightning's reach: the lightning lands far more often from close in.
    # Its Chmmr rule (circling 700-850 out) was dropped after the tolerance
    # check: the base entry dealt more, though it takes far more. Constant
    # speed, so keep moving is off. λ is low: among the fastest
    # ships, and the tractor can't hold it, so it can always run.
    "Slylandro": ShipBehaviour(
        harm_taken_weight=0.25,
        keep_moving=False,
        specials=("slylandro_harvest",),
        band=Band(150.0, 300.0, approach_speed=math.inf, run_offset=110.0, back_off=True),
        weapons=(WeaponUse(FIRE_LAUNCH), None),
    ),
    # Pass 1: the slides are its movement and fire (a special), holding the
    # earlier band (600-900, or just outside a shorter-reaching opponent
    # while its gun still reaches) with no table band; fight for fight as
    # before. Table bands with a reach margin don't stop at the gun's reach,
    # and held it out of range. λ is middling: it slides out of the way but
    # can't outrun the fast ships.
    # Pass 2: against these, a back-off band at 0.7-1 of the gun's 1,080
    # reach, where the slides leave the movement free. In the mirror pass 3
    # went back to no band (a cycle: no band ranks better over both).
    # Deferred item: with the band's reach cap (0.95 of the gun) its own
    # rule is a table band, and nearer, 400-700, dealt clearly more.
    "Supox": ShipBehaviour(
        harm_taken_weight=0.5,
        specials=("supox_slides",),
        band=Band(400.0, 700.0, outside_reach_margin=150.0, reach_cap=0.95),
        opponents={
            **dict.fromkeys(
                ("Ilwrath", "Pkunk", "Shofixti"),
                {"band": Band(756.0, 1080.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
            ),
            # Against the capped band (its per-opponent sweep): farther,
            # nearer, or in the mirror no table band (its own 600-900 rule);
            # the Zoq-Fot-Pik override dropped.
            "KohrAh": {"band": Band(520.0, 910.0, outside_reach_margin=150.0, reach_cap=0.95)},
            **dict.fromkeys(
                ("Melnorme", "Utwig"), {"band": Band(280.0, 490.0, outside_reach_margin=150.0, reach_cap=0.95)}
            ),
            "Supox": {"band": None},
        },
    ),
    # Deferred item, by the harm ranking: sing within 300 when the song can
    # take crew (a special); the gun fires within 15 degrees of the target,
    # with no battery kept for the song. Below the song's cost it keeps out
    # of reach; otherwise a back-off band closes in at full speed to 600
    # and steers 110 degrees off inside 200. Pass 1's close-in and crew-pod
    # specials, and its gun on the half-step aim keeping the song's battery,
    # held a full battery all fight and dealt half as much. Its Chmmr rule
    # was dropped after the tolerance check: the base entry dealt more,
    # though it takes far more.
    # λ is middling: it can't outrun the fast
    # ships.
    "Syreen": ShipBehaviour(
        harm_taken_weight=0.5,
        specials=("syreen_song",),
        recharge_battery=5.0,
        band=Band(200.0, 600.0, approach_speed=math.inf, run_offset=110.0, back_off=True),
        weapons=(WeaponUse(FIRE_AIMED, tolerance=15.0), None),
        opponents={
            # Pass 2: off or farther (rechecked against the retuned base:
            # kept, the Supox's farther again; the predictive Yehat override
            # dropped).
            **dict.fromkeys(("Slylandro", "ZoqFotPik"), {"band": None}),
            "Supox": {"band": Band(845.0, 1521.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
            # Its per-opponent sweep against the retuned base: off or farther.
            **dict.fromkeys(("Spathi", "Thraddash"), {"band": None}),
            # Against the Arilou, by the user's choice of the higher pooled
            # harm (2026-11-25): +1.083 [+0.992, +1.174] over 1,500
            # deployments (block 92), ahead where the Syreen starts weak but
            # behind where both start strong; P90 7.75 s against 7.58 s.
            **dict.fromkeys(
                ("Arilou", "Ilwrath", "Pkunk", "Shofixti"),
                {"band": Band(260.0, 780.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
            ),
            # Pod screen (play-test notes, 2026-11-28, blocks 12000-12050):
            # collect crew pods below full crew against the Utwig, +0.022
            # [+0.012, +0.032] on confirmation; in the mirror only those
            # nearer it than the other Syreen, ahead in a cell and behind in
            # none. Against every other ship collecting dealt no more.
            "Utwig": {"specials": ("collect_crew_pods", "syreen_song")},
            "Syreen": {"specials": ("collect_near_crew_pods", "syreen_song")},
        },
    ),
    # Pass 1 at the default perception delay, by the harm ranking: the band
    # runs from 0.7 of the gun's 1,080 reach to all of it, closing in at up
    # to 60, with no recharging; the rear missile homes, so it launches
    # whenever the opponent is in its reach. Against the Vux it closes in to
    # 300-756 at full speed and veers off at 110 degrees rather than running
    # into its limpets. The earlier per-opponent settings (Chmmr, Earthling,
    # Pkunk, Thraddash, Utwig) dealt less harm and were dropped.
    # λ is low: the Spathi is cheap and outruns nearly everything, so a high
    # λ would reward running away.
    "Spathi": ShipBehaviour(
        harm_taken_weight=0.25,
        band=Band(756.0, 1080.0, approach_speed=60.0),
        weapons=(WeaponUse(FIRE_AIMED), WeaponUse(FIRE_LAUNCH)),
        opponents={
            "Vux": {
                "band": Band(300.0, 756.0, approach_speed=math.inf, run_offset=110.0),
            },
            # Pass 2: back-off, farther or off.
            "Chenjesu": {"band": Band(756.0, 1080.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
            "Pkunk": {"band": Band(982.8, 1404.0, approach_speed=60.0)},
            "Utwig": {"band": None, "specials": ("spathi_return_to_gun_range",)},
            # Deployment screens: against the Yehat (block 332) a band at
            # 0.5-0.9 of the rear missile's reach, +0.617 [+0.566, +0.668]
            # and ahead in all four cells, P90 7.8 s against 29.2 s; against
            # the Umgah (block 359) close in to 756 at the base pace, +0.468
            # [+0.400, +0.535], all four cells, P90 8.8 s against 12.1 s.
            "Yehat": {"band": Band(540.0, 972.0)},
            "Umgah": {"band": Band(0.0, 756.0)},
            # The mirror and the Thraddash keep the base band: pass 2
            # dropped it and a recheck went back (cycles; the band ranks
            # better flown together).
        },
    ),
    # Pass 1: the Thraddash, Umgah and Vux run their whole earlier rules as
    # one special, fight for fight as before; their movement is split out in
    # pass 2. λ low for the Thraddash, which outruns most ships on its
    # afterburner; middling for the Umgah, which escapes only by hopping
    # backwards; high for the Vux, slow and unable to run.
    # Pass 2, split from its whole earlier rules and screened by the harm
    # ranking: burning forward from side or rear shots, leading a closing
    # opponent or homing escorts through the trail tail first (holding
    # fire), and dashing in from far off on the afterburner are specials.
    # A predictive band holds 700-1,200, running from a closer before it
    # arrives and closing in below 60; the gun is aimed within its full
    # 1,620, keeping 8 battery for the afterburner. It deals as much harm as
    # the earlier back-off band at 900-1,400 and takes far less, but against
    # the opponents below that earlier band (firing within 1,400) dealt
    # clearly more and is kept. Against a Chmmr, the earlier rule. λ is low:
    # it outruns most ships on its afterburner.
    "Thraddash": ShipBehaviour(
        harm_taken_weight=0.25,
        coast_above_top_speed=True,
        specials=("thraddash_dodge_burn", "thraddash_trail"),
        band=Band(700.0, 1200.0, approach_speed=60.0),
        weapons=(WeaponUse(FIRE_AIMED, reserve=8.0), None),
        opponents={
            **{
                name: {
                    "band": Band(900.0, 1400.0, approach_speed=math.inf, run_offset=110.0, back_off=True),
                    "weapons": (WeaponUse(FIRE_AIMED, range_fraction=1400.0 / 1620.0, reserve=8.0), None),
                }
                # The Spathi: recheck round 1 made the band predictive and
                # round 3 went back (a cycle; back-off ranks better flown
                # together).
                for name in ("Mmrnmrhm", "Spathi", "Thraddash", "Vux")
            },
            # Recheck after the user notes: against the Orz, no band.
            "Orz": {
                "band": None,
                "weapons": (WeaponUse(FIRE_AIMED, range_fraction=1400.0 / 1620.0, reserve=8.0), None),
            },
            # Recheck after the tolerance check: the same band, predictive.
            "ZoqFotPik": {
                "band": Band(900.0, 1400.0, approach_speed=60.0),
                "weapons": (WeaponUse(FIRE_AIMED, range_fraction=1400.0 / 1620.0, reserve=8.0), None),
            },
            "Chmmr": {
                "specials": ("thraddash_dodge_burn", "thraddash_chmmr"),
                "band": None,
                "weapons": (),
            },
            # Pass 2: nearer, off, back-off or farther.
            **dict.fromkeys(("Arilou", "Shofixti"), {"band": Band(490.0, 840.0, approach_speed=60.0)}),
            **dict.fromkeys(("Chenjesu", "KohrAh", "Melnorme", "Mycon"), {"band": None}),
            # Deployment screen (block 361): against the Umgah, a band at
            # 0.5-0.9 of the gun's reach, +0.480 [+0.396, +0.564], ahead in
            # three cells, P90 7.8 s against 9.9 s.
            "Umgah": {"band": Band(810.0, 1458.0)},
            "Earthling": {"band": Band(700.0, 1200.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
            # Farther again after the tolerance check.
            "KzerZa": {"band": Band(1183.0, 2028.0, approach_speed=60.0)},
            # Deployment screens, farther. Against the Utwig (block 261) harm
            # stays near zero (0.019 to 0.026 per deployment); it led on
            # pressure in all four cells, P90 5.75 s against 7.25 s. Against
            # the Syreen (block 164), by the user's choice over pace
            # (2026-11-25): +1.150 [+1.062, +1.237], ahead in all four
            # cells, though the P90 slows from 25.4 s to 26.8 s.
            **dict.fromkeys(("Syreen", "Utwig"), {"band": Band(910.0, 1560.0, approach_speed=60.0)}),
        },
    ),
    # The Umgah against 11 opponents (user note, 2026-11-24): its hop runs
    # started from as far as the battery allowed and seldom landed. Against
    # these a run starts only within 800 or 1,000, and beyond it the Umgah
    # flies in nose first. Each was confirmed on seeds 100-119: clearly
    # ahead on harm dealt against the Slylandro (+1.8 a fight), Vux, Thraddash
    # and Syreen, and on the λ score, harm dealt tied, against the rest.
    # Against the other 13 the earlier rule ranked as well or better.
    "Umgah": ShipBehaviour(
        harm_taken_weight=0.5,
        evade_headings=False,
        shoot_down=False,
        keep_moving=False,
        specials=("umgah_rules",),
        opponents={
            **dict.fromkeys(("Pkunk", "Umgah", "Vux"), {"specials": ("umgah_close_in_800",)}),
            **dict.fromkeys(
                ("Earthling", "Melnorme", "Mycon", "Spathi", "Syreen", "Thraddash"),
                {"specials": ("umgah_close_in_1000",)},
            ),
            # Hop escape screen (play-test notes, 2026-11-28, blocks
            # 12150-12174): hop straight back off a hull closing ahead, and
            # against the Ilwrath and Slylandro also from shots ahead.
            **dict.fromkeys(("Androsynth", "Supox"), {"specials": ("umgah_hop_off_hull", "umgah_rules")}),
            "Ilwrath": {"specials": ("umgah_hop_from_shots", "umgah_hop_off_hull", "umgah_rules")},
            "Slylandro": {"specials": ("umgah_hop_from_shots", "umgah_hop_off_hull", "umgah_close_in_800")},
            "Utwig": {"specials": ("umgah_hop_off_hull", "umgah_close_in_1000")},
        },
    ),
    # Pass 1 at the default perception delay, by the harm ranking: the
    # shield defends against a hit due within 0.2 s or after crew was lost
    # (against the Shofixti also wherever its blast would kill); the bolts
    # are aimed. A back-off band closes in at full speed to 900 and steers
    # 110 degrees off inside 500, nearer than the bolts' 1,080 that
    # approach_range held. The Spathi's return to firing range made this
    # same 500-900 band win against it. Against a Chmmr, keep the earlier
    # rule. Tolerance check: the bolts fire within 15 degrees,
    # in place of 11.25, dealing 13% more. λ is middling: heavy and no
    # faster than most, it can't run.
    "Utwig": ShipBehaviour(
        harm_taken_weight=0.5,
        band=Band(500.0, 900.0, approach_speed=math.inf, run_offset=110.0, back_off=True),
        weapons=(WeaponUse(FIRE_AIMED, tolerance=15.0), WeaponUse(FIRE_DEFEND, threat_seconds=0.2, on_crew_loss=True)),
        opponents={
            "Shofixti": {"specials": ("shield_glory",), "band": None},
            "Chmmr": {"specials": ("utwig_chmmr",), "band": None, "weapons": ()},
            # Pass 2 (and the Shofixti's band): farther, off or predictive.
            **dict.fromkeys(
                ("Androsynth", "Orz", "Thraddash"),
                {"band": Band(650.0, 1170.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
            ),
            **dict.fromkeys(
                ("Ilwrath", "Pkunk", "Slylandro", "Supox", "Syreen", "Utwig"), {"band": None}
            ),
            # No band against the Zoq-Fot-Pik after the tolerance check.
            "ZoqFotPik": {"band": None},
            "Yehat": {"band": Band(500.0, 900.0, approach_speed=60.0)},
            # Recheck round 2: a predictive band at 0.7-1 of the bolts' reach.
            "KzerZa": {"band": Band(756.0, 1080.0, approach_speed=60.0)},
        },
    ),
    "Vux": ShipBehaviour(
        harm_taken_weight=1.0,
        specials=("vux_rules",),
        opponents=dict.fromkeys(
            ("Thraddash", "Spathi"), {"specials": ("vux_intercept", "vux_rules")}
        ),
    ),
    # Pass 1 at the default perception delay, by the harm ranking: the
    # shield defends against a hit due within 0.2 s or after crew was lost;
    # the guns are aimed. A back-off band closes in at full speed to 700,
    # near the guns' 720, and steers 110 degrees off only inside 100, where
    # approach_range backed off inside 504. Against the Shofixti it shields
    # wherever its blast would kill. Pass 3 dropped its earlier Chmmr rule:
    # against the Chmmr's pass 2 band the table defaults dealt clearly more.
    # Tolerance check: the guns fire within 30 degrees, in place of 11.25,
    # dealing half as much again. λ is middling: slow, it can't run.
    "Yehat": ShipBehaviour(
        harm_taken_weight=0.5,
        band=Band(100.0, 700.0, approach_speed=math.inf, run_offset=110.0, back_off=True),
        weapons=(WeaponUse(FIRE_AIMED, tolerance=30.0), WeaponUse(FIRE_DEFEND, threat_seconds=0.2, on_crew_loss=True)),
        opponents={
            # Against the Shofixti, the base band again, by the user's choice
            # of the higher pooled harm (2026-11-25): +0.506 [+0.426,
            # +0.587] over 1,200 deployments (block 162), ahead where the
            # Yehat starts strong but behind where it starts weak; P90 6.3 s
            # against 16.6 s. Pass 3 had dropped the band.
            "Shofixti": {"specials": ("shield_glory",)},
            # Pass 2: predictive, off or farther.
            "Ilwrath": {"band": Band(100.0, 700.0, approach_speed=60.0)},
            "Melnorme": {"band": None},
            # Deployment screen (block 247): the guns fire within 60
            # degrees, +0.383 harm per deployment [+0.220, +0.546], P90
            # 9.46 s against 10.33 s.
            "Slylandro": {
                "band": None,
                "weapons": (
                    WeaponUse(FIRE_AIMED, tolerance=60.0),
                    WeaponUse(FIRE_DEFEND, threat_seconds=0.2, on_crew_loss=True),
                ),
            },
            **dict.fromkeys(
                ("Supox", "Vux"),
                {"band": Band(130.0, 910.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
            ),
            # Pass 3: farther again; after the tolerance check, farther
            # again against the Zoq-Fot-Pik and the base band against the
            # Utwig.
            **dict.fromkeys(
                ("Syreen", "ZoqFotPik"),
                {"band": Band(169.0, 1183.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
            ),
        },
    ),
    # Pass 1 at the default perception delay, by the harm ranking: with the
    # tongue ready, lick when aimed within its reach and lunge at an
    # opponent it can reach within a second (specials); the gun is aimed
    # late, keeping the tongue's 7 battery spare while the tongue can land.
    # Tolerance check: the gun is a table weapon instead, fired within 30
    # degrees (not 11.25) and keeping the tongue's 7 battery spare; it
    # took clearly less harm.
    # Below 30% battery it keeps out of reach; otherwise a back-off band
    # closes in at full speed to the gun's firing range and steers 110 degrees off
    # only inside 100, where approach_range backed off inside 605. Against
    # the Orz it keeps that earlier band. Against the Arilou (user note,
    # 2026-11-24) it doesn't lunge: lunging took it into the laser about
    # eight times a fight. Without it, it deals 0.37 harm a fight to 0.03
    # and takes 0.60 to 4.81 on seeds 100-119; holding just outside the
    # laser's reach as well added nothing. λ is middling: it outruns only
    # the slow ships.
    "ZoqFotPik": ShipBehaviour(
        harm_taken_weight=0.5,
        specials=("zoq_fot_pik_tongue", "zoq_fot_pik_lunge"),
        recharge_battery=3.0,
        band=Band(100.0, SPIT_RANGE, approach_speed=math.inf, run_offset=110.0, back_off=True),
        weapons=(WeaponUse(FIRE_AIMED, tolerance=30.0, reserve=7.0), None),
        opponents={
            "Orz": {"band": Band(604.8, SPIT_RANGE, approach_speed=math.inf, run_offset=110.0, back_off=True)},
            "Arilou": {"specials": ("zoq_fot_pik_tongue",)},
            # Pass 2: nearer or farther.
            "Melnorme": {"band": Band(70.0, 604.8, approach_speed=math.inf, run_offset=110.0, back_off=True)},
            # Against the Chmmr, deployment screen (block 399): the same
            # farther band; harm stays near zero (+0.004 [+0.001, +0.008]),
            # P90 8.0 s against 8.4 s.
            **dict.fromkeys(
                ("ZoqFotPik", "Chmmr"),
                {"band": Band(130.0, 1123.2, approach_speed=math.inf, run_offset=110.0, back_off=True)},
            ),
            # Deferred item: against the Spathi, which keeps its distance,
            # chase it within 600, with no recharging.
            "Spathi": {
                "band": Band(
                    0.0, 600.0, approach_speed=math.inf, inside=BAND_INSIDE_CHASE, run_offset=110.0, back_off=True
                ),
                "recharge_battery": None,
            },
            # Deployment screens (blocks 266, 270): harm stays near zero
            # against both; each led on pressure frames within the pace
            # limit. No recharging against the Yehat; against the
            # Shofixti, close in to 100.
            "Yehat": {"recharge_battery": None, "recharge_resume": None},
            "Shofixti": {"band": Band(0.0, 100.0)},
        },
    ),
}

# Pair settling (2026-11-25 to 2026-11-27, pair_settle2/, seed blocks
# 5000-8249): every pairing and mirror was settled on its own, its two sides
# screened in turn (deployment_screen) against each other's current setting
# until both kept. Each entry is what a pairing's report (*_pair.json)
# changed against the rules above, merged over the ship's overrides against
# that opponent. A mixed confirmation (ahead in one cell, behind in another)
# was promoted when its pooled interval lay above zero. "cap" and "cycle": a
# side reached 4 screens, or a pair of settings recurred, so every pair
# visited was flown on fresh seeds; of those within both sides' pace limits,
# the most harm dealt by both won (if none were, the quickest pace would).
# 127 of the 325 pairings kept both sides' rules and have no entry.
PAIR_SETTLED: dict[str, dict[str, dict[str, Any]]] = {
    "Androsynth": {
        "Chenjesu": {"recharge_battery": None, "band": None},
        "Ilwrath": {"band": Band(1000.0, None, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        "KzerZa": {"recharge_battery": None, "band": None},
        "Mycon": {"recharge_battery": None},
        "Orz": {"band": Band(1000.0, None, inside=BAND_INSIDE_CHASE, run_offset=135.0)},
        # Re-settled after the Umgah's hop screen (2026-11-28, pair_settle_pace/).
        "Umgah": {"weapons": (WeaponUse(FIRE_LAUNCH), None)},
        "Yehat": {"band": Band(0.0, 1000.0)},
        "ZoqFotPik": {"dodge_unseen": True},
    },
    "Arilou": {
        "Androsynth": {"band": Band(200.0, 400.0, approach_speed=60.0, intercept=True)},
        "Arilou": {
            "band": Band(200.0, 400.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Chenjesu": {"weapons": (WeaponUse(FIRE_LAUNCH), WeaponUse(FIRE_DEFEND, threat_seconds=0.1))},
        # Re-settled under the pace-gain rule (2026-11-28, pair_settle_pace/).
        "Druuge": {
            "band": Band(200.0, 400.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Earthling": {  # cap: the most harm within the pace limits
            "band": Band(140.0, 280.0, approach_speed=60.0, intercept=True),
            "weapons": (WeaponUse(FIRE_LAUNCH), WeaponUse(FIRE_DEFEND, threat_seconds=0.1)),
        },
        "Ilwrath": {
            "band": Band(200.0, 400.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
            "weapons": (WeaponUse(FIRE_LAUNCH), WeaponUse(FIRE_DEFEND, threat_seconds=0.1)),
        },
        # Re-settled under the pace-gain rule (2026-11-28, pair_settle_pace/).
        "KohrAh": {"dodge_unseen": True, "band": Band(200.0, 400.0, approach_speed=60.0, intercept=True)},
        "KzerZa": {"weapons": (WeaponUse(FIRE_LAUNCH), WeaponUse(FIRE_DEFEND, threat_seconds=0.1))},
        "Melnorme": {
            "band": Band(200.0, 400.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Mmrnmrhm": {"band": Band(200.0, 400.0, approach_speed=60.0, intercept=True)},
        # Re-settled under the pace-gain rule (2026-11-28, pair_settle_pace/).
        "Mycon": {
            "band": Band(200.0, 400.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        # Re-settled under the pace-gain rule (2026-11-28, pair_settle_pace/).
        "Orz": {
            "band": Band(
                200.0, 400.0, approach_speed=math.inf, inside=BAND_INSIDE_CHASE, run_offset=110.0, back_off=True,
            ),
            "dodge_unseen": True,
            "weapons": (WeaponUse(FIRE_LAUNCH), WeaponUse(FIRE_DEFEND, threat_seconds=0.1)),
        },
        "Pkunk": {"dodge_unseen": True},  # cap: the most harm within the pace limits
        "Slylandro": {"weapons": (WeaponUse(FIRE_LAUNCH), WeaponUse(FIRE_DEFEND, threat_seconds=0.1))},
        "Supox": {"weapons": (WeaponUse(FIRE_LAUNCH), WeaponUse(FIRE_DEFEND, threat_seconds=0.1))},
        "Syreen": {"dodge_unseen": True},
        "Thraddash": {"band": Band(0.0, 320.0)},
        "Utwig": {"dodge_unseen": True},
        "Yehat": {  # cap: the most harm within the pace limits
            "dodge_unseen": True,
            "band": Band(182.0, 364.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
    },
    "Chmmr": {
        # Re-settled under the pace-gain rule (2026-11-28, pair_settle_pace/).
        "Androsynth": {
            "band": Band(
                0.0, 1318.2, approach_speed=math.inf, inside=BAND_INSIDE_FACE, back_off=True, intercept=True,
            ),
        },
        "Chenjesu": {
            "band": Band(0.0, 600.0, approach_speed=math.inf, inside=BAND_INSIDE_FACE, back_off=True, intercept=True),
        },
        "Druuge": {
            "band": Band(0.0, 600.0, approach_speed=math.inf, inside=BAND_INSIDE_FACE, back_off=True, intercept=True),
        },
        "Ilwrath": {
            "band": Band(0.0, 780.0, approach_speed=math.inf, inside=BAND_INSIDE_FACE, back_off=True, intercept=True),
        },
        "Pkunk": {"band": None},
        "Shofixti": {"band": Band(0.0, 600.0, approach_speed=60.0, inside=BAND_INSIDE_FACE)},
        "Slylandro": {"band": None},
        "Supox": {
            "band": Band(0.0, 780.0, approach_speed=math.inf, inside=BAND_INSIDE_CHASE, back_off=True),
            "weapons": (WeaponUse(FIRE_AIMED, tolerance=90.0), None),
        },
        "Syreen": {"band": None},
        "Umgah": {
            "band": Band(0.0, 600.0, approach_speed=math.inf, inside=BAND_INSIDE_FACE, back_off=True, intercept=True),
        },
        "Utwig": {"band": Band(0.0, 600.0, approach_speed=math.inf, inside=BAND_INSIDE_CHASE, back_off=True)},
        "Yehat": {
            "band": Band(
                0.0, 1318.2, approach_speed=math.inf, inside=BAND_INSIDE_FACE, back_off=True, intercept=True,
            ),
        },
    },
    "Druuge": {
        "Chenjesu": {"specials": ("druuge_recoil_escape", "druuge_crew_battery")},
        "Druuge": {"band": Band(0.0, 1728.0)},
        "Melnorme": {
            "band": Band(1512.0, 2160.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Orz": {"band": None},
        "Vux": {"band": Band(0.0, 1512.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
    },
    "Earthling": {
        # Re-settled under the pace-gain rule (2026-11-28, pair_settle_pace/).
        "Chenjesu": {
            "band": Band(
                1000.0, 2160.0, approach_speed=math.inf, inside=BAND_INSIDE_FACE, run_offset=110.0, back_off=True,
                intercept=True,
            ),
        },
        "Earthling": {
            "band": Band(
                1000.0, 2160.0, approach_speed=math.inf, inside=BAND_INSIDE_FACE, run_offset=110.0, back_off=True,
            ),
        },
        "KohrAh": {
            "band": Band(
                1000.0, 2160.0, approach_speed=math.inf, inside=BAND_INSIDE_FACE, run_offset=110.0, back_off=True,
                intercept=True,
            ),
        },
        "KzerZa": {
            "band": Band(
                1000.0, 2160.0, approach_speed=math.inf, inside=BAND_INSIDE_FACE, run_offset=110.0, back_off=True,
            ),
        },
        "Melnorme": {
            "band": Band(
                1000.0, 2160.0, approach_speed=math.inf, inside=BAND_INSIDE_FACE, run_offset=110.0, back_off=True,
            ),
        },
        # Re-settled under the pace-gain rule (2026-11-28, pair_settle_pace/).
        "Mycon": {
            "band": Band(
                1000.0, 2160.0, approach_speed=math.inf, inside=BAND_INSIDE_FACE, run_offset=110.0, back_off=True,
                intercept=True,
            ),
        },
        "Orz": {"band": Band(1000.0, 2160.0, inside=BAND_INSIDE_FACE, run_offset=135.0, intercept=True)},
        "Pkunk": {"band": Band(0.0, 1000.0)},
        "Shofixti": {"band": Band(0.0, 1000.0)},
        "Slylandro": {"band": None},
        "Syreen": {  # cap: the most harm within the pace limits
            "band": Band(
                1000.0, 2160.0, approach_speed=math.inf, inside=BAND_INSIDE_FACE, run_offset=110.0, back_off=True,
            ),
        },
        # Re-settled under the pace-gain rule (2026-11-28, pair_settle_pace/).
        "Vux": {"band": Band(1000.0, 2160.0, inside=BAND_INSIDE_FACE, run_offset=135.0, intercept=True)},
        "ZoqFotPik": {
            "band": Band(
                0.0, 1000.0, approach_speed=math.inf, inside=BAND_INSIDE_CHASE, run_offset=110.0, back_off=True,
            ),
        },
    },
    "Ilwrath": {
        "Chenjesu": {"band": Band(0.0, 300.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        # Re-settled under the pace-gain rule (2026-11-28, pair_settle_pace/).
        "Druuge": {
            "band": Band(0.0, 300.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Ilwrath": {
            "band": Band(0.0, 300.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        # Re-settled under the pace-gain rule (2026-11-28, pair_settle_pace/).
        "KzerZa": {
            "band": Band(0.0, 300.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Melnorme": {"band": Band(0.0, 300.0, approach_speed=60.0)},
        "Mycon": {"band": Band(0.0, 300.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True)},
        "Orz": {"band": Band(0.0, 300.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True)},
        "Pkunk": {"band": Band(0.0, 144.0)},
        # Re-settled after the Umgah's hop screen (2026-11-28, pair_settle_pace/).
        "Umgah": {"band": Band(0.0, 300.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True)},
        "Utwig": {"band": Band(0.0, 300.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True)},
        "Yehat": {"band": Band(0.0, 300.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True)},
    },
    "KzerZa": {
        "Chenjesu": {
            "band": Band(
                0.0, 1000.0, approach_speed=math.inf, inside=BAND_INSIDE_FACE, run_offset=110.0, back_off=True,
                intercept=True,
            ),
        },
        # Re-settled under the pace-gain rule (2026-11-28, pair_settle_pace/).
        "Druuge": {"dodge_unseen": True},
        "Ilwrath": {  # cap: the most harm within the pace limits
            "band": Band(
                0.0, 700.0, approach_speed=math.inf, inside=BAND_INSIDE_CHASE, run_offset=110.0, back_off=True,
            ),
        },
        "KohrAh": {
            "band": Band(
                0.0, 1000.0, approach_speed=math.inf, inside=BAND_INSIDE_FACE, run_offset=110.0, back_off=True,
                intercept=True,
            ),
        },
        "KzerZa": {"band": Band(0.0, 1152.0)},
        "Pkunk": {"weapons": (WeaponUse(FIRE_AIMED, tolerance=30.0), None)},
        "Slylandro": {"weapons": (WeaponUse(FIRE_AIMED, tolerance=30.0), None)},
        "Umgah": {
            "band": Band(
                0.0, 1000.0, approach_speed=math.inf, inside=BAND_INSIDE_FACE, run_offset=110.0, back_off=True,
                intercept=True,
            ),
        },
    },
    "Melnorme": {
        "Chenjesu": {
            "band": Band(800.0, 1400.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Ilwrath": {
            "band": Band(800.0, 1400.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Mmrnmrhm": {
            "band": Band(800.0, 1400.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Orz": {
            "band": Band(1040.0, 1820.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Shofixti": {
            "band": Band(800.0, 1400.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Spathi": {"band": None},
        "Supox": {"band": None},
        "Syreen": {
            "band": Band(800.0, 1400.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Vux": {
            "band": Band(1040.0, 1820.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "ZoqFotPik": {"band": Band(392.0, 686.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
    },
    "Mmrnmrhm": {
        # Re-settled under the pace-gain rule (2026-11-28, pair_settle_pace/).
        "Androsynth": {"band": Band(0.0, 394.8)},
        "Mmrnmrhm": {
            "band": Band(394.8, 564.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Mycon": {
            "band": Band(394.8, 564.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Supox": {"dodge_unseen": True},
    },
    "Mycon": {
        "Earthling": {"specials": ("mycon_retreat_regenerate_below_8",)},
        "Mmrnmrhm": {"specials": ("mycon_save_regenerate_out_of_reach_below_12",)},
        "Orz": {"band": Band(3747.744, 5353.92, approach_speed=60.0)},
        "Spathi": {"specials": ("mycon_save_regenerate_out_of_reach",)},
        "Utwig": {"band": Band(2676.96, 4818.528)},
        "Vux": {"specials": ("mycon_save_regenerate_out_of_reach",)},
        "Yehat": {
            "specials": ("mycon_crossing", "mycon_follow_up", "mycon_save_regenerate_out_of_reach_below_12"),
            "band": Band(3747.744, 5353.92, approach_speed=math.inf, run_offset=110.0, back_off=True),
        },
        "ZoqFotPik": {"dodge_unseen": True},
    },
    "Orz": {
        "Androsynth": {"band": Band(907.2, 1296.0, approach_speed=60.0)},
        # Re-settled under the pace-gain rule (2026-11-28, pair_settle_pace/).
        "Arilou": {"band": Band(490.0, 770.0, approach_speed=60.0, intercept=True)},
        "Chenjesu": {"band": Band(907.2, 1296.0, approach_speed=60.0)},
        "Druuge": {
            "dodge_unseen": True,
            "band": Band(700.0, 1100.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Earthling": {"band": Band(907.2, 1296.0, approach_speed=60.0, intercept=True)},
        "Melnorme": {"band": None},
        "Mmrnmrhm": {
            "band": Band(907.2, 1296.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Orz": {"band": Band(907.2, 1296.0, approach_speed=60.0)},
        "Thraddash": {
            "band": Band(907.2, 1296.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Utwig": {"band": Band(907.2, 1296.0, approach_speed=60.0, intercept=True)},
        "Yehat": {"dodge_unseen": True, "band": Band(490.0, 770.0, intercept=True)},
        "ZoqFotPik": {  # cap: the most harm within the pace limits
            "band": Band(1533.168, 2190.24, approach_speed=math.inf, run_offset=110.0, back_off=True),
        },
    },
    "Pkunk": {
        "Arilou": {  # cap: the most harm within the pace limits
            "band": Band(150.0, 350.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
            "weapons": (WeaponUse(FIRE_AIMED, tolerance=90.0), None),
        },
        "Chmmr": {"band": Band(195.0, 455.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        "Earthling": {
            "band": Band(195.0, 455.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Ilwrath": {
            "band": Band(253.5, 591.5, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "KohrAh": {"band": Band(253.5, 591.5, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        "Mmrnmrhm": {
            "band": Band(150.0, 350.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Mycon": {
            "band": Band(150.0, 350.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Slylandro": {"band": None},
        "Supox": {  # cap: the most harm within the pace limits
            "band": Band(195.0, 455.0, approach_speed=math.inf, run_offset=110.0, back_off=True),
        },
        "Syreen": {"band": Band(150.0, 350.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        "Thraddash": {
            "band": Band(150.0, 350.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Umgah": {
            "band": Band(195.0, 455.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Vux": {"band": Band(195.0, 455.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        "Yehat": {"weapons": (WeaponUse(FIRE_AIMED, tolerance=90.0), None)},
        "ZoqFotPik": {  # cap: the most harm within the pace limits
            "dodge_unseen": True,
            "band": Band(
                150.0, 350.0, approach_speed=math.inf, inside=BAND_INSIDE_CHASE, run_offset=110.0, back_off=True,
            ),
        },
    },
    "Shofixti": {
        "Chenjesu": {"band": Band(280.0, 490.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        "Druuge": {
            "dodge_unseen": True,
            "band": Band(400.0, 700.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Earthling": {
            "band": Band(400.0, 700.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Ilwrath": {
            "recharge_battery": None,
            "recharge_resume": None,
            "band": Band(520.0, 910.0, approach_speed=60.0),
        },
        "KzerZa": {
            "band": Band(
                400.0, 700.0, approach_speed=math.inf, inside=BAND_INSIDE_CHASE, run_offset=110.0, back_off=True,
            ),
        },
        "Mmrnmrhm": {
            "band": Band(400.0, 700.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Mycon": {"recharge_battery": None, "recharge_resume": None},
        "Orz": {
            "band": Band(
                400.0, 700.0, approach_speed=math.inf, inside=BAND_INSIDE_CHASE, run_offset=110.0, back_off=True,
            ),
        },
        "Shofixti": {"band": Band(0.0, 691.2)},
        "Slylandro": {"band": Band(0.0, 691.2, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        "Spathi": {"band": Band(520.0, 910.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        "Syreen": {  # cap: the most harm within the pace limits
            "band": Band(
                400.0, 700.0, approach_speed=math.inf, inside=BAND_INSIDE_CHASE, run_offset=110.0, back_off=True,
            ),
        },
        "Thraddash": {
            "band": Band(400.0, 700.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Utwig": {  # cap: the most harm within the pace limits
            "band": Band(280.0, 490.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Vux": {"band": Band(280.0, 490.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True)},
        "Yehat": {
            "band": Band(
                520.0, 910.0, approach_speed=math.inf, inside=BAND_INSIDE_CHASE, run_offset=110.0, back_off=True,
            ),
        },
    },
    "Slylandro": {
        "Androsynth": {
            "band": Band(195.0, 390.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Arilou": {
            "band": Band(150.0, 300.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Chenjesu": {
            "dodge_unseen": True,
            "band": Band(150.0, 300.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Chmmr": {
            "band": Band(150.0, 300.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Druuge": {
            "dodge_unseen": True,
            "band": Band(
                150.0, 300.0, approach_speed=math.inf, inside=BAND_INSIDE_CHASE, run_offset=110.0, back_off=True,
                intercept=True,
            ),
        },
        "Earthling": {"band": Band(150.0, 300.0, approach_speed=60.0, intercept=True)},
        "KohrAh": {
            "band": Band(
                150.0, 300.0, approach_speed=math.inf, inside=BAND_INSIDE_CHASE, run_offset=110.0, back_off=True,
            ),
        },
        "KzerZa": {
            "dodge_unseen": True,
            "band": Band(150.0, 300.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Mmrnmrhm": {
            "band": Band(150.0, 300.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Mycon": {
            "band": Band(
                150.0, 300.0, approach_speed=math.inf, inside=BAND_INSIDE_CHASE, run_offset=110.0, back_off=True,
                intercept=True,
            ),
        },
        "Pkunk": {
            "band": Band(105.0, 210.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Shofixti": {"dodge_unseen": True, "band": Band(195.0, 390.0, approach_speed=60.0)},
        "Supox": {"dodge_unseen": True},
        "Syreen": {
            "band": Band(
                150.0, 300.0, approach_speed=math.inf, inside=BAND_INSIDE_CHASE, run_offset=110.0, back_off=True,
            ),
        },
        "Thraddash": {
            "band": Band(150.0, 300.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Umgah": {"band": Band(253.5, 507.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        "Utwig": {
            "band": Band(
                150.0, 300.0, approach_speed=math.inf, inside=BAND_INSIDE_CHASE, run_offset=110.0, back_off=True,
            ),
        },
        "Vux": {"band": Band(150.0, 300.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True)},
        "ZoqFotPik": {"dodge_unseen": True},  # cap: the most harm within the pace limits
    },
    "Spathi": {
        # Allow room to turn out of the tractor pull before the laser pass.
        "Chmmr": {
            "band": Band(950.0, 1150.0, approach_speed=35.0),
            "satellite_band": Band(1150.0, 1400.0, approach_speed=35.0),
            "satellite_band_above": 1,
            "late_specials": ("spathi_escort_fire",),
        },
        # Re-settled under the pace-gain rule (2026-11-28, pair_settle_pace/).
        "Druuge": {
            "band": Band(756.0, 1080.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
            "dodge_unseen": True,
        },
        "Earthling": {"band": Band(0.0, 756.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        "KohrAh": {"band": Band(756.0, 1080.0, approach_speed=60.0, intercept=True)},
        "KzerZa": {"band": Band(756.0, 1080.0, approach_speed=60.0, intercept=True)},
        "Melnorme": {"band": Band(756.0, 1080.0, approach_speed=60.0, intercept=True)},
        # Re-settled under the pace-gain rule (2026-11-28, pair_settle_pace/).
        "Mmrnmrhm": {"band": Band(0.0, 756.0)},
        "Mycon": {"band": Band(756.0, 1080.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        "Slylandro": {"band": Band(982.8, 1404.0, approach_speed=60.0)},
        "Spathi": {
            "band": Band(0.0, 756.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Vux": {"band": Band(390.0, 982.8, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True)},
    },
    "Supox": {
        "Androsynth": {"band": Band(0.0, 400.0)},
        "Chenjesu": {"dodge_unseen": True, "band": Band(280.0, 490.0, outside_reach_margin=150.0, reach_cap=0.95)},
        "Ilwrath": {"band": Band(982.8, 1404.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        "KohrAh": {"dodge_unseen": True},
        "KzerZa": {"band": None},
        "Melnorme": {"band": Band(0.0, 280.0)},
        "Mmrnmrhm": {"band": Band(0.0, 400.0)},
        "Mycon": {"band": Band(0.0, 400.0)},
        "Orz": {"band": Band(520.0, 910.0, outside_reach_margin=150.0, reach_cap=0.95)},
        "Shofixti": {"band": Band(982.8, 1404.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        "Slylandro": {"band": None},
        "Syreen": {"band": None},
        "Umgah": {"band": None},
        "Utwig": {"band": Band(0.0, 280.0)},
        "ZoqFotPik": {  # cap: the most harm within the pace limits
            "dodge_unseen": True,
            "band": Band(520.0, 910.0, outside_reach_margin=150.0, reach_cap=0.95),
        },
    },
    "Syreen": {
        "Arilou": {"weapons": (WeaponUse(FIRE_AIMED, tolerance=30.0), None)},
        "Chenjesu": {
            "recharge_battery": None,
            "band": Band(
                200.0, 600.0, approach_speed=math.inf, inside=BAND_INSIDE_CHASE, run_offset=110.0, back_off=True,
            ),
        },
        "Chmmr": {
            "band": Band(200.0, 600.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Druuge": {
            "band": Band(200.0, 600.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Ilwrath": {"band": Band(338.0, 1014.0, approach_speed=60.0)},
        "KohrAh": {
            "band": Band(
                260.0, 780.0, approach_speed=math.inf, inside=BAND_INSIDE_CHASE, run_offset=110.0, back_off=True,
            ),
        },
        "KzerZa": {
            "band": Band(
                200.0, 600.0, approach_speed=math.inf, inside=BAND_INSIDE_CHASE, run_offset=110.0, back_off=True,
            ),
        },
        "Melnorme": {"band": Band(140.0, 420.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        "Mmrnmrhm": {
            "band": Band(260.0, 780.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Mycon": {
            "band": Band(200.0, 600.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Pkunk": {"band": None, "weapons": (WeaponUse(FIRE_AIMED, tolerance=30.0), None)},
        "Slylandro": {"weapons": (WeaponUse(FIRE_AIMED, tolerance=30.0), None)},
        "Supox": {"band": None},
        "Syreen": {"band": Band(140.0, 420.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        "Utwig": {
            "band": Band(260.0, 780.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Vux": {
            "band": Band(338.0, 1014.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
    },
    "Thraddash": {
        "Androsynth": {"band": None},
        "Chenjesu": {"dodge_unseen": True},
        # Re-settled under the pace-gain rule (2026-11-28, pair_settle_pace/).
        "Druuge": {"band": None},
        "KohrAh": {"dodge_unseen": True},
        "Pkunk": {"band": Band(490.0, 840.0, approach_speed=60.0)},
        "Spathi": {"band": None},
        "Vux": {"band": None},
        "ZoqFotPik": {"band": Band(900.0, 1400.0, approach_speed=60.0, inside=BAND_INSIDE_CHASE)},
    },
    "Umgah": {
        "Earthling": {"specials": ("umgah_rules",)},
    },
    "Utwig": {
        "Androsynth": {"weapons": (WeaponUse(FIRE_AIMED, tolerance=30.0), WeaponUse(FIRE_DEFEND, on_crew_loss=True))},
        "Arilou": {
            "band": Band(500.0, 900.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Chenjesu": {
            "band": Band(500.0, 900.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Druuge": {
            "band": Band(650.0, 1170.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "KohrAh": {
            "band": Band(500.0, 900.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Melnorme": {
            "band": Band(500.0, 900.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Mmrnmrhm": {
            "band": Band(500.0, 900.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Orz": {"band": None},
        "Pkunk": {  # cap: the most harm within the pace limits
            "weapons": (WeaponUse(FIRE_AIMED, tolerance=30.0), WeaponUse(FIRE_DEFEND, on_crew_loss=True)),
        },
        "Slylandro": {"weapons": (WeaponUse(FIRE_AIMED, tolerance=30.0), WeaponUse(FIRE_DEFEND, on_crew_loss=True))},
        "Spathi": {"band": None},
        "Umgah": {
            "band": Band(650.0, 1170.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Utwig": {"band": Band(0.0, 864.0)},
        "Yehat": {
            "band": None,
            "weapons": (WeaponUse(FIRE_AIMED, tolerance=30.0), WeaponUse(FIRE_DEFEND, on_crew_loss=True)),
        },
    },
    "Yehat": {
        "Arilou": {  # cap: the most harm within the pace limits
            "band": Band(
                130.0, 910.0, approach_speed=math.inf, inside=BAND_INSIDE_CHASE, run_offset=110.0, back_off=True,
            ),
        },
        "Chmmr": {
            "band": Band(169.0, 1183.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Druuge": {
            "band": Band(100.0, 700.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Earthling": {
            "band": Band(
                100.0, 700.0, approach_speed=math.inf, inside=BAND_INSIDE_CHASE, run_offset=110.0, back_off=True,
            ),
        },
        "Ilwrath": {"band": Band(130.0, 910.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        "Mmrnmrhm": {
            "band": Band(130.0, 910.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Mycon": {
            "specials": ("yehat_range_intercept",),
            "band": Band(
                100.0, 700.0, approach_speed=math.inf, inside=BAND_INSIDE_CHASE, run_offset=110.0, back_off=True,
            ),
        },
        "Orz": {"band": Band(130.0, 910.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        "Pkunk": {
            "band": Band(169.0, 1183.0, approach_speed=math.inf, run_offset=110.0, back_off=True),
            "weapons": (WeaponUse(FIRE_AIMED, tolerance=60.0), WeaponUse(FIRE_DEFEND, on_crew_loss=True)),
        },
        "Shofixti": {
            "band": Band(130.0, 910.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Spathi": {
            "band": Band(100.0, 700.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Syreen": {  # cap: the most harm within the pace limits
            "band": Band(169.0, 1183.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Umgah": {"band": Band(130.0, 910.0, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        "Utwig": {
            "band": Band(100.0, 700.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Vux": {"band": Band(130.0, 910.0, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True)},
    },
    "ZoqFotPik": {
        "Androsynth": {"recharge_battery": None},
        "Chenjesu": {"dodge_unseen": True},
        "Chmmr": {"band": Band(169.0, 1460.16, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        "Druuge": {
            "band": Band(100.0, SPIT_RANGE, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Earthling": {"band": Band(0.0, 100.0, intercept=True)},
        "Ilwrath": {
            "band": Band(100.0, SPIT_RANGE, approach_speed=60.0, intercept=True),
            "weapons": (WeaponUse(FIRE_AIMED, tolerance=30.0), None),
        },
        "KohrAh": {"band": Band(70.0, 604.8, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        "KzerZa": {"band": Band(70.0, 604.8, approach_speed=math.inf, run_offset=110.0, back_off=True)},
        "Melnorme": {"recharge_battery": None, "band": Band(0.0, 70.0)},
        "Mmrnmrhm": {
            "recharge_battery": None,
            "band": Band(100.0, SPIT_RANGE, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
            "weapons": (WeaponUse(FIRE_AIMED, tolerance=30.0), None),
        },
        "Mycon": {
            "band": Band(
                100.0, SPIT_RANGE, approach_speed=math.inf, inside=BAND_INSIDE_CHASE, run_offset=110.0, back_off=True,
                intercept=True,
            ),
        },
        "Pkunk": {"band": None},  # cap: the most harm within the pace limits
        "Shofixti": {"weapons": (WeaponUse(FIRE_AIMED, tolerance=30.0), None)},
        "Slylandro": {  # cap: the most harm within the pace limits
            "recharge_battery": None,
            "band": None,
            "weapons": (WeaponUse(FIRE_AIMED, tolerance=60.0), None),
        },
        "Supox": {  # cap: the most harm within the pace limits
            "band": Band(70.0, 604.8, approach_speed=math.inf, run_offset=110.0, back_off=True),
            "weapons": (WeaponUse(FIRE_AIMED, tolerance=30.0), None),
        },
        "Syreen": {  # cap: the most harm within the pace limits
            "recharge_battery": None,
            "band": Band(70.0, 604.8, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
            "weapons": (WeaponUse(FIRE_AIMED, tolerance=30.0), None),
        },
        "Umgah": {
            "band": Band(100.0, SPIT_RANGE, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
            "weapons": (WeaponUse(FIRE_AIMED, tolerance=30.0), None),
        },
        "Utwig": {
            "band": Band(100.0, SPIT_RANGE, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "Vux": {
            "recharge_battery": None,
            "band": Band(130.0, 1123.2, approach_speed=math.inf, run_offset=110.0, back_off=True),
            "weapons": (WeaponUse(FIRE_AIMED, tolerance=30.0), None),
        },
        "Yehat": {
            "band": Band(100.0, SPIT_RANGE, approach_speed=math.inf, run_offset=110.0, back_off=True, intercept=True),
        },
        "ZoqFotPik": {"weapons": (WeaponUse(FIRE_AIMED, tolerance=30.0), None)},
    },
}


def _with_pair_settled(
    table: dict[str, ShipBehaviour], settled: Mapping[str, Mapping[str, Mapping[str, Any]]]
) -> dict[str, ShipBehaviour]:
    """``table`` with each ship's pair-settled fields merged over its
    overrides against each opponent."""

    merged = dict(table)
    for ship, against in settled.items():
        entry = merged.get(ship, DEFAULT_BEHAVIOUR)
        opponents = dict(entry.opponents)
        for opponent, changes in against.items():
            opponents[opponent] = {**opponents.get(opponent, {}), **changes}
        merged[ship] = replace(entry, opponents=opponents)
    return merged


SHIP_BEHAVIOURS = _with_pair_settled(SHIP_BEHAVIOURS, PAIR_SETTLED)

# (id of the base entry, opponent) -> (base entry, entry with the overrides
# applied). The base is kept so a reused id is never served stale.
_AGAINST: dict[tuple[int, str], tuple[ShipBehaviour, ShipBehaviour]] = {}


def ship_behaviour(
    ship_name: str | None,
    opponent: str | None = None,
    entry: ShipBehaviour | None = None,
) -> ShipBehaviour:
    """The ship's behaviour, with its overrides against ``opponent`` applied.

    ``entry`` replaces the ship's table entry, for flying candidate
    settings in the arena.
    """

    base = entry if entry is not None else SHIP_BEHAVIOURS.get(str(ship_name), DEFAULT_BEHAVIOUR)
    overrides = base.opponents.get(str(opponent)) if opponent is not None else None
    if not overrides:
        return base
    key = (id(base), str(opponent))
    cached = _AGAINST.get(key)
    if cached is None or cached[0] is not base:
        cached = (base, replace(base, **overrides))
        _AGAINST[key] = cached
    return cached[1]
