# Ship mechanics and damage avoidance

2026-12-13 · Reference checkout `a7b1b19c` · **Stages 1–15 complete**

The goal is to correct nine differences from The Ur-Quan Masters (UQM)
and help ships avoid preventable losses while retaining their ability to
fight. Stages 1–9 use the audit's numbering. Stages 10–15 follow the
defense review's priority order. Each stage can be requested separately.
The proposed order puts mechanics first so pilots learn and evaluate the
rules they will fly under.

| Stages | Deliverable | Completion criterion |
|---|---|---|
| 1–9 | Battle rules and matching predictions | Reproducible agreement with the specified behavior |
| 10–14 | Individual defensive decisions | Reproduce the failure, compare alternatives and record the decision per matchup |
| 15 | Coordinated defense across all 25 ships | Verify interactions, fleet results, regressions and decision cost |

## Scope and existing requirements

- The nine explicit corrections below revise the earlier scope of
  [Coded pilots](CODED_PILOTS_SPEC.md) that kept battle rules fixed.
  The audit found unintended differences that also affect range, pursuit
  and defensive timing. Preserve unrelated StarAI behavior, including
  gun placement (except for the [reflection audit](#reflection-audit)),
  heading resolution and [deployed unit rules](BATTLE_AND_TRAINING_REVIEW_SPEC.md#deployed-units-2026-12-13).
  Use the local reference under `uqm_src/sc2/src/uqm/ships/`. Reference
  paths below are relative to that directory.
- Keep [PPO D15](PPO_TRAINING_SPEC.md#d15-shields-and-units-heading-home)
  as the control for unit readiness, bypass effects and paid protection.
  Stages 11 and 14 explicitly test an exception to Utwig's restriction on
  evasion while charged. A safe interception may conserve its last charge
  or let it fire during a gap. Preserve the current default until measured.
- Follow [Pilot effectiveness](PILOT_EFFECTIVENESS_SPEC.md) for the
  teacher freeze, harm 4, paired comparisons, schema 15, warp-in and
  high-speed starts. Keep frozen experiments reproducible. Evaluate new
  tactics separately before adopting them. Retain the existing gravity
  assist decisions. Preserve the action space, scoring, saved pilots and
  training state. This plan schedules no training, promotion or packaging.

## Reflection audit

2026-12-17. Before training on reflected examples, remove fixed lateral
errors. This revises the earlier placement freeze, including the X-form
launch pair in stage 4. Keep longitudinal offsets, firing angles, range,
shot order and the integer catalog. Put a lone forward or rear gun on
the centerline. For a pair, round half its separation to the nearest
integer, outward on a tie. The reference Pkunk and VUX weapons start
on axis. Yehat and Utwig use equal opposing transverse offsets.

Checked all 25 ships against actual heading-zero assets. The changed
lateral offsets in world units are as follows.

| Mounts | New offsets |
|---|---|
| Androsynth, Ilwrath, Kzer-Za, Mycon, Shofixti primary, both Thraddash weapons, VUX limpet | 0 |
| Kzer-Za fighters | ±34 |
| Mmrnmhrm X-form and Y-wing | ±49 and ±12 |
| Pkunk | 0, ±54 |
| Utwig | ±18, ±46, ±63 |
| Yehat | ±34 |

Original's Y-wing forecast now uses its own 48-unit half-width.
VUX primary and the fighter's own laser were already centered. No
mount changes for Arilou, Chenjesu, Chmmr, Druuge, Earthling, Kohr-Ah,
Melnorme, Orz, Slylandro, Spathi, Supox, Syreen, Umgah or Zoq-Fot-Pik.
The interception test's crossing follows the Yehat's left gun one unit
inward to retain its five-unit separation. Earlier stage results describe
the old layout.

An Androsynth bubble aligned with or facing away from the target draws
the side of its random offset, using that side for the initial turn too.
Lightning draws the side of a three-step turn for an exact half-turn.
Use the existing seeded battle RNG. Keep randomized formation, orbit,
confusion and other steering tie choices. Keep art, mask contacts,
rounding and simultaneous control handling. These changes target
systematic bias. They do not require frame-identical reflected battles.

### Combat reference after the corrections

On `8c5136ec` (game prefix `cf1ea96435c2c432`), ran
`.venv\Scripts\python.exe -B -m work.ppo.reflection_benchmark --workers 22`
with one thread each for OpenBLAS, MKL and OpenMP. Each pilot flew
200 deployments against Coded (25 ships × four strengths × seeds
78900–78901, 50 s cap, standard starts and delay). Harm 4 dealt per
deployment and paired 95% intervals follow. These measure pilot
differences under the corrected rules. They cannot isolate the effect of
the placement changes or predict the benefit of training on reflections.

| Ship | Coded | Released | Released minus Coded |
|---|---:|---:|---:|
| Yehat | 2.088 | 2.477 | +0.389 [0.191, 0.587] |
| VUX | 0.465 | 1.202 | +0.737 [0.527, 0.947] |
| Pkunk | 1.345 | 2.527 | +1.182 [0.975, 1.389] |
| Chmmr | 2.289 | 2.755 | +0.466 [0.260, 0.672] |

The four installed release slots were read only. The local record under
`work/measurements/ppo/reflection/benchmark` includes weight identities,
every deployment, per-cell intervals and empty losses.

## Mechanics verification for stages 1–9

For each correction, first capture the current behavior in a focused
source-level case. Record UQM's constants, unit conversion and update
order. Use simulation ticks at 24 Hz and StarAI world units throughout.
Exercise actual movement, hit detection and expiry, including the last
tick available for a hit. Distinguish path length, straight-line reach,
gun offset and any conservative firing margin the pilot chooses.

Keep Fight mode and the headless arena consistent. Check the relevant
catalog entries, launch geometry, observations, coded range and lead
calculations, threat paths, shot outcomes and pressure predictions.
For changing speeds, check remaining travel at multiple ages. Review
hard-coded ranges and waits, including matchup overrides, separately
from intentional tactical margins. Update affected characterization tests
and document any change to an earlier requirement. Keep unrelated ships
and abilities as controls. Mechanics acceptance depends on fidelity even
when a corrected ship performs worse.

### Stage 1. Earthling nuke acceleration

The current `EarthlingA1` stays at 40 throughout its 60-tick life, giving
2,400 units of nominal travel. Follow `human/human.c` (`nuke_preprocess`).
Launch at 40, increase speed by 4 each tick to 80 and hold that cap.
Accelerate between tracking turns as well as on a turn. Preserve the
tracking cadence, lifetime, lack of inherited velocity and ability to
hit the launching ship.

Check the speed trace from launch through the cap, a straight flight
of about 4,500 units, a turning pursuit, a receding target and a launch
from a fast cruiser. Record exactly which movement segments can collide.
Use the speed curve for interception and evasion. Recheck the cruiser's
launch restraint and point-defense reserve at the corrected reach.

### Stage 2. Orz howitzer velocity

In `abilities.json`, `OrzA1` currently has `parent_vel = 1.0`. Match
`orz/orz.c` by giving the round zero inherited velocity. Fire from the
moving turret at the correct bearing. With identical muzzle position and
bearing, compare stationary, forward, reverse and transverse motion.
The initial world velocity must agree in all four cases. Check a rotated
turret, lead while drifting and the existing marine controls.

### Stage 3. Melnorme confusion pulse velocity

Apply the same zero-inheritance rule to `MelnormeA2` only. Its current
`parent_vel` is 1.0. Compare the pulse launch in `melnorme/melnorme.c`.
Repeat the moving-launch checks from stage 2 and verify pulse arrival,
shield bypass, confusion duration and follow-up timing. Retain the
charged primary's own attachment and release behavior.

### Stage 4. Laser reach from the existing guns

**Keep measuring each beam from its configured gun point.** Match the
final unobstructed tip relative to the ship center. Account for the
gun's actual offset and beam direction when deriving the segment length.
Adding the full target distance to an already forward muzzle would count
the offset twice. Keep visual trimming at the hull separate from collision
geometry.

| Laser | Audited current reach | Required final reach | Reference |
|---|---:|---:|---|
| Arilou | 400 | 436 | `arilou/arilou.c` |
| VUX | ≈689 | 648 | `vux/vux.c` |
| Mmrnmhrm X-form (`MmrnmrhmXFormA1`) | 564 | 580 | `mmrnmhrm/mmrnmhrm.c` |
| Chmmr | ≈674 | Keep existing match to ≈672 | `chmmr/chmmr.c` |
| Earthling point defense | 400 | Keep 400 | `human/human.c` |

Verify Arilou auto-aim off the nose, VUX's forward muzzle and both
X-form wing guns converging at the same tip. UQM's X-form includes a
16-unit forward offset in addition to 564. Keep the Y-wing unchanged.
Test axial and diagonal headings, wraparound, obstacles and targets
just inside and outside reach. Check rendered endpoints, collision
segments and pilot range estimates against the same geometry.

### Stage 5. VUX limpets on low-increment ships

Replace the flat 8 in the low-increment branch of `SpaceShip.attach_limpet`
with twice the thrust increment, as in `vux/vux.c`. With a limpet attached
and an increment of 4 or less, preserve that increment. The top thrust
rating becomes 6 for Earthling, normal Androsynth and Chenjesu, 4 for
Druuge, and 8 for an increment of 4. Keep the existing higher-increment
branch and wait penalties outside this correction.

Check zero, one and repeated attachments, reset, and transitions into
and out of forms. Cover the separate penalty calculations in Androsynth
and Mmrnmrhm. Retain each form's limpet state. Verify observed speed
ratings and predicted movement. Keep external impulses, including
Druuge recoil, distinct from the engine's thrust rating.

### Stage 6. Zoq-Fot-Pik spit deceleration

Follow `zoqfot/zoqfot.c` (`spit_preprocess`). The wait of 2 produces
three ticks per speed stage. Replace the current two-tick cadence.
For ten movement ticks the nominal trace is 96 × 3, 88 × 3, 80 × 3,
then 72 × 1. Straight travel should be 864 units instead of 816.
Keep the single randomized deflection at the first speed change,
the selected visual variant and zero inherited velocity. Test the
straight trace and both deflection directions, expiry and the farthest
collidable segment. Recheck aiming and distance choices in stage 13.

### Stage 7. Umgah consecutive reverse zips

The current `a2_wait = 1` spaces zips two ticks apart. In `umgah/umgah.c`,
postprocessing clears the special counter in the activation tick.
Allow one zip on every consecutive eligible tick with held special
input. Preserve the thrust-wait check, energy cost per zip, ordinary
input rules, collision handling and velocity reset after each zip.

Test consecutive held inputs, release, blocked thrust, insufficient
energy, simultaneous cone use and a collision during a run. Compare
the pilot's predicted zip count, distance and timing with live movement.
Check both the shared evasion projection and Umgah's approach rules.

### Stage 8. Slylandro lightning segment length

Match `slylandr/slylandr.c`. Each segment spans 16–140 units inclusive,
up from 16–128. Check the UQM draw in display units (4 through 35)
and its conversion to world units. Preserve segment count, direction
logic, damage and interruption on contact. Exercise both endpoints with
controlled draws, repeat a seeded bolt and check collision and drawing.
Distinguish the total possible length from a bent bolt's actual reach.

### Stage 9. Chmmr tractor pull point

The current `ChmmrA2` pulls toward the muzzle. Follow `chmmr/chmmr.c` by
aiming the pull at a point 272 units ahead of the ship center along its
heading (600 / 3 + 72). Compute the wrapped vector from the target to
that point. Keep pulse timing, mass scaling, visibility and inertia
checks. Leave the primary laser geometry alone.

Test a lateral target, a target between the muzzle and the new point,
one beyond the point, exact coincidence, rotation and wraparound.
Verify the impulse direction and magnitude, safe zero distance and
visual direction. Recheck tractor use and escape predictions on both
sides of the matchup.

## Defensive decisions

The following stages are experiments except where a deterministic test
demonstrates an error in prediction or control timing. Keep simulator
rules fixed within each comparison. The [review evidence](#review-evidence)
predates the nine corrections. Refresh affected baselines before drawing
conclusions from new trials.

### Stage 10. Yehat shield timing

The coded trigger looks ahead 0.2 seconds plus one decision tick.
The fighter estimate assumes stationary ships. A retreating Yehat can
spend three energy while still outside laser reach. A second problem
occurs when the current shield expires during object updates, before
collision resolution.

- Reproduce the stationary case with fighter shots on ticks 3 and 11.
  Activation on tick 1 misses the second hit. Activation on tick 2 should
  cover both with one ten-tick shield. Check the final protected tick,
  refresh when contact is unavoidable and no repeated payment while safe.
- Compare the control, a two-tick fighter trigger, motion-aware reach,
  and renewal only when needed. Estimate the next volley using visible
  readiness, relative motion, flank approach, the off-station wait and
  the eight-tick cooldown. Include return fire and multiple fighters.
- Keep incoming cannon shots, boarders and other shieldable threats
  independent of the fighter trigger. Protect the necessary shield
  energy even when evasion has already requested primary fire. Verify
  actual action order when both buttons are pressed.
- Record unused activations, energy, hits on expiry, crew lost to
  fighters and cannon separately, interceptions and useful firing time.

### Stage 11. Utwig battery management and trained pilot diagnosis

Utwig cannot fire while shielding. A volley is free, a shield costs
energy to raise and sustain, and absorbed damage replenishes energy.
Losing the last charge with the shield down can permanently disarm it.

- Compare normal, intermediate, one-point and depleted starts. Track
  the six-tick drain, twelve-tick cycle, pending absorption and the
  remaining protection at zero. Preserve a paid last chance to absorb
  a shot. Test release and immediate reactivation around a firing gap.
- Compare the existing rule with later fighter protection at low energy,
  safe free volleys and deliberate absorption of valuable hits. Include
  overlapping fighters and cannon fire, Chmmr lasers and threats that
  bypass shields. Check whether the planned shot actually launches.
- Compare the coded teacher and installed User-Trained pilot on matched
  observations and deployments. Classify hits by available and pending
  charge, shield release, missed timing, positioning and competing fire.
  Measure permanent shield losses, absorbed energy, firing opportunities
  and damage by source. Diagnose whether the teacher can demonstrate a
  better action. A forced shield override is a diagnostic only.

### Stage 12. Druuge recoil as a movement choice

Preserve the current special and interception planner as controls. The
special normally requires closing objects within 500 and every nearby
danger ahead. Only selected matchups include a closing hull within 300.
The existing interception path already includes recoil when aiming at a
threat. Test firing purely for displacement, including a lateral escape
where the round is unlikely to hit.

Compare coasting, thrust, ordinary aimed fire, interception and firing
now or after a feasible turn. Start with a 15-tick comparison of coasting
and immediate recoil. Project the actual impulse (24, capped at 96),
current drift, cooldown, planet clearance, wraparound, follow-up threats
and time to regain aim. Account for four battery per shot and subsequent
crew spent in the furnace. Preserve computer-control restrictions.

Test fighters, DOGIs, limpets, homing and straight projectiles, closing
hulls and mixed bearings. Include Kzer-Za, Chenjesu, VUX, Mycon, Druuge,
Earthling, Androsynth and the existing close-escape matchups. Report
contacts, drain, fighter hits, direct crew damage, furnace losses,
planet impacts, survival and return to useful fire separately.

### Stage 13. Shofixti blast avoidance

Predict the lethal radius from current crew and the full 720-unit blast
reach. Allow for closing speed, turn time, blast origin, protection and
the possibility of detonation when Shofixti itself is about to die.
Do not rely on observing a projectile before an instant attack.

| Defender | Compare against its current approach |
|---|---|
| Arilou | Reserve teleport energy and escape a lethal detonation. Test a follow-up attack and measure prolonged fights without output. |
| Zoq-Fot-Pik | Try a 740–865 standoff, disable the tongue lunge and free the primary's seven-energy reserve. Separate the effects of distance, lunge and reserve. |
| Syreen | Test the same standoff and choose when closing to sing is worth the risk. |
| Pkunk | Test an earlier turn across the approach and side-gun fire. Include rebirth and repeated contacts. |
| Umgah | Test an earlier reverse zip, cone coverage and disengagement before committing. Use stage 7 timing. |
| Other ships | Screen lethal approaches across the fleet, including weak starts, shield timing, firing from outside reach and recoil escapes. |

Count blast damage, early losses with no output, survival, harm dealt,
quiet time and successful follow-ups. Keep the existing attribution of
self-destruction. Surviving an enemy sacrifice can be valuable even
when it awards no harm. Report that trade-off explicitly.

### Stage 14. Intercept fighters with real gun geometry

The shared planner approximates an interception with a shot from the
ship center and treats entering fighter laser range as a hit. A fighter
inside range may still be reloading. Model the earliest actual attack
and compare it with the first feasible interception from each gun.

- Start with Yehat's twin guns and Utwig's six parallel bolts. Use
  actual muzzle offsets, heading steps, turn credits, readiness, flight
  time, expiry, collision size and projectiles already in flight.
  Account for obstacles, changes in formation and simultaneous threats.
- Reproduce a visible fighter 260 units directly ahead of a stationary
  defender. In the review's fixed-heading case, a shot on tick 1 killed
  it on tick 3 for Yehat and tick 2 for Utwig. Test misses between guns,
  off-axis crossings, a fighter already in range, a returning fighter
  with and without a shot, and a late interception on the firing tick.
- Compare shooting, shielding, combined actions where legal and a
  fallback if the projected kill fails. Preserve carrier recovery and
  crew accounting. Separate credited interceptions, friendly fire,
  expiration and recovery. Check transfer to marines, DOGIs, limpets
  and destroyable projectiles, including Earthling point defense.

### Stage 15. Coordinate defense across the fleet

The controller currently claims movement and firing controls in order.
One rule can commit to a dodge before another pays for protection.
Compare legal combinations before committing controls. Evaluate staying
on course, maneuvering, shooting down a threat, using a defensive ability,
using an attack for movement, and accepting a limited hit when prevention
would cost more. Include combinations such as moving while firing.

Consider expected crew loss, lasting impairments, battery recovery,
furnace cost, future exposure, lost firing opportunities and the next
useful attack. Preserve protection against planet collisions. Cover
teleport, slides, zips, afterburner trails, point defense, shields and
recoil. Respect ship-specific exclusions, held actions and conflicting
inputs. Check that the chosen actions execute as predicted.

Screen all 25 ships against the full roster, including mirrors. Compare
the shared change with the accepted individual tactics. Review losses
by matchup and starting strength, repeat meaningful regressions on fresh
seeds, and measure per-decision cost and headless throughput. Record
which behaviors generalize and which remain matchup-specific.

## Evidence and acceptance for pilot work

1. Use only pilot-visible state and history. Preserve perception delay,
   cloak, warp-in, confusion, off-slot summaries and both player slots.
   Use the battle ledger for evaluation only. Keep the same behavior
   in battle, training opponents and coded demonstrations.
2. Use the [existing selection rules](PILOT_EFFECTIVENESS_SPEC.md#3-coded-selection-and-confirmation).
   Pair geometry, delay, resources and opponent policy. Screen at 50 s
   and confirm at 100 s on fresh seeds across all four strong/weak crew
   combinations with equal cell weights. Keep every start through
   permanent loss or the cap. Separate low-battery challenges, varied
   delays, impairments, high-speed starts and rotating successors.
3. Freeze compared pilots and rosters. Record revisions, settings,
   pilot identities, fallbacks and seed ranges. Test fixed coded and
   available User-Trained opponents, reciprocal changes and mirrors.
   Verify stale results are excluded after gameplay changes. Keep
   measurements from different mechanics, horizons or score versions
   separate.
4. Report harm dealt and taken, paired 95% intervals, kills, survival,
   active time, pressure, quiet and progress gap P90, empty survivors
   and early empty losses within 15 active seconds. Include the stage's
   direct damage and resource measures. Show totals with exposure time.
   A drop in one damage source may hide an increase in another.
5. Require the existing positive lower bound on paired harm dealt for
   automatic tactical promotion. Flag cell regressions, increased early
   empty losses and inadequate samples for review. Record defensive
   gains with uncertain offensive outcomes separately. Retain a
   reproducible timing correction on its correctness evidence and
   evaluate any accompanying tactical change independently.

## Review evidence

These are exploratory, in-memory trials at `a7b1b19c`, before this plan.
They motivate future comparisons. They are neither acceptance thresholds
nor completed implementation stages. Each row uses 100-second caps and
four crew combinations. Counts are totals across starts. Harm and active
seconds are means per deployment. Arrows run from control to trial.

| Matchup and trial | Seeds | Starts | Observation |
|---|---|---:|---|
| Yehat vs coded Kzer-Za, later motion-aware shielding and renewal | 79300–79311 | 48 | Fighter crew losses 238 → 133, cannon losses 362 → 458, active seconds 25.2 → 36.0, harm dealt 0.344 → 0.557 |
| Utwig vs coded Kzer-Za, one battery point and later fighter shielding | 78900–78909 | 40 | Permanent shield losses 13 → 4, survivors 15 → 20, harm dealt 2.679 → 3.753 |
| Utwig vs coded Kzer-Za, normal energy, coded → User-Trained defender | 78200–78211 | 48 | Fighter crew losses 3 → 152, permanent shield losses 1 → 9, survivors 35 → 6 |
| Druuge vs coded Mycon, immediate recoil option | 79000–79011 | 48 | Survivors 12 → 23, harm taken 0.779 → 0.560 |
| Druuge vs coded Chenjesu, same option | 79000–79011 | 48 | Harm dealt 0.435 → 0.808, furnace crew 32 → 76, DOGI contacts 32 → 36 |
| Druuge vs coded Kzer-Za, same option | 79000–79011 | 48 | Survivors 22 → 28, fighter crew losses 126 → 104 |
| Arilou vs coded Shofixti, teleport | 78600–78611 | 48 | Survivors 0 → 45, no credited harm either way |
| Zoq-Fot-Pik vs coded Shofixti, ranged attack | 78600–78611 | 48 | Early empty losses 38 → 4, harm dealt 0.017 → 1.133 |
| Syreen vs coded Shofixti, standoff | 78600–78611 | 48 | Survivors 0 → 15, early empty losses 30 → 11 |

At normal energy, delaying Utwig's fighter response reduced survival
from 35 to 32 on 78200–78211. Of the trained defender's 152 fighter hits,
144 came with charge available or pending. Adding the coded shield request
cut those hits to 31 while cannon crew losses rose from 377 to 488.
Pkunk and Umgah each suffered 24 early empty losses against coded
Shofixti in the separate 50-second screen (78400–78405), with both
coded and User-Trained defenders.

Against User-Trained Kzer-Za on 79400–79407 (32 starts), Yehat's
motion-aware trial reduced fighter losses from 194 to 96 and low-energy
Utwig's later trigger reduced permanent shield losses from eight to two.
On 79100–79105 (24 starts per matchup), the Druuge improvement against
User-Trained Chenjesu repeated. The benefit against User-Trained Mycon
was uncertain. Use fresh seeds for future confirmations.

## Progress

### 1. Earthling nuke

Adopted the human.c speed curve. At 24 Hz, 10, 1 and 20 display units
convert to 40 launch speed, +4 per movement and an 80 cap. The old
trace stayed at 40. The new 60 segments cover 4,580 from the projectile
start, excluding the gun and mask offset. World removal before collision
leaves segments 1–59 (4,500) available. Pilot reach uses 90% of nominal
travel (4,122). Retained the tuned pursuit bands, launch minimum, forward
speed restraint, tracking credits and self-hit rules. A requested ready
defence now keeps its four energy when primary would spend it first.

EarthlingFlightTests covers turning, fast launch, final hit versus expiry,
a receding target, pressure and evasion at five ages. The focused battle,
pilot, shot and deployment runs passed 426 tests. These mechanical
corrections supersede the fixed battle rules in Coded pilots. The frozen
teacher revision, score and observation format remain unchanged.

### 2. Orz howitzer

Adopted zero inheritance from orz.c. The turret sets facing before
launch at 30 × 4 = 120 per tick. A forward drift of 30 previously
produced 150. Stationary, forward, reverse and sideways launches now
agree at the rotated gun. Travel is 1,440, with 1,320 through tick 11
and a pilot margin to 1,296. The live hit test exposed a pressure
prediction on the discarded twelfth sweep. Clipped that horizon and
the corresponding threat checks. IndependentLaunchTests, turret,
marine, geometry, catalog, pilot and deployment tests passed (146).

### 3. Melnorme pulse

Adopted initialize_confusion's independent 30 × 4 = 120 along
ship facing. A drift of 30 used to add 30 to the pulse. Corrected
the pilot's muzzle lead to use target world velocity. At 24 Hz,
20 movements cover 2,400 and the last hit is on tick 19 (2,280).
A drifting launch through an active Yehat shield now starts 400
ticks of confusion on that last sweep, then reads 399. Retained
charged primary attachment, release and shield-aware follow-up.
IndependentLaunchTests and Melnorme, pilot, unit, shield and special
object checks passed (61).

### 4. Laser reach

Adopted Arilou (100 + 9) × 4 = 436, VUX (150 + 12) × 4 = 648 and
X-form (125 + 16) × 4 + 16 = 580. The old VUX tip was 689 and X-form
ended at 564. Arilou now supplies the gun as its collision start. The
gun ray intersects the ship's reach circle before any visual trimming.
Both wing guns retain their separate starts and common tip. VUX's
45-unit offset leaves 603. Chmmr retains 600 from its gun, 674 from
center, now also used by pilots. Point defence stays at 400. Kept
measured pursuit bands and the Y-wing.

BeamReachTests covers axial and diagonal headings, off-axis tracking,
wrap, drawing, a blocking planet and tiny targets four units inside
and outside. Beam, pilot and collision rerun passed 330 tests after
correcting the satellite ring expectation. The separate form, action
and beam run passed 79.

### 5. VUX limpet penalties

Adopted the vux.c low-increment rule. One display unit is four
world units. At or below that increment, attachment adds the wait
penalties and doubles the unchanged increment for the engine limit.
The previous flat 8 reproduced on all four affected hulls. Repeated
attachments give 6 on Earthling, base Androsynth and Chenjesu, 4 on
Druuge and 8 at the threshold. Druuge still recoils by 24. Both
transformers restore their own form counts through the shared penalty
method, preserving the higher-increment calculation and reset.
LimpetTests and form, movement, observation and unit checks passed (82).

### 6. Zoq-Fot-Pik spit

Adopted SPIT_WAIT 2, a drop of two display units (8 world) after
each three movements. Replaced the two-tick, 816-unit trace with
96 × 3, 88 × 3, 80 × 3, 72 × 1 (864). Ticks 1–9 can hit (792).
The first change on tick 4 draws one deflection. Pilot lead, pressure
and threat paths use nominal speeds and the observed bearing without
guessing the random draw. Firing and approach bands tied to primary
range now use 777.6 (90%). Kept closer and wider tactical overrides,
tongue controls and battery policy for stage 13. Adjusted the earlier
rule's test to probe inside 70% of current reach. The focused spit,
tongue, mechanics and pilot rerun passed 302 tests.

### 7. Umgah consecutive zips

Adopted the effective zero gap from umgah_postprocess. Its special
counter clears after motion. In StarAI a wait of zero ticks down
before the next controls. Held, eligible input now moves 40 × 4 = 160
each tick for one energy instead of every other tick. Evasion projects
the pre-control decrement. Approach and Mauler lead count each movement
and discard launcher drift. Four zips covered 640 against a moving
target. A seven-tick approach now avoids a slow crossing that formerly
fell inside its longer duration. Retained the player repeat setting,
thrust block, cone, impact handling and velocity reset. UmgahRunTests,
controls, Umgah and pilot checks passed (322).

### 8. Slylandro lightning

Adopted the slylandr.c draw, 4 plus a value from 0–31, scaled
by four after the draw. Replaced continuous 16–128 lengths with
16–140 in four-unit steps. The initial empty tick and the 17-wait
growth and decay stay intact. Nine segments allow 1,260 of path.
A bent bolt ends closer and contact still cuts it short. Retained the
1,000-unit Chmmr matchup margin. Controlled endpoint draws, repeat
seed 278, rendering, collision, damage, cooldown and pilot checks
passed in the focused run (311).

### 9. Chmmr tractor

Adopted the chmmr.c pull point 600 / 3 + 18 × 4 = 272 along the
heading. The old pull toward the gun at 74 moved an intervening ship
in the opposite direction. Impulse and silhouettes now use the same
wrapped target-to-point direction. Coincidence produces neither.
Visibility, inertia, the first-update impulse of 12 / mass and the
primary remain intact. The pilot checks for an inward component
before pulling a nearby escaping ship. A lateral Spathi received its
impulse on the next movement and its one-tick escape projection
matched within 0.001. Focused tractor, beam and pilot checks passed
(50), including rotated and wrapped cases.

### Integrated verification for stages 1–9

The first source suite found an outdated lightning draw mock in the
16-direction test. Updated it to request five display units for a
20-unit segment. Additional regression cases caught stale constant-speed
estimates in the off-slot attack summary and deployment helper. Both now
use fractional swept contact times on the remaining live segments.
The Earthling evasion projection follows the live fine turn each tick
over a 20-tick pursuit. A cruiser moving at 70 overran its own launch
and lost four crew. A ready point defence keeps four energy even with
one tick on its timer, since controls run after the decrement.

At 24 Hz with seed 31821, compared 24 ticks each with full and headless
assets against Supox for Earthling, Orz, Melnorme, Arilou, VUX, Mmrnmrhm,
Druuge, Chenjesu, Androsynth, Zoq-Fot-Pik, Umgah, Slylandro and Chmmr.
All 312 observation rows and the shot outcomes matched. With five ticks
of perception delay, repeated ten coded pairs in both slot orders for
240 ticks each. Seeds 31830–31839 in order covered Earthling/Umgah,
Orz/Arilou, Melnorme/Yehat, VUX/Androsynth, Mmrnmrhm/VUX,
Zoq-Fot-Pik/Earthling, Slylandro/Chmmr, Chmmr/Spathi, Druuge/VUX and
Chenjesu/VUX. Both passes reproduced the same results and 337 outcomes
over 4,800 ticks per pass. These checks establish repeatability only.
The earlier pilot experiments remain tied to their original revisions.

The final `runalltests.cmd` source suite passed all 1,919 tests in
104 seconds. No packaging, pilot promotion or fleet training was run.

### 10. Yehat shield timing

At `07506607` a stationary fighter on the flank with three ticks to
reload fired on ticks 3 and 11. Paying on tick 1 left 19 crew. The
shield flag was still true at decision 11, but object updates removed
protection before impact. Paying on tick 2 instead left 20 crew with
one payment. The coded pilot now dates protection from the observed
activation cooldown, including refreshes. It credits all ten collisions
and checks for a hit in the next tick on expiry. This also stops the
blast special from renewing an already paid shield. No new inputs.

With both buttons pressed, primary spent one first. Three energy
then bought only the guns. Four bought both. Corrected the first-claim
conflict even for evasion fire and the float32 reading of three as
2.99999993. Retain these timing fixes on deterministic evidence.
The earlier fighter horizon remains the tactical control.

#### Shield comparison protocol

Run `.venv\Scripts\python.exe -m work.ppo.shield_trials` with
`--first`, `--seeds` (per cell), `--seconds`, `--variants` in row
order and a new `--output` JSON path. The runner takes no cached rows.
It records game and trial hashes and freezes installed weights before
flight. Default rosters are fixed coded and greedy User-Trained. No
fallbacks. All panels below use 24 Hz, delay 5 on both sides, schema
15, harm 4, standard openings, ordinary warp-in, natural rebirth and
same-type replacements until permanent loss or cap. Pair within each
of SS, SW, WS and WW, then weight cells equally. Keep each row group
separate. The CSV gives mean harm, paired changes from the reference
with 95% bounds (also by cell for dealt harm), total active and pressure
seconds, gap P90s in seconds, event counts and the deployment selection
gate. Early changes are differences in the fraction lost empty within
15 active seconds. A gate result alone does not change the teacher.

[Yehat panel](SHIP_SHIELD_STAGE10.csv) uses game `5f4b39a44022`,
trial `3b8f3671b532` and Kzer-Za `ea9ac41f80ce` (hash prefixes).
The screen used 83100–83103 and confirmation 83200–83207. Compare
`renew` (the corrections above) with `control` (previous), `two`
(fighter trigger capped at two ticks) and `motion` (two ticks with a
coasting projection toward the nearer flank or returning carrier).
Readiness includes reload and the wait away from the flank. Jitter,
turns and the formation slot are uncertain. Cannon and marine checks
retain their own horizon. A1 and A2 count commits. Unused counts
shields with no blocked damage through the end of observed play.
Interceptions are launched crew lost to the defender's guns. Useful
fire counts frames covered by the deployment watch's credible launches.

Against coded Kzer-Za over 32 fresh starts, renewal reduced hits on
expiry from 58 to 44, with 762 → 872 active seconds. Against trained
Kzer-Za the counts were 78 → 57 in 804 → 1,005 seconds. With renewal
held fixed, two ticks reduced fighter losses 167 → 123 and 206 → 107
but cannon losses rose 233 → 275 and 185 → 272 respectively. Paired
harm dealt changed by +0.337 [0.085, 0.589] and +0.121 [−0.002, 0.243].
Motion spent much less but gained only +0.005 [−0.107, 0.117] and
−0.027 [−0.146, 0.092]. Mirror runs (`--opponent Yehat --rosters
control coded --variants control renew`) held each side fixed in
turn, with 83500–83501 at 50 s and 83300–83302 at 100 s.
Mirror results were unchanged. Rechecking `renew two` with
83400–83407 at 100 s gave +0.054 [−0.118, 0.225] against coded
and +0.371 [0.202, 0.540] against trained. The fighter benefit and
higher cannon losses repeated. Keep both fighter trials experimental
under the teacher freeze. The positive lower bound did not repeat
consistently and eight starts per cell leave wide intervals. The
focused pilot, deployment and ability run passed 359 tests. The
expanded timing cases and cache invalidation checks passed 13.

### 11. Utwig battery and pilot diagnosis

At `ab5d980f`, the float32 observation could report the last point
as 0.99999998. With a fighter ready and the carrier ahead, this
produced a volley and a lost crew member where the full precision
controller shielded. With the battery gone, the Chmmr special could
still request protection and withhold the free volley. It could also
release the paid last cycle outside laser range.

The coded pilot now counts pending absorption before testing renewal
and tolerates float32 roundoff on both ships. Final controls preserve
the paid hold across special rules and gaps in target visibility.
They drop incompatible primary requests and allow the aimed volley
when the shield cannot rise. Keep the D15 hold through the frame
that banks absorption. The first focused run caught a release one
frame early on some blast impacts. Corrected it and repeated all
panels below. No changes to the simulator or installed pilots.

#### Verification and trials

The activation tick pays one and leaves 11 on the counter. Tick 7
tries the midpoint drain. Even a failed drain protects through tick
12. On tick 13 a final absorbed point can fund renewal, otherwise an
empty shield drops. Two fighters and a blast on the same tick banked
eight and a Chmmr laser banked two. A trial release launched six
bolts for free and reactivated next tick. In a separate charged
interception the visible fighter 260 ahead died on tick 2. The
fallback still spent the last point that tick. Stage 14 can test
whether the bolts in flight justify waiting. Bypassing attacks alone
did not request a shield. Tested both player slots.

The [Utwig panel](SHIP_SHIELD_STAGE11.csv) follows the stage 10
protocol with `--ship Utwig`, `--energy` in points and the opponent,
roster, variants, first seed and count in each group. The game hash
starts `a4f76feeb916`. The measured trial hash was `ad605122e12f`
(`37d3006c7520` after removing a trailing blank line). Installed
greedy pilots were Utwig `e0c37f296014`, Kzer-Za `ea9ac41f80ce` and
Chmmr `4326f764415a`. No substitutions. Screens start at 84200,
confirmations at 84300, with offsets of 10 for Chmmr and 20 for
mirrors. The additional one-point neural screen starts at 84400.
Independent rechecks use 84500–84503. Battery profiles share geometry
and stay separate. There are 2–6 seeds per cell, enough to flag large
differences but imprecise for smaller effects.

| Rule | Comparison |
|---|---|
| teacher | Corrected coded controller, reference for each group |
| control | Previous coded actions, including simultaneous requests |
| late | Two-tick fighter horizon at two or fewer available points |
| gap | Try a ready aimed volley or forward interception while charged, guarding against overlapping, omitted and approaching attacks |
| absorb | Time shields to a blast, including inferred launches, or a closing Chmmr laser |
| trained | Installed Utwig flying alone, with the teacher independently scoring the same observations |
| override | Diagnostic only. Add the teacher's shield request to the trained action |

The ledger checks launches, individual bolts, shield payments and
actual energy gained after the cap. Opportunities count ready frames
within coded range and 15 degrees of lead, including protected time.
Gap launches follow an active shield. Disarms exclude starts already
depleted. Hit columns count impacts, damage columns count actual
crew lost. Exposure, pending absorption, release and primary requests
can overlap. In reach means a visible fighter within 176, close means
the opposing hull within 750. Missed means a shield was available
but unrequested. These counts cannot establish pilot intent.

#### Results and decisions

- At normal charge against coded Kzer-Za, all 588 ready primary
  requests launched over 24 starts. The old rule asked 2,870 more
  times while blocked with the same 588 launches. All 5,140 ready
  teacher requests across the panels launched six bolts each.
  The gap trial got 645 volleys but cannon losses rose 92 → 126.
  Its gain of +0.470 [−0.334, 1.274] did not confirm the screen.
  Against trained Kzer-Za it gained +0.628 [−0.374, 1.630].
  Deliberate absorption had no reliable gain against either.
- With one point against coded Kzer-Za, later fighter protection
  reduced disarms 7 → 4, survivors rose 12 → 15, active seconds
  1,218 → 1,429 and dealt harm changed +0.677 [−0.165, 1.519].
  Against trained Kzer-Za, disarms fell 6 → 4 and survivors rose
  17 → 19, with +0.393 [−0.648, 1.434]. The separate recheck reduced
  disarms 7 → 2 and 7 → 3 respectively, again with uncertain harm.
  At five points against coded Kzer-Za they fell 3 → 1. At zero
  all 12 teacher starts ended in loss with four volleys in total.
- Against Chmmr the gap trial gained +0.483 [−0.484, 1.450] coded
  and +0.740 [−0.145, 1.626] trained. The absorption trial lost
  ground on both means. Mirror confirmation gave identical output
  against the old and corrected controllers. Keep all three tactics
  experimental. No confirmed positive lower bound warranted changing
  the charged evasion rule.
- Against coded Kzer-Za at normal charge the trained pilot survived
  1/24 versus the teacher's 17/24. Its harm deficit was 3.423
  [2.241, 4.604]. Of 74 fighter hits, 55 had charge available,
  eight had pending energy, 13 followed release and 70 occurred
  with a fighter in range. The teacher called for protection on
  all 55 charged misses on the identical observations, but only
  nine of 39 charged cannon hits. Of 42 cannon hits, 31 came at
  close range and three coincided with primary input. Forcing the
  shield reduced fighter hits to 23 while cannon crew losses rose
  207 → 239 over 763 → 1,032 active seconds.
- Against trained Kzer-Za, the teacher again covered all 52 charged
  fighter misses and seven of 35 charged cannon hits. The override
  reduced fighter hits 56 → 14 with cannon crew losses 205 → 234.
  Fresh normal starts reproduced the trained harm deficit against
  both opponents. The teacher demonstrates better fighter timing.
  Close cannon exposure and lost firing opportunities remain separate
  problems. Leave the override outside battle, demonstrations and
  training.

The source-level pilot, arena, shield, action, observation, warp-in,
deployment, harm and cache checks passed 632 tests. No training,
packaging or pilot promotion was run.

### 12. Druuge recoil as movement

At `89563295`, with a shell 600 to starboard crossing at 120, the
controller turned and thrust. Coasting and the controller each lost
six crew. A shot on tick 1 perpendicular to the incoming path missed
both targets but saved all six. Repeated across the wrap in slot 2.
With the shell 1,500 astern, five ticks of turning reached 22.5°.
Firing on tick 6 saved six where the immediate-only rule lost them.

The catalog gives a 24 impulse and 96 recoil limit. Actual thrust
also applies the shared 72 gravity-whip limit and bounds the velocity
change by 24. Starting with backward speeds 0, 48, 72 and 96 gave
24, 72, 72 and 72. Use the live rule for projection. This clarifies
the nominal cap in the stage plan and leaves battle physics intact.

#### Experiment

Run `python -m work.ppo.recoil_trials` with `--first`, `--seeds` per
cell, `--seconds` and a new CSV `--output`. The [recoil panel](SHIP_RECOIL_STAGE12.csv)
contains the settings, game, trial and installed pilot hash prefixes.
Same deployment and interval protocol as stage 10. No cached results
or substitutions. Each group starts with the unchanged coded pilot,
including its close escape, interception and furnace decisions.

- `now` compares 15 ticks of coasting with one immediate shot.
  Require strictly less predicted loss. Count all visible threats
  together, including a closing hull. Use swept paths, nearest wrapped
  offsets, observed drift, homing, expiry and a planet clearance veto.
  Leave forced turns and urgent omitted attacks to the control.
- `choice` also checks straight thrust, ordinary aim, interception and
  feasible turns before firing. Charge a quarter crew per round
  (4 of 16 furnace energy), an extra point for spending the last
  round without spare crew, and time to reload or turn back toward
  lead. Recheck the absolute escape heading every decision. Both
  variants intervene only for a winning displacement. Otherwise the
  regular pilot still chooses its action. Fighter reach and interception
  retain the shared approximations due for review in stage 14.
- The 50 s screen uses 85100–85102 and 100 s confirmation uses
  85200–85203. Each includes mirrors against each fixed replacement
  (`--opponents Druuge --rosters now choice`). Separate 50 s checks
  against coded Chenjesu and Earthling use 85300–85301 for each
  `--profile` of low (quarter battery), fast, limpet, delay0 and delay10.
  The limpet column includes the initial attachment in that profile.
  There were no new attachments in the VUX deployments. A controlled
  contact verified the count and a DOGI contact drained ten.
- Direct crew excludes fighter lasers, planet and furnace losses.
  Hull contacts count physical bounces. Drain excludes cannon payments.
  Escapes start with a committed displacement and end at the next
  credible launch. Returns and return ticks count completed intervals
  only, in active time. Several displacements can precede one return.

#### Decisions

On the 16 confirmation starts against each coded opponent, immediate
recoil reduced Kzer-Za fighter hits 77 → 67 over 791 → 930 active
seconds. Direct crew rose 27 → 39 and furnace losses 12 → 19.
Against Chenjesu the DOGI contacts fell 21 → 18, drain 188 → 158
and direct losses 126 → 118, but furnace losses rose 16 → 24.
Of 32 escapes, 23 returned to useful fire after a mean 7.5 active
seconds. Neither pilot survived. Against Mycon survivors rose 6 → 8
and harm taken fell 0.650 → 0.504, while output fell 0.361 → 0.246.

Keep the incumbent against VUX (little exposure), Earthling and
Androsynth (no coded survivors), Pkunk and Spathi (lower mean output),
Slylandro and Chmmr (uncertain gains). The trained Slylandro SS and
Spathi WW regressions in the choice screen were inconclusive on fresh
starts. The mirror and Orz screen gains also failed confirmation.
Against a fixed immediate-recoil mirror the immediate change was
−0.218 [−1.065, 0.628]. No turned option passed confirmation.

Immediate recoil against coded Zoq-Fot-Pik gained +0.679
[0.024, 1.334] with 5 → 10 survivors. Rechecked `control now` at 100 s
on 85400–85405 against both rosters for Zoq-Fot-Pik, Kzer-Za, Chenjesu
and Orz. The Zoq-Fot-Pik gain was +0.510 [−0.512, 1.532]. Only trained
Kzer-Za passed on recheck, +0.657 [0.199, 1.114], fighter hits 97 → 74.
Against coded Kzer-Za they rose 50 → 56. Coded Chenjesu contacts
rose 9 → 28. Keep the experiments separate from the frozen teacher.
The lower bounds did not repeat and 2–6 seeds per cell leave substantial
uncertainty. All 3,553 displacement requests launched across 2,976
deployments. The focused pilot, arena, observation, control, deployment,
warp, opening and cache checks passed 471 tests.

### 13. Shofixti blast avoidance

At `ff981b50` the coded Arilou tried its laser at distance 400 with
no visible projectile. Detonating that tick cost Arilou all six crew.
Teleporting instead saved all six, in either slot. The Scout's gun
at (33, 33) coincides with its centre, including after rotation. Its
own death stops it there. The target still moves before area damage.
In the wrapped test, 400 separation, Scout speed 35 and target speed
30 away gave damage at 430. A blast on the next decision would have
used 425. One crew remains vulnerable through 720, six through 520,
ten through 360, and 20 survive even at the origin.

The trial reads the visible hull and crew, velocity, turn credits,
protection and cooldowns. It also checks whether friendly fire could
kill the Scout soon enough to provoke a blast outside the lethal
circle. With a last-crew Scout 660 away and incoming bolts, the
shield trials blocked the blast. A zip from 260 left Umgah with two
crew. An oblique recoil from 190 left Druuge with one.

#### Panels and counting

Use `python -m work.ppo.blast_trials` with `--ships`, `--rosters`,
`--variants` (reference first), `--seconds`, `--first`, `--seeds`
per cell and a new CSV `--output`. Defaults screen the fleet against
coded and installed greedy Shofixti. Same paired protocol as stage 10.
The [main panel](SHIP_BLAST_STAGE13.csv) has 4,416 deployments, with
game `a4f76feeb916` and Shofixti `aca57ac61811`. No fallbacks.

| Starts per cell | Comparisons |
|---|---|
| 86100–86101 | 50 s screen of all 25 defenders |
| 86200–86204 | 100 s confirmation for the five named defenders |
| 86200–86202 | 100 s confirmation for the other 20, including mirrors |
| 86300–86307 | 100 s recheck of Syreen and Zoq-Fot-Pik. Arilou through 86305 |
| 86400–86401 | Separate 50 s low, fast, limpet, delay0 and delay10 checks of Syreen and Zoq-Fot-Pik against coded Shofixti |
| 86500–86503 | 100 s regression and Supox rechecks |
| 86600–86605 | Direct 100 s comparisons of saving energy and closing to sing |

The control is the unchanged teacher. The two mirror horizons and
the mirror recheck also face a fixed `guard` opponent. Blasts count
enemy sacrifices, with survival measured on that frame, before any
rebirth. Own sacrifices have their own column. Lethal entries count
crossings into the current lethal radius before protection. Outside
counts primary commits starting beyond 720. Follow and teleport hits
count the next positive harm event after surviving a sacrifice or
teleporting. Ticks are active time from the most recent such event.
One hit may satisfy both. The ledger never supplies pilot inputs.

The first observer counted lost launched crew as extra hull impacts.
Split these into unit columns and repeated all affected Kzer-Za and
Orz groups. Combined losses, scores and timing agreed throughout.
Trial `15d96ae5095e` precedes that reporting change and the addition
of rotating lineups. The corrected rows use `e61128aec40a`. The shared
runner now records twelve digest characters from the pilot key.
The stage 12 CSV recorded twelve characters including the name.
Rechecked those prefixes against the installed keys. The longer
digests are Androsynth `2a00af83f4ce`, Chenjesu `779af0fb0fe0`,
Chmmr `4326f764415a`, Druuge `446d426ebbc4`, Earthling `e28ac6d86ec1`,
Kzer-Za `ea9ac41f80ce`, Mycon `4f45f9adf28c`, Orz `4ec8554287be`,
Pkunk `3434b7f9a44e`, Slylandro `005b8de7dcb6`, Spathi `03ae121130b6`,
VUX `660a6f505d59` and Zoq-Fot-Pik `ff6f0f03543c`.

#### Results and decisions

- **Arilou** already reserved three on ordinary shots. Enforcing it
  on final input and teleporting at blast risk (`escape`) increased
  survival 0 → 17 of 20 against coded Shofixti. It survived 140 of
  143 sacrifices over 1,195 active seconds. All 17 survivors scored
  zero, with a quiet P90 of 76.5 s. Against trained Shofixti 14
  survived and one scored after a jump. The `follow` trial risked
  a laser pass after teleport. Neither roster left any survivors.
  On recheck `escape` saved 20/24 and 15/24 respectively.
- **Zoq-Fot-Pik** already has zero reserve in this settled matchup.
  Restore seven with `stock`. Test the 740–865 band (`range`), no
  tongue lunge (`no_lunge`), both (`ranged`) and both with seven
  held back (`reserve`). Neither isolated change helped reliably.
  Both together saved five of 20 against coded Shofixti, all empty.
  The retreat often turned the nose away before the gun could fire.
  `lead` aims before entering the band and checks target travel over
  the nine live segments, 792 plus the 31 launch offset and target
  radius. It fired 417 times from outside blast reach and cut early
  empty losses 17 → 4. On 32 fresh starts the harm gain was +0.589
  [0.364, 0.814] coded and +0.872 [0.458, 1.286] trained. No survivors.
  Against the same aim with seven reserved (`saved`), releasing the
  reserve gained +0.442 [0.099, 0.785] and +0.831 [0.383, 1.278].
  Prefer `lead` for further trials.
- **Syreen** gained +1.078 [0.643, 1.513] coded and +1.782
  [1.362, 2.202] trained on the fresh 32 with the same 740–865 band.
  Four survived against each roster. The `song` trial closed to
  610–720 when at least two crew could be taken and a turn away
  looked safe. Against the band alone this gave +0.077
  [−0.063, 0.216] coded and −0.417 [−0.666, −0.167] trained, with
  SS and SW losses. Prefer `range`. The small impaired and low
  battery checks leave its gains uncertain.
- **Pkunk** turned 100° across an approach before entering range
  (`cross`) and tried earlier side fire (`side`). Against coded
  Shofixti the latter cut early empty losses 20 → 9 and blast crew
  276 → 198, with 22 rebirths in each group. Active seconds grew
  58 → 351. **Umgah** tried releasing thrust for consecutive reverse
  zips near 720 (`zip`), then a closer retreat with cone coverage
  (`cone`). The latter cut early empty losses 20 → 12 while active
  seconds grew 80 → 267. Neither ship survived any confirmation
  start or gained reliable output. Retain both controls.
- **Other ships** tried `guard` with earlier shields, recoil, firing
  from standoff or turning across a lethal approach. Coded Utwig
  and Yehat blast losses fell 70 → 57 and 27 → 24. Survival stayed
  5/12 and 9/12. Retain their existing timing. The trained-opponent
  Supox gain did not repeat. Reject a shared retreat. Both rosters
  repeated harm losses for Chenjesu, Kohr-Ah, Kzer-Za and Melnorme.
  Review SS for Chenjesu and Kzer-Za, SW for Melnorme and increased
  early empty losses for Kohr-Ah, Kzer-Za and Melnorme. The recheck
  also flagged Utwig SS and Shofixti SS or SW. The mirror failed
  against the replacement. Keep the other incumbents, including
  Druuge, where no reliable confirmation gain emerged.

#### Different opponents after a sacrifice

The [transfer panel](SHIP_BLAST_TRANSFER_STAGE13.csv) uses
`--rosters dive rotate` with three seeds per cell, 86700–86702 at
50 s and 86800–86802 at 100 s. Trial `d2cfcc6bf92d` includes the
challenge lineup code. `dive` fixes the earlier glory dive. `rotate`
starts with the coded Scout, then cycles through the other 24 coded
types in the challenge order. Only ordinary replacements advance
it. New types counts additional distinct opponents per deployment,
summed over starts.

At 100 s the Arilou escape survived all 12 opening sacrifices in
rotation and scored later in ten. Its harm gain was +0.998
[0.396, 1.600]. The sacrifice itself still awards zero. Against
repeated dives it survived nine but lost output in SS, SW and WS.
Syreen gained +0.685 [0.350, 1.021] in rotation. Zoq-Fot-Pik's
gain of +0.093 [−0.618, 0.804] was uncertain. Both gained against dives.
These small panels distinguish fleet value from repeated single-type
fights. Keep all candidates experimental under the teacher freeze.

The focused source run passed 747 tests. It covered both stages,
including deployed crew accounting, warp visibility, replacement,
rebirth, shield timing, harm and cache invalidation. The shared
runner reproduced the stage 12 Chenjesu and changed-mirror screens.
Checked all three panels for complete cells, interval bounds, exposure
and consistent event totals. There was no training, promotion or packaging.

### 14. Intercept fighters with real gun geometry

Keep the gun and attack forecasts for experiments. Keep Utwig's
anti-limpet tactic available separately against VUX. Leave the frozen
pilots unchanged. More fighter kills sometimes came at the cost of
more cannon damage, and no change passed repeated comparisons across
both rosters.

#### What a volley can stop

At `626d4fef` both teachers requested a shield against the visible
fighter 260 ahead, coming straight in at 32 with three ticks of reload.
Use `approach` in `tests/test_fighter_interception.py`, seed 83000,
zero delay and a stationary defender in either slot. The centre shot
missed the opportunity for Yehat. With no defence the fighter fired
on tick 6. Firing on tick 1 and holding course killed it on tick 3 for
Yehat and tick 2 for Utwig. Neither lost crew. Yehat spent one of ten
energy and Utwig kept its last point.

At heading zero Yehat launches 29.5 forward at lateral offsets −35
and +32. Utwig launches at 92.5 (−19, +16), 55.5 (−47, +45) and 41.5
(−64, +62). A returning fighter flew through the central gap on both
ships. At 190 ahead and 16 right it died to Utwig on tick 1 and still
took one crew. The laser precedes projectile collisions. Only an
earlier kill prevents it.

`work/ppo/interception.py` projects ten ticks from the visible state.
Use actual mounts after the turn and before hull translation, swept
projectile masks, readiness, turn credits, gravity and live flight
segments. Check other shots, the opposing hull, asteroids and planet.
Bolts can pass through fighters and limpets. Resolve other hits in
time order and track remaining health across guns. Include visible
friendly shots. Infer Utwig's sixth bolt only on the first step after
launch when the five visible siblings fit and the missing one would
be farthest away.

Estimate launch, reload and the off-station wait from D15, adjust
the flank for motion and turns, and follow a homeward fighter toward
its carrier. Recompute every decision. The observation hides exact
formation, jitter and tie breaks. Obstacles use approximate radii
and unit steering can change. A moved fighter in the failed-kill
test brought shielding back in time for the next laser.

Run `accuracy("Yehat")` and `accuracy("Utwig")` from the test module.
Pair a stationary replay with a single tick 1 volley at each of 204
placements per ship. Vary distance ahead from 140 to 320 by 60, across
from −160 to 160 by 20, reload over 0, 3 and 8, and formation over
13 slots. Exclude one Yehat case and two Utwig cases with no laser
within ten ticks. Compare range entry and the old centre shot with
the new forecasts. Arrows run from old to new.

| Defender | Exact laser tick | New within one tick | Actual kills before laser | Correct kill forecasts | False kill forecasts |
|---|---:|---:|---:|---:|---:|
| Yehat | 0 → 134 of 203 | 180 | 16 | 2 → 8 | 7 → 1 |
| Utwig | 0 → 126 of 202 | 185 | 54 | 14 → 51 | 4 → 9 |

The new forecast got the kill tick exactly right on five Yehat and
51 Utwig interceptions. A predicted kill still carries risk.

#### Decisions and measurement

`control` uses the coded pilot. After planet avoidance, `guns` holds
course for an immediate shot or coverage in flight and keeps normal
shielding. `cover` also defers payment for a fighter projected to die
before firing. Retain the next-tick guard and check other fighters,
cannon fire and omitted threats separately. `turn` adds up to four
heading steps either way and launch through tick 3. Prefer more kills,
then earlier kills and more hits. `window` lets Utwig fire by shortening
the other fighter warning to two ticks for that decision. Utwig's
shield still vetoes fire. With a second imminent threat Yehat executed
both actions at four energy and shield alone at three. Earthling's
`point` tries point defence against eligible passing and returning
objects while reserving its cost before firing a nuke.

Use `python -m work.ppo.intercept_trials` with `--ships`, `--opponents`,
`--variants` in row order, `--rosters`, `--profile`, `--seconds`,
`--first`, `--seeds` per cell and a fresh CSV `--output`. Same paired
protocol and columns as stage 10. Use 24 Hz, delay 5 unless marked,
schema 15, harm 4, game `a4f76feeb916`, no cached rows or fallbacks.
Freeze greedy Kzer-Za `ea9ac41f80ce`, Orz `4ec8554287be`, Chenjesu
`779af0fb0fe0`, VUX `660a6f505d59`, Earthling `e28ac6d86ec1`,
Yehat `72fa05abd6fe` and Utwig `e0c37f296014`. Adding the opt-in
`limpets` selection changed the trial hash from `fa368caa2f7c` to
`01438f287d54`. Runs including stage 13 rotation also hash the lineup
code, giving `4711e86f0508` and `6739721209b9` respectively.

`planned` counts immediate requests before conflicts, `volleys` their
actual launches, `combined` frames with both abilities used, `preparing`
future launches and `in_flight` decisions relying on existing shots.
Count actual interceptions by defender weapons, including ordinary
fire, from the ledger alone. Balance each launched fighter or marine
against interception, friendly fire, expiry, recovery, carrier death,
other loss or still away. Count recovery even without a crew refund
event. `destroyed_*` counts other objects destroyed by the defender's
weapons. `crew_*` gives losses by source. `limpet` includes the initial
attachment in the impaired profile.

#### Kzer-Za

The [fighter panel](SHIP_INTERCEPT_STAGE14.csv) covers 1,880 deployments.
Use 87100–87101 for the 50 s screen and 87200–87204 for 100 s. Utwig
with one point uses 87110–87111 and 87210–87213. Repeat at 100 s on
87500–87505 and 87510–87514 respectively. Separate 50 s checks on
87600–87601 cover quarter charge, high speed, one limpet, delays 0
and 10 and rotating successors. Recheck rotation at 100 s on
87610–87611. Four fresh seeds each starting at 87700, 87710, 87720
and 87730 check one point, impairment, trained opposition and rotation.

- In 20 starts against coded Kzer-Za at 87200, Yehat `cover` raised
  interceptions 2 → 6. Fighter crew losses fell 115 → 111, cannon
  losses rose 135 → 139 and active seconds rose 457 → 485. Harm dealt
  changed +0.056 [−0.045, 0.157] and +0.003 [−0.003, 0.009] against
  the trained pilot. Neither roster left survivors. Turning lost
  −0.114 [−0.255, 0.028] against the trained pilot. No clear gain
  emerged on recheck. Neither Kzer-Za roster deployed fighters against
  Earthling in the standard panels.
- Coded Kzer-Za launched 574 fighters against control Utwig. Of these,
  17 were intercepted, 282 lost to friendly fire, 19 expired, 66
  recovered, 70 died with the carrier, 73 had other losses and 47
  remained away. `cover` launched 27 of 325 immediate requests.
  Interceptions rose to 53, fighter losses 1 → 6, cannon losses
  82 → 68, survivors 15 → 16 and active seconds 1,298 → 1,399.
- Against trained Kzer-Za, `window` raised interceptions 24 → 141
  and cannon losses 78 → 111. Survivors fell 15 → 13 and active
  seconds 1,437 → 1,349. Harm changed −0.677 [−1.950, 0.597].
  At 87500 `turn` raised interceptions 29 → 90 and cannon losses
  93 → 167. Survivors fell 16 → 13. `cover` regressed in SW.
- At one point every rule lost the shield permanently in seven of
  16 starts per roster at 87210. At 87510 `turn` raised permanent
  losses 3 → 5 coded and 4 → 6 trained. Coded harm changed −1.263
  [−2.288, −0.239] for `turn` and −0.883 [−1.665, −0.100] for `guns`.
  The earlier SW flags, these losses and the impairment and rotation
  regressions did not repeat consistently on fresh seeds. Keep normal
  shielding and targeting for both ships.

#### Transfer and selection

The [transfer panel](SHIP_INTERCEPT_TRANSFER_STAGE14.csv) covers 3,128
deployments. Check Orz, Chenjesu, VUX and Earthling on 87120–87121
at 50 s and 87220–87222 at 100 s. Include Earthling `point` as a fixed
opponent. Test reciprocal and mirror changes against Yehat and Utwig
on 87300–87301 and 87400–87401, including fixed `turn`. Recheck VUX
and Earthling on 87520–87525 and Orz on 87530–87533 and 87740–87743.

- A controlled Utwig volley took one of three marine hits and two of
  three DOGI hits even though the forecast expected all three on the
  DOGI. It destroyed the limpet and nuke. Earthling point defence hit
  all five object types in separate fixtures. Utwig `turn` flagged WS
  against coded Orz. `guns` against trained Orz lost −0.429
  [−0.691, −0.167] and then −0.414 [−0.975, 0.147].
- At 87220, Yehat `turn` cut trained Chenjesu drains 85 → 67 over
  206 → 209 seconds with no survivors. Earthling `point` took 12 → 29
  coded drains over 157 → 181 seconds with six DOGI kills both ways.
  Utwig `turn` destroyed 7 → 33 coded nukes but survivors fell 9 → 7.
  Harm on recheck was −0.409 [−0.932, 0.115]. Reject broader use.
  No reciprocal or mirror benefit held up.
- Utwig `turn` cut attachments against VUX at 87520 from 325 to 184
  coded and 280 to 140 trained. At 87800–87809, 40 starts per roster,
  coded harm improved +0.530 [0.225, 0.835] with 428 → 230 attachments.
  Trained harm changed +0.371 [−0.034, 0.777] with 509 → 293.
- Isolate this choice with `--ships Utwig --variants control limpets`.
  It applies `turn` only while facing VUX. Screen on 87820–87821.
  On 87900–87911, 48 starts per roster, coded attachments fell
  619 → 253 over 3,055 → 2,769 active seconds. Trained attachments
  fell 546 → 287 over 3,596 → 3,307 seconds. Survivors fell 28 → 25
  and 38 → 32. Harm changed +0.262 [−0.077, 0.601] and +0.121
  [−0.207, 0.450] respectively. Keep the defensive finding separate.
- Rotation after VUX on 87810–87812 and 87920–87924 gave uncertain
  changes of −0.284 and +0.040. With one point and high speed tested
  separately on 87930–87932, coded harm rose +0.273 [0.062, 0.484]
  and +0.564 [0.052, 1.076]. High-speed survivors fell 8 → 6.
  These small samples do not establish a general gain.

The focused source run passed 851 tests and 2,487 subtests. Checked
both panels for complete cells, paired differences, bounds, exposure,
action commitments and unit accounting. No training, promotion or
packaging.

### 15. Coordinate defense across the fleet

Freeze the accepted coded tactics at `aa4a3518`. Use the same game for
the separate experimental controller. Screen seeds 88100–88101 for all
625 ordered pairs, four strengths, 50 s, against coded and all 25 local
User-Trained opponents. Each side of the comparison has 10,000 starts.
Reserve fresh seeds for 100 s confirmations, cell losses, reciprocal
opponents and separate challenges. Keep the existing selection rules.

Run `python -m work.ppo.fleet_defense --cache PATH --first 88100
--variants control --output CONTROL.csv` first. Omit `--variants control`
and use a fresh output path for the paired panel. The local SQLite cache
commits completed deployments in batches of 16. Repeat the same command
after interruption. Keys include the game, trial sources, opponent
identity, profile, delay, horizon, versions, seed and strength cell.
The independent control does not depend on the experimental controller.
Elapsed times include headless battle setup and observation, with time
inside the evaluated pilot's decision measured separately.

The `joint` trial in `work/ppo/coordination.py` compares complete masks
before issuing a command. It keeps the accepted proposal on ties, near
the well, during entry or confusion and when an imminent omitted strike
makes the geometry incomplete. It prices ten ticks of swept exposure,
crew and impairments, reload, battery recovery, a share of the next
furnace payment, lost aim and lethal hits. The horizon and prices are
experimental. Holding a turn toward its existing goal matters. Against
a cannon approaching from 350 units behind, extrapolating one Arilou
tap spent three points on an unnecessary teleport. Continuing the turn
kept all six crew and the attack.

The live fixtures in `tests/test_fleet_defense.py` compare the predicted
first step with both player slots, including diagonal slide, zip, burn,
recoil, reversal, shields and point defense with fire. They also exercise
paid protection, held shots, turret conflicts, impairment bypass and
delayed visibility. The projection estimates shot contact from the hull
centre and the trail from a stationary patch. It cannot know future
commands, the teleport destination or exact mask contacts.

The control completed 10,000 starts in 554.9 s at 22 workers. The paired
screen reused all 10,000. Run `python -m work.ppo.fleet_review PANEL.csv
--full` to check both grids, policy identities, counts, cell weights,
intervals and exposure. Add `--repeat` to list pairs for fresh seeds.
Repeat either sign of a resolved pooled change, a clear cell loss or
an increase in early empty losses with positive lower bound. Also check
changes of 0.2 harm or more in the same direction against both fixed
rosters. This last cutoff sets review priority only. Keep every start
and apply the existing selection rule independently to each matchup.

#### Full screen

The [50 s screen](SHIP_DEFENSE_STAGE15.csv) at `0c9cd4ff` has 20,000
deployments. All 625 pairings, mirrors included, have eight starts per
policy per roster. Game `a4f76feeb916`, control `aff777af4b9b`, trial
`a8dda633bdd8`, schema 15, harm 4, five frames of delay. The panel
identifies each greedy User-Trained opponent by its frozen weights key.
No fallbacks. Match geometry, entry and equipment are identical within
each pair. The independent fixed-roster panels agree on just one positive
matchup interval, Kzer-Za against itself.

| Fixed opponents | Mean dealt | Paired change [95%] | Mean taken | Kills | Survived | Empty survivors | Early empty losses |
|---|---|---|---|---|---|---|---|
| Coded | 1.10532 → 1.11516 | +0.00984 [+0.00112, +0.01857] | 0.71691 → 0.71255 | 6,288 → 6,349 | 1,321 → 1,349 | 83 → 85 | 985 → 981 |
| User-Trained | 1.21028 → 1.21150 | +0.00122 [−0.00555, +0.00800] | 0.67891 → 0.68090 | 6,868 → 6,874 | 1,493 → 1,485 | 98 → 96 | 891 → 875 |

Fleet intervals here combine the 625 paired variances with equal
matchup weights, treating distinct matchup starts as independent. Keep
the small samples and multiple comparisons in mind. On the coded roster,
67 pairings improved, 71 declined and 487 had the same mean. The trained
counts were 80, 71 and 474. Against coded opponents, fighter laser crew
fell 700 → 618 and DOGI drains 410 → 393 over 92,755 → 93,284 active
seconds. Against trained opponents the same measures went 818 → 790
and 431 → 503 over 96,151 → 96,143 s. Furnace crew rose 287 → 290 and
248 → 257. Planet crew went 380 → 383 and 330 → 329.

The 22-worker screen took 622.4 s for the candidate. Per decision the
coded panel averaged 416 → 488 µs and the trained panel 409 → 489 µs.
Headless throughput per worker was 462 → 416 and 520 → 462 frames/s
respectively. Divide total decision time by decisions and total frames
by summed worker elapsed time. These wall times include different CPU
loads as tests and follow-up trials overlapped the candidate.

#### Confirmation and reciprocal checks

The [confirmation table](SHIP_DEFENSE_CONFIRM_STAGE15.csv) contains
2,928 deployments. Select a single group in `work.ppo.fleet_review`
with `--panel confirm`, `--panel mirror` or `--panel reciprocal`. Each
row gives the exact opponents and seeds for `work.ppo.fleet_defense`.
Use `--pairs Ship/Opponent ...` and `--rosters coded user` for fixed
opponents. The `joint` roster fixes the **opposing** pilot at the trial
policy for both sides of a paired comparison.

- Screen review selected 22 pairings. Add the large single-roster
  changes Arilou/Mycon, KzerZa/Supox and Yehat/Supox and the Druuge
  mirror. For 25 pairs use 88200–88203 at 100 s, 16 starts per policy
  per fixed roster. For the Kzer-Za mirror use 88200–88207 at 100 s
  against all three opponents. No positive screen interval repeated
  on its original roster.
- At 100 s, Arilou against coded Kohr-Ah fell −0.956 [−1.581, −0.331].
  Teleports dropped 109 → 10, primary fire 626 → 334 and exposure
  671 → 238 s. Flag SS, WS and three additional early empty losses.
  Trained Kohr-Ah also flagged WS. Against Mycon, harm fell −1.710
  [−2.819, −0.601] coded and −1.884 [−3.166, −0.602] trained.
  Survivors fell 8 → 2 and 6 → 2. A short projected miss was inadequate
  evidence for cancelling a teleport. Also reject the Arilou change
  against coded Orz, −0.474 [−0.862, −0.086]. Review Chmmr SW against
  trained Mmrnmhrm despite the positive overall estimate.
- In the Kzer-Za mirror the paired change was +0.267 [−0.100, +0.634]
  coded, −0.150 [−0.603, +0.303] trained and +0.026 [−0.309, +0.361]
  against the replacement, with a loss in SW. The Orz mirror improved
  against trained Orz by +0.804 [+0.002, +1.606] but declined against
  coded Orz by −0.359 [−0.773, +0.055]. Neither qualified.
- On the opening 50 s seeds, test all 25 mirrors and both directions
  of the 23 non-mirrors against `joint`. Druuge/Orz, Orz/KzerZa and
  Thraddash/KohrAh had positive intervals. Arilou/Melnorme,
  Druuge/Thraddash, Supox/Chenjesu and Umgah/Spathi had negative ones.
  Hold the accepted individual tactics fixed for further tests.

#### Independent repeats, challenges and timing

The [challenge table](SHIP_DEFENSE_CHALLENGES_STAGE15.csv) keeps its
panels separate. The name in the first column selects `--panel`. In
all, 3,168 deployments include 400 uncached timing replays.

- `extended100` uses 88300–88307 against fixed coded, trained and
  changed opponents for Chmmr/Mmrnmrhm, Druuge/Melnorme, Orz/KzerZa,
  Orz/Orz and Thraddash/Spathi. None of the 15 paired output intervals
  excluded zero. Orz/Orz was −0.072 coded, +0.091 trained and −0.036
  against the replacement. Orz against coded Kzer-Za reversed to
  −0.312 [−0.918, +0.295].
- `repeat50` and `changed50` repeat the losses on 88400–88401 at the
  original horizon. Supox against Chenjesu lost SS against both coded
  policies. The pooled result was −0.668 [−2.117, +0.782] against each.
  `damage100` uses 88200–88203 to check the seven additional matchups
  flagged by intervals on harm taken. Against trained VUX, the change
  in Supox harm taken was −0.223 [−0.390, −0.057], with 80 → 20 limpets over 973 → 993
  active seconds. The dealt change of +0.484 [−0.845, +1.814] was
  uncertain. The direction of the defensive result reversed from the
  screen.
- Use seeds 88500–88501 for `low` (quarter battery), `one` (one point),
  `limpet` (one attachment), `delay0`, `delay10`, `fast` (high speed)
  and `rotate` (successive coded replacements). Each row names its own
  first opponent. The five rotating pairs reached 50 additional types
  summed over starts on each policy. None had a clear gain.
- Recheck flagged challenges on 88600–88603 at 100 s. Flag more early
  empty losses for low Arilou against trained Kohr-Ah and one-point
  Yehat against coded Kzer-Za. Chmmr with one limpet failed to gain
  against either Mmrnmrhm. For Orz/KzerZa, a zero-delay coded gain and
  high-speed loss in the screen became +0.940 [−0.118, +1.999] and
  −0.010 [−0.548, +0.528]. Do not mix these conditions.
- For `cost`, take each ship's coded matchup with the most changes
  of command (first alphabetically on ties). Replay the 50 s starts
  in a fresh cache with 16 workers and no concurrent evaluations.
  All 400 deployments reproduced every non-timing result and counter.
  The control used 1,261 µs per decision over 107,375 decisions and
  the trial 1,300 µs over 115,405. Per-worker throughput was 324 and
  328 frames/s. These are particularly busy matchups and the pilots
  fly different trajectories. The replay is only timing evidence.

#### Parallel fire at VUX limpets

The centre-line estimate failed a live check. From 230 units ahead,
the incoming limpet passed between the parallel shots of both Utwig
and Yehat and attached. Keep the original fleet trial frozen. The
separate `lanes` option in `work.ppo.limpet_coordination` rechecks each
legal move against the Stage 14 muzzle positions, swept masks and bolts
in flight. When no immediate option avoids the hit, it can wait one
tick and check the shot again. At lateral offsets 0, −16, 16, 24 and
32 the new decisions stopped the limpet with both ships in both slots.
On centre, Utwig fired after turning and Yehat waited until tick two.

The [VUX comparison](SHIP_DEFENSE_LIMPETS_STAGE15.csv), trial
`28ef5952ba31`, has 672 deployments. Use `--first 88700 --seeds 2`
for 50 s, then `--first 88800 --seeds 8 --seconds 100 --rosters coded
user joint`. All differences use the accepted control as reference.
At 100 s the Utwig attachment counts for control, joint and lanes were
474 → 420 → 262 over 2,389 → 2,342 → 2,213 active seconds against coded
VUX. Trained counts were 462 → 409 → 290 over 2,475 → 2,430 → 2,421 s.
Against the changed opponent they were 484 → 430 → 273. Keep the
interception finding. Output remained uncertain at +0.113
[−0.246, +0.471] coded and +0.141 [−0.141, +0.422] trained. Survival
went 22 → 19 and 20 → 22. Yehat changed 62 → 56 and 76 → 72
attachments, with harm changes of −0.094 and +0.061 respectively.
Keep the correction available for experiments. Neither tactic passed.

#### Final decisions

The [last two repeats](SHIP_DEFENSE_REPEAT_STAGE15.csv) use 100 s and
all three opponent policies. On 88900–88911, Supox against VUX reduced
attachments again. Coded counts fell 91 → 59 over 2,370 → 2,346 active
seconds, trained counts 131 → 69 over 2,761 → 2,640 s, and changed
opponent counts 85 → 63 over 2,279 → 2,443 s. Keep this defensive
finding separate. The harm changes were +0.015 [−0.474, +0.504],
+0.455 [−0.034, +0.945] and +0.196 [−0.336, +0.728]. Coded survival
fell 29 → 27. On 88900–88907, the zero-delay Orz/KzerZa estimates
became −0.126 coded, −0.370 trained and −0.144 against the replacement.
All three intervals crossed zero.

**Keep the accepted individual tactics.** Comparing legal combinations
helped in specific encounters with limpets. It did not reliably improve
output across the fleet, and suppressing teleports was particularly
costly. Do not enable the shared trial or any matchup override in battle,
training opponents or demonstrations. A `promote` value in the `gate`
column applies to that row alone. The one positive 100 s result
against trained Orz failed both mirror requirements and the independent
repeat. No tactical change met the complete selection rule.

Checked all five tables, 27,248 deployments including 400 timing replays,
with all 22 review pairs repeated against both fixed rosters. Verified
all 25 changed mirrors, source and pilot identities, four-cell weights,
intervals, counts and exposure. The full source suite passed 1,990 tests.
Battle mechanics, training state, saved pilots and packaged files are
unchanged.
