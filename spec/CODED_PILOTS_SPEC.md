# Coded pilots, 2026-12-12

The later [pilot effectiveness spec](PILOT_EFFECTIVENESS_SPEC.md) revises
the scoring, screening and observation instructions below in stages. Historical results
here use harm 3. See [progress](PILOT_EFFECTIVENESS_PROGRESS.md).

This supplements the Harm and PPO specs. The user approved the baseline
review and asked that a neural pilot be able to copy timed decisions.
Keep the existing battle rules, action space, observations and scores.
Leave saved pilots alone. Track the steps and the evidence here.

## Steps

1. Use the existing saved comet attack against Earthling and Thraddash.
   Test the earlier Umgah approach against Earthling, retaining the safer
   run when badly damaged against a fresh opponent. Keep the response to
   a charging comet in the reciprocal check.
2. Predict first contact with the hull, including large homing plasma.
   Give Yehat credit for shield time already purchased. Use the observed
   turret angle, cooldown, energy and perception delay for anticipated
   shots. Keep hidden objects hidden.
3. Project turns with the battle's credit cadence, held and fresh keys,
   effective movement including limpets, and actual timer phases. Check
   that a projected intercept can turn in time. Use this in evasion and
   planet escapes. Keep observations and the physical simulator independent
   of changes to the coded controller.
4. Adjust charge release, approach and pursuit for the reviewed matchups.
   Switch tactics on selected long pursuits using the existing quiet clock.
   Only use observations available to the copying network for the trigger.
   Keep the current pressure definition, pauses, reset and 30 s cap.
   Supply the clock on either side of the arena, including copy and PPO
   opponents, and in battle. Avoid duplicate watches for measured sides.
5. Verify source tests and paired deployments with both controllers updated.
   Report harm, pace, regressions and sampling limits. Recheck both sides
   where a counter changes. Preserve the 15 s pace target and check special
   cases against the established rules in the Harm spec.

## Progress

Before implementation, 100 fresh seeds per starting cell confirmed the
saved ram against Earthling and Thraddash and the earlier Umgah hop against
Earthling. The latter lost ground starting weak against a strong Earthling.
The same ram against Druuge had a 35 s quiet P90, so use a hybrid there.

### 1. Approach and counters

Androsynth uses the saved ram against Earthling and Thraddash. Against
Druuge it approaches with one bubble at a time and commits below 2,400
units with at least 80% battery. When the Mauler recoils through the wrap,
the comet can aim for the earlier meeting across an arena edge. Earthling
crosses the comet's path when it cannot launch a useful nuke and keeps
point defence. Umgah uses the earlier hop against Earthling except when
at or below a quarter crew against a healthier opponent. Against Druuge,
lead the pass by the flight time, dropping the Umgah's drift and allowing
for a ready, aligned Mauler's recoil.

### 2. Defence

The defensive sweep uses hull and projectile sizes, remaining life and
relative movement. Mycon plasma changes radius as it ages. These are
estimates of contact with the sprite masks. Leave a little extra room for
a Supox slide. Yehat saves the cost of refreshing active protection and
gives a needed shield priority when it cannot afford both actions. Utwig
continues to hold a paid shield. Project delayed shots only from visible
state, including an Orz turret's bearing. An Arilou can teleport from a
predicted imminent hit if cooldown provides evidence of a launch.

### 3. Flight

The [gravity assist experiment](PILOT_EFFECTIVENESS_SPEC.md#5a-gravity-assists-to-maintain-firing-distance)
tests whether Mycon, Earthling and Chenjesu can preserve firing distance
by gaining speed near the planet and aiming while coasting. Keep
the existing planet rules as controls until measured.
Also [test defensive planet passes](PILOT_EFFECTIVENESS_SPEC.md#5b-gravity-assists-to-escape-pursuing-units)
across the fleet to escape fighters, incoming limpets and DOGIs, then
regain a useful attacking position.

The [paired trials](PILOT_EFFECTIVENESS_PROGRESS.md#gravity-trials-baseline-aa0af3aa)
retain the existing planet rules. Faster exits did not consistently
increase lasting harm. The Mycon timing change below did.

Live projections use the same credit accounting as battle controls,
including a fresh tap, a held key, the initial turn and thrust timers and
the movement penalties from limpets. A shot interception has to fit the
time to turn after refining the lead. Preserve the nominal horizon in
the existing observation. Verify turns and speed against the simulator.

### 4. Timing and attacks

The [stage 5 follow-up](PILOT_EFFECTIVENESS_PROGRESS.md#stage-5-follow-up)
extends the firing-range intercept to VUX against Spathi and Thraddash.
Keep the beam and limpet rules. Against Thraddash with at most a quarter
of VUX crew left, keep away until a limpet has attached. Closing earlier
caused more empty losses against the trained Torch.

Against Mmrnmrhm, Androsynth uses the saved ram from any range on a
90% battery and leads the target during the comet attack. This revises
the straight ram in the Harm spec's earlier step 2.8a. Starting earlier
helped even with straight steering, but the lead produced more lasting
harm across both fixed opponents. The mirror keeps its old policy.

After seeing comet form end against Mmrnmrhm, allow a return attack
at six battery units plus one per 240 units of distance, keeping the
90% switch at any range. On subsequent comets, take the earliest
intercept including wrapped paths. Keep the original lead throughout
the first comet and retain the usual recharge and band state across
opponent changes. Reset the pass history on replacement. The shorter
recharge and wrap intercept improved later rams at a cost in survival.

Against Melnorme, Arilou can use the same emergency teleport as against
Orz and Thraddash. Require visible evidence of a launch in the primary
cooldown and a projected hit within two frames. This covers a close
release during perception delay without reading the hidden projectile.

Against a faster Yehat, Mycon reserves a close shot while it has at
least 12 crew and enough battery for two plasmoids. Lead the target
by five frames, preserve overspeed and fire within 400 units and
35 degrees if the ship will clear the plasmoid. Keep earlier planet
and evasion decisions. Keep opening regeneration below 12 crew.

After observing that full reserve against Yehat, prepare a second
crossing as the battery recharges to 16. Keep the five-frame lead
and clearance check, firing within 525 units with at least 20 battery.
With at least 12 crew beyond 1,300 units, save the shot and keep normal
range control. Skip this follow-up with attached limpets or without
a faster pursuer. Reset reserve history with the pilot. The restriction
protects partial and impaired openings where starting the turn early
increased empty losses. It changes the earlier return to range control
because the old rule could spend the next shot facing away.

For the 525-unit follow-up, widen the release angle from 35° to 90°
only after observing Mycon's own primary cooldown with the reserve
history above. Both when observing the cooldown and when shooting,
require a nonzero delay on Mycon and visible crew damage on Yehat.
Also require at most nine Mycon crew or more than five Yehat crew.
Wide shots against untouched targets cost early empty losses under
unequal delays. A healthy Mycon spending a shot at a wide angle
against a weak Yehat lost harm with rotating successors.

Keep the five-frame lead, clearance check, 45° thrust limit and
35° opening. Regeneration alone never widens the angle. The wider
shot lets the plasmoid home in on a passing Yehat before the hull
finishes turning. Reset launch history with the pilot.

Against Chmmr, Spathi starts its retreat at a projected range of 950,
approaches from beyond 1,150 and limits closing speed to 35 on entry.
The extra room helps it turn out of the tractor pull. Keep the usual
gun and rear missile control with at most one visible satellite.
With two or three, use 1,150 and 1,400 at the same entry speed.
Reserve energy for the forward gun. Within 1,510 units, try the
orbit-predicted satellite shot after steering, keeping normal fire
against the hull when aligned. Salvos damaged more escorts and the
wider turns reduced exposure. See the [paired results](PILOT_EFFECTIVENESS_STAGE5C.csv).

Against Thraddash, keep Kohr-Ah's usual defence with more than 95%
or at most 30% crew. In between, advance on the saw lead at 1,400
units or farther and thrust within 55°. Closer in, line up the saw
and turn 80° off the bearing while it is in flight, thrusting within
45° of that heading. Reserve gas for the ship itself in range. This
narrower pursuit improves output against the coded Torch while leaving
weak starts unchanged and limiting the extra damage taken against
the trained pilot. It does not establish a gain against that pilot.

The quiet clock is elapsed active time without pressure, not elapsed
fight time or time since damage. The trigger reads the same normalized
value as a copied pilot. A fresh ship resets it. A watch already running
for scoring or training supplies the value, otherwise the arena or live
battle supplies a watch for the selected side. A teacher label at the
threshold must change with only that input changed in a controlled
example. This tests whether the decision can be represented. How often a
trained pilot reproduces it still depends on the training data and fit.

Schema 15 also gives each viewer the time since visible progress and
the frequency of recent advances (PPO D19). The scoring ledger stays
private. Keep the quiet clock available separately. Evaluate Yehat
against Mycon with an intercept at firing range, projecting Mycon's
observed thrust and allowing for Yehat's drift. Keep normal evasion,
planet avoidance and shield priority. Compare the change from the
opening with waiting for an observed stall. Restrict the experiment
to this matchup until there is evidence for its use elsewhere.

Test the same short prediction of enemy thrust for Chmmr against
Spathi with a 32-frame lead limit. Keep the existing tractor rule.
For Melnorme against Arilou test releasing a held charge on the bearing
after the current turn, preserving earlier defensive actions and the
normal release when also firing confusion. Confirm each tactic on
fresh seeds with the opponent fixed. Check the reciprocal deployment.
Keep the usual release below the battery cost of confusion. Waiting for
tighter alignment with too little energy to disrupt the next pass led
to more early empty losses in the challenge panel.

Use a direct approach for Chmmr after a quiet spell against Thraddash.
Extend tractor range against a low-energy Torch. Holding the tractor
back until the Torch ran low made this fight worse. Keep pulling Shofixti.
Ilwrath can try a gravity pass and then a limited lead. An indefinitely
long intercept made it keep chasing a target that had already turned.
Arilou tries to cut across the wrap and can change position by teleporting
if it cannot close. Druuge and Earthling can also intercept a distant
Androsynth. A stalled Umgah can use a partial run against Druuge.

Melnorme uses the existing enemy confusion time, active shield flag,
battery, own charge and visible friendly secondary slots. Aim confusion
before releasing the primary against a usable shield. Keep the charge
through the pulse's flight. Confirm that confusion will last until impact
and that existing protection has ended. If the pulse misses, take an open
shot or finish charging. Keeping a shot indefinitely blocks regeneration.
Do not renew confusion unnecessarily. The charge can still be used to
intercept a dangerous shot by the higher priority evasion rule.

### 5. Verification and limits

The pulse launches on the centreline about 92.5 units ahead, using the
actual arena assets. The small test placeholders gave a spurious lateral
offset. The live regression test now checks the launch position and the
first release against a shielding Yehat and Utwig. After six quiet seconds,
try to intercept or take an open shot instead of prolonging the setup.
Apply the same sequence to Thraddash to interrupt the afterburner.
Trying it indiscriminately against other secondaries cost harm or pace
in the exploratory runs, so the remaining matchups keep their usual aim.

In a controlled copy check, record one Ilwrath position against a fleeing
Thraddash at each clock value from 0 through 144 frames. Only input 622
differs. Fit the regular CPU `fit_copy` model in memory on the even frames
repeated 160 times, seed 37. It agreed on all 72 unseen odd frames and
changed actions at frame 72, like the coded pilot. This isolates a timing
decision. It does not measure the quality of a complete trained pilot.

#### Development comparisons

Use `arena.build_matches` with the standard five-frame delay, compact
arena assets, all four starting strength combinations and equal weight
per combination. Run `deployment.measure(match, full=False)` on the
original and revised controllers with the same seeds and both sides
updated. The rows below used seeds 16500–16519 for 80 deployments or
16500–16507 for 32. Some of these seeds also informed tuning. Harm is
mean deployment damage plus kill credit. The approximate
95% margins use 1.96 times the standard error of the equal-weight mean
of paired differences across the four cells. P90 is the 90th percentile
of the longest spell without pressure per deployment, in seconds. The
last column counts deployments with at least one frame of pressure.

| Pilot vs opponent | Pairs | Harm | Change | Quiet P90 (s) | Any pressure |
| --- | ---: | ---: | ---: | ---: | ---: |
| Androsynth vs Earthling | 80 | 0.119 → 1.834 | +1.715 ±0.188 | 4.8 → 11.5 | 100% → 100% |
| Earthling vs Androsynth | 80 | 0.022 → 0.110 | +0.088 ±0.063 | 50.0 → 2.8 | 14% → 99% |
| Androsynth vs Thraddash | 80 | 0.284 → 1.763 | +1.479 ±0.295 | 9.8 → 13.2 | 99% → 100% |
| Thraddash vs Androsynth | 80 | 0.096 → 0.167 | +0.071 ±0.084 | 50.0 → 2.4 | 60% → 81% |
| Androsynth vs Druuge | 80 | 0.035 → 1.054 | +1.019 ±0.156 | 19.6 → 14.0 | 100% → 100% |
| Druuge vs Androsynth | 80 | 0.029 → 0.406 | +0.377 ±0.139 | 50.0 → 7.5 | 15% → 89% |
| Arilou vs Orz | 80 | 0.130 → 0.510 | +0.380 ±0.133 | 14.0 → 50.0 | 18% → 63% |
| Arilou vs Thraddash | 80 | 0.018 → 0.363 | +0.346 ±0.110 | 21.6 → 50.0 | 4% → 56% |
| Arilou vs Spathi | 80 | 0.004 → 0.054 | +0.050 ±0.036 | 50.0 → 50.0 | 10% → 54% |
| Yehat vs Mycon | 80 | 0.268 → 0.461 | +0.193 ±0.105 | 22.5 → 41.8 | 68% → 86% |
| Utwig vs Mycon | 80 | 1.088 → 2.362 | +1.273 ±0.253 | 18.7 → 28.3 | 70% → 99% |
| Yehat vs KzerZa | 80 | 0.228 → 0.295 | +0.067 ±0.114 | 46.3 → 38.9 | 55% → 64% |
| Melnorme vs Yehat | 80 | 0.230 → 0.763 | +0.533 ±0.143 | 13.0 → 12.6 | 98% → 95% |
| Umgah vs Earthling | 80 | 0.090 → 0.188 | +0.098 ±0.083 | 20.6 → 17.7 | 24% → 31% |
| Umgah vs Druuge | 80 | 0.063 → 0.111 | +0.048 ±0.054 | 44.5 → 45.8 | 8% → 14% |
| Ilwrath vs Thraddash | 80 | 0.009 → 0.025 | +0.017 ±0.032 | 19.5 → 23.4 | 5% → 8% |
| Ilwrath vs ZoqFotPik | 80 | 0.016 → 0.046 | +0.030 ±0.035 | 10.3 → 16.5 | 6% → 20% |
| Chmmr vs Thraddash | 80 | 0.090 → 0.268 | +0.178 ±0.087 | 50.0 → 50.0 | 10% → 34% |
| Chmmr vs Shofixti | 80 | 0.143 → 0.153 | +0.009 ±0.025 | 9.7 → 10.3 | 68% → 65% |
| Pkunk vs Melnorme | 80 | 0.804 → 0.857 | +0.052 ±0.166 | 6.6 → 6.0 | 89% → 91% |
| Melnorme vs Utwig | 80 | 0.479 → 0.748 | +0.269 ±0.152 | 18.0 → 11.8 | 88% → 88% |
| Melnorme vs Thraddash | 80 | 2.925 → 3.142 | +0.217 ±0.391 | 13.3 → 10.5 | 100% → 99% |
| Ilwrath vs Spathi | 32 | 0.007 → 0.059 | +0.052 ±0.070 | 36.0 → 33.3 | 16% → 31% |
| Ilwrath vs Syreen | 32 | 0.052 → 0.121 | +0.069 ±0.108 | 11.4 → 12.1 | 19% → 28% |

The 15 s target, scoring and automatic promotion rules are unchanged.
These results include tradeoffs in the requested controller changes.
They are not a new settlement of every pairing. In particular, improved
survival can expose a longer quiet spell. Against Orz, Arilou reached
the cap in 79% of these runs, up from 0%, but still had many empty
passes. Against Mycon, Utwig went from 14% to 93% surviving the cap.
Arilou, Chmmr and Ilwrath still struggle to force contact in some fights.
The small changes against Kzer-Za and Druuge for Yehat and Umgah,
respectively, and the Ilwrath results remain uncertain.

Reciprocal screens used eight seeds per cell. Some opponents lost harm
as the other side learned to defend. Mycon against Utwig fell from 1.211
to 0.042, Orz against Arilou from 4.167 to 0.306, and Yehat against
Melnorme from 1.963 to 0.519. Kohr-Ah against Thraddash fell from 3.620
to 1.613. Repeating the latter with the old small-shot radius restored
much of Kohr-Ah's advantage. Keep the more realistic reach of the
roughly 84 by 74 blade so opponents can respond to it. Raw harm against
another changing baseline cannot establish a fleet-wide gain.

#### Fresh seeds

After selecting the rules, repeat the comparisons on seeds 16700–16711.
These 528 paired deployments cover 11 directed matchups with 48 pairs
each. The same conditions, weighting and uncertainty estimates apply.

| Pilot vs opponent | Harm | Change | Quiet P90 (s) |
| --- | ---: | ---: | ---: |
| Melnorme vs Yehat | 0.254 → 0.760 | +0.505 ±0.166 | 13.0 → 13.4 |
| Melnorme vs Utwig | 0.574 → 0.921 | +0.347 ±0.214 | 19.8 → 11.5 |
| Melnorme vs Thraddash | 2.872 → 2.990 | +0.119 ±0.341 | 11.6 → 13.5 |
| Androsynth vs Druuge | 0.117 → 1.010 | +0.893 ±0.195 | 14.5 → 15.6 |
| Androsynth vs Earthling | 0.097 → 1.854 | +1.757 ±0.235 | 3.7 → 11.2 |
| Androsynth vs Thraddash | 0.320 → 1.944 | +1.624 ±0.334 | 12.0 → 10.7 |
| Arilou vs Orz | 0.068 → 0.459 | +0.390 ±0.153 | 14.9 → 50.0 |
| Arilou vs Thraddash | 0.060 → 0.294 | +0.234 ±0.126 | 30.4 → 50.0 |
| Chmmr vs Thraddash | 0.090 → 0.135 | +0.045 ±0.084 | 50.0 → 50.0 |
| Yehat vs Mycon | 0.397 → 0.662 | +0.265 ±0.195 | 25.2 → 39.3 |
| Utwig vs Mycon | 1.146 → 2.414 | +1.268 ±0.294 | 19.2 → 30.5 |

Both shield matchups for Melnorme improved in this check. The intervals
for Melnorme and Chmmr against Thraddash both include zero. Androsynth
against Druuge came in slightly above the 15 s target. The longer gaps
against Orz, Thraddash and Mycon persisted for the more survivable
defenders. No pace threshold or automatic score was adjusted to hide them.

The source suite passed all 1,782 tests with dummy SDL drivers using
`python -B -m unittest discover -s tests`. No packaging or saved-pilot
changes were involved.
