# Pilot effectiveness and competence

Reference revision `cd761f82`, 2026-12-12. Follow the stages below and record
verification in [the progress log](PILOT_EFFECTIVENESS_PROGRESS.md). Each stage
supersedes the named earlier requirements as it lands. Entries marked as
experiments require evidence before changing defaults. Do not delete saved
pilots or start the fleet training run as part of these changes.

**Training gate passed, 2026-12-13.** The Umgah and Yehat
[transfer experiment](#transfer-to-unseen-pilots) finished under the
earlier entry rules. The [warp-in gate](#warp-in-gate) applies to both
single-ship experiments and fleet training. See the
[verification record](PILOT_EFFECTIVENESS_PROGRESS.md#warp-in-gate)
before starting new runs.

Keep the coded teachers at `0c9ab155` for the current experiment.
The last three stage 5 changes gained 0.00112 mean harm across the
fleet at 100 s, with a paired 95% interval of [−0.00010, +0.00234].
The [remaining cases](PILOT_EFFECTIVENESS_PROGRESS.md#which-weaknesses-repeated)
are diagnostic matchups. Reopen a coded tactic when a failure persists
after PPO across independent starts and the teacher could demonstrate
a missing behaviour. Continue to fix reproducible simulation, observation
and scoring errors. Retain schema 15 and the decisions from 5a and 5b.

## Goal and evidence

Build strong coded teachers and select neural pilots that remain competent
under varied conditions. Effectiveness is the lasting harm one ship causes
before permanent death or loss of useful fighting ability. Competence is
the breadth of circumstances in which it can do so.

The reference screen covered 25 × 25 ordered matchups, mirrors included,
four strength cells and two seeds per cell. Extending all 1,296 survivors
from 50 to 100 seconds raised mean harm from 1.139 to 1.634 at 40.8% more
simulation frames. Of 116 survivors with no output, 40 eventually scored.
Among 243 survivors who did no more harm, a 30 s gap in credited harm
identified 128 and a 15 s gap in pressure identified 119. The respective
warnings also flagged 112 and 164 ships that later scored. These exploratory
numbers use harm 3. Recheck them under the new ledger.

## 1. Lasting harm, version 4

Revise phase 5 and D10 of the Harm spec and the accounting used by PPO D10.
Keep the scale sqrt(target cost / highest catalog cost), normal crew
denominator, 0.5 crew share and 1.0 kill share. For a fresh ordinary hull
the total available is 1.5 times the scale. A weak hull retains its kill
share. Report full and weak starts separately. Keep Pkunk half lives,
launched crew escrow, Chmmr settlement and Utwig shield loss.

- Count effective enemy crew missing below the level at the start of the
  life. Record who caused each loss. Restoring crew fills the most recently
  lost levels first and reverses only their credited amounts, on the
  recovery frame. A planet, self-harm or a departed attacker cannot earn
  or reverse the current pilot's credit. A new loss of restored crew is
  attributed afresh. Extra crew above the starting level must be removed
  before damage counts. Own crew losses and gains still follow actual crew.
- Each limpet pays the existing diminishing amount immediately as an
  advance against the hull kill. Subtract the cumulative value of attached
  limpets, including those present at entry, from the remaining hull kill
  on both sides. Never reduce satellite or disarm credit or make a kill
  negative. Reset on rebirth. A death from an unrelated cause awards no
  extra kill. The same full kill must be worth the same by either route.
- Keep component totals and distinguish positive advances from refunds.
  Do not reset pressure on a refund. Version stored measurements and
  re-evaluate stale comparisons. Regenerate the fleet picker table using
  current coded and available pilot rows. The picker still compares
  absolute net exchanges between different ships per the Inference spec.

## 2. Measure progress and competence

Keep the existing credible-pressure clock, including defensive contacts
and its pauses. Also count active frames since output last exceeded its
prior maximum for this deployment. This second clock prevents repeatedly
repairing and inflicting the same damage from looking like sustained
progress. Pause while either ship is unavailable. Continue across enemy
replacement and natural rebirth. Start afresh on own replacement.

Report dealt and taken harm separately, kills, survival at the cap,
pressure, active time, quiet and progress gap P90, share over 15 s without
pressure and over 30 s without progress, zero output, early permanent
losses with zero output (within 15 active seconds) and empty survivors.
Include opening and trailing gaps. Keep per-cell means and paired 95%
intervals. Weight each starting cell equally even with extra short fights.
Never infer ineffectiveness from low crew, silence, survival or a clock alone.

## 3. Coded selection and confirmation

Revise D12 and the later pace exceptions in the Harm spec. Screen at 50 s.
Confirm finalists at 100 s on fresh matched seeds, retaining every start
and stopping at permanent loss. Carry state through the whole fight. Longer
comparisons are warranted when the result is still changing. Do not mix
horizons or score versions in a paired comparison or resume stale rows.

Compare output within each cell, including near-zero cells. A positive
lower bound on the equally weighted paired mean is required for automatic
promotion. A clear cell regression, a paired increase in early empty
losses with a positive lower 95% bound, or insufficient repetitions to
estimate variance calls for review. Show pressure,
progress gaps and empty losses alongside the result. A better pace alone
cannot promote a tactic and a slower productive pass can win. Confirm with
the opponent held fixed. Check changed opponents and mirrors separately
before adopting reciprocal tactics. For mirrors, confirm the gain against
the incumbent and again against the proposed replacement, holding the
opponent constant within each comparison. If only the first test passes,
send the tactic to review. When reciprocal tuning cycles or reaches its
round cap, compare joint output on common starts and retain the earliest
pair on ties. This removes the remaining pace-only route to promotion.
Recheck regressions on fresh seeds.

## 4. Neural evaluation and selection

From 2026-12-16, PPO routine evaluations use the training fight length
so selection accounts for damage in longer fights. The independent final
test doubles this limit. Apply the same cap to both pilots in each pair
and recheck incumbents when the limit changes. The coded tactic screens
and separate challenge experiments retain their own limits.

Use paired deployment output to compare checkpoints of the same ship
and to qualify releases. Retain net exchange for the fleet picker and as
a diagnostic. Carry separate dealt and net rows through caches, metadata,
release checks and the training display. Include objective and horizon
in evaluation identities. Recheck incompatible incumbents. Keep a durable
report by opponent and starting cell, including the greatest reliable
losses and counts of empty deployments. Retain distinct unseen final seeds.
Use equal representation across all 100 opponent and strength combinations.
Report uncertainties and review concentrated losses before release.

Add a challenge panel with archived and updated pilots, varied delay,
intermediate crew and battery, permanent impairments and varied geometry.
Test a deterministic sequence of different successors after kills, with
the same sequence for each candidate and no future identity in observations.
Use these diagnostics to distinguish a specialist from a general improvement.

Run this as a separate, read-only evaluation. Freeze both pilots and the
opponent rosters before the first flight. Allow archived pilot folders,
record each fallback to coded and refuse missing candidates. Pair the
starting geometry, delays, impairments, initial opponent and order of
successors. Vary geometry with the arena seed. Only an ordinary replacement
advances the roster. Rotate through all types before repeating. The
challenge changes the successor order only. Apply the same
[warp-in rules](#warp-in-gate) to fixed and rotating replacements.
Report results by roster, starting profile and first opponent. Group
repeated comparisons on the same starts when estimating uncertainty.

## 5. Observable history and coded tactics

Append a bounded time since visible progress and trial a rolling recent
progress input. Keep the quiet clock. Derive inputs only from observable
state, including visible satellites, limpets and irreversible shield loss.
Preserve perception delay, invisibility, pauses and resets. Never feed
privileged scoring events or a test countdown to a pilot. Verify identical
timing for coded teachers, copies, rollout opponents and live play on both
sides. Test replay parity and controlled examples that differ only in time.

Trial reassessment after 15 active seconds and a stronger warning after
25–30. With pressure but little progress, vary attack timing and energy
use. With neither, reconsider the approach. Do not force a charge or time
out a deployment. Prefer a proven opening when delay itself is costly.
Retest Yehat interception against Mycon, Kohr-Ah pursuit against Thraddash,
Melnorme release against Arilou and Chmmr pursuit against Spathi first.
Check transfer, reciprocal tactics, VUX and Androsynth empty losses.

### 5a. Gravity assists to maintain firing distance

Explore deliberate planet passes for **Mycon, Earthling and Chenjesu**.
The hypothesis is that a slow, long-range ship can gain speed, coast
away from a pursuer and turn to deliver damage while staying outside
the pursuer's effective reach. Prioritize Mycon against the updated
Yehat. Include fast pursuers, opponents with comparable range and
enemies that disengage. Test both favorable and awkward planet positions.

Use each ship's current policy as the control. Earthling already seeks
the planet when slow and it lies away from the opponent. Mycon tries
a pass when slow and earlier steering rules leave it free. Chenjesu
has no dedicated gravity assist in its current table. Compare those
policies with a version that disables deliberate assists while retaining
collision avoidance, and a version that plans entry, exit and firing.

- From the same visible inputs, project both sides of the planet and a
  direct course. Account for current drift, thrust, turn timing, gravity,
  the opponent's likely intercept and the next arena wrap. Reject
  collisions and passes that give a pursuer an easy close engagement.
  Compare an opening pass with one taken opportunistically during combat.
- After the pass, preserve useful excess speed by coasting while aiming.
  Plan when to turn back, take another pass or abandon separation to
  exploit a vulnerable target. Check whether a ship outruns its own shot.
  For Mycon include regeneration and plasmoid clearance. For Earthling
  preserve energy for point defense. For Chenjesu coordinate held crystal
  release, detonation and DOGI deployment.
- Record attempted and completed passes, exit speed and direction,
  time in useful firing range outside enemy reach, close encounters,
  planet hits, productive attacks and harm after the pass. Include starts
  where no pass occurs. Report damage taken, kills, survival, empty
  losses, both gap distributions and decision cost. A speed gain or a
  longer retreat earns no score by itself.
- Use paired seeds, all strengths and fresh 100 s confirmation under
  stage 3. Check against fixed coded and trained opponents and rotating
  successors. Retain a tactic only if lasting output and competence
  support it. Decide per ship and matchup before sharing the rule.

### 5b. Gravity assists to escape pursuing units

Test this defensive use across all 25 ships, including ships with short
range or high normal speed. Compare a direct escape, the existing
defense and each feasible side of a planet pass. Separate the benefit
of increased speed from forcing pursuers onto a longer path. Use the
observed threat positions, headings, attack delays and time to contact.
Keep hidden units hidden. A detour only helps if the ship can reach
the pass before the threat catches it or still recover after contact.

| Threat | What to test | What to measure |
| --- | --- | --- |
| Kzer-Za fighters | Put the planet between the ship and attacking fighters, allow for their path around it and compare with shooting them down. Distinguish returning fighters. | Fighter hits, crew lost, time until a renewed attack and energy spent on defense |
| VUX limpets | Outrun or divert incoming limpets. Separately test escaping with existing limpets using the ship's reduced acceleration and turn rate. A pass cannot remove attached limpets. | New attachments, movement retained and time to regain useful separation |
| Chenjesu DOGIs | Test whether an exit vector keeps the ship clear after a DOGI bounces off the planet. Allow for repeated approaches. | Contacts, battery drained, time without enough energy to attack or defend and time until the next useful shot |

Include single and multiple pursuers, nearby and distant planets, low
crew or battery, existing impairments and unfavorable wrap geometry.
Test whether the enemy hull can intercept the exit. After clearing the
threat, turn the gained speed into a firing pass, a counterattack or
time to recharge. Record how often the ship re-engages and how much
lasting harm it then deals. Compare full deployments on matched starts
under stages 2–4. Escapes, speed and survival have no standalone bonus.

## 6. Experiments before restarting all ships

### First neural screen

Start with **Yehat, Umgah, Mycon and Zoq-Fot-Pik**. These include a
previously successful learner, frequent early losses, long stalls and
a difficult Thraddash matchup. Keep all trial files separate from
installed pilots. Make one fresh four-round copy per ship. Use the same
copy, initial critic and optimizer state for all its comparisons.

| Trial | Own loss weight | Discount per frame |
| --- | ---: | ---: |
| Control | 1 | 0.998 |
| Quarter loss | 0.25 | 0.998 |
| Zero loss | 0 | 0.998 |
| Longer horizon | 1 | 0.9995 |

Run ten iterations per trial for the first screen, including the three
critic-only updates. Keep 300 fights per iteration, 50 s, all 25 fixed
coded opponents, four strength combinations, three matched seeds and
the normal training delays. Fix the quiet cost at 0.25 per 10 s after
15 s. Use matched minibatch seeds. Share sampled flights only while the
policies and fight settings are identical. Weight both own losses and
their reversals in the learning target. Keep actual net exchange, the
quiet cost, terminal boundaries and the evaluation ledger independent
of that weight. Apply each discount to bootstrapping and GAE.

Evaluate the coded teacher, copy and iteration ten on the same reserved
100 s starts against all coded opponents at delay five. Compare each
trial to control by paired lasting harm, with diagnostics by opponent
and strength. Keep the release seeds unseen. This short run tests
learning direction. Confirm promising changes with longer training,
independent training and evaluation seeds and the rotating challenge
before choosing defaults. Leave the full fleet paused.

### Continue the two discount trials

The [ten-iteration results](PILOT_EFFECTIVENESS_PROGRESS.md#ten-iteration-results)
did not resolve a winner. Continue the control and longer horizon
to 30 iterations for all four ships. Keep the own-loss weight at 1.
Restore each branch's policy, teacher, critic and both optimizers.
Continue the seed sequence, update schedule and penalty for straying
from the copy. Keep the original checkpoints and measurements intact.

Use fresh matched starts at 100 s to compare both discounts, each
against its own iteration-ten policy, the coded teacher and a frozen
installed pilot. Keep 25 opponents and four strengths equally represented.
Separately run the stage 4 rotating challenge against frozen coded,
Default and User rosters for the two new policies and both references.
Group repeated geometry for intervals. Review early empty losses,
stalls and concentrated regressions before extending promising trials
to 60–100 iterations. Test the quiet cost separately. Keep the release
panel reserved and the fleet paused.

### Sixty iterations and reduced quiet cost

For ships showing improvement after 30 iterations, continue the
standard discount from its iteration-30 state to 60. Also train a
second branch from that same state. Change only the quiet cost in
the second branch from 0.25 to 0.05 per 10 s after 15 s. Retain
the full own-loss penalty and the 0.998 discount in both. Match
the training starts and shuffle seeds, and use separate optimizers
initialized with the same moments and step counts. This measures the
effect of reducing the cost after iteration 30.

On fresh fixed and rotating starts compare these branches to one
another, the common iteration-30 parent, coded and the same installed
pilots. Look for missed openings, early empty losses and unproductive
retreats. Use a separate directory, preserve previous results and
review transfer before deciding on further training.

Where the standard control continues improving on both panels,
extend it to 100 iterations. Use a fresh pair of panels to compare
60 and 100 with each other, coded and the frozen installed pilot.
Keep all training settings fixed. This checks whether continued
training closes the observed gap to older pilots at similar iteration
counts. The training histories and opponent pools still differ.

### Transfer to unseen pilots

Umgah improved on both panels through 100, while Yehat's gains
from 30 to 60 were clear only on fixed starts. Repeat PPO on both
ships from their original iteration-zero copies and critics. Use a
new training seed block. Give both branches the same starts, delays,
minibatch seeds, budget and standard learning settings. Compare
coded-only training with a fixed mix of half coded and half learned
opponents. For each opposing ship, freeze three recent main pilots
whose weights differ from all evaluation pilots. Sample their actions
as in ordinary pool training. Keep the training mix balanced across
opponents, independent of the evolving scores.

Queue both ships through 60, then both through 100. Use fresh fixed
and rotating panels at each checkpoint. Measure transfer primarily
by paired lasting harm against the frozen User roster, which has a
learned pilot for all 25 ships. Report coded and Default rotations
separately since some Default slots fall back to coded pilots.
Group repeated opening geometry for intervals. Compare with coded
and installed pilots and check for fixed regressions and early empty
losses. At 100 also fly the saved iteration-60 pilots on the new
starts. The first check is informational. Keep release seeds and
installed pilots intact.

### High-speed openings

Treat arena openings as samples of combat already in progress. To give
pilots practice using and countering momentum, draw a fast start in 20%
of eligible copy and PPO training fights. Choose one eligible side
uniformly, giving each side 10% when both qualify. Exclude non-inertial
ships and stationary Vux close starts. Use an independent seeded stream
so ordinary placement, headings and the other ship's velocity stay paired.

- Keep the random travel direction independent of facing. Draw speed
  uniformly from 1.10 to 1.75 times normal max thrust, capped at the
  gravity-whip limit of 72.
- For Thraddash use the A2 thrust rating (72) and for Druuge use the A1
  recoil rating (96), even above the gravity-whip limit. This changes
  initial conditions only. Ordinary thrust and ability physics stay intact.
- Keep the standard opening distribution for fixed and rotating benchmarks.
  Allow separate challenge runs forcing either eligible side to start fast.
- Fresh arrivals use their normal game entry velocity. Survivors retain
  their momentum. This supersedes random velocity on arena replacements.

### Warp-in gate

Previously the surviving AI in Fight mode could read an untrackable
entrant's arrival point as soon as entry began. Ordinary arena
replacements skipped the trail. This gave the survivor different
information and preparation time depending on the mode.

Keep the following behavior covered before new training runs.

- Use the same reveal and activation timing in Fight mode, training,
  fixed evaluations and rotating evaluations. Apply it to ordinary
  replacements and Pkunk rebirth, including headless simulations.
  Keep an off-screen replacement hidden throughout any prior wait.
- Until the trail first shows a silhouette at the final arrival point,
  neither coded nor neural pilots may read that point directly or
  infer it from privileged inputs such as enemy distance, bearing
  or relative position. Use the same simulation frame for the reveal
  without a display. Preserve the survivor's ability to maneuver and
  fire, including anticipation from cues available to a human player.
- Keep the entrant protected, untrackable and unable to act until
  materialization. Preserve held human controls and discard entry taps.
- Count from the start of each trail. Reveal at elapsed frame 22 and
  activate at 35 with the current animation. A second entry must not
  reset the first. Keep the arena's off-screen wait before the trail.

Mark the gate as passed only after source regression tests pass and the
[progress log](PILOT_EFFECTIVENESS_PROGRESS.md#warp-in-gate) records
the evidence. Compare two otherwise identical starts with different
hidden destinations. Check coded and neural inputs for leaks before the
reveal, then verify the reveal frame, first actionable frame and first
possible hit across modes. Cover both player slots, simultaneous entry,
ordinary replacement and Pkunk rebirth. Keep results measured under
the old entry rules separate from post-fix comparisons.

### Further experiments

- The reduced quiet cost gave mixed results. Test zero quiet cost
  separately. Test whether discounting future gains after a long stall
  works better than a continuing penalty. Avoid paying
  for firing or surviving, or making early death a way to earn a bonus.
- Compare bounded history with a small recurrent model on representative
  ships under matched compute and training seeds. Preserve the action set.
  Include resets, sequence boundaries and inference cost. Use held-out
  combat performance after copying and PPO. Action agreement alone is weak
  evidence. Fresh networks are acceptable for structural changes.
- Calibrate disability values by measuring victims' lost future output in
  paired follow-up fights. Test equal and linear cost weights and sensitivity
  to weak-target finishes. Keep square-root weighting pending evidence.
- Report reference revision, seed blocks, opponents, delays, samples,
  uncertainty, regressions and cost. Run source tests. Update active specs
  and this work's progress log with decisions before fleet-wide retraining.
