# Pilot effectiveness progress

Follow [the specification](PILOT_EFFECTIVENESS_SPEC.md). Reference
`cd761f82`, 2026-12-12. The earlier experiments used harm 3.

| Stage | Status | Verification |
| --- | --- | --- |
| 1. Lasting harm | Implemented | Harm 4 and regenerated fleet table |
| 2. Progress and competence | Implemented for scoring | Two clocks, deployment summaries and empty-loss diagnostics |
| 3. Coded selection | Implemented | Paired output, 100 s confirmation, controlled mirrors and cycle checks |
| 4. Neural selection | Implemented | Selection, release margins, chart, final panel and rotating challenge |
| 5. Observable history and tactics | Broad tuning paused | Keep schema 15 and confirmed changes. Use the [fleet reassessment](#continuous-fleet-assessment) to diagnose failures after PPO |
| 5a. Gravity assists for long-range ships | Evaluated | Keep current passes. Adopt the confirmed Mycon crossing against Yehat |
| 5b. Defensive gravity assists | Evaluated | All 25 ships against fighters, limpets and DOGIs. Keep existing defences |
| 6. Restart experiments | [Opponent comparison complete](#transfer-results), fleet paused | [Ten iterations](#ten-iteration-results), [30](#thirty-iteration-results), [60](#sixty-iteration-results) and [100](#umgah-at-100) |
| [High-speed openings](#high-speed-openings) | Implemented | 20.11% of 10,000 eligible draws, forced openings checked across all 25 hulls |
| [Warp-in gate](#warp-in-gate) | **Passed** | Reveal at 22, activation at 35 in all four modes |

## 2026-12-16 PPO evaluation duration

Routine checks, pool panels and exploiter checks now use the PPO fight
length. Final tests use twice that length. Both sides of a paired check
use the same cap. Standalone tests read the pilot's saved fight length,
with a 50 s fallback. A change in length triggers a new comparison of the
playable pilot before selection. Charts group results by the latest
check's duration. Earlier scores stay in the training state. Legacy
champions and panels without a recorded limit were checked at 50 s.

All 240 targeted source tests passed, covering cache separation, a
resumed champion, chart history, standalone evaluations and the training
screen. A headless Androsynth mirror on seed 70000 reached all four
limits at 480, 960, 4,800 and 9,600 frames (20/40 s and 200/400 s).
Shofixti against Kzer-Za ended at frame 79 under the 400 s limit.
No packaged build or packaged test ran.

## 2026-12-16 training display

Stage 4 now shows **Damage | vs. Coded**. A fully healthy 30-point ship
is worth 1.00 damage. The training screen and new log entries divide harm
by 1.5 before rounding. Historical chart points, margins, colours, reference
lines and Quiet Cost use the same conversion. Stored results, reward rules
and training settings are unchanged.

All 257 targeted source tests passed. A headless render confirmed the
heading, divider, score tooltip and chart summary fit at the existing size.

## 2026-12-13 training results

Stage 4 now shows **Harm | vs. Coded** and **Net vs. Pool** in equal-width
columns. The latest mean and its signed gain share a button so the player
can read the comparison directly and still use one chart. The gain uses
the paired check or, for older saves, the two unrounded means from the
same check. Each side aligns independently. The neutral divider lines
up with the heading's bar, even for two-digit scores. The mean stays
in place when a comparison is missing. The dashed coded reference sits
behind the trainee's history, 95% margins and selected pilot marker.
The legend identifies the coded pilot and gives its mean, even when
the selected marker is unavailable. The trainer retains paired gains
and margins for diagnostics and release checks.

The pool chart keeps the latest panel's net measure without a margin.
Harm and Net vs. Pool use the same fixed scales in the table and on
their chart dots. Raised full colour for Harm from 2.50 to 3.50 because
the trained Yehat reached 2.741 in a routine 50 s check under harm 4.
Earlier scoring rules produced means up to 3.497. Net vs. Pool stays
at 2.25, above the observed peak magnitude of 2.138.

To highlight the largest changes from coded, both signs now share the
largest absolute difference displayed across all ships, including
unticked ships. The scale has a floor of 0.10 so small changes early
in a run stay pale. Differences that round to zero stay white.
Table counts use a shared font and field widths per column,
including totals. Tooltips explain the quantities and limits, including
locked settings. The latest and selected scores share a line when they
refer to the same iteration.

Old compact histories can show the latest mean and a selected mean
with a matching check. On the next save the trainer recovers earlier
means and margins from recorded deployment outputs. The display adds
no fights and leaves training, selection and release rules unchanged.

The initial implementation passed the 1,871-test source suite. After
combining the harm values and revising the tooltips, all 175 focused
tests passed. They cover decimal alignment, independent shading,
dash spacing, drawing order, legend labels and column sizing. Verified
the table, tooltips and chart at 1536 × 960.

After aligning the heading and revising the scales, all 83 focused
screen and chart tests and all 1,876 source tests passed. Checked the
rendered table at 1536 × 960 with saved scores, two-digit means and
missing comparisons.

## 2026-12-12 implementation

1. The shared harm tracker reverses attributable crew credit on recovery.
   It fills the latest missing levels first. A later replacement cannot
   be charged for the previous pilot's hits. Limpets prepay part of
   the hull kill for both sides. The tests cover mixed sources, restored
   crew, excess crew, rebirth, disarm, satellite settlement and limpets
   carried into a fight. The existing square-root scale is unchanged.
2. Deployment reports now include harm taken, pressure frames, active
   time, progress-gap P90 and exceedance, zero output, early empty deaths
   and empty survivors. The progress clock uses a new peak in cumulative
   output, so restoring then losing the same crew does not reset it.
   It is a scoring diagnostic. Only the existing pressure clock is fed to
   pilots. The future observable input must not expose the event ledger.
3. Coded selection uses the lower bound of the pooled paired interval.
   Review a gain with clear losses in a cell or increased early empty
   deaths. Cycles now rank combined harm, preserving the first profile
   on ties. A mirror faces each strategy as a fixed opponent in turn.
   Raw rows include harm version and frame limit. Resuming an older CSV
   requires a fresh output file. A stale pair report requires a fresh
   output directory.
4. The training state records output and net exchange separately.
   Checkpoint selection and vs Baseline use output. Release eligibility
   requires a positive lower bound on the output gain. A net-only record
   cannot qualify. Keep net exchange for ship picking, exploiters and the
   pool panel. The independent final test uses 100 s and saves results
   by opponent and strength. Check identities include the objective,
   horizon, version, game and starts. The PPO optimization reward,
   discount, observation schema and network are unchanged.

### Measurements

Regenerated `src/Config/fleet_matchups.json` with the source measurement
functions in `work/ppo/fleet_matchups.py` and the compact headless arena.
The 6,800 deployments used seeds 1000 and 1001, SS and SW, the standard
five-frame delay and the 50 s check. They cover 25 coded, 18 Default and
25 User-Trained rows. The two Kzer-Za pilots had identical lookup keys
and scores, leaving 42 distinct trained rows. All earlier lookup keys
are present. Twenty repeat deployments using the ordinary asset loader
reproduced all five sampled score pairs. The old table predates the last
coded changes, so differences also reflect the updated controllers.

The following harm 4 check used seeds 40800 and 40801, four strength
cells and the original controllers with compact arena assets. Each row
has eight starts at each horizon. All 18 permanent losses before the
short cap reproduced their loss frame, output and harm taken. Thirty
survivors continued. This checks the measurement path and has too few
seeds to select a tactic.

| Matchup | Mean harm 50 s | Mean harm 100 s | Pressure gap P90 at 100 s | Progress gap P90 at 100 s |
| --- | ---: | ---: | ---: | ---: |
| Androsynth mirror | 0.133 | 0.133 | 13.1 s | 100.0 s |
| Utwig vs Mycon | 2.413 | 4.620 | 39.0 s | 39.4 s |
| VUX vs Thraddash | 0.595 | 0.613 | 39.8 s | 96.9 s |
| Umgah vs Druuge | 0.212 | 0.212 | 76.2 s | 76.2 s |
| Yehat vs Mycon | 0.607 | 1.114 | 52.0 s | 52.0 s |
| Orz vs Syreen | 2.163 | 4.471 | 16.4 s | 16.4 s |

Verified that four real starts run at both horizons produced eight
distinct CSV rows. Resuming each horizon skipped all its completed jobs.

The installed User-Trained Yehat and coded Yehat each flew the 200
routine checks against all 25 coded opponents and all four starts.
Dealt harm was 2.741 versus 2.096, a paired gain of 0.645 ± 0.242.
Taken harm was 0.515 versus 0.736. The pilot lost 0.850 output against
Chenjesu despite the overall gain. Its SS and SW net scores matched
the refreshed fleet row for every opponent. These are routine check
seeds, so this verifies the evaluation and reporting path only.

### Verification

All 1,793 source tests passed with dummy SDL audio and video using
`python -B -m unittest discover -s tests`. Coverage includes a pilot
with higher output and worse net exchange, an invalid release margin,
stale checkpoints, different horizons, a mirror that loses its advantage
against the proposed opponent and a faster tactic with equal output.
No packaging checks ran.

## Challenge panel

Run `python -B -m work.ppo.challenge Yehat --workers 10 --output panel.json`
from the checkout with a new report path. Use `--default-dir` for an
archive and `--user-dir` for an updated folder. The command snapshots
weights before starting, records their keys and uses coded fallback only
for missing opponents. It never replaces an installed pilot. The opening
opponent and seed determine geometry and a shuffled roster. After a
permanent enemy death the next type enters following the usual pause.
Rebirth retains the same pilot. A test caught a replacement being counted
before it flew. Count appearances only from the first decision.

Each side starts with a fraction of its usual crew and starting energy.
Partial gives both 65% crew, 50% energy and delay 5. Impaired gives
the candidate 50% crew, 25% energy, two limpets and delay 10 against
80% crew, 75% energy and delay 0. Advantage reverses those conditions.
The control gets the identical starts. Each profile also applies to
its side's successors. These deliberately combine stressors and do
not isolate a particular impairment.

The installed User-Trained Yehat faced the same 450 challenges as the
pre-tactic coded Yehat. Seeds 50100 and 50101 cover 25 opening opponents,
three profiles and three rosters. Default had 18 pilots and seven coded
fallbacks. User had 25. The 100 s check took 365 s with 10 workers during
other sweeps. The paired t intervals group repeats of the same geometry
into 50 opening opponent and seed combinations. These are diagnostic
intervals without adjustment for examining multiple subgroups.

| Profile | Coded output | User output | User gain, 95% interval |
| --- | ---: | ---: | ---: |
| Overall | 1.344 | 1.433 | +0.089 [−0.065, +0.244] |
| Partial | 1.300 | 1.756 | +0.457 [+0.176, +0.738] |
| Impaired | 0.351 | 0.366 | +0.015 [−0.106, +0.136] |
| Advantage | 2.381 | 2.177 | −0.204 [−0.473, +0.066] |

The trained pilot took 0.817 harm versus 0.876, scored 1.79 versus
1.73 kills and survived 25.3% versus 18.7%. Early empty losses fell
from 9.6% to 5.3%. Pressure rose from 59.3 to 72.0 frames while active
time grew from 40.7 to 50.2 s. Quiet P90 rose from 47.4 to 57.0 s
and progress gap P90 from 50.8 to 66.9 s. The routine check's clear
advantage did not generalize reliably to this panel.

Repeated the same 450 pairs with the new tactics and final arrival
handling (119 s, 20 workers). All 450 User results reproduced, including
frames, kills and both harm totals. Coded Yehat's output moved from
1.344 to 1.337, a paired change of −0.006 [−0.050, +0.037]. Only
52 starts reached Mycon. The result against rotating opponents matters
because repeatedly killing the same ship can exaggerate a narrow gain.

## Observation history

Schema 15 appends two inputs without changing the earlier 680 or
the action set. The encoder remains a read-only snapshot. Decision
collection maintains history per viewer and frame. Replay uses the
same prefix a pilot receives. The quiet clock is unchanged. The 42
distinct installed pilot keys still match the regenerated fleet table.
Keep the PPO recipe as the control and leave saved pilots untouched.

### Calibration before changing tactics

Flew the full 25 × 25 × 4 matrix with seeds 28700 and 28701 under
harm 4. This reproduces the earlier pilot policies and settings. Each
of the 5,000 deployments ran until permanent loss or 100 s. We read
50 s from the same trajectory. The compact arena simulated 4,068,135
frames in 423 s on 22 workers, including other concurrent work. The
first 50 s cost 2,888,622 frames. Mean lasting harm rose from 1.137
to 1.633. At 100 s mean harm taken was 0.838, kills 1.947, survival
15.1%, pressure 132 frames, active time 27.7 s, quiet P90 18.0 s and
progress gap P90 27.5 s.

Of 1,296 ships alive at 50 s, 244 failed to increase their final
output, including two whose output decreased after repairs. Of 119
empty survivors, 41 later scored. Judge the conditions at 50 s,
using the current gap unless specified. A warning is useful here
when final lasting output fails to increase by more than 1e−8.

| Warning | No gain | Later gain | Share with no gain |
| --- | ---: | ---: | ---: |
| Any earlier quiet gap over 15 s | 118 | 165 | 41.7% |
| Quiet at least 15 s | 61 | 62 | 49.6% |
| Scoring progress gap at least 30 s | 101 | 71 | 58.7% |
| Visible gap at least 15 s | 125 | 138 | 47.5% |
| Visible gap at least 25 s | 107 | 76 | 58.5% |
| Visible gap at least 30 s | 100 | 65 | 60.6% |
| No visible advances in the last 15 s | 126 | 138 | 47.7% |

The first implementation missed final hits between observations. All
78 extra warnings relative to the 30 s scoring clock followed kills.
After counting a visible disappearance followed by arrival, replayed
every survivor to 50 s. Harm, kills, activity, pressure and both scoring
clocks matched on all 1,296 replays. The two progress warnings now
agree in 1,281 cases. Four additional warnings and eleven misses remain.
The visible 30 s warning identified 48 of 77 flagged starts on seed
28700 and 52 of 88 on 28701. Its precision exceeded current quiet
by 11.0 percentage points, with a paired 95% bootstrap interval
of +1.9 to +20.5 points (4,000 resamples of the 625 ordered matchups).
It still missed 144 of the 244 stalls. Use the clock for reassessment
only. The rolling count's extra value to a network remains unproven.

## Paired tactics

Screened temporary variants on seeds 51150–51161, all four strengths,
five-frame delay, 50 s and 100 s on the same trajectories. Within a
deployment, the delayed variants switch once at the visible threshold.
Reran all 384 delayed flights after fixing the arrival rule. The 1,536
final trajectories used 2,130,473 frames. The initial sweep took 390 s
with 18 workers and the rerun 164 s with 12, overlapping other checks.
Each entry below uses 48 starts per policy with opponents held fixed.
Intervals are approximate paired 95% intervals with equal cell weights.

| Tactic | Coded control at 100 s | Start immediately | Wait 15 s | Wait 30 s | Immediate gain against fixed User pilot |
| --- | ---: | ---: | ---: | ---: | ---: |
| Yehat intercept vs Mycon | 1.212 | 4.491 | 3.847 | 2.426 | +1.588 [+0.968, +2.208] |
| Chmmr lead vs Spathi | 0.691 | 4.850 | 3.321 | 1.790 | +0.167 [+0.062, +0.273] |
| Melnorme release vs Arilou | 0.568 | 1.653 | 0.639 | 0.565 | +0.298 [+0.089, +0.507] |
| Kohr-Ah pursuit vs Thraddash | 3.304 | 3.920 | 3.343 | 3.325 | −0.715 [−1.319, −0.111] |

The first three openings also improved output against the fixed coded
opponent at 50 s by 1.694, 2.522 and 1.070 respectively. Kohr-Ah's
pursuit with gas reserved for close contact gained 0.616 [+0.121,
+1.110] against coded Thraddash but lost against the User pilot,
especially from weak starts. Keep its existing policy.

### Confirmation against fixed opponents

Use the three winning openings from the first decision, with the usual
planet avoidance and threat response. A warning triggered too late in
many weak starts. Yehat projects a short burn and intercepts at firing
range. Chmmr limits lead to 32 frames while retaining its tractor.
Melnorme releases a held charge within 3.5 degrees of predicted aim
after turning, preserving its prior defensive action and confusion shot.
The final rule also requires enough energy for confusion. See the
challenge results below for why this qualification matters.
Each change is restricted to the tested pairing in the behaviour table.

Fresh 100 s confirmations used seeds 52500–52519 for Yehat and
52500–52515 for Chmmr and 55100–55131 for the final Melnorme rule.
Each ship flew an identical number of
starts with each policy. The comparisons passed the promotion rule.
Every cell's mean improved. Both Melnorme cells facing a strong Arilou had intervals
including zero. Values below are control → new.

| Measure | Yehat vs Mycon | Chmmr vs Spathi | Melnorme vs Arilou |
| --- | ---: | ---: | ---: |
| Matched starts | 80 | 64 | 128 |
| Output | 1.258 → 4.374 | 0.967 → 4.911 | 0.543 → 0.927 |
| Gain, 95% interval | +3.116 [2.679, 3.552] | +3.944 [3.592, 4.295] | +0.384 [0.174, 0.594] |
| Taken | 0.626 → 0.294 | 0.670 → 0.672 | 1.017 → 1.017 |
| Kills | 1.16 → 4.14 | 0.98 → 4.98 | 0.56 → 0.98 |
| Survival | 48.8% → 76.3% | 50% → 50% | 0% → 0% |
| Early empty losses | 8 → 2 | 1 → 0 | 26 → 15 |
| Pressure frames | 123 → 182 | 11 → 40 | 30 → 32 |
| Active seconds | 71.3 → 74.6 | 60.7 → 58.9 | 25.1 → 25.5 |
| Quiet P90, s | 59.9 → 38.7 | 53.1 → 15.1 | 11.9 → 8.7 |
| Progress gap P90, s | 65.8 → 42.7 | 53.1 → 15.1 | 38.4 → 33.8 |

The reciprocal checks measure the unchanged pilot facing stronger
opposition. Mycon fell from 0.456 to 0.086, Spathi from 1.186 to
0.014 and Arilou from 1.803 to 0.823. Prioritize counterplay for
these three. Do not read this as a fleet-wide increase in output.
The 320 two-way Yehat flights took 174 s with ten workers and the
512 for Chmmr and the initial Melnorme rule took 46 s with 18.
Worker contention differed across runs. The first integration replay
matched 704 flights on frame count and both harm totals. Refreshed
the 11 affected fleet-table entries with the usual 50 s net checks,
including a second pass over the four Melnorme entries after revision.

### Rotating successors and the Melnorme correction

On seeds 53800–53811, start each new policy against its intended
opponent, then rotate through different types. Compare with the old
policy on the same 72 starts per matchup, grouping the three challenge
profiles and two opponent rosters (coded and User) by seed. The 432
flights took 73 s with 18 workers. Chmmr gained 0.890 [0.403, 1.376]
and Yehat gained 0.223 [−0.067, 0.513]. Reaching a successor rose
from 37.5% to 63.9% for Chmmr and 69.4% to 73.6% for Yehat.

Melnorme's first release rule had gained 1.158 [0.676, 1.640]
against repeated coded Arilou on seeds 52500–52515. Its change
with rotating successors was only +0.022 [−0.247, +0.290]. Early
empty losses rose from 25% to 37.5%. On 64 fresh impaired geometries
(54400–54463), two rosters, early empty losses rose from 50.0% to
64.8%, a paired increase of 14.8 percentage points [4.2, 25.5].
An additional check (54600–54631) held crew and energy fixed and
varied delay between 5 and 10 and limpets between zero and two.
All four combinations showed more early empty losses.

With battery below the cost of confusion, take the earlier firing
opportunity. This also allows recharge to resume. On seeds 54800–54815
the resulting rule matched the old policy's mean output and early
empty loss rate on both partial and impaired starts against each roster.
The final implementation reproduced all 224 candidate flights exactly
on frames and both harm totals. The fresh standard confirmation above,
its reciprocal and a fixed User opponent took 46 s for 768 flights on
19 workers. Against User-Trained Arilou the revised rule gained 0.085
[−0.004, 0.173]. Its early empty losses fell from 32.8% to 28.9%.
Keep the narrower rule. There is still no clear gain against that
trained opponent.

### Transfer and unresolved cases

These smaller checks used seeds 51150–51157, 32 starts per policy.

- Applying Chmmr's new lead to Pkunk lost 6.316 [5.370, 7.262].
  Keep the restriction to Spathi.
- VUX with the range intercept gained 2.104 [1.465, 2.743] against
  Thraddash and 0.816 [0.436, 1.195] against Spathi. Empty outcomes
  fell from 14 to one and three to one. One extra early empty loss
  against Thraddash warrants investigation.
- Androsynth's earlier comet attack gained 1.862 [1.434, 2.290]
  against Mmrnmrhm and cut empty outcomes from 25 to zero. In the
  mirror it gained 0.299 [0.144, 0.455] against the incumbent but
  lost 1.166 [0.788, 1.544] against the proposed opponent. Early
  empty losses against the incumbent rose from zero to five. Reject
  the mirror change. Confirm the non-mirror cases independently.

## Verification after stages 4 and 5

All 1,810 tests passed with dummy SDL video and audio using
`python -B -m unittest discover -s tests` (105 s). Coverage includes
all three openings in real fights, low-battery release timing,
visibility, repeated frame reads, satellite damage, prefix replay,
both live controllers, copy and rollout, lineup rotation and natural
rebirth. All experimental scripts and raw reports were kept outside
the checkout. No packaging checks ran.

## Gravity trials, baseline `aa0af3aa`

Use `python -B -m work.ppo.gravity_trials` with compact assets, harm 4,
schema 15 and delay 5. Each standard seed covers SS, SW, WS and WW,
including starts with no feasible pass. Retain the control's planet
avoidance and projectile defence throughout. The pilot sees observations
only. The separate observer reads the ordinary deployment ledger.

The planner flies the ship with its observed drift, effective movement
and control timers. It tries a direct heading and two offsets on each
side of the planet. It rejects paths inside the hull clearance and
checks for a hull intercept across the wrap through two seconds after
exit. Opponent pursuit is an estimate sampled every four frames. Try
the opening at the first visible decision, or reconsider during combat
after one second and every 36 frames while free. Coast at excess speed
when able to shoot or when the opponent is closing. Keep Mycon clearance
and regeneration, Earthling's point defence reserve and Chenjesu's
crystal holding, detonation and DOGI rules. Normal steering resumes if
no route qualifies. Both planning variants can still use the old pass.

Reproduce the main comparison with a new report path. Add
`--profiles full finish` and use `--seeds 59300 28` to rotate successors.
The JSON contains per-start diagnostics, frozen opponent keys, cell
means, paired intervals, gap distributions and decision time. The
control restores the old Mycon entry on either side. The tests below
use paired 95% intervals without adjustment for multiple comparisons.
Keep the small fleet screens exploratory.

```
python -B -m work.ppo.gravity_trials --ships Mycon --opponents Yehat --policies control pair pair_pass --seeds 58700 40 --seconds 100 --rosters coded user --workers 14 --output mycon.json
```

### Offensive screen

The first Mycon vs Yehat screen (58010–58021) produced 10 deliberate
exits with the opening plan and 40 with the opportunistic plan across
48 starts each. Mean 50 s output was 0.029 for the control, 0.048 with
deliberate assists off, 0.024 for opening and 0.041 for opportunistic.
The second screen (58030–58035) crossed Mycon, Earthling and Chenjesu
with Yehat, Spathi, Druuge and Thraddash. None of the planned passes
had a positive lower bound. It took 94 s for 1,152 flights. The
opportunistic rule lost 0.289 [0.010, 0.567] for Earthling vs Thraddash
and 0.434 [0.119, 0.748] for Chenjesu vs Druuge.

Each ship below has 96 starts per policy in the second screen. A
deliberate attempt starts when steering for the planet and stays open
for six seconds after the last steering request. Count an exit after
observed entry and departure without planet damage. Direction is mean
absolute angle from the enemy bearing, 180° directly away. Range time
uses primary reach outside the enemy's direct reach plus hull radius.
These are geometric opportunities. Read the damage over all starts.

| Ship | Control / off / opening / opportunistic harm | Attempts → exits, opportunistic | Exit speed / angle | Range seconds, control → opportunistic | Planet hits | Decision µs |
| --- | --- | --- | --- | --- | --- | --- |
| Mycon | 0.504 / 0.435 / 0.482 / 0.507 | 212 → 138 | 62.6 / 121° | 23.39 → 22.33 | 7 → 0 | 195 → 226 |
| Earthling | 0.839 / 0.779 / 0.847 / 0.780 | 142 → 36 | 44.3 / 141° | 2.97 → 3.18 | 3 → 3 | 209 → 245 |
| Chenjesu | 2.292 / 2.292 / 2.303 / 2.019 | 75 → 64 | 49.8 / 105° | 21.34 → 22.73 | 1 → 2 | 173 → 204 |

When the planet began within 3,000 units and over 90° from the enemy,
opportunistic gains were +0.005, −0.111 and −0.150 on 24, 22 and 17
starts respectively. On the other starts they were +0.002, −0.052
and −0.325. Forward speed reached primary shot speed on 8,551, 1,089
and 49 decision frames respectively, a warning about launch clearance.
With comparable long ranges on 59700–59705 the planner found no useful
new pass for Mycon vs Chenjesu. Chenjesu vs Mycon changed by
−0.084 [−0.298, 0.130].

At 100 s on 59100–59109, 40 starts per policy and fixed opponent,
Earthling vs coded Thraddash changed by −0.029 [−0.436, 0.378].
Chenjesu vs coded Druuge repeated the loss, −0.908 [−1.368, −0.448].
Against User-Trained Thraddash and Druuge the respective changes were
−0.019 and −0.013, both uncertain. Against coded Yehat the two ships
gained 0.051 and 0.042, both uncertain. Against User Yehat Earthling
gained 0.006 [−0.001, 0.013] and Chenjesu lost 0.472 [0.089, 0.856].
With Yehat first, then rotating successors on 59200–59205, three
challenge profiles and both rosters, gains were 0.059 [−0.016, 0.135]
and 0.070 [−0.244, 0.383], grouping by seed. Keep both controls.

### Mycon counterplay against the updated Yehat

On fresh seeds 58100–58123 at 100 s, opportunistic Mycon vs Yehat
gained 0.042 [−0.006, 0.090] vs coded and 0.050 [0.006, 0.094] vs
User. Saving a plasmoid for a close crossing and planning passes
gained 0.134 [0.039, 0.229] and 0.295 [0.189, 0.400]. Turning in for
the same crossing without a pass gained 0.099 and 0.351. Early empty
losses vs coded rose from 49 to 66 of 96 without a pass, or 54 with
one. These tests do not isolate a reliable incremental gain from gravity.
The 960 flights including a direct approach took 34 s.

After screening battery and turn timing on 58040–58053, two broader
crossing tactics improved output on 58300–58347 but struggled with
rotating opponents. On 58400–58419 the pass variant raised early empty
losses against coded Yehat on partial starts from 35% to 70% and on
advantage starts from 0% to 70%. Reject those variants.

Require a faster Yehat, at least 12 crew and the energy for two shots.
While those conditions hold, close on five frames of predicted drift,
save the battery and fire within 400 units and 35° when clear. Fall
back to the previous rule as soon as the conditions fail. This leaves
the opening regeneration on weak starts intact. The 50 s screen on
58600–58615 gained 0.134 [0.047, 0.222] vs coded and 0.217 [0.080,
0.353] vs User. The following fresh 100 s check used 58700–58739,
160 starts per policy per opponent, 960 flights in 68 s.

| Measure | Coded control → crossing | User control → crossing |
| --- | ---: | ---: |
| Lasting output | 0.064 → 0.244 | 0.108 → 0.279 |
| Paired gain | +0.180 [0.128, 0.233] | +0.171 [0.113, 0.228] |
| SS / SW | 0.043 / 0.155 → 0.153 / 0.768 | 0.051 / 0.250 → 0.166 / 0.843 |
| WS / WW | 0.004 / 0.053 → 0.004 / 0.051 | 0.032 / 0.101 → 0.032 / 0.076 |
| Taken | 1.098 → 1.098 | 1.091 → 1.098 |
| Kills | 0.050 → 0.206 | 0.087 → 0.231 |
| Survived | 0 → 0 | 1 → 0 |
| Early empty losses | 84 → 63 | 89 → 73 |
| Empty starts | 135 → 93 | 119 → 86 |
| Active seconds | 16.1 → 12.7 | 14.0 → 12.2 |
| Pressure frames | 112 → 59 | 104 → 61 |
| Quiet / progress P90, s | 8.4 / 30.5 → 6.8 / 25.7 | 8.1 / 20.3 → 7.3 / 16.9 |
| Over 15 / 30 s | 2.5% / 11.3% → 2.5% / 6.9% | 1.9% / 3.8% → 1.3% / 3.1% |

Adding planned passes to the crossing gained only 0.020 [−0.017,
0.056] vs coded and 0.040 [0.001, 0.080] vs User. Against coded,
attempts rose from 37 to 133 and exits from 8 to 111. Exit speed
rose from 51.3 to 65.0 and angle from 138° to 145°. Useful range
rose from 10.15 to 13.45 s, close encounters from 233 to 260 and
decision time from 244 to 283 µs. Across the 160 starts, frames with
positive output after the first deliberate exit rose from one to ten
and harm since that exit from 0.985 to 6.501. Quiet and progress P90
rose to 13.3 and 37.0 s. Post-exit totals include later exchanges.
They cannot establish the incremental benefit of the pass.

On 59600–59647 (192 more starts per opponent, 1,152 flights in 45 s)
the crossing again gained 0.159 [0.101, 0.217] and 0.182 [0.116, 0.247].
Both weak-start cells matched control against both opponents. Adding
passes changed output by −0.020 [−0.057, 0.018] and +0.018 [−0.033,
0.068]. Fewer early empty losses with the passes merit further study,
but their additional output did not replicate. Adopt only the crossing.

The usual partial, impaired and advantage rotation on 58800–58819
never exercised the full reserve. All 120 starts matched the control.
With full battery, full crew and a full or quarter-crew opponent,
59300–59327, delay 5 on both sides, the crossing gained 0.480
[0.322, 0.637] over 112 starts grouped by geometry. Reaching a new
opponent rose from 5 to 35 and early empty losses fell from 64 to 18.
The unchanged coded Yehat facing the new Mycon lost 0.819 [0.336,
1.302] on 64 reciprocal starts, 58700–58715. This is a matchup gain.
Replayed all 552 crossing flights from the first confirmation and both
rotations with the integrated table. All deployment fields matched.
Refreshed the four affected fleet scores with the usual SS and SW net
checks on 1000–1001.

### Defensive trials

Screened all 25 ships against each pursuer on 58200–58201 at 50 s
(2,400 flights, 252 s). Each policy has 200 matched starts per opponent.
Use `--policies control direct left right` and the ship list with
`--opponents KzerZa Vux Chenjesu`. Direct tries a 24-frame burn away
from the most urgent visible unit. Each flank uses the normal defence
when the plan fails its clearance, recovery or intercept check. Ships
without inertia can test obstruction but cannot accelerate under gravity.

| Opponent | Control harm | Direct | Left | Right |
| --- | ---: | ---: | ---: | ---: |
| Kzer-Za | 0.638 | 0.518 | 0.605 | 0.568 |
| VUX | 1.409 | 0.861 | 1.351 | 1.343 |
| Chenjesu | 0.687 | 0.399 | 0.730 | 0.676 |

Direct escape reduced attachments from 415 to 214, but output fell
by 0.548 [0.405, 0.692] and both gap P90s reached the 50 s cap. The
left pass was the better flank on average against each opponent. On
fresh 58500–58501 at 100 s, retaining all starts (1,200 flights, 183 s),
none of the three fleet means clearly improved. Intervals here pool
ships within each strength cell. Use individual confirmations to
decide a matchup. Each column shows control → left.

| Measure | Kzer-Za | VUX | Chenjesu |
| --- | ---: | ---: | ---: |
| Output | 0.831 → 0.800 | 2.259 → 2.225 | 0.759 → 0.800 |
| Paired gain | −0.031 [−0.140, 0.078] | −0.034 [−0.173, 0.106] | +0.041 [−0.064, 0.146] |
| Taken | 0.928 → 0.930 | 0.611 → 0.593 | 1.000 → 0.994 |
| Kills | 0.650 → 0.625 | 2.815 → 2.785 | 0.595 → 0.625 |
| Survived / early empty losses | 13 / 55 → 12 / 56 | 90 / 23 → 95 / 23 | 0 / 46 → 1 / 50 |
| Pressure frames | 100 → 96 | 290 → 291 | 91 → 90 |
| Active seconds | 21.5 → 21.8 | 51.8 → 53.1 | 16.8 → 18.3 |
| Quiet / progress P90, s | 15.6 / 18.6 → 18.3 / 20.9 | 23.9 / 41.0 → 29.9 / 45.1 | 15.7 / 20.6 → 17.3 / 20.1 |
| Attempts / exits | 19 / 3 → 121 / 87 | 46 / 6 → 292 / 220 | 19 / 2 → 148 / 112 |
| Planet hits | 3 → 4 | 11 → 11 | 2 → 4 |
| Cleared / re-engaged | 100 / 86 → 109 / 85 | 145 / 142 → 143 / 141 | 132 / 103 → 139 / 109 |
| Total harm after clearance | 127.4 → 125.0 | 314.3 → 318.8 | 106.2 → 121.0 |

Clearance means the nearest visible active unit went from within
1,000 to beyond 1,250 or disappeared. Re-engagement requires a new
credible launch or a positive harm frame from then on. These are
associations. Units can also expire, be shot down or leave with the
opponent. The three panels included 73, 86 and 84 starts within 2,700
of the planet. All saw both single and multiple threats.

- Fighter hits costing crew fell from 640 to 629, one crew each.
  Mean time between hits rose from 0.54 to 0.62 s. Returning fighters
  were seen in 82 and 83 starts and excluded from pursuit. Estimated
  defence cost fell from 1,541 to 1,482 battery units. This proxy counts
  primary uses during evasion plus Earthling, Yehat and Utwig secondaries
  with fighters visible. It cannot identify every shot's intended target.
- Attachments went from 564 to 566. Final observed maximum speed was
  83.2% of normal for both. Mean time to first clearance among those
  clearing fell from 4.66 to 4.14 s. Attached limpets stay attached.
- DOGI contacts fell from 413 to 405 and battery drained from 2,183
  to 2,045. After the first approach, mean time below primary cost
  rose from 2.70 to 2.87 s and below secondary cost fell from 4.25
  to 3.94 s. Among recoveries the next credible launch or positive
  harm frame after contact took 3.39 vs 3.64 s.

Mean exit speeds for the left rule were 62.5, 54.4 and 62.4. To test
obstruction, project the same flight again with units free to cross
the planet. Of 118, 286 and 170 selected routes, the planet interfered
with 28, 19 and 29 individual pursuits but delayed the first predicted
contact on only zero, zero and three routes. A fighter can steer around
the planet, a DOGI can bounce and return and another unit can arrive
first. This coarse projection cannot attribute actual harm to either
speed or obstruction alone.

Fresh 100 s checks on 58900–58909, 40 starts per fixed pilot, rejected
the apparent gains below. The small-screen Thraddash vs fighters and
Zoq-Fot-Pik vs limpets gains had already reversed on 58500–58501.

| Candidate | Coded gain | User gain |
| --- | ---: | ---: |
| Arilou right vs fighters | −0.254 [−0.617, 0.110] | −0.278 [−0.685, 0.130] |
| Pkunk left vs limpets | +0.028 [−0.278, 0.335] | −0.027 [−0.112, 0.057] |
| Androsynth left vs limpets | −0.111 [−0.344, 0.122] | −0.195 [−0.387, −0.004] |
| Supox left vs DOGIs | −0.305 [−0.801, 0.192] | +0.002 [−0.004, 0.008] |
| Earthling left vs DOGIs | +0.053 [−0.020, 0.126] | +0.049 [−0.017, 0.116] |

Direct Shofixti and VUX escapes from fighters also failed to confirm
on 59500–59509. On 59000–59001 all 25 ships also tried choosing either
flank (`escape`) against rotating User pilots under the impaired profile
with two attached limpets. Across 50 starts per first opponent, gains
were 0.000 [−0.101, 0.101], −0.002 [−0.051, 0.047] and +0.036
[−0.031, 0.103] respectively.

Three standard pairings never exposed the relevant units. Repeat them
with `--rosters launch` on 59400–59405 at 100 s. Earthling saw fighters
in all 24 starts. Withholding point defence while fighters were visible
raised hits from 15 to 201 and cut output by 0.931 [0.657, 1.204].
The control used point defence 182 times with fighters visible, costing
728 energy. Neither flank reliably beat it. With VUX launching even
against slow hulls, Druuge saw limpets in 16 starts and Umgah in 19.
Neither flank had a positive lower bound. Keep the current defences.

### Verification

The 27 trial reports cover 14,324 deployments and 7,903,964 frames,
excluding integration replays, reciprocal and fleet checks. Timings
include worker contention. Reports stay under the ignored local
`work/measurements/ppo/` directory. All 1,822 source tests passed
with dummy SDL video and audio using `python -B -m unittest discover -s tests`
(97 s). No builds, packaging checks or neural training ran.

## Stage 5 follow-up

The working tree after 5a and 5b is the control. It includes the Mycon
crossing, the previous planet rules and the four updated fleet scores.
`aa0af3aa` predates those changes. No observation, delay, scoring,
physics or training settings changed in this round.

### Method and results

Use compact arena assets, harm 4, schema 15, five frames of perception
delay on each side and all four standard crew and satellite cells.
A seed count is per cell. Stop a deployment at permanent loss, otherwise
fly it continuously to the cap. Use fresh seeds at 100 s after screening
at 50 s. The comparison is always within a block, with the same geometry
and opposing controller. User means a frozen installed User-Trained
pilot. All 25 were available. No fallback was needed.

[Paired deployment results](PILOT_EFFECTIVENESS_STAGE5.csv) give each
finalist's 100 s results by cell and overall. The changed side identifies
which controller received the trial rule. For reverse checks, read all
metrics from the unchanged opponent's point of view. The first letter
of the cell always belongs to the measured ship. Opponent replacements
either repeat or rotate using the challenge shuffle, keeping the cell's
strength and showing the pilot only the current opponent. A successor
counts when it makes its first decision. Roster comparisons are separate,
so a shared geometry never counts twice in an interval.

Each row pairs the same starts and gives the changes in mean harm dealt,
harm taken and early empty loss rate with approximate 95% limits. Use the arena's
paired t intervals for both harm totals in each cell and the deployment screen's
equal-cell mean ± 1.96 standard errors for pooled harm and early
empty losses. No multiplicity correction. Zero width means no variation in
these observations. Kills, harm dealt and taken, pressure frames and
active seconds are means. Survival, empty starts, early empty losses,
empty survivors and successor encounters are counts. The two gap P90s
are in seconds. The fractions over 15 and 30 seconds refer to pressure
and progress respectively, including the opening and trailing gaps.
Small panels and rare losses give imprecise estimates.

Fixed confirmations, reporting paired changes in dealt harm with
95% intervals. N is starts per policy per opponent. Increased output
against a fixed ship can come at its reciprocal pilot's expense.
Across these seven fixed blocks, early empty losses went from 139
to 84 of 560 vs coded and 134 to 90 of 560 vs User. These counts
reflect the sample sizes below and are not fleet estimates.

| Pilot against opponent | N | Coded | User |
| --- | ---: | ---: | ---: |
| VUX against Thraddash | 64 | +1.040 [0.761, 1.319] | +0.143 [0.041, 0.245] |
| VUX against Spathi | 80 | +0.949 [0.727, 1.171] | +0.160 [0.070, 0.250] |
| Androsynth against Mmrnmrhm | 56 | +1.677 [1.335, 2.019] | +1.602 [1.255, 1.949] |
| Mycon against Yehat | 160 | +0.077 [0.019, 0.136] | +0.132 [0.060, 0.204] |
| Spathi against Chmmr | 64 | +0.720 [0.567, 0.873] | +1.107 [0.886, 1.328] |
| Arilou against Melnorme | 72 | +0.788 [0.542, 1.035] | +1.116 [0.819, 1.413] |
| Kohr-Ah against Thraddash | 64 | +0.618 [0.248, 0.988] | +0.108 [−0.083, 0.299] |

### VUX

Replayed 51150–51157, reproducing the prior +2.104 and +0.816.
Against Thraddash on 51156 WW, VUX crossed inside beam range facing
about 40° off target and then took five primary hits. Its last four
crew were lost from frame 128 to 166 outside beam range. No limpet
attached. The control lasted 1,603 frames and dealt 0.217. Against
Spathi on 51151 WS both policies died empty. Returning to the old
steering just inside beam range failed the 60000–60007 screen against
Thraddash, with four early empty deaths instead of zero against coded.

- Against Thraddash, full pursuit gained 1.879 and 0.446 on that
  screen and 2.062 and 0.368 on 60100–60119 (coded and User).
  Repeated on 60500–60515. Across the two independent fixed blocks,
  early empty losses against User rose from 5 to 12 of 144, +4.86
  percentage points [0.02, 9.70]. All new losses were weak starts.
  The User rotation on 60300–60309 also went from zero to four of 40.
  Reject unconditional pursuit.
- Screened a quarter-crew safeguard on 60200–60209. Keep the old
  retreat against an unimpaired Torch when at or below that level.
  An attached limpet allows the intercept again. The screen gained
  1.039 and 0.268, with no early empty losses. On 60500–60515
  both opponents saw three early empty losses under each rule.
  The cost against coded is higher taken harm and much lower survival
  (33 → 8 of 64). Kills rose from 0.44 to 1.91 and empty survivors
  fell from 11 to zero. The gains are primarily on strong starts.
  On 60600–60609 rotating output gained 0.201 [0.060, 0.343] vs coded
  and changed by −0.045 [−0.174, 0.085] vs User. A fresh User rotation
  (60900–60915) gave +0.054 [−0.041, 0.150]. No clear transfer there.
  Reverse changes were +0.045 and +0.062, both uncertain.
- Against Spathi use the intercept throughout. The 60000–60007
  screen gained 0.625 and 0.167. On 60100–60119 early empty losses
  fell from 13 to 4 and 18 to 6. The rotation on 60300–60309 gained
  0.430 [0.273, 0.586] vs coded and was flat vs User. The User WS
  loss of 0.171 did not repeat on 60700–60723 (WS +0.030, overall
  +0.224 [0.145, 0.304]). In reverse, coded Spathi lost 0.927
  [0.509, 1.346] and User Spathi lost an uncertain 0.459.

### Androsynth

The earlier exploratory tactic was not stored. Tested the existing
saved ram from any range, a straight ram and an immediate half-charge
switch on 60400–60407. All three beat the control at 50 s. The saved
ram gained 1.368 and 1.557. On the earlier 51150–51157 it gained
1.727 against coded with six empty starts, so it does not reproduce
the earlier +1.862 and zero empties exactly. Use its own fresh evidence.

On 60800–60813 the saved ram beat the control in every cell against
both pilots. Keeping straight steering after the early switch also
improved output (+1.256 and +0.993) but trailed the lead. Pressure
frames fell as the pilot stopped spending battery on bubbles. The
long quiet gaps matter, especially the four empty survivors against
coded, but kills rose from 0.12 to 1.75 there. On 61100–61108 rotation
gains were 1.021 [0.738, 1.304] and 1.027 [0.668, 1.385]. In reverse,
Mmrnmrhm lost 1.800 [1.431, 2.169] and 0.837 [0.569, 1.105].
Adopt the saved ram only against Mmrnmrhm. Preserve the mirror.

### Mycon

Keep the 5a opening. On 61000–61011 and 61200–61213, tried turning
earlier during recharge, taking a single close shot and skipping the
opening repair. On 61300–61317 a 625-unit shot gained 0.166 [0.051,
0.281] against User but raised early empty losses against coded from
33 to 46 of 72. A 525-unit shot without opening repair on 61600–61635
gained an uncertain 0.054 and 0.088, with 11 more early empty losses
against coded. An opening at 700 on 62100–62115 clearly lost against
both. At 550 without repair it gained against coded but regressed in
User SS on 62200–62239. Drop those variants.

On 62100–62115, keeping opening regeneration and lining up the next
shot from 16 battery, within 525 units to fire, gained 0.109 [0.021,
0.198] and 0.194 [0.076, 0.313]. With at least 12 crew and over 1,300
units to go, preserve the charge and let the band steer. On 62200–62239
both WS and WW improved against both pilots. Each weak-cell interval
still included zero. All 160 weak openings per policy regenerated.
The change shortened deployments and sharply reduced pressure frames.
Against coded, kills rose from 0.200 to 0.263, progress gap P90 fell
from 24.1 to 10.4 s and no ship survived the cap.

Replayed the 640 flights with a separate observer. Count harm starting
six frames after the first plasmoid, including zero for ships that did
not reach that point. Strong starts gained 0.070 [−0.012, 0.151] in
this window against coded and 0.167 [0.055, 0.279] against User. Weak
starts changed by −0.037 [−0.099, 0.024] and +0.050 [−0.042, 0.143].
Weak ships firing a second time fell from 49 to 8 of 80 against coded
and 55 to 25 against User. The gain on weak starts is mainly a better
first hit. Harm after the cutoff can still include the first plasmoid.
There is no evidence of a sustained recovery on weak starts.

The rotation on 62500–62515 gained 0.057 [−0.099, 0.213] and 0.146
[0.026, 0.267]. Reverse Yehat output changed by −0.168 and +0.043,
both uncertain overall. In the three custom challenge profiles on
62700–62723, impaired early empty losses vs coded rose from 16 to 22
of 24. The impairment penalty did not repeat on 63100–63119. Leaving
limpet-impaired turns alone matched control. On partial battery without
limpets (63000–63039) early empty losses fell by 55 points vs User
but rose by 40 points [23, 57] vs coded.

Only follow a full battery seen by the pilot on this deployment. This
one bit of observation history is cleared by the normal controller reset.
It uses no score or deployment timer. It is not a new network input,
so copying a partial start from one snapshot may be ambiguous. The
guard keeps all standard starts eligible. All 80 fresh partial and
impaired starts on 63200–63219 matched control on lasting output
and early empty losses. Two partial User flights changed timing after
recharging (63200 and 63214). At 100 s on
63300–63335 gains were 0.062 [0.017, 0.107] and 0.177 [0.081, 0.274].
User WS and WW changed by −0.007 and −0.054, both uncertain. On
63500–63539 those cells gained 0.015 and 0.147 and overall User gained
0.179 [0.100, 0.257]. Rotation gains on that block were 0.070
[−0.024, 0.164] and 0.095 [0.015, 0.176]. Adopt the guarded rule.

### Spathi and Arilou

- Spathi often started turning inside the tractor pull and drifted
  through laser range. On 61400–61406, try a 135° retreat from 850
  units or turn fully away from 950. Approach only above 1,150 and
  below 35 closing speed. Both beat the coded control. Earlier missiles
  alone did not help and prioritizing satellites lost 0.460 vs User.
  At 100 s on 61700–61715, the angled retreat gained 1.567 and 0.389.
  The wider retreat gained 0.720 and 1.107. The angled rule left only
  one survivor against User, compared with 29 for the wider one.
  On 62300–62309 the wider retreat gained 0.794 [0.474, 1.114] and
  0.350 [0.102, 0.599] with rotation. The angled rule gained 0.898
  and an uncertain 0.133. Keep the wider retreat. Chmmr output fell
  by 3.854 [3.498, 4.210] and 2.437 [2.073, 2.800] in reverse.
  Full Chmmr remains largely unharmed. Progress gap P90 rose to 94.8 s
  and 86.0 s with six and three empty survivors. This is primarily
  a counter against one remaining satellite.
- Arilou can be hit before a Melnorme release becomes visible. On
  61500–61507 five angled approaches gave mixed results. Using the
  visible primary cooldown to infer an imminent impact gained 0.649
  [0.346, 0.952] and 0.577 [0.264, 0.890]. Adopt the existing two-frame
  teleport check in this matchup. On 61800–61817 all cells improved.
  Early empty losses fell by 17 and 16 of 72. Surviving longer also
  exposed longer gaps. On 61900–61909 rotation gained 0.348 [−0.008,
  0.704] and 0.530 [0.269, 0.791]. In reverse, coded and User Melnorme
  lost 0.523 [0.253, 0.793] and 0.785 [0.433, 1.137].

### Kohr-Ah

Against Thraddash on 62000–62005, pursue the saw lead, reserve gas
for the hull and cross at 80° with a flying saw inside 1,400 units.
This gained 1.896 [1.354, 2.438] vs coded but lost an uncertain 0.373
vs User. The two weak cells lost 0.866 and 0.656 there. On 62400–62406
reacting to enemy overspeed or a single crew loss lost 0.695 and 0.513
vs User. Delaying pursuit until 15 s without visible progress did not
confirm on 62600–62613 (+0.097 and −0.155, both uncertain).

Do not pursue at 30% crew or less. This gained 1.440 [1.066, 1.813]
against fixed coded on 62600–62613. Across that block and 62900–62921
against User, mean taken harm rose by 0.098 [0.078, 0.118]. The
62800–62811 rotations gave +0.055 and −0.023, both uncertain. In
reverse User Thraddash gained 0.028 [0.013, 0.043].

On 63400–63407, also preserve the original defence above 95% crew.
The short screen was inconclusive (+0.138 and +0.070). At 100 s on
63600–63611 the narrower rule gained 0.901 [0.486, 1.315] and 0.189
[−0.052, 0.431]. User taken harm increased by 0.041 compared with
0.089 for immediate strong pursuit. Allowing defensive gas with 35
battery increased it by 0.073. On 63700–63715, the narrower rule
repeated the coded gain, but survival fell from 30 to 25 of 64.
Against User survival stayed at 55 of 64. Across both fixed blocks
the User gain was 0.143 [−0.005, 0.291] with 0.030 [0.020, 0.040]
more taken. On 63800–63811 rotating gains were 0.105 [−0.186, 0.396]
and 0.078 [−0.063, 0.220]. Reverse changes were −0.010 and less
than 0.001. All 160 fixed and rotating weak starts in these three
blocks matched control on every deployment field.

Adopt only the 30–95% crew rule for the replicated fixed coded gain.
It limits the cost of pursuit compared with charging from full crew.
It is still costlier than the original and shows no reliable gain
against User, on weak starts or with changing opponents.

### Verification of the follow-up

The 41 blocks used 16,632 flights and 12,976,604 frames on 9–20
parallel workers, excluding traces, integration replays and fleet
measurements. The local reports and experimental scripts are under
`work/measurements/ppo/` (ignored). The CSV preserves the main
confirmation, rotation and reciprocal measurements. The trials used
one set of User pilot keys throughout. The gravity tool keeps its
original Mycon crossing and VUX control for the earlier experiments.

Replayed the 2,352 finalist flights from the CSV using the integrated
controllers. The first pass found 12 Androsynth differences on
successor encounters. Dropping the usual movement band had changed
the state carried into the next matchup. Restored that band and
replayed all 256 Androsynth candidate flights successfully. Four VUX
rotations reached the other newly tuned matchup. With both changes
active the two Spathi-first gains were 0.442 [0.288, 0.597] and
0.013 [−0.103, 0.129]. The Thraddash-first gains were unchanged.
The CSV isolates each change. The Spathi rotation against Chmmr
used the revised VUX as a possible successor for both policies.

The final replay matched every field for 2,348 flights. The other
four are the VUX combinations above. Refreshed 26 fleet-picker
measurements using `work.ppo.fleet_matchups.measure` with compact
assets, SS and SW net harm, 50 s and seeds 1000–1001. All 14 coded
directions and 11 of 12 affected trained entries changed. The table
retains all 25 coded rows and 42 distinct pilot keys.

The first suite run flagged two tests expecting the previous Spathi
band against Chmmr. Check the new band there and keep the unmodified
entry check against Thraddash. All 1,833 source tests passed on the
rerun with dummy SDL audio and video using
`python -B -m unittest discover -s tests` (104.8 s). Checked the 210
CSV rows for paired totals and interval consistency. No packaging,
full builds, pilot replacements or stage 6 experiments ran.

## Stage 5 continued from `05990e6c`

The checkout was clean at this revision. Keep the seven changes in
[the previous panel](PILOT_EFFECTIVENESS_STAGE5.csv) as the control,
including the current gravity policies. The new
[tactic comparisons](PILOT_EFFECTIVENESS_STAGE5C.csv) include the
50 s screens and independent 100 s blocks. Each row gives its rule,
seed range, cell, horizon and roster. Read reciprocal rows from the
unchanged pilot's perspective. A challenger changes only its own rule.
We did not train the opponents or use future roster identities.

The trials used harm 4, schema 15, compact headless assets and the normal
five-frame delay on both sides except for the profiles below. Standard panels
included all four strength cells, natural rebirth and the original ship
through successive kills, stopping at permanent loss. Rotations use
the challenge shuffle with the same opening geometry, roster and
starting strength on both sides of each comparison. In each cell
the first letter describes the measured pilot and the second describes
the opponent. S means normal strength, W means quarter crew and
one satellite for Chmmr. User denotes frozen greedy User-Trained
controllers. Treat rosters and profiles separately even on shared seeds.

The two paired CSVs report both policies' means for dealt and taken harm,
kills, pressure frames and active seconds. Survival, zero output, early
empty permanent losses (within 15 active seconds) and empty survivors
are counts. The tactic panel also counts starts reaching a successor.
Gaps are nearest-rank P90 seconds of the longest active gaps,
including opening and trailing gaps. Over 15 s
without pressure and over 30 s without progress are fractions. Intervals
for paired changes in dealt, taken and early empty rate use the arena
t estimate within each cell and the deployment screen's equal-cell mean
± 1.96 standard errors overall. No multiplicity correction. A zero-width
interval reflects only the observed differences. Rare events and very
small panels need further sampling.

### Spathi against Chmmr

Adopt `burst1150`. On 64100–64105, earlier missiles and combined
launches (`double`, `gunrun`, `salvo`, `tight`) lost ground or
failed to help. Aiming at escorts before range control (`sweep`)
exposed the hull. Aiming after the turn (`escort`) worked better.
On 64200–64205, keeping the battery for gun bursts while turning out
at 1,150 gained 0.014 vs coded and 0.013 vs User. Turning out at
1,250 hurt the coded result relative to 1,150. Waiting for a large
recharge before shooting (`pulse`) also lagged.

At 100 s on 64300–64317, mean output across 72 starts per roster
gained 0.021 [0.014, 0.029] and 0.032 [0.022, 0.041]. Against full
escorts alone, dealt rose 0.008 → 0.051 and 0.011 → 0.074, gains
of 0.043 [0.027, 0.058] and 0.063 [0.044, 0.082]. Taken
fell 0.619 → 0.331 and 0.816 → 0.259. Of 36 per roster, 26 and 28
survived, up from 15 and 8. Quiet P90 rose 10.8 → 28.6 and
10.6 → 21.1 s while progress P90 fell 95.5 → 53.0 and
77.1 → 44.8 s.

On those fully escorted starts, forward shots on frames when the
opponent used its tractor rose 97 → 448 and 85 → 550. Shots one
frame after another gun shot rose 118 → 627 and 151 → 747.
Satellite HP removed rose 14 → 193 and 26 → 267. Only one and two
satellites were destroyed, previously zero. Neither policy killed a
full Chmmr. This is still gradual damage. Keep the original retreat
and both weapons with at most one visible satellite. All 72 weakened
Chmmr pairs matched on every recorded deployment field.

Rotation on 64400–64408 gained 0.024 [0.010, 0.037] and 0.033
[0.022, 0.044]. No full Chmmr fell to allow a different successor.
Chmmr lost 0.369 [0.166, 0.573] and an uncertain 0.217 in reverse.

The fleet screen found an extra Spathi WS early empty loss on
70000 and two extra empty Chmmr survivors in reverse. A retest
on 70200–70215 used 64 coded starts per direction. Spathi gained
0.024 [0.019, 0.030], with four early empty losses falling to
three and WS unchanged at one. Its empty survivors went from five
to zero. In reverse Chmmr lost 0.269 [0.069, 0.469] and its
empty survivors rose from three to 15. Fighting the improved
Spathi is a real weakness in the previous Chmmr pursuit.

### Mycon against Yehat

On 65000–65011 and 65100–65127, coasting, turning away or aiming
early after firing gave mixed results. Closing the follow-up to 410
while coasting (`glide`) lost 0.047 against coded. On 65200–65227,
a broader follow-up angle improved the chance of catching a passing
Yehat. A turn away at 155° below 16 battery (`veer155`) looked useful
on 65300–65319, but on 65500–65555 gained only against User. Adding
that turn to the broader shot (`slant`, 65600–65619 and 65700–65763)
did not confirm. Keep the existing movement and repair.

For `pass90`, wait for evidence of a launch from Mycon's own primary
cooldown after observing the full reserve. Widen the 525-unit shot
from 35° to 90°, keeping the first shot, steering and clearance.
At 100 s on 65400–65459, 65700–65763 and 66500–66563, 752 paired
starts per roster gained 0.018 [0.009, 0.028] and 0.035 [0.010, 0.061].
Weak starts firing twice rose 47 → 48 and 119 → 145 of 376.
Harm from six frames after the first shot, including zeros on starts
that never got there, was unchanged on weak coded starts and gained
0.026 [0.009, 0.043] on weak User starts. This window can include
the first plasmoid. No Mycon survived the cap.

On 65900–65917, reciprocal coded Yehat lost 0.140 [0.018, 0.263]
and User lost an uncertain 0.088. Rotation with 66600–66639 added
gained 0.033 [0.007, 0.060] against coded but raised a concern in
User SW. On 66700–66771 that cell lost an uncertain 0.032. Across
all 130 User rotation seeds, SW lost 0.079 [0.005, 0.153]. Spending
the second shot can leave too little for a different successor.
On 66617 the incumbent killed four ships while the trial killed none.

On 66800–66817, test keeping the tight angle when Yehat has five
crew or less (`finish`), except after seeing a full battery with
low crew (`repair`) or when Mycon currently has nine crew or less
(`hurt`). Prefer the current crew check. It requires no further
history. Require this same condition to remember an earlier launch
and to use the wider angle. Normal pilot reset clears the flag.
The observation schema is unchanged. A single snapshot cannot always
distinguish a first crossing from a later one.

For `hurt` on 66900–66947 and 68000–68107 at 100 s, 624 pairs per
roster gained 0.0093 [0.0021, 0.0165] and 0.0120 [−0.0004, 0.0245].
The larger second block alone was uncertain. The two weak cells
together gained 0.017 [0.003, 0.031] against User and were flat
against coded. Second shots on weak starts rose 35 → 36 of 312
and 102 → 121 of 312. In both rosters the harm changes from six
frames after launch match the overall changes. Early empty losses
fell 258 → 250 and 255 → 251. The guarded rule reproduced the
incumbent on every deployment field for all 40 User SW rotation
pairs on 66600–66639. This is a regression replay, not new evidence.

Fresh rotations on 68200–68217 gave +0.016 [−0.011, 0.044] against
coded and +0.065 [−0.003, 0.133] against User, including +0.029
in User SW. In reverse, Yehat lost an uncertain 0.092 and 0.243.
Keep testing the guarded shot for the coded gain and improved weak User
starts. Evidence for a general improvement against User is limited.

Use the three standard challenge profiles (partial, impaired and
advantage) plus quarter crew against full, with a full battery at
0/0 and 24/5 delay (zero, lag), two attached limpets (limpet) or
75% battery (low). The latter two use 5/5. At 65800–65819 test
`pass90` and `slant`. At 68300–68311 test `hurt`, adding full crew
and battery on both sides at 0/0 (instant) and 24/5 (slow). These
custom starts use the challenge geometry and rotation. Partial and
impaired starts showed no change in dealt harm or early empty losses
under `hurt`. Full User instant and slow lost an uncertain 0.020
and 0.040 with one and two additional early empty losses.

On 68400–68447, full starts at 0/0 delay lost 0.020 [0.001, 0.040]
against User. Both rosters had five extra early empty losses. At 24/5,
coded gained 0.034 [0.015, 0.053] and User an uncertain 0.018.
On 68500–68523, symmetric 1, 3 and 8 frame delays gave mixed coded
results and positive User estimates. At 5/0, both full, coded lost an
uncertain 0.018. With the wider shot disabled at zero own delay
(`guard`), 60 fresh 0/0 pairs on 68600–68629 matched exactly.
At 5/0 (`asym`), estimates remained negative on both rosters.
On 68700–68795 with 5/0, coded lost 0.010 [0.002, 0.018] with
73 → 77 early empty losses. User gained an uncertain 0.012 but
had four more early empty losses. Reject `guard`. Opponent delay
is unavailable to the pilot.

On 68800–68817, wait for visible damage on Yehat (`worn`). Also
test exceptions at low battery (`dry`), within 350 (`inside`) or
after seeing the full reserve while below 12 crew (`rescue`).
The first two exceptions each cost two extra early empty losses
in coded 5/0. Waiting for visible damage matched `rescue` in
dealt harm without needing more memory.

Adopt `worn`. Require a nonzero own delay and a Yehat below full
crew in addition to the `hurt` conditions, both when observing
the cooldown and when taking the shot. At 100 s on 68900–69003
gains were 0.019 [0.006, 0.031] vs coded and 0.007 [−0.004, 0.017]
vs User. On 69300–69415 both gained, 0.011 [0.002, 0.020] and
0.026 [0.009, 0.042]. The low-crew exception in `rescue` added
only 0.001 to the latter estimate. Keep the simpler check.

Across both blocks, 880 starts per roster gained 0.015
[0.007, 0.022] and 0.017 [0.007, 0.027]. The gains from six
frames after the first shot were the same. Early empty losses
fell 334 → 326 and 371 → 369. Taken was unchanged and no Mycon
survived 100 s. Most of the gains came in SW. Of 440 weak starts
per roster, second shots rose 56 → 58 and 117 → 127. Weak harm
gained 0.002 [−0.002, 0.006] and 0.005 [−0.001, 0.011].
Weak openings still need work.

On 69100–69131, 128 rotations per roster gained an uncertain
0.034 and 0.001. User SW was flat. Reverse changes were −0.131
[−0.274, 0.012] and −0.084 [−0.205, 0.038]. At 5/0 on
68900–69003, harm changed by less than 0.001 vs coded and
−0.002 [−0.005, 0.001] vs User with no extra early losses.
On 69200–69215 the 12 other challenge profiles matched on every
field against coded. User differed in nine of 192 starts at
1/1, 3/3, 8/8 and 24/5 with full ships. Partial batteries and
attached limpets matched. The 24/5 change was −0.103 [−0.310,
0.104]. Recheck on 69500–69579 gave less than 0.001 vs coded
and −0.001 [−0.005, 0.003] vs User. Both rosters had unchanged
early empty losses. User had one extra zero.

### Androsynth against Mmrnmrhm

Adopt `wrap6`. On 66000–66005, `fast12` raised the number of comet
attacks against coded from 64 to 112 but lost an uncertain 0.331 harm.
Direct pursuit and intercepting in normal form gave conflicting results
across rosters. On 66100–66106, keep the usual aim while charging.
Allow an earlier switch after the first comet, at six battery units
plus distance / 240. Keep the usual 90% launch at any distance.
In the later comets take the earliest intercept across the arena wrap.
That combination gained 0.686 and 0.804 at 50 s. The separate
`near` control used the existing range intercept beyond 689 units
and lost 0.469 against User.

At 100 s on 66200–66213, wrap steering alone (`edge`) gained 0.457
and 1.267, compared with 0.654 and 1.259 for the combination. Retest
the latter given the higher damage taken. On 66400–66413 gains repeated
at 0.582 [0.199, 0.964] and 0.977 [0.522, 1.432]. Weak against
strong on that block was slightly negative on both rosters (−0.026
and −0.004), with neither clear. Both pooled WS changes are positive.

Across the two fixed blocks, 112 starts per roster gained 0.618
[0.338, 0.898] and 1.118 [0.799, 1.437]. The number reaching a second
comet rose 95 → 102 and 100 → 105. Harm from the second transformation
onward, counting zero for starts that never got there, rose 1.019 → 1.637
and 1.253 → 2.371. Quiet P90 fell 77.1 → 48.8 and 63.0 → 38.5 s.
Progress P90 fell 77.1 → 60.5 and 70.2 → 46.0 s. Both remain long.
Empty survivors fell from four and five to zero. Early empty losses
stayed at two and zero. Taken rose 0.630 → 0.668 and 0.538 → 0.643.
Survival fell 41 → 36 and 50 → 36. Kills rose 1.76 → 2.38 and
1.89 → 3.03. These gains depend on facing the same type repeatedly.
On 66300–66309 rotation gained an uncertain 0.060 and 0.083. Reverse
changes were −0.006 and +0.014, both uncertain. Preserve the mirror.

### Kohr-Ah against Thraddash

Test changes below or at 30% crew, including ships that reached
that threshold mid-fight. Keep the prior 30–95% pursuit. The separate
`lead` control tested the existing general range intercept at all
crew levels. On 67000–67004, travelling across the bearing at 90°
while holding a saw (`drift`) gained 0.505 [0.111, 0.899] vs coded
and 0.184 [−0.088, 0.456] vs User. Pursuing at limited closing
speed (`flow`) and waiting for 20 battery before pursuing (`ready`)
gained more against coded and less against User. Saving gas outside
its reach gave uncertain results. On 67100–67105 the 60° and 115°
variations and cutting defensive spending while crossing did not
improve both rosters reliably.

On 67200–67215, `drift` gained an uncertain 0.108 vs coded and
lost an uncertain 0.025 vs User. User WS lost 0.444 and WW gained
0.415. Among weak starts the saw count fell 1,157 → 631 and
1,821 → 1,246. Gas activations rose 57 → 155 and 103 → 259.
Both took more harm. On 67300–67309, rotation gained 0.380
[−0.083, 0.842] and 0.045 [−0.636, 0.726]. Both coded blocks
had one extra early empty loss. Reverse changes were −0.033 and
−0.001, both uncertain.

On 67400–67405, `lead` gained 0.634 [0.126, 1.143] vs coded
at 50 s but looked worse vs User. At 100 s on 67500–67511 it
lost 1.219 [0.778, 1.660] vs User. Reject it. The narrower
`burn` aims at a 12-frame projection of the opponent's acceleration
while no saw is held and only allows the normal release within
11.25°. It gained an uncertain 0.039 and 0.304 at 50 s. At
100 s on 67500–67511 it gained an uncertain 0.104 and 0.326.
On the same starts `drift` gained 0.708 [0.366, 1.051]
vs coded and lost an uncertain 0.011 vs User.

On 67600–67625, `drift` again traded output vs User (−0.331)
for damage vs coded (+0.283). Combine the three independent
100 s blocks, 216 starts per roster. Coded gained 0.326
[0.123, 0.529] but took 0.082 more and survival fell 102 → 86.
User lost 0.169 [−0.032, 0.371]. On weak starts alone the
changes were +0.673 [0.291, 1.055] and −0.336 [−0.739, 0.067].
Weak User survival fell 70 → 64 and quiet P90 rose 11.0 → 15.4 s.
Reject this trade despite the clear coded gain.

`burn` on 67600–67625 gained an uncertain 0.207 and lost an
uncertain 0.046. Combining both 100 s blocks gives +0.174
[−0.077, 0.426] and +0.071 [−0.164, 0.306] on 152 starts
per roster. On weak starts vs User, survival improved 49 → 57
of 76 and taken fell 0.445 → 0.336, but there was one more
early empty loss. Output gained 0.142 [−0.329, 0.613].
On 67700–67709 rotation gained 0.459 [0.007, 0.910] vs coded
and lost an uncertain 0.158 vs User. Reverse changes were −0.115
and +0.025, both uncertain. Keep Kohr-Ah unchanged. No alternative
reliably improved weak starts against both opponent sets.

### Continuous fleet assessment

[Paired fleet results](PILOT_EFFECTIVENESS_FLEET.csv) cover every
ordered coded matchup, including the 25 mirrors, using 70000–70001
in each of SS, SW, WS and WW. Two seeds per cell give 5,000 flights
per policy. This is a screen. The larger independent blocks above
provide the evidence for the decisions. At frame 1,200 sample the
current deployment ledger and continue to frame 2,400. A permanent
loss ends the flight and carries its final values to both later caps.
The second checkpoint counts first output after 50 s, no further
net gain among 50 s survivors (including later deaths), and survivors
still empty at both caps. Later recovery can undo earlier damage.

Run `python -B -m work.ppo.deployment_checkpoints raw.csv --first 70000 --seeds 2`
with each policy and separate output paths. Supply the same tools
to the baseline checkout. Compare the two raw files with
`python -B -m work.ppo.deployment_report control.csv trial.csv paired.csv`.
The survey reader requires every ordered pair and horizon, all
four cells, unique starts and a common contiguous seed block.

The control ran at `05990e6c`. A second full pass ran during tactic
testing. Both passes matched exactly on deployment fields for all
4,952 starts outside the six affected directions. The final panel
replaced the 48 affected flights with fresh runs in both directions
using all three integrated tactics.
The control used 2,871,673 frames to reach the first cap and 4,040,255
through the second. The integrated survey used 2,872,633 and 4,041,962
respectively, 40.7% more frames to extend surviving deployments.

| Metric per 5,000 starts | Control 50 s | Integrated 50 s | Control 100 s | Integrated 100 s |
|---|---:|---:|---:|---:|
| Mean dealt | 1.13952 | 1.14034 | 1.63683 | 1.63795 |
| Mean taken | 0.72116 | 0.72092 | 0.83457 | 0.83468 |
| Mean kills | 1.3090 | 1.3098 | 1.9478 | 1.9488 |
| Survived | 1,313 | 1,315 | 754 | 754 |
| Mean pressure frames | 93.52 | 93.44 | 131.15 | 131.02 |
| Mean active seconds | 19.77 | 19.78 | 27.50 | 27.51 |
| Quiet P90 seconds | 15.50 | 15.63 | 18.04 | 18.04 |
| Progress P90 seconds | 23.38 | 23.38 | 27.04 | 27.00 |
| Zero output | 1,221 | 1,222 | 1,185 | 1,187 |
| Empty survivors | 115 | 116 | 46 | 48 |
| Early empty losses | 956 | 957 | 956 | 957 |

Mean differences across all 2,500 matchup and strength combinations
use the equal-weight paired estimate, summing within-combination
sampling variances. Dealt changed by +0.00082 [−0.00048, 0.00211]
at 50 s and +0.00112 [−0.00010, 0.00234] at 100 s. Taken changed
by −0.00024 [−0.00095, 0.00048] and +0.00010 [−0.00097, 0.00117].
The early empty rate changed by +0.00020 [−0.00019, 0.00059].
There is no clear fleet-wide gain. The largest 100 s changes were
Androsynth vs Mmrnmrhm (+1.045) and Chmmr vs Spathi (−0.361).
Mycon and Yehat were unchanged on these few seeds in both orders.
At 100 s, 65 directions averaged below 0.05 and 21 were zero.
Weak starts accounted for 714 of 957 early empty losses. Each pilot
had 200 starts. Umgah lost 112 early without output, Zoq-Fot-Pik 86,
Shofixti 79 and Ilwrath 73.

Of the integrated 116 empty survivors at 50 s, 36 later scored,
47 survived empty and 33 died empty. One initially productive
survivor ended empty. Of 241 survivors with no further net gain,
the 30 s progress warning at 50 s found 134, and the 15 s pressure
warning found 130. They also flagged 116 and 185 respectively that
later improved. At baseline 37 of 115 later scored. The warnings
found 132 and 129 of 240 with no further gain and flagged 117 and
183 that improved. Keep both clocks diagnostic.

### Which weaknesses repeated

Select all 21 directions with zero output on the eight baseline starts
and all directions with at least three empty survivors at 100 s.
The [recheck of 29 matchups](PILOT_EFFECTIVENESS_RECHECK.csv) used
70100–70105, six fresh seeds per cell and 696 continuous flights.
None of these directions changed. The file gives absolute results
at both horizons. This is a selected sample. For example, Shofixti
against Kzer-Za went from zero on every screen start to 0.255
mean harm and 11 early empty losses in 24. It drops in priority.

1. Start with early losses where there is no pressure. Against
   Shofixti, Arilou, Pkunk and Umgah each had 24 early empty losses
   and zero pressure frames on all 24 recheck starts. Inspect the
   first contact and self-destruction timing. Test earlier turns
   and firing before committing to close range. Check Shofixti in
   reverse, especially its 22 early empty losses against Spathi.
2. Test approach and escape against Thraddash. Zoq-Fot-Pik lost
   all 24 early without output. Umgah went empty 24 times including
   13 early losses. Against Kohr-Ah, Umgah lost 23 early and never
   scored. Test the existing VUX and Yehat interception logic where
   there is a viable crossing, and Umgah's defensive hop where
   closing straight in is unsafe. These are transfer hypotheses.
3. Tackle evasive targets. Against Arilou, Spathi survived empty
   16 times and Thraddash 10. Both had a 100 s progress P90.
   Try timing the second volley around visible evidence of escape.
   Androsynth against Arilou went empty on all 24 and lost every
   ship. It needs an opening test before changing the return ram.
   Revisit Chmmr's pursuit of the revised Spathi on the independent
   reverse evidence above. Keep Spathi fixed during the test.
4. Separate pressure from progress. Mycon against Thraddash averaged
   231 pressure frames but had 14 empty survivors. The reverse had
   seven. Both progress P90s reached the cap. Test changes to shot
   timing after repeated misses. The Androsynth mirror averaged
   2,193 pressure frames yet all 24 survived empty for the entire
   100 s. Keep the mirror policy as requested and track separately.

### Verification against `05990e6c`

The 47 tactic blocks used 35,292 flights and 16,782,421 simulation
frames with 5–14 workers per block, excluding diagnostic traces,
integrated replays, picker measurements and fleet surveys. All
trained panels used one set of 25 User pilot keys with no fallback.
Transfer to other saved pilots is untested. Experimental scripts
and raw flights remain local under `work/measurements/ppo/`.
The three CSVs retain all screens, confirmations and fleet results.
Checked the 1,425 tactic, 6,250 fleet and 290 recheck rows for
coverage, counts and equal-cell means, and both paired reports
for interval consistency.

Replayed the adopted trials from s503–s505, m525–m529 and
a503–a505 with the integrated controllers, including reverse
and challenge starts. All 3,824 flights matched on every recorded
deployment field and sequence of opponents across 2,149,873 frames.
No standard fixed or rotating confirmation cell showed a clear
loss in dealt harm for the changed pilot.

Refreshed 11 fleet-picker entries with `work.ppo.fleet_matchups.measure`
using compact assets, 50 s net exchanges in SS and SW, seeds
1000–1001. Five of six coded entries and three of five trained
entries changed. The table retains all 25 coded rows and 42
distinct pilot keys. No pilot weights changed.

All 1,843 tests passed again after refreshing the final picker table
with dummy SDL audio and video using
`python -B -m unittest discover -s tests` (104.9 s). The new tests cover
the three policies, history and reset behaviour, continuous
checkpoints, paired starts and interpretation of late output.
Keep stage 6 and fleet training pending. No packaging or builds ran.

## Four-ship neural screen

Decision on 2026-12-12 at `0c9ab155`. Pause further broad stage 5
tuning. The last 35,292 tactic flights found local gains but no clear
fleet-wide increase. Keep the stage 5 findings as diagnostics.

A read-only comparison selected the ten directions with zero output
in all 24 starts of the recheck. On 75100–75105, with all four
strengths, five-frame delays, fixed coded opponents and 100 s under
harm 4, the installed User pilots scored on 62 of 240 starts and the
coded pilots on 10. Early empty losses were 96 and 154. Mean harm was
0.193 and 0.018 respectively. Umgah and Zoq-Fot-Pik against Thraddash
accounted for most of the gain. Arilou, Pkunk and Umgah still scored
zero against Shofixti, whose self-destruction earns no enemy kill.
These pilots trained on schema 12 and harm 2. The selected cases do
not estimate fleet gains or isolate any training setting.

### Running the screen

Run or resume from the checkout with
`.\.venv\Scripts\python.exe -B -u -m work.ppo.stage6 --workers 18`. The first run
uses CUDA and 18 compact arena workers. It processes Umgah, Yehat,
Mycon and Zoq-Fot-Pik in sequence. An exclusive lock protects the run.
To pause, place an empty file named `PAUSE` in
`work/measurements/ppo/stage6/`. The runner checks between copies,
iterations and evaluation panels. Remove that file before resuming.
Use `--run NAME` for a separate directory if the source or settings
change. A different directory alone does not give independent seeds.

Each ship has an isolated copy repository and a `run.json` recording
the game fingerprint and settings. Schema 15 copies use the standard
seeds 0–2 and 10–15. The initial 50 s check uses 1000–1001. PPO uses
100000 + 10i through 100002 + 10i for zero-based iteration i, with
both delays drawn from 0–10. The four learners start from the same
copy and critic. Each iteration draws its minibatch seed from the
ship and training seeds. Identical policies share one batch of fights.
After divergence, each policy samples its own actions on matched starts.
The session saves the four learners and optimizers together in
`training.pth` after every iteration. In `history.json`, `reward` is
net harm less quiet cost and `learning_reward` applies the trial loss
weight. Both are undiscounted sums. The discount enters the learning
update. Batch wall times count shared flights once.

The held-out screen uses 76100–76103 across 25 coded opponents and
four strengths at delay 5, or 400 deployments per policy at 100 s.
The release seeds remain unused. Each ship's `report.json` compares
the four iteration-ten policies with the teacher, copy and control.
The balanced panel uses paired 95% t intervals across starts. The
intervals describe variation across these starts within one training
run. Subgroup results have four seeds per cell and no multiplicity
correction. Inspect individual deployment files before interpreting
large changes. No trial installs a pilot or changes a game default.

### Initial verification

Umgah completed the four copy rounds in 164.6 s including its check.
The final fit used 1,080,000 frames and agreed with 94.0% of training
actions. On the 200 routine deployments the copy dealt 0.184 against
the teacher's 0.238, a paired difference of −0.053 ± 0.069. These
figures precede PPO. The first 300 training fights gave each branch
the same 360,000 samples. Reloading the checkpoint showed one shared
policy and four distinct critics. A separate 48-flight test on
76210–76211 checked all twelve comparisons and the saved report
against a fresh read using one opponent and repeated policy weights.

At the fourth checkpoint all four policies and critics were distinct.
All four updates used 360,000 samples each from the same 300 fights
per iteration through that checkpoint. The control and longer horizon
retained identical undiscounted rewards. The quarter-loss sum matched
one quarter of the control plus three quarters of the zero-loss sum
within 0.000002 in each iteration. The remaining training and held-out
comparisons are pending. No setting has been selected.

All 1,849 source tests passed in 181.6 s with dummy SDL audio and
video using `python -B -m unittest discover -s tests`. The six new
tests cover signed losses, discounting, terminal boundaries, matched
starts, changed source, shared flights and checkpoint resumption.
No builds or packaging checks ran.

### Ten-iteration results

The four-ship screen finished on 2026-12-12 at 22:31 local time.
Each of 16 branches completed three critic-only and seven policy
updates. The first four batches per ship were shared. The remaining
six iterations used separate flights for each branch. In total,
33,600 distinct training fights supplied 57.6 million samples counting
each branch's use of a sample. The four copies and their routine
checks took 720 s, PPO batches and updates 4,196 s and the held-out
flights 533 s. Verified the run identities and saved weights, then
recomputed all 48 comparisons from 9,600 held-out deployment rows.

Mean lasting harm per deployment on the same 400 starts per ship
and policy, with the same fixed opponent type after each kill.

| Ship | Coded | Copy | Control | Quarter loss | Zero loss | Longer horizon |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Umgah | 0.201 | 0.144 | 0.206 | 0.207 | 0.197 | 0.215 |
| Yehat | 3.529 | 3.369 | 3.393 | 3.519 | 3.287 | 3.485 |
| Mycon | 0.849 | 0.859 | 0.889 | 0.813 | 0.949 | 0.877 |
| Zoq-Fot-Pik | 0.766 | 0.719 | 0.799 | 0.744 | 0.779 | 0.781 |
| Mean | 1.336 | 1.273 | 1.322 | 1.321 | 1.303 | 1.339 |
| Early empty losses in 1,600 starts | 532 | 583 | 550 | 556 | 570 | 540 |

All twelve per-ship comparisons of alternatives to control included
zero in their 95% intervals. Across 1,600 paired starts the changes
were −0.001 [−0.066, +0.064] for quarter loss, −0.019 [−0.088, +0.050]
for zero loss and +0.018 [−0.049, +0.085] for the longer horizon.
The latter gained 0.003 [−0.065, +0.072] over coded. The control
improved over the copy by 0.049 [−0.021, +0.119] and reduced early
empty losses by 2.1 percentage points [0.3, 3.8]. Umgah improved
over its copy by 0.062 [0.021, 0.103] under control, recovering the
initial imitation loss. No iteration-ten branch clearly beat its
own coded teacher in dealt harm. Keep the defaults unchanged.

On 16 starts against Thraddash all four Umgah branches scored zero.
Zoq-Fot-Pik scored on one start each under quarter loss and longer
horizon, none under control or zero loss. Against Chenjesu the
Zoq-Fot-Pik control lost 0.479 [0.171, 0.787] relative to coded.
Mycon's control lost 0.630 [0.080, 1.180] against Druuge and 0.420
[0.002, 0.838] against Kzer-Za. The zero-loss Yehat fell behind
coded by 0.242 [0.022, 0.463] overall. Treat these as cases to
recheck on independent starts, given the number of comparisons.

### Installed pilots on the same starts

After the screen, froze the four installed User pilots and evaluated
them once on the same 1,600 starts under harm 4. The 18-worker check
took about 130 s. The rows and weight keys are under
`work/measurements/ppo/stage6/reference-20261212/`. The table gives
the iteration of the playable weights and 95% paired intervals.

| Ship | Iteration | Mean dealt | Gain over coded | Early empty losses in 400 |
| --- | ---: | ---: | ---: | ---: |
| Umgah | 100 | 1.288 | +1.087 [0.904, 1.270] | 109 |
| Yehat | 90 | 4.512 | +0.983 [0.701, 1.264] | 13 |
| Mycon | 100 | 1.012 | +0.162 [0.012, 0.313] | 91 |
| Zoq-Fot-Pik | 100 | 1.328 | +0.562 [0.407, 0.717] | 107 |

These pilots averaged 2.035, gaining 0.699 [0.598, 0.799] over
coded and 0.713 [0.613, 0.813] over the ten-iteration control.
Early empty losses fell from 532 for coded to 320. Against Thraddash,
Umgah scored in 13 of 16 starts and Zoq-Fot-Pik in 10. Yehat still
scored in none. Umgah also scored in none against Shofixti. Mycon
lost 0.378 against Yehat relative to coded.

This comparison cannot isolate training duration. The installed
pilots used schema 12, harm 2 and quiet cost 0.05 per 10 s after
20 s, with different training histories. A useful next test is to
continue the control and 0.9995 discount checkpoints to iteration
30 on matched training starts and recheck on fresh seeds. Keep the
iteration-ten results separate. Check longer training and rotating
opponents before changing defaults or restarting the fleet.

### Continuation to 30

Started 2026-12-12 at 23:57 Mountain time. Run or resume with
`.\.venv\Scripts\python.exe -B -u -m work.ppo.stage6_continue --workers 18`.
The continuation lives in `work/measurements/ppo/stage6/round30/`.
Use a `PAUSE` file in that directory to stop at the next iteration
or panel boundary. Remove it before resuming. The iteration-ten
folders remain read-only inputs. An exclusive lock prevents two
continuations from writing the same checkpoints.

Verified the source fingerprint, iteration-ten history, copy, teacher,
policy and both optimizer states for Umgah, Yehat, Mycon and Zoq-Fot-Pik.
Keep the iteration-ten checkpoint hash and frozen roster keys with
each continuation. Use the same CUDA learner and 18 compact workers.
Resume control and long at 11 with seeds 100100–100102, stepping by
ten to 100290–100292 at 30, with separately sampled fights on matched
starts and the same minibatch seeds. Both keep own-loss weight 1 and
the standard quiet cost. Save the two branches together after each
iteration. The first ten history entries retain the original screen.

Each ship's fixed panel on 77000–77003 has 400 starts per policy at
100 s, delay five and all four strength combinations. Fly coded, the
installed reference, both iteration-ten policies and both iteration-30
policies. Compare on the new starts only. Keep the results in
`report.json` and the raw flights in the six named panel files.

For `rotation.json`, use the three challenge profiles with coded,
Default and User rosters on 77100–77101. Each of the two references
and two iteration-30 policies gets the same 450 starts. Reuse each
flight across comparisons. Group by opening opponent and seed for 50
independent geometries per ship. Record all fallbacks and opponent
sequences. The snapshot has 18 Default and 25 User pilots, seven
Default fallbacks and 42 distinct keys. The four installed references
match the keys in the first screen's supplementary check.

Reloaded the first iteration-11 checkpoint. For both Umgah branches
the teacher weights stayed identical, policy optimizer steps advanced
from 2,464 to 2,816 and critic steps from 3,520 to 3,872. An isolated
Umgah vs Thraddash check on 77500–77501 and 77510–77511 flew 48 fixed
and 24 rotating deployments and reproduced all fourteen comparisons
from saved reports. The rotation test accounts for JSON storing the
opponent tuple as an array. All 1,851 source tests passed in 191.4 s
with dummy SDL audio and video using
`python -B -m unittest discover -s tests`. No packaging checks ran.

### Thirty-iteration results

Finished all four ships on 2026-12-13 at 01:55 Mountain time. The
48,000 additional training fights supplied 57.6 million samples.
Flight batches took 5,488 s and learning 475 s. The 9,600 fixed and
7,200 rotating deployments took another 591 s and 489 s. Verified
all checkpoint histories, teacher weights, optimizer advancement and
panel identities. Recomputed 32 fixed comparisons and the grouped
intervals of all 24 rotating comparisons.

Each fixed entry is mean lasting harm over 400 matched starts.
Both iteration-ten columns use the fresh starts for this panel.

| Ship | Coded | Control 10 | Control 30 | Long 10 | Long 30 | Installed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Umgah | 0.190 | 0.192 | 0.335 | 0.219 | 0.331 | 1.114 |
| Yehat | 3.444 | 3.425 | 3.821 | 3.378 | 3.651 | 4.449 |
| Mycon | 0.910 | 0.883 | 0.836 | 0.817 | 0.788 | 1.025 |
| Zoq-Fot-Pik | 0.804 | 0.852 | 0.914 | 0.723 | 0.883 | 1.372 |
| Mean | 1.337 | 1.338 | 1.476 | 1.284 | 1.413 | 1.990 |
| Early empty losses in 1,600 | 524 | 543 | 483 | 554 | 507 | 314 |

Control gained 0.139 [0.069, 0.209] over iteration ten and 0.140
[0.066, 0.213] over coded. Long gained 0.129 [0.058, 0.200] over
its own iteration ten and changed by −0.063 [−0.134, +0.008] vs
control. No ship showed a clear advantage for a different discount.
Control's early empty loss rate fell by 2.6 percentage points
[0.6, 4.5] relative to coded with little change in harm taken.

Rotating results use 450 deployments per ship and policy. The paired
intervals group all nine repeats of each ship, opening opponent and
seed. The challenge also changes delays, strengths and impairments.

| Ship | Coded | Control 30 | Long 30 | Installed |
| --- | ---: | ---: | ---: | ---: |
| Umgah | 0.087 | 0.103 | 0.110 | 0.317 |
| Yehat | 1.206 | 1.202 | 1.203 | 1.343 |
| Mycon | 0.471 | 0.476 | 0.425 | 0.566 |
| Zoq-Fot-Pik | 0.311 | 0.265 | 0.305 | 0.490 |
| Mean | 0.519 | 0.511 | 0.511 | 0.679 |
| Early empty losses in 1,800 | 572 | 591 | 605 | 416 |

Control changed by −0.008 [−0.045, +0.030] vs coded and took
0.019 [0.006, 0.033] more harm. Long and control differed by less
than 0.001 [−0.038, +0.037]. Against the frozen User roster control
lost 0.075 [0.019, 0.131] vs coded. Under the impaired profile it
lost 0.031 [0.002, 0.059]. Over-30-second progress gaps fell from
279 to 223 with control, yet this did not increase overall output.
These subgroup intervals are exploratory.

Continue the control on Umgah and Yehat. Only these two controls
had positive lower bounds vs both coded and their own iteration-ten
policies on the fixed panel. Umgah still scored on none of 16 starts
vs Thraddash and Yehat lost 1.681 vs coded against Arilou. Mycon
did not improve over ten and long lost 0.122 [0.002, 0.243] vs coded.
Zoq-Fot-Pik long improved over ten, but neither branch clearly beat
coded. Its rotating control had 210 early empty losses vs 189 for
coded. Hold those ships at 30 for this follow-up.

### Quiet cost from 30 to 60

Started 2026-12-13 at 01:55 Mountain time with 18 workers on CUDA.
Run or resume with
`.\.venv\Scripts\python.exe -B -u -m work.ppo.stage6_continue --quiet`.
The separate `round60` folder has its own lock and `PAUSE` file
convention. Copy the round-30 roster snapshot to reuse the same
opponents. Both branches start with independent copies of the
iteration-30 control's full learner state. Keep the 0.998 discount
and change the quiet cost from 0.25 to 0.05 per 10 s after 15 s
in the reduced branch only. Continue on matched training seeds
100300–100302 through 100590–100592, advancing by ten each time.
The five pilots on both panels are coded, installed, the common
iteration-30 control and the two new pilots. Use 78000–78003 for
fixed checks and 78100–78101 for rotation.

### Sixty-iteration results

Finished both ships at 03:14 Mountain time on 2026-12-13. The
36,000 additional training fights supplied 43.2 million samples.
Flights took 3,767 s, learning 354 s, 4,000 fixed deployments 268 s
and 4,500 rotating deployments 348 s. At iteration 31 each ship's
two branches had matching sample counts, lives and net exchange.
The recorded quiet costs differed by the intended factor of five.
At 60 each branch had 20,064 policy and 21,120 critic optimizer
steps. Verified checkpoint histories, teachers and pilot keys.
Recomputed all 18 fixed comparisons and the grouped intervals
for all 18 rotating comparisons from saved deployments.

Each entry is mean lasting harm. Within each row the five pilots
flew the same 400 fixed or 450 rotating starts. The paired 95%
intervals below group the nine rotations of each opening geometry.

| Ship and panel | Coded | Control 30 | Control 60 | Reduced 60 | Installed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Umgah fixed | 0.226 | 0.362 | 0.704 | 0.590 | 1.214 |
| Umgah rotating | 0.075 | 0.103 | 0.191 | 0.196 | 0.325 |
| Yehat fixed | 3.396 | 3.669 | 4.193 | 4.490 | 4.442 |
| Yehat rotating | 1.336 | 1.443 | 1.454 | 1.416 | 1.538 |

Umgah's standard control gained 0.342 [0.239, 0.445] over 30 on
fixed starts and 0.088 [0.050, 0.126] on rotating starts. Rotating
early empty losses fell from 232 to 194. Gains appeared against
each of the three rosters. Against Thraddash, neither new pilot
scored in any of the 16 fixed starts. The installed pilot scored
in 12. The reduced quiet cost hurt fixed performance by 0.114
[0.025, 0.204]. Its rotating change relative to the standard setting
was +0.005 [−0.030, +0.040].

Yehat's standard control gained 0.524 [0.287, 0.762] over 30 on
fixed starts. The rotating change was +0.011 [−0.102, +0.123].
Rotating deployments with progress gaps over 30 s rose from 87
to 111 and early empty losses rose from 31 to 33. Reducing the
cost gained 0.297 [0.039, 0.555] over standard on fixed starts,
but the rotating change was −0.037 [−0.180, +0.106]. Against
Chenjesu, mean fixed output dropped from 2.197 to 0.812. Treat
individual matchup results as exploratory.

Keep the standard cost. The two ships responded differently on
fixed starts and neither showed a clear benefit from reducing
the cost on rotating starts. This test only changed the cost
after iteration 30. Hold Yehat at 60. Extend Umgah alone because
its standard control improved clearly on both panels.

### Umgah at 100

Started at 03:15 Mountain time on 2026-12-13. Run or resume with
`.\.venv\Scripts\python.exe -B -u -m work.ppo.stage6_continue --hundred Umgah`.
Use the same lock and pause convention in `round100`. Continue only
the standard control from its full iteration-60 checkpoint on
100600–100602 through 100990–100992, stepping by ten. Compare
iterations 60 and 100, coded and the original installed reference
on 79000–79003 fixed and 79100–79101 rotating. All 1,851 source
tests passed in 193.5 s, including stale pilot rejection, optimizer
continuity, seed separation and removal of the reduced branch.

Finished at 03:39 Mountain time. The extra 12,000 training fights
supplied 14.4 million samples. Flights took 1,234 s, learning 117 s,
1,600 fixed deployments 58 s and 1,800 rotating deployments 63 s.
Verified the first 60 history entries against the parent, the new
minibatch seeds, unchanged teacher and the advance to 34,144 policy
and 35,200 critic optimizer steps. Matched the evaluated pilots to
the checkpoints and recomputed all six paired harm comparisons on
each panel, grouping rotating repeats by opening opponent and seed.

| Umgah on fresh starts | Coded | Control 60 | Control 100 | Installed 100 |
| --- | ---: | ---: | ---: | ---: |
| Fixed mean harm | 0.211 | 0.735 | 1.357 | 1.235 |
| Early empty losses in 400 | 200 | 157 | 108 | 105 |
| Rotating mean harm | 0.096 | 0.211 | 0.276 | 0.288 |
| Early empty losses in 450 | 241 | 202 | 170 | 174 |

From 60 to 100, Umgah gained 0.622 [0.473, 0.770] on fixed starts
and 0.066 [0.021, 0.110] on rotating starts. Mean fixed harm rose
against 23 of 25 opponents. It fell by 0.120 against Supox and
stayed at zero against Shofixti. Against Thraddash it went from
scoring in 0 of 16 deployments to 14 of 16, matching the installed
pilot's count. Excluding Thraddash, the fixed gain was still 0.562
[0.414, 0.710]. Rotating progress gaps over 30 s rose from 21 to
28 of 450 deployments, with an uncertain change in rate.

Relative to the installed pilot, the new pilot scored +0.121
[−0.012, +0.255] on fixed starts and −0.012 [−0.073, +0.049]
on rotating starts. Neither comparison establishes a winner.
These intervals measure variation over starts for a single training
run. The older pilot used different observations, scoring and
training history.

### Decision after the screen

Keep the standard PPO settings. Umgah learned a previously missing
matchup late in training, so a failure at 30 or even 60 iterations
alone is weak evidence for rewriting a teacher. The four ships
differed substantially and only Umgah reached 100. Leave the
installed pilots unchanged and the fleet paused. No release seeds,
builds or packaged checks were used.

The next useful comparison is a repeat with independent training
seeds on Umgah and Yehat. Pair the coded-only control with a mix of
coded and frozen learned opponents under the same training budget.
Hold out a separate set of pilots and fresh starts to test whether
that mix improves rotating performance, especially on Yehat. Check
the fixed scores and early empty losses for regressions.

### Transfer to unseen pilots

Started 2026-12-13 at 07:03 Mountain time on CUDA with 18 workers.
Reference `274fbe4b`. Run or resume with
`.\.venv\Scripts\python.exe -B -u -m work.ppo.stage6_transfer --workers 18`.
The queue lives in `work/measurements/ppo/stage6/transfer/`. The
`queue.json` file lists both ships to 60, then both to 100, Umgah
first each time. Each stage trains both branches and evaluates them
before advancing. A single lock guards the queue. Place a `PAUSE`
file in the queue directory to stop between iterations or panels.
Remove it before resuming. Both branches share one atomic checkpoint
per ship and stage. A restart rechecks and reuses completed results.

Restore the original iteration-zero policy, teacher, critic and empty
optimizers for each ship. Compare the standard coded-only control with
a 50/50 mix from the first iteration. Match training starts and
minibatch seeds across the two branches, using 320000–320002 through
320990–320992 in steps of ten. Retain all other standard settings.
Per ship and iteration the control flies 300 coded opponents. For
each opposing ship and seed, the mixed branch randomly assigns two
of the four strength combinations to learned opponents. Each of three
frozen main pilots per opponent flies twice per iteration. The stored
`history.json` records every draw in match order. The two branches
fly separately even during critic warmup.

The 75 training snapshots in `pool/` exclude all 42 distinct learned
pilots in the original frozen Default and User rosters. Different
snapshots may share earlier training history. The primary comparison
uses only the 25 User opponents. All are learned pilots. Default has
seven coded fallbacks. Compare both branches with coded and installed
pilots on 400 fixed and 450 rotating starts per policy, including
150 User starts grouped by 50 opening geometries. Use 81000–81003
and 81100–81101 at 60, then 82000–82003 and 82100–82101 at 100.
At 100 also evaluate both iteration-60 pilots. Each stage saves
`report.json` and `rotation.json`. The queue records the paired
mixed-minus-control results for User, all rotations and fixed starts.

Verified the original copies and the first 60 scheduled draws for
both ships before launch. Reloaded Umgah's first saved checkpoint
and confirmed 300 coded fights for control, 150 coded and 150 learned
for mixed, 360,000 samples per branch, unchanged teachers, distinct
critics and 352 critic optimizer steps per branch. All 12 Stage 6
source tests passed, including the final comparison with both parents.

### Transfer results

Finished all four stages at 11:26 Mountain time on 2026-12-13, after
4 h 23 min. These results use the **pre-fix warp-in rules**. The
120,000 training fights supplied 144 million samples. Training took
14,483 s, 8,000 fixed deployments 576 s and 9,000 rotating deployments
712 s. Verified the training draws, minibatch seeds, history continuity
and evaluation pilot keys. Recomputed 32 fixed comparisons and the
paired harm intervals for 32 rotating comparisons overall and by roster.

The primary result is mean lasting harm per deployment against the
held-out User roster. Each row uses 150 matched starts grouped by
50 opening geometries. Each checkpoint has fresh evaluation seeds.

| Ship | Iteration | Coded-only training | Mixed training | Mixed minus coded-only, paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Umgah | 60 | 0.158 | 0.108 | −0.050 [−0.123, +0.023] |
| Yehat | 60 | 1.092 | 1.160 | +0.068 [−0.130, +0.266] |
| Umgah | 100 | 0.213 | 0.187 | −0.026 [−0.093, +0.041] |
| Yehat | 100 | 1.085 | 1.374 | +0.289 [+0.030, +0.548] |

At iteration 100, the fixed panel included 400 starts and the full
rotation included 450, including the 150 User starts above.

| Ship and panel | Coded pilot | Installed pilot | Coded-only training | Mixed training |
| --- | ---: | ---: | ---: | ---: |
| Umgah fixed | 0.198 | 1.180 | 1.290 | 1.106 |
| Umgah rotating | 0.081 | 0.300 | 0.314 | 0.275 |
| Yehat fixed | 3.551 | 4.443 | 4.719 | 4.529 |
| Yehat rotating | 1.303 | 1.399 | 1.468 | 1.666 |

Mixed Yehat gained 26.6% against the User roster and 0.198
[0.044, 0.351] across all rotations over coded-only training.
It also beat the installed pilot by 0.366 [0.151, 0.581] against
User pilots. Fixed harm changed by −0.191 [−0.448, +0.067].
Early losses without scoring rose from 7 to 21 of 400 fixed starts,
up 3.5 percentage points [1.0, 6.0]. Five of those 21 were against
Chenjesu. On User starts the counts fell from nine to five.

Mixed Umgah lost 0.184 [0.025, 0.342] on fixed starts. It scored
against Thraddash in four of 16 starts versus 13 for coded-only.
The rotating difference was −0.039 [−0.101, +0.022]. Rechecking
the coded-only 60 and 100 pilots on the same final starts confirmed
the earlier late gain, +0.569 [0.430, 0.707] fixed and +0.131
[0.070, 0.191] rotating.

Keep both checkpoints for each ship. Favor coded-only training for
Umgah and investigate mixed Yehat's early losses before promotion.
One paired run per ship cannot settle a fleet-wide training mix.
The intervals describe variation over starts within this run. No
pilot was installed and no further training was queued.

### High-speed openings

Copy and PPO now share a seeded opening sampler. No training run was
started. For 10,000 Earthling versus Spathi draws
(both strong, seeds 0 through 9999), 1,032 selected the trainee, 979
selected its opponent and 7,989 left both speeds unchanged. The tests
check paired positions, hull headings, travel directions, the other
ship's velocity and the battle random stream. A forced opening check
covered all 25 hulls. Thraddash started at its A2 rating of 72 and
Druuge at its A1 recoil rating of 96. Live thrust still applies the
gravity-whip cap of 72 when computing the target velocity.

Standard fixed and rotating openings keep their earlier distribution.
For separate paired challenges, `python -m work.ppo.challenge` accepts
`--high-speed ship` or `--high-speed opponent`. The report records
the requested side and counts skipped pairs. Non-inertial ships and
stationary Vux ambushes are ineligible. See `test_high_speed_openings.py`.

### Warp-in gate

**Passed on 2026-12-13.** All 46 focused tests passed, followed by
all 1,868 tests in the full source suite (`python -B -m unittest discover -s tests`).
The fix is based on `274fbe4b`, with game fingerprint
`6622bcc717602d9aa947a407021ba55d576f9a096c92eb1cd375cdca7b9196fc`.
Keep the completed transfer results above separate from new runs.
The scoring, selection rules and installed pilots are unchanged.

`test_warp_visibility.py` compares paired destinations in Fight mode,
training, fixed evaluation and rotating evaluation for both slots,
ordinary replacement and Pkunk rebirth. All 16 combinations use the
same timeline, measured from each trail's start.

| Elapsed frames | Verified behavior |
| --- | --- |
| 0–21 | Two different destinations give identical survivor observations. The coded and neural controllers receive the same masked inputs. |
| 22–34 | The final silhouette first appears at 22. The survivor can now see the destination. The entrant remains untrackable, protected and unable to act. |
| 35 | Materialization completes. The next decision can control the entrant. A projectile held at its position first hits on the step from 35 to 36. |

An ordinary replacement for a defeated opponent still spends 72 frames
off-screen before its trail when the trainee survives. A fresh ship
uses its game entry velocity. The survivor retains momentum and can
act throughout. Simultaneous and staggered arrivals keep independent
clocks. Chmmr satellites wait for activation. Vux limpets cannot aim
at the entrant, and asteroids ignore it until activation. The entry
control tests cover held keys, discarded taps and survivor fire.

**2026-12-14.** The camera frames an arriving ship before its destination
is public. A replacement asteroid sampled outside that view could give
away the destination. The battle now counts replacements due during
hidden entry and places them off-screen when the final silhouette first
appears. The paired destinations in `test_asteroid_spawning.py` kept
identical random state through frame 21 after a planet impact. Both
received one replacement at frame 22.
