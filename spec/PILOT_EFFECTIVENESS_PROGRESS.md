# Pilot effectiveness progress

Follow [the specification](PILOT_EFFECTIVENESS_SPEC.md). Reference
`cd761f82`, 2026-12-12. The earlier experiments used harm 3.

| Stage | Status | Verification |
| --- | --- | --- |
| 1. Lasting harm | Implemented | Harm 4 and regenerated fleet table |
| 2. Progress and competence | Implemented for scoring | Two clocks, deployment summaries and empty-loss diagnostics |
| 3. Coded selection | Implemented | Paired output, 100 s confirmation, controlled mirrors and cycle checks |
| 4. Neural selection | Implemented | Selection, release margins, chart, final panel and rotating challenge |
| 5. Observable history and tactics | First pass implemented | Schema 15, fleet calibration, three confirmed openings. Counterplay and transfer checks remain |
| 5a. Gravity assists for long-range ships | Planned | Test Mycon, Earthling and Chenjesu. Start with Mycon vs updated Yehat |
| 5b. Defensive gravity assists | Planned | Test all ships escaping Kzer-Za fighters, incoming VUX limpets and Chenjesu DOGIs |
| 6. Restart experiments | Planned | Compare controls on held-out seeds before choosing defaults |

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

## Next steps

1. Test [deliberate gravity assists](PILOT_EFFECTIVENESS_SPEC.md#5a-gravity-assists-to-maintain-firing-distance)
   for Mycon against Yehat, then Earthling and Chenjesu against fast
   pursuers. The current Earthling rule favors a planet away from the
   opponent. Mycon attempts a pass below top speed when steering is
   free. Chenjesu has no dedicated assist in its table. Keep those
   controls and compare useful firing distance and lasting harm.
   Include the separate [escape trials](PILOT_EFFECTIVENESS_SPEC.md#5b-gravity-assists-to-escape-pursuing-units)
   across all 25 ships. Measure the cost of each detour and whether
   it enables a productive counterattack.
2. Investigate Spathi and Arilou counterplay and confirm the VUX and
   Androsynth non-mirror candidates against fixed and rotating pilots.
   Look for a safer Kohr-Ah approach when starting weak.
3. Run the stage 6 reward, discount, pacing, memory and disability
   comparisons on fresh networks. Keep the present optimization settings
   as controls. No saved pilots were replaced and no retraining started.
