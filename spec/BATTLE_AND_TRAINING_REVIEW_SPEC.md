# Battle and training review, 2026-12-12

The user approved implementing the findings of the December 12 review in
tested commits. This plan supplements the PPO and Harm specs. Record each
completed step and verification here. Leave packaging to its own schedule.

## Fight and training input, 2026-12-18

Keep the pointer visible and stationary during keyboard use on both
screens. Hover has a thin white outline and never selects. Ordinary
buttons respond to the left mouse button only.

In fleet setup and round selection, keep each player's color, focus,
keys and picker independent. A click on a player's half focuses that
control or performs A1 if already focused. A focused occupied fleet
slot opens its picker for replacement. Right-click removes a ship
only on its focused slot. With a picker open, right-click closes only
that player's picker. During ship selection, right-click withdraws
only that side's editable choice. Keep committed ships distinct from
focus and preserve hidden picks, forced order, survivors and AI timing.
The shared Confirm, Continue and Cancel buttons have a separate yellow
mouse focus. Either player's keyboard focus can still reach them
without preparing a mouse activation.

Training keeps single-click commands, checkboxes, sorting, dragging,
and local wheel adjustments. Tab and Shift+Tab move focus between
enabled controls, Enter activates, and arrows step sliders. Keep
focus attached to the ship when sorting. Esc returns or dismisses
a dialog. Right-click dismisses cancellable dialogs. Confirmation
prompts start on Cancel and use focus before activation, keeping the
required text for destructive actions. Training continues in the
background as before.

**Implementation and verification.** Fleet setup and ship selection
now route clicks through the same actions as each player's keys.
Training tracks controls by ship and action, drops disabled controls
from the tab order and ends drags when the window loses focus. A
single scroll reported by both SDL wheel event formats steps once.

Checked mixed keyboard and mouse input, simultaneous pickers,
replacement and removal, independent ship choices, shared buttons,
typed confirmations, sorting, dragging and local scrolling. Repeated
11 interaction tests at 800×500 and checked Training hit areas at
both 800×500 and 1536×960.

## Fight and match timers, 2026-12-17

The fight screen now shows Fight in cyan above Match in gold, beside
Pause at the right edge of the left sidebar. The labels share a left
edge and the digits line up in fixed columns. Both use `HH:MM:SS` with
a blank third hour position until 100 hours.

Both clocks count simulation ticks, including ship entry and the victory
sequence. Fight resets when the next pairing starts. Match runs across
all pairings in the battle. Pauses, ship selection and countdowns add
no time. The same rules apply to campaign encounters.

Checked the layout at 1536×960 and 800×500. The match UI tests cover
hour rollover, alignment, ship selection and pausing. All 2,377 source
tests passed.

Both timers now use the training indicator's 2 px black text outline
for contrast. Render both rows at 4× resolution and downsample them
together. Cache the result with premultiplied alpha so updating the
clocks skips the per-pixel conversion. Verified the outline, scaling,
alignment and cache reuse at 1536×960 and 800×500.

## Ship spawns at the gravity boundary, 2026-12-14

With two Chmmr and seed `533074`, player 2 started at (4432, 3076),
exactly 1,020 units from the planet. With no input or asteroids, gravity
pulled the ship to 1,019.5 units on the first active tick. Placement had
accepted the boundary even though ship physics includes it in the well.

In regular battles, ship centers must start strictly beyond
`GRAVITY_RANGE`. Vux close starts also use this check. Their exception
allows less distance to the opponent. Training placement is unchanged.

The same seed now leaves player 2 stationary through 150 ticks with
zero or five asteroids. The placement tests cover the reproduced spawn
and positions just outside the well. A separate comparison against Chmmr
physics matched at 17,304 points, including all 36 integer positions on
the boundary. All 2,021 source tests passed.

## Off-screen asteroid replacements, 2026-12-14

The respawn check used the ships eligible for collision and accepted
every position unless it found exactly two. A Kohr-Ah blade exposed the
bug after a victory. It could affect any ship. Respawns now use the
camera targets and zoom from battle drawing, including the wreck hold,
the lone survivor and a frozen camera. Placement protects the whole
sprite as the view moves between ticks and wraps across arena edges.
The fallback after repeated rejected draws also stays out of view.
See PPO D4 for hidden arrivals.

The blade regression in `test_asteroid_spawning.py` rejected visible
positions during the wreck hold and after the zoom. A separate check
of 5,000 seeded spawns at 11 interpolation points each found no overlap
with the rendered view. The full source suite passed 2,019 tests.
All six asteroid tests also passed together after adding one more case
for a wrapped midpoint that switches axes at different times.

## Deployed units, 2026-12-13

The requested follow-up changes battle mechanics and the interpretation
of unit readiness in [PPO D15](PPO_TRAINING_SPEC.md#d15-shields-and-units-heading-home).
It supersedes the earlier no-mechanics-change scope for these units.
Keep carrier cleanup, crew accounting, pilot compatibility and scoring.

- A turning enemy could indefinitely deny a Kzer-Za fighter its station.
  Keep current formations and 171–176 distance. Fire immediately on
  station. After two consecutive ready ticks in range off station, fire
  on the third. Reset the wait on losing range or target. Fire when ready
  in range on the way home without diverting. Keep the launch delay,
  eight-tick laser cooldown, 176 range, damage, lifetime and recovery.
- An Orz marine turns its thrust direction up to 22.5° per tick and
  coasts until within 11.25° of the desired heading. Preserve inertia.
  Allow aligned thrust every tick. Use UQM's linear lead of at least
  one tick, otherwise whole distance divided by 64, outbound and home.
  Reserve trajectory simulation for a predicted planet encounter within
  45 ticks. This reduces pursuit cost while preserving planet avoidance.
  Roll every 12 unpaused ticks aboard to match UQM's countdown.
- A Chenjesu DOGI avoids the forward 33.75° on either side to approximate
  UQM's rounded headings. Separate turn and thrust interruption on contact
  (one and three ticks). Keep its own six-tick recovery.

## Steps

1. Count one kill per life. At carrier death settle the crew still away
   against the lethal source. Never double-count a later unit loss. Version
   the changed score so old checks cannot defend a playable pilot.
2. Discard taps during entry, preserve held human controls and leave a
   survivor in control. Ignore secondary controls consistently in confusion.
   A computer Shofixti must not sacrifice itself against a protected entrant.
3. Append schema 14 inputs for turn readiness, charging, pending shield
   energy, temporary protection and units outside the nearest slots. Keep
   perception delay and compatibility for schemas 11 through 13.
4. Correct the coded Utwig, Earthling and Arilou decisions. Distinguish
   collision danger from useful laser targets. Consider confusion in evasion.
5. Judge charged attacks at release. Keep the same quiet clock in training
   and battle for every playable pilot schema.
6. Version playable comparisons and release eligibility against evaluation
   changes. Verify that stale champions fly again before a comparison.
7. Reserve manual selection for human players and use the confirmed fleets
   even if saving fails. Explain the failure on screen.
8. Verify the whole source suite and compare coded pilots on paired seeded
   fights. Record the coverage and limitations of any ranking measurement.

## Progress

1. Complete. Harm 3 settles deployed crew through each unit's normal
   single-loss guard at carrier death. The blast regression covers both
   carriers, both sides and units inside and outside the blast. All 82
   tests in harm_reward, event_reward_update and orz_abilities passed.

2. Complete. Entry drops taps while the survivor can still fly. The
   computer waits to detonate until the enemy finishes entry or teleport.
   Confusion disables secondary modifiers and sustained shield control.
   The battle entry, battle AI, computer control, Melnorme, Utwig, Orz,
   arena and Pkunk rebirth suites passed (157 tests).

3. Complete. D16 in PPO_TRAINING_SPEC.md defines schema 14 and its 680
   inputs. The Chenjesu regression verifies identical legacy prefixes and
   distinct next-turn predictions. Checks include delayed units, held
   charge, protection and schema 11–13 loading. The install test now checks
   exact zero padding and uses the same float32 tolerance as the widening
   test. All 107 observation, units, network, perception, turn, model and
   PPO training tests passed.

4. Complete. The default coded pilots pass 382 tests across baseline
   shields, strategies, specials, units, ship actions and perception.
   Against one incoming Kzer-Za blast the Utwig finishes with 20 crew
   and 6 battery, and the Earthling retains 18 battery. Boarded marines
   and immune pulses no longer trigger a wasted laser volley.

5. Complete. Charged Melnorme shots are judged once on release. Battle
   checks for a quiet clock inside the actual pilot prefix. Deployment,
   deployment_pilot, battle_ai and pilot_network passed (83 tests), including
   live clock increments with saved schema 11, 12 and 13 models.

6. Complete. Playable checks, champion state and release metadata share
   an evaluation fingerprint. A source stamp in the existing pilot manifest
   links a bundled trainer to its matching checkout. PPO league, PPO
   training and release selection passed (96 tests). The manifest path
   was exercised with temporary pilot files in source tests only.

7. Complete. The ship picker ignores manual input on computer players,
   including during the random-choice delay. It uses the confirmed roster
   directly and displays a warning on save failure. Menu keys, state,
   focus, fleet picker, match UI and battle names passed (172 tests).

8. Complete. On 2026-12-12 all 1,733 tests passed under
   `.venv\Scripts\python.exe -B -m unittest discover -s tests` with dummy
   SDL video and audio. No user pilots were retrained or replaced. No
   packaging or packaged smoke tests were run.

## Additional verification

A read-only check compared turn readiness with the next tick and the
first available turn in 14,000 states, including cooldown changes, empty
and full buckets, fractional credits and timers. All predictions agreed
and no projection changed the ship. Off-slot projectile probes covered
the nearest eight slots being full, a faster ninth or tenth shot, expiry,
receding motion and an incoming shot across the arena boundary.

### Paired pilot results

These results compare the coded controller at `7e64a7c4` (before step 4)
with `36d0c163` in the same current simulator. Only player 1's coded
controller and its strategy, engine, observation view and threat logic
varied. The opponent used the current controller throughout. The setup
used `arena.apply_arena_settings` defaults, seeds 0 through 19, all four
strong/weak combinations, rebirth and `deployment.measure(full=False)`.
There were 80 paired deployments per matchup, or 1,280 fights total.

The scores are equal-cell means of harm dealt per deployment. The
interval is the paired 95% interval for the change from
`deployment.compare`. The last column gives the 90th percentile of the
longest quiet spell in frames, before and after.

| Coded pilot | Opponent | Before | After | Change, 95% interval | Quiet frames |
|---|---|---:|---:|---:|---:|
| Utwig | Kzer-Za | 1.3472 | 1.4086 | −0.0272 to +0.1501 | 404 → 404 |
| Earthling | Kzer-Za | 0.6580 | 0.7207 | −0.0719 to +0.1972 | 251 → 225 |
| Earthling | Mycon | 0.2785 | 0.2918 | −0.0095 to +0.0361 | 590 → 572 |
| Earthling | Orz | 0.4234 | 0.4470 | −0.0619 to +0.1091 | 303 → 285 |
| Arilou | Kzer-Za | 0.9635 | 0.9664 | −0.0027 to +0.0084 | 637 → 637 |
| Arilou | Orz | 0.0691 | 0.0845 | −0.0085 to +0.0393 | 273 → 273 |
| Spathi | Melnorme | 0.2847 | 0.2847 | 0 to 0 | 168 → 168 |
| Pkunk | Melnorme | 0.7942 | 0.7942 | 0 to 0 | 138 → 138 |

All eight verdicts were ties. Each interval includes zero. The choice
to keep the fixes rests on the reproducible control and scoring errors.
This sample covers the listed matchups only. It cannot establish a
roster-wide improvement.

### Deployed unit results, 2026-12-13

Implemented the three changes above, including the pilot rules in PPO D15.
All 1,887 source tests passed with dummy SDL video and audio using
`.venv\Scripts\python.exe -B -m unittest discover -s tests`.
No packaging or pilot retraining was performed.

Regression tests cover firing while moving, loss of readiness, cooldown,
recovery, pilot perception and defense, marine turning, lead, thrust and
boarding, and DOGI approach and contact. A separate check compared the
estimated return shot with stepping through 12,000 random straight routes
with stationary ships, varying initial cooldown and remaining life. All
agreed. The estimate uses the carrier center. Ship movement, an earlier
hull contact and planet detours can still change the actual window.

Compared the source at `43d89d90` with these changes using
`src.training.baseline.arena.run_match`, default coded pilots on both
sides, 720 frames with respawns, all 25 opponents and all four strong
and weak starting combinations. Seeds were 291–296 for Kzer-Za and
291–292 for the other two ships. These are paired fights. The last
column uses `arena.paired_difference` for the change in mean score.

| Ship | Pairs | Mean harm dealt, before → after | Mean harm taken, before → after | Score change and 95% interval |
|---|---:|---:|---:|---:|
| Kzer-Za | 600 | 1.4656 → 1.4635 | 0.7982 → 0.7721 | +0.021 [−0.058, +0.100] |
| Orz | 200 | 1.3291 → 1.3773 | 1.4385 → 1.3988 | +0.052 [−0.082, +0.187] |
| Chenjesu | 200 | 1.3323 → 1.4183 | 0.9831 → 1.0287 | +0.028 [−0.142, +0.199] |

Excluding mirror matches so only one side has fighters, the Kzer-Za
fired 4,526 fighter lasers over 576 fights, up from 3,907. Actual crew
damage rose from 2,144 to 2,397 (+11.8%). The paired mean gain per
fight was 0.439 [0.152, 0.726]. Of the 2,397 damage, 1,847 came from
station, 489 from maneuvering and 61 from return fire. Earlier shots can
replace later ones. None of the three ships showed a clear overall score
change in this sample.

A separate run of the same 600 Kzer-Za starts disabled return fire
and its pilot estimate while retaining the other changes. Enabling
return fire changed at least one of the recorded battle outcomes in
39 fights. Mean score changed by −0.004 [−0.024, +0.016]. In the 576
non-mirror fights, laser damage rose from 2,365 to 2,397. Most of the
measured increase came from allowing fire during maneuvering. Keep
return fire for UQM fidelity. Its separate effect on score is uncertain.

For eight headless marines tracking a target moving at 16 units per
tick, the median time for their updates together fell from 0.137 to
0.044 ms per tick in open pursuit, 0.276 to 0.107 ms at close range
and 0.291 to 0.188 ms with a planet in the path. Each median used seven
timing samples of ten 40-tick runs on this machine. These measurements
exclude other battle work and rendering.

The pilot pays a small extra cost to estimate eight fighter shots.
For a stationary target on the route home, eight return estimates took
about 9.8 µs together, up from 0.5 µs for the previous unconditional
answer. Eight attack estimates took about 27 µs, up from 25 µs.
