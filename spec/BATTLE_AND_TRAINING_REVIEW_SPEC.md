# Battle and training review, 2026-12-12

The user approved implementing the findings of the December 12 review in
tested commits. This plan supplements the PPO and Harm specs. Record each
completed step and verification here. Leave packaging to its own schedule.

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
