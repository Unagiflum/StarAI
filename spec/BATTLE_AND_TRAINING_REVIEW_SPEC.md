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
