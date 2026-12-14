# Optional HD campaign and Original pilots

**Status — Standalone Original pilots implemented, 2026-12-14.** The campaign,
flagship and full comparison panel remain deferred. Track implementation
and verification in [Progress](#progress).

## Player experience

Start StarAI as usual. Choose **Campaign** to play the full story of
The Ur-Quan Masters (UQM) in HD, including the original dialogue, voice
performances, exploration, quests and endings. Keep the current menus,
settings and battle engine. Enter an encounter and return to the adventure
in the same application.

The player can command the fleet without flying every ship. For example,
choose an Earthling Cruiser to defend the starbase, let a User-Trained
pilot fly it against an Original Ilwrath, and take the helm personally if
the flagship enters battle. The player still controls navigation, diplomacy,
spending and the decision to retreat.

## Scope and authority

- Use UQM's campaign logic as the reference for story, events, economy and
  encounter consequences. Use StarAI's simulator for combat in every mode.
  Prefer a progressive native port. The internal division between translated
  code and reused campaign logic remains open.
- Keep Play Game, ordinary fleet training and existing saves usable without
  campaign content. Load HD resources on demand. Keep campaign data separate
  from saved battle fleets, pilot files and training schedules.
- The [PPO training spec](PPO_TRAINING_SPEC.md), [coded pilot spec](CODED_PILOTS_SPEC.md),
  [pilot effectiveness spec](PILOT_EFFECTIVENESS_SPEC.md) and
  [battle and training review](BATTLE_AND_TRAINING_REVIEW_SPEC.md) retain
  authority. Reconcile any changes to those requirements in the phase that
  implements them. PPO D2, D8 and D12 cover integration of Original.

## Proposed phases

Each of the first five phases has value in standalone battles or training.
The order is a suggestion. Once Original pilots and the flagship are playable,
the Sol sequence can proceed with Human and Original flagship control while
neural training is still experimental.

| Phase | Deliverable | Evidence for completion |
| --- | --- | --- |
| 1 | Original pilots for the 25 regular ships | Both sides can select and fly them under StarAI rules. |
| 2 | Original comparison panel | Repeatable comparisons against Coded and available trained pilots identify who actually flew. |
| 3 | Configurable flagship in standalone battles | Human and Original can fly legal early and late configurations. |
| 4 | Dedicated flagship training screen | A saved pilot can fly equipment combinations withheld from training. |
| 5 | Optional practice against the flagship | Regular pilots can face varied flagships and still play existing matchups. |
| 6 | HD campaign support | Load the chosen content, play a voiced conversation and resume a saved campaign. |
| 7 | Opening Sol sequence | Complete the starbase encounter and resume play with the correct consequences. |
| 8 | Full campaign | Verify story branches, timed events, losses and a complete run through the finale. |

## Original pilots

Translate UQM's tactical algorithms into Python. Start with the shared
threat assessment and steering in `uqm_src/sc2/src/uqm/cyborg.c` and the
individual tactics in the adjacent `ships/` directory. Preserve how each
pilot chooses to pursue, evade, fire and use special abilities. Use
**Original** to distinguish this adaptation from StarAI's **Coded** teachers.
Matching the original frame sequences or win rates is unnecessary.

- Run at 24 simulation frames per second. Use 64 hull headings, turn credits,
  current cooldowns, firing geometry, wrapped distances and collision rules.
  Retain the simulator's exceptions for individual abilities.
- Account for StarAI's Orz marine pursuit and boarding behaviour, shield
  protection against planetary impacts and incoming marines, and Arilou
  teleport destinations that avoid fatal placement inside the planet.
- Use UQM Awesome only. Original sees enemy objects immediately, independent
  of both the slider and training delays. Keep the usual computer controls and
  [warp-in timing](PILOT_EFFECTIVENESS_SPEC.md#warp-in-gate).
  An Original pilot cannot read a hidden arrival point or future
  campaign events. Use private seeded random draws for UQM decisions. No neural
  pilot needs to reproduce them. Keep the simulator and pilot schemas unchanged.
- Test representative decisions under the changed rules, both player slots
  and all 25 ships. Check that identical visible situations give equivalent
  decisions in live play and headless evaluation with the same random seed.

For the comparison panel, hold starts, opponent, delays and time limit fixed
when comparing controllers. Include strong and weak starts. Report results
by matchup, with harm dealt, crew losses, wins, early losses, stalls and
uncertainty. Identify missing pilots and fallbacks. Keep this diagnostic
separate from teacher selection, PPO rewards, promotion and release checks.

## Who flies

Extend the existing controller picker with Original for either side of Play
Game. Preserve existing fleet choices and the fallback order in PPO D12.
Original is an explicit choice and works without a neural inference runtime.
Show O on the selector and battle robot and remember the choice in saved
fleets. Keep existing standalone fleet selection rules.

Use Original as an additional opponent for main PPO training. After
playtesting, [PPO D8](PPO_TRAINING_SPEC.md) raises Original's share of
scripted opponents to 30% to give pilots more practice against its distinct
tactics. Coded gets the other 70%. When pool entries exist the expected
mix is 35% Coded, 15% Original and 50% neural. Record opponent scores
separately. Leave copying, exploiters, promotion, release and fixed checks
unchanged.

In **Campaign Settings**, choose independently who deploys a ship and who
flies it. Save the choices with the campaign. The following defaults are
proposed for a first playthrough.

| Setting | Choices | Proposed default |
| --- | --- | --- |
| Escort pilot | Human, Original, Coded, Default, User-Trained | Human |
| Flagship pilot | Human, Original, then Coded, Default and User-Trained as supported | Human |
| Enemy pilot | Original, Coded, Default, User-Trained | Original |
| Player ship selection | Manual or automatic | Manual |

Manual selection stays available with AI flight in the campaign. Keep the
existing standalone ship picker rules. Automatic selection must respect
scripted deployments and warn before risking the flagship when escorts
remain. Let the player order a retreat whenever the encounter permits one,
including during AI flight. Enemy composition, reinforcements and special
objectives come from the encounter even when the enemy controller changes.

Show the actual pilot on the battle HUD. Resolve missing regular pilots
per ship from User-Trained to Default to Coded. Explain unavailable choices.
If a flagship or special encounter lacks a compatible pilot, offer a
supported controller or manual flight before the player is put at risk.
Keep the saved preference for later encounters.

## Flagship and training

Use one equipment model for outfitting, battles and training. Derive flight,
crew capacity, firing arcs, battery costs, recharge, tracking and point
defence from installed equipment and placement. Track actual crew separately
from capacity. Use `ships/sis_ship/sis_ship.c` in the UQM source as the
reference for configuration and Original flagship tactics.

Offer **Fleet Pilots** and **Flagship Pilot** under Train AI where training
is available. Keep flagship progress, checkpoints and evaluation results
separate from the regular fleet schedule.

1. Select possible opponents and equipment ranges. Allow fixed values and
   ranges for thrusters, turning jets, crew pods, trackers, dynamos, Shiva
   furnaces and point defence. Allow weapon types and mounting positions
   to vary independently where legal.
2. Offer starting, early, mid-game, late, fully upgraded, mixed and custom
   presets. Allow a read-only copy of the current campaign flagship.
   Training consumes no campaign time, resources, crew or ships.
3. Sample legal builds within the selected constraints, respecting shared
   slots, equipment limits and crew capacity. Explain impossible combinations
   before starting. Record the seed and sampled equipment for reproduction.
4. Start with one pilot that observes its own configuration and capabilities.
   Include front, side and rear weapons, low power, partial crew and builds
   with little fighting ability. Move the same weapon from bow to stern and
   verify that the pilot sees the change in firing arc.
5. Evaluate on unseen builds and seeds against fixed opponents. Report
   survival, victories, crew retained, harm dealt and time without progress
   by equipment group. Report unarmed starts separately. Prioritize keeping
   the flagship alive and winning the encounter. A pilot that survives by
   avoiding every fight cannot qualify on survival alone. Decide reward
   weights and promotion thresholds from trials.

### Regular pilots facing the flagship

The current [training contract](../src/training/contracts.py) reserves 25
opponent identifiers at the start of the observation. Inserting a new type
there would shift later inputs for saved pilots. Version any extension,
preserve the existing input order and verify that old checkpoints produce
the same actions on unchanged regular battles. Give opponents only information
observable in combat. Test both the flagship pilot and its opponent on each
side of the arena.

Make flagship practice opt-in. Keep the ordinary 25-ship schedule, comparison
panels and release measurements reproducible. Evaluate transfer to the
flagship separately and check for regressions against regular ships.

## HD adventure

Identify the exact HD asset set available before choosing a loader. The
[HD MegaMod project](https://uqm-mods.sourceforge.net/Readme) documents
incompatibilities with the earlier HD mod. Record the chosen version,
resource mappings, attribution and redistribution terms alongside the
[project notices](../NOTICE.md). Check individual add-ons separately.
HD artwork does not imply adopting a mod's gameplay or story changes.

Cover the original conversations and response branches, synchronized
voices, subtitles, animated portraits, music and effects. Match the HD
presentation across the starmap, navigation, planets, lander, starbase,
shipyard and outfitting. Check for missing art, speech references and
timing data. Explain missing or incompatible content from Campaign and
leave the rest of StarAI available.

Support mouse and keyboard throughout. Click dialogue responses, fleet
slots, landing sites and destinations. Pan and zoom the starmap, inspect
stars on hover, move equipment between valid slots and scroll through
saves. Make travel costs visible before committing fuel. Verify hit areas
at supported display scales and preserve keyboard navigation.

### Campaign state and encounters

Keep one campaign clock and a persistent record of location, explored
systems, planetary resources, fuel, cargo, crew, equipment, escorts, alien
relations, quest flags and scheduled events. Cover HyperSpace, QuasiSpace,
system exploration, landers, trade, alliances, moving fleets and deadlines.
Version saves and verify that loading restores future events as well as
visible state.

The campaign supplies the participating ships, current crew, flagship
configuration, pilot preferences, reinforcement rules, objectives and
escape permissions. StarAI resolves combat. Apply the outcome once,
including destroyed ships, surviving crew, retreat fuel, salvage and quest
transitions. A cancelled encounter or reload must never duplicate a reward
or loss. Losing the flagship in ordinary combat ends the campaign.

Test finite and infinite enemy fleets, forced encounters, damaged opponents,
restricted escape and encounters with no salvage. UQM's `comm.c` skips the
Sa-Matra battle with Cyborg enabled. Keep the finale playable under AI
settings. Verify the shield generators and the flagship's final objective
separately. Offer manual control when a pilot cannot handle the objective.

### First playable sequence

1. Begin in Sol, approach Earth and speak to the starbase commander using
   the HD portraits, original voices and selectable responses.
2. Obtain and deliver radioactives, explore the Moon and report back.
   Check the commander's responses before and after each discovery.
3. Deploy the starting Cruiser against the weakened Original Ilwrath. Fly
   manually, then repeat with a trained pilot. Confirm that victory skips
   the usual salvage tally. In separate runs, lose the Cruiser and continue
   with the flagship, then verify the consequence of losing the flagship.
4. After victory, establish the starbase, recruit crew and change equipment.
   Save and reload before and after battle. Verify the roster, supplies,
   conversation state, clock and next available actions.

Before calling the campaign complete, compare representative quest branches,
timed events and failure conditions against the chosen UQM reference. Check
that a save just before a deadline produces the same event once after reload.
Play through the ending with manual flight and with AI delegation, recording
any required handover. Use source-level tests and playthroughs for routine
verification.

## Open choices

- Exact HD package, distribution method and compatibility with external UQM saves.
- Individual escort overrides, mid-battle takeover and accelerated AI combat.
- Optional mouse steering within the normal turn and thrust limits.
- Flagship teaching strategy, automated retreat and a dedicated finale pilot.

## Progress

2026-12-13 — Recorded the proposed scope and verification goals. All phases
remain deferred. No game, content, pilot or training changes were made.

### 2026-12-14. Shared tactics and first five ships

Started the standalone game integration under the name Original. The user
chose Awesome with immediate perception to preserve the UQM reactions.
The new controller draws from its own seeded stream and uses the existing
observation with a viewer-local delay override. Ported the priority of
concerns, pursuit, enticement, avoidance and firing checks. Swept circles
and current gun coordinates approximate UQM's speculative sprite collisions.
Earthling, Orz, Spathi, Utwig and Yehat flew 250 ticks each in source trials.
Original, perception, observation, warp and turn suites passed (69 tests).

### 2026-12-14. Full roster and arena

Ported the remaining 20 callbacks. The arena selects immediate perception
only for an Original controller. A generic method lookup also matched a
test double, so selection now checks the controller type explicitly.
All 423 targeted tests passed on rerun, including real held-shot releases,
transformations, unit and shield decisions, seeded arena play and warp-in.

A source sweep flew Original against Original in all 625 ordered pairings,
240 ticks each, seeds 93000–93624 in catalog order. Player one alternated
full and weak starts by opposing ship, player two started full. All fights
completed. Every pilot requested both abilities somewhere in this sweep.
These short checks exercise the code and do not rank pilot strength.

### 2026-12-14. Battle integration

Both fleet selectors and saved fleets support Original, including when
neural inference is unavailable. The picker explains Awesome's zero delay
and shows a violet availability dot. The battle HUD shows the O robot
until a failure hands control to Coded. Automatic ship selection keeps
the existing scripted matchup table. No Original ranking table was fitted.
Verified the rendered picker and legend, keyboard navigation, saved choices,
fallback and matched live/arena actions on both sides over 100 frames.
Battle, picker, configuration and Original suites passed (244 tests).

### 2026-12-14. Main PPO opponents

The league draws Coded, Original and existing neural pool entries. Each
Original opponent uses the match key and player number for its private
draws. A new life clears ship memory while continuing the random stream.
Original scores use `Ship:original` and the Coded keys are unchanged.
All 65 league tests passed, including sampling with and without pool
entries and identical training trajectories when only Original's delay
varies. Tested a temporary CPU learner with two real simulation workers,
25 temporary neural opponents and 300 short fights of 64 ticks. The draw
gave 114 Coded, 26 Original and 160 neural opponents. The policy updated
on 19,054 decisions. Learning gains remain unmeasured.
Full source suite passed (2,012 tests).

### 2026-12-14. Cooldown and movement verification

StarAI decrements action timers before trying the pilot's controls. Original
now treats one remaining tick as ready for this frame. Utwig's shield field
measures a paid cycle and keeps its separate check. Added regression tests
for an Earthling launch, a Syreen call and an Orz marine launch. Predicted
rotations matched the simulator for all 25 ships over six right turns and
six left turns each, including taps, held turns and changes of direction.

Flew each saved User-Trained pilot and each Coded pilot against Original
for one deployment capped at 240 frames. Used seeds 94000–94024, alternating
full and weak starts against the opponent three places ahead in catalog
order. All 50 completed with finite harm scores. Loaded the existing weights
read-only. These short deployments check compatibility only.

Repeated the 625 ordered Original matchups after the cooldown fix. All
completed and all 25 pilots requested both abilities. In 100 short rounds
through the battle AI manager, Original flew both sides against Coded
and User-Trained. The expected badges stayed in place for all 6,000
frames without fallback. Full source suite passed (2,014 tests).

### 2026-12-14. Scripted opponent mix

Increased Original's fraction of scripted training fights from 20% to
30% after playtesting. All 65 league tests passed, including seeded
draws with and without pool versions and the Coded fallback for
exploiters.

Two temporary CPU training batches each flew 300 Kohr-Ah fights of
32 ticks. Without a pool the learner met 202 Coded and 98 Original
opponents. With one temporary entry per ship it met 103 Coded, 45
Original and 152 neural opponents. Both policy updates completed.
This checks the training path only. The saved pilots and schedule were
untouched.
