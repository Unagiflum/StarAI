# PPO Training Specification

## Status And Authority

The [training performance plan](TRAINING_PERFORMANCE_SPEC.md) governs
the environment upgrade and speed experiments. [D20](#d20-reproducible-training-performance)
defines the numerical exception to D17 and the evidence needed to adopt it.
No performance experiment has been adopted by writing this plan.

The [pilot effectiveness spec](PILOT_EFFECTIVENESS_SPEC.md) governs the
staged scoring and evaluation changes. See [progress](PILOT_EFFECTIVENESS_PROGRESS.md)
for the implemented stages and outstanding training trials.

The [warp-in gate](PILOT_EFFECTIVENESS_SPEC.md#warp-in-gate) requires
consistent arrival visibility and protection in Fight mode, training
and evaluations. It [passed on 2026-12-13](PILOT_EFFECTIVENESS_PROGRESS.md#warp-in-gate).
Keep results from the completed Umgah and Yehat
transfer experiment separate from runs under the new entry rules.

The December 12 follow-up in BATTLE_AND_TRAINING_REVIEW_SPEC.md tracks
corrections and the corresponding verification by step. The implementation
notes under each decision below describe the current behavior.

Decisions recorded 2026-12-04. The user asked on 2026-12-04 for the phases
to be implemented in order; the Phases table shows how far that has got.

This document is the source of truth for replacing the Monte Carlo value
network with PPO, and for the game settings that training depends on. Items
under "Decisions" are settled. Items under "Suggestions" are not, and must not
be built until the user accepts them.

Phase 6 removed the Monte Carlo trainer. The specs that describe it
(coordinated batch scheduling, multi-process and multi-training, event reward
update, opponent model cache, inference) are history: their code is gone,
except the event ledger, causal credit and harm measurement, which remain.

The prototype is `work/ppo/ppo_prototype.py`. Its runs are in
`work/measurements/ppo` (git-ignored).

## Terms

Stage 4 of [pilot effectiveness](PILOT_EFFECTIVENESS_SPEC.md) updates
D5–D7 and D10–D12. Use paired **harm dealt** per deployment for playable
selection and release margins. Show the trainee's mean and the coded
pilot's reference score together in the Damage chart.
Keep the newer pilot on a tie. Retain net exchange for the fleet picker,
the pool panel and exploiters. Own losses reduce future opportunities
and the full net penalty can favor an idle pilot over a productive one.
Keep the PPO reward and discount as experiment controls. Ordinary checks
use the PPO fight length and the independent final panel uses twice that
length. Require matching objective, game, horizon, harm version and starts
for comparisons.
These rules take precedence over the earlier net selection instructions.

- **Baseline:** a ship's scripted strategy (`src/training/baseline`).
- **Copy:** a network trained to choose the baseline's actions.
- **Pilot:** a copy improved with PPO.
- **Harm** measures output before permanent loss, capped at the selected
  fight length for routine checks and twice that for the final panel. See
  `src/training/baseline/deployment.py`.
- **Iteration:** one PPO round: 300 fights, then one update.

## Why PPO

The Monte Carlo networks play far worse than the baseline, and 420 batches of
training did not improve them. Against baseline opponents they deal 0.14 harm
per life on average, and the baseline with 30% random actions deals 0.49. No
ship's network caught up.

The Yehat prototype started slightly behind the baseline and passed it. These
are 200 deployments per row, against all 25 baselines, on seeds not used for
training:

| Yehat | Harm | Difference from baseline |
|---|---|---|
| Baseline | 2.15 | |
| Copy | 1.96 | -0.19 ± 0.18 |
| Pilot, iteration 170 | 2.95 | +0.80 ± 0.22 |

Final test, after 200 iterations, on 1,000 deployments never used before: the
pilot dealt 3.07 harm and the baseline 2.07 (+1.00 ± 0.10, or 49% more). It was
ahead against all 25 opponents, and clearly ahead (95% interval above zero)
against 21. Full results: `Yehat_a.final.txt` in the runs folder. The pilot is
`Yehat_a/policy_0200.npz`.

Only the Yehat has been trained with PPO. Copies of the Kzer-Za and Supox also came close to their
baselines.

## Decisions

### D1. Ships always have 64 directions

Remove the Ship Directions setting. 64 becomes the only value.

- The default is currently 16, so players who never changed it will notice
  finer aiming. Held turns are as fast as before. A tap turns 5.6° instead of
  22.5°.
- Ignore a saved `ship_directions` value when loading settings.
- Some weapons pick from the ship's directions (the Androsynth bubble, the
  Chenjesu DOGI's jitter, Slylandro bounces), so they aim in finer steps at
  64 than at 16. That was already so for players who chose 64; the Orz
  turret and Slylandro lightning keep 16 facings.
- Touches `src/const.py`, `src/configuration.py`, `src/Menus/game_settings.py`,
  model metadata and about 15 test files.

### D2. AI perception delay is a difficulty slider from 0 to 10 frames

- **Original exception, 2026-12-14.** The [Original controller](OPTIONAL_CAMPAIGN_SPEC.md#original-pilots)
  flies UQM Awesome at zero delay in battle and training. This keeps its
  immediate reactions independent of the slider and sampled delays. Keep
  normal warp-in visibility, other controllers' delays and all saved inputs.
- The slider currently goes to 24. Saved values above 10 become 10. The default
  stays 5.
- Training draws a delay from 0 to 10 for each fight.
- The pilot is told its delay through one new observation input, added at the
  end. Existing copies and pilots can gain that input with zero weights, so
  they keep their skill and continue training.
- Each ship can have its own delay (`perception_delay_frames`, read through
  `const.perception_delay_for`); without one it follows the slider. Arena
  fights set each side's (`ArenaMatch.ship_perception_delay` and
  `opponent_perception_delay`).
- The baseline's guess at shots it can't see yet reads its own delay from that
  input (`ObservationView.perception_delay`). Observations from before the
  input existed fall back to the slider's value.
- The input is observation schema 8 (622 inputs). Schema 9 (623 inputs)
  added the quiet clock after it (D11), and schema 10 (627 inputs) the planet
  inputs (D13). Schema 11 (627 inputs, 2026-12-09) put the ships in
  alphabetical order, Melnorme before Mmrnmrhm, which swapped two of the
  enemy ship type inputs; no pilot saved before it plays, and training state
  from before it (state version 1) is refused. Schema 12 (633 inputs,
  2026-12-11) appended each ship's confusion and rebirth chance (D14), and
  schema 13 (655 inputs, 2026-12-12) what shields stop and which marines and
  fighters are heading home (D15). Schema 14 adds readiness, protection
  and omitted threats (D16). Schema 15 adds visible progress (D19).
  A model saved under a schema that lacks
  only inputs appended since can still play, reading only its own schema's
  first inputs (627 for schema 11, 633 for schema 12, 655 for schema 13,
  680 for schema 14), and
  training state made for fewer inputs is widened when it is read
  (`trainer.widen_state_inputs`), so training carries on; state for more
  inputs than the game gives is refused. A pilot whose metadata records
  another ship order (`ship_type_catalog_order`) doesn't load.

With the delay changed for **both** ships, the Yehat pilot trained only at 5
frames still beat the baseline at every delay tested:

| Delay (frames) | Baseline harm | Pilot harm | Difference |
|---|---|---|---|
| 0 | 1.35 | 2.02 | +0.67 ± 0.19 |
| 5 | 2.15 | 2.95 | +0.80 ± 0.22 |
| 10 | 1.92 | 2.88 | +0.96 ± 0.21 |
| 20 | 1.89 | 2.79 | +0.90 ± 0.21 |

This doesn't show how much the slider changes difficulty for a human, whose
own view is never delayed (see S6).

### D3. The repeat-key delay is 0 for AI ships, in training and in battle

This replaces the earlier decision to train at 3. The player's setting (0 to 10)
stays, and no longer affects AI ships.

- At 3, a held turn moves one 5.6° step, waits 2 frames, then turns at full
  speed. At 0 it reaches full speed 2 frames sooner, and a 1-frame press still
  turns only 5.6°.
- Each ship can have its own delay (`input_repeat_delay_frames`, read through
  `const.input_repeat_delay_for`). Battles set computer-controlled ships to
  `const.AI_INPUT_REPEAT_DELAY_FRAMES` (0) when a round starts, and the arena
  sets every ship to it.

Checked on 2026-12-04 by flying the same deployments (200 per ship) with only the
tested ship's delay changed and its opponent at 3:

| | Harm at 3 | Harm at 0 | Change |
|---|---|---|---|
| All 25 baselines | 1.14 | 1.27 | +0.13 ± 0.03 |
| Yehat pilot (trained at 3) | 2.94 | 3.20 | +0.25 ± 0.19 |

12 baselines were clearly better at 0, and none were clearly worse. Full
results: `repeat_key_check.txt` in the runs folder.

### D4. The asteroid count stays as it is

The setting (1 to 20) is unchanged.

**Respawn fix, 2026-12-14.** The old visibility test accepted every
position when a single ship survived. Replacements now clear the full
sprite from the wrapped camera view for the whole tick, including the
wreck view and the zoom to the survivor. This applies to all ships,
independently of the display rate. During a hidden entry, retain the
number of replacements due and place them on reveal so their positions
cannot disclose the destination early. The training arena still places
its opening asteroids before either ship.

### D5. PPO replaces the Monte Carlo network

Remove the Monte Carlo training and every setting only it uses:

- starting epsilon, epsilon floor and epsilon decay
- starting baseline use, baseline floor and baseline decay
- action frame span and frame span multiplier
- replay size and gradient steps
- "Go to epsilon"
- the two old reward schemes and their sliders. PPO uses D10.

Settings that PPO has its own version of (learning rate, minibatch size,
network size, discount, match length) become fixed constants in the code,
starting from the prototype's values. Keep `harm.py`, the event ledger,
observations, the baseline and the arena, which PPO uses.

The prototype's values:

| Setting | Value |
|---|---|
| Policy and critic networks | 2 layers of 512 each |
| Fights per iteration | 300 (25 opponents × 4 starting conditions × 3 seeds) |
| Discount per frame, GAE λ | 0.998, 0.97 |
| Learning rate | 0.0002 policy, 0.0003 critic |
| Critic-only iterations at the start | 3 |
| Penalty for straying from the copy | 0.3 after warmup, halving every 15 iterations for main pilots and every 7 by default for exploiters (D7), off after six half-lives |

New copies entering PPO enforce left/right symmetry in the policy,
frozen copy and critic. See [D21](#enforced-symmetry-in-training-and-play)
for the decision, saved mode and treatment of existing pilots.

How the fights become training samples (decided 2026-12-05, after a review of
the first run):

- Copy and PPO sample [high-speed openings](PILOT_EFFECTIVENESS_SPEC.md#high-speed-openings)
  for practice on both sides of a fast encounter. Standard evaluation
  openings stay unchanged for comparison.
- A decision is recorded whenever the battle flies the pilot's ship. It is
  alive and neither entering nor awaiting rebirth. While an opponent
  enters or returns, the battle still takes the survivor's controls, so those
  decisions are recorded too. They used not to be: with strong ships against
  a Pkunk, 12% of a fight's frames (3–6 re-entries of 35 frames) went
  unrecorded and their harm was credited to the decision before.
- During entry only held human controls persist. The pilot makes no
  decision for an entering ship. Discard transient presses and releases
  so unrecorded entry actions cannot fire on the first active frame.
- A fight cut off at its length is not terminal: a real battle has no time
  limit, and the pilot can't see the fight's clock. Its last decision
  bootstraps from the critic's value of the observation after the last
  frame, so its reward counts and it is trained on.
- Fight Length (20–300 s in 5 s steps, default 50 s)
  sets the limit for PPO training, checks of the copy and later pilots,
  their paired coded opponents, pool panels and exploiter checks. This
  lets late damage learned in longer fights count toward selection.
  The independent final test allows twice that time, up to 600 s.
  On 2026-12-17 the upper limit rose from 200 s to allow longer trials
  for ships that often survive to the previous cutoff.
  Standalone evaluations use the pilot's saved fight length, defaulting
  to 50 s when absent. Copy data collection stays at 50 s. Since the pilot
  can't see the fight's clock, a pilot trained at one length flies or trains
  at another. An iteration is a set number of fights, so 200 s fights take
  about four times as long.
- Each fight draws its sampled actions from its own seed (its opponent, seed
  and starting condition). The 100 fights sharing a seed number used to share
  one sequence of draws.
- The copy's agreement with the baseline is logged on frames spread over
  every opponent, and on the next round's new fights, which the copy hasn't
  learned from, with the share on the frames where the baseline fires a
  weapon or its special. Agreement says how often the copy picks the
  baseline's action, not how well it fights: in the first run the Chenjesu
  copy agreed on 96.6% of frames and scored −0.39 ± 0.19 against its
  baseline. The copy's check is the measure that counts.

### D6. PPO pilots go in slot 1 as the default AI

(Slots are gone since 2026-12-06: a ship has one pilot of the user's and one
Default pilot. D12 replaces the slot and bundled-model rules below.)

Start with the trained Yehat. Each later ship follows when it is trained.

The Yehat pilot has been in the user's slot 1 since 2026-12-04, for play-testing.
`work/ppo/convert_pilot.py` (which no longer runs) wrote it as an
ordinary game model. The old network is in
`%LOCALAPPDATA%\StarAI\models_backup`.

- Slot 1 still holds a Monte Carlo network for the other 24 ships. Slots 2 to 4
  are empty.
- Pilots rescale their inputs (a mean and spread per input, clipped at ±10).
  The model file and loader need to support that.
- Battles picked a ship's bundled model first, then its slots in order, and
  flew the baseline if there was none. D12 replaces this.
- Move the 24 remaining old networks from slot 1 to a backup folder. Ships without a pilot
  yet then fly the baseline instead of a much weaker network.
- A model bundled in `src/Models` hid the user's model in the same slot and
  couldn't be trained. D12 has the user's own pilot win instead.
- To resume training, a ship also needs its critic and optimizer state. Keep
  that in a separate file from the model the game plays.
- **The user's pilot is the best checked pilot, not the newest** (decided
  2026-12-05). The first run wrote every iteration to the slot, so the game
  flew whatever came last: the Earthling's iteration 10 scored −0.18 ± 0.13
  against its baseline where its copy had scored −0.05 ± 0.12. Now the copy
  plays first. Each check (at the end of every turn, on the same 200 fights) keeps
  each fight's harm dealt, and a checked pilot replaces the playable one if it
  does at least as well on those fights, fight by fight; a tie plays the
  newer. The newest pilot lives in the training state. The pilot's metadata
  names the playable iteration (`training.playable`), and its progress is
  still the training's, which the schedule reads.
- Picking the best of many checks on the same fights flatters the winner, so
  the final-test seeds (2000–2009, 1,000 fights) judge the chosen pilot:
  `python -m src.training.ppo evaluate <Ship> --final` (with `--default`, the
  Default pilot). It checks any pilot the game can fly (installed by hand or
  in training); it used to refuse all but pilots with training state. Each final test is
  recorded in `final_tests.json` beside the user's models, and a ship's next
  one says how often it has met the final seeds: a pilot chosen after seeing
  them is no longer fairly tested by them.
- **A ship flies its best pilot even if the baseline is better** (decided
  2026-12-05, settling S5). In a battle, a player set to a trained AI gets
  the ship's best pilot, whatever its check says; the baseline flies only
  when the ship has no pilot, or when the player picks the baseline. The
  player chooses which, and the checks are there to choose the best pilot,
  not to overrule that choice.

### D7. The training screen trains one ship at a time, on a schedule

The user chooses which ships to train and in what order. Training goes in
runs: Start gives each ticked ship the run's iterations more, in turns of 10
iterations each (about 10 minutes on most ships), so all of them improve
together. A run can be paused to free the CPU, and resumes where it stopped.

- A turn is a number of iterations, not minutes (decided 2026-12-05). With
  10-minute turns, a slow ship fell behind: in the first full run some ships
  reached 15 iterations while the KzerZa had 5. Every ship needs the same
  iterations in the end, so minutes saved nothing. They only left the slow
  ships training alone at the end, against opponents that had stopped
  changing, and held back the exploiters, which wait for every ship (D8).
  A slow ship's turns now take longer instead.
- **Runs, without catch-up** (decided 2026-12-05). A run fixes each ticked
  ship's iterations when it starts; its target is that, rounded up to a
  multiple of the turn, plus Run Iterations rounded up to whole turns. A Yehat
  at 47 and a Vux at 200, with 10 per turn and a run of 300, train to 350 and
  500. The first round only brings ships to a multiple of the turn (the Yehat
  trains 3 iterations, the Vux waits); after it, every round gives each ship
  one turn in schedule order. So ships scheduled together advance at the same
  rate, have the same iterations left, and finish in the same round; one that
  was ahead stays ahead. A ship far behind is brought up to speed in a run of
  its own. (Before, the ship with the fewest iterations always went next, so a
  ship ticked later took every turn until it was level.)
- A turn cut short by a pause is saved in the schedule and finishes first when
  the run continues, panel (if due) included. A ship's first turn also makes its copy.
  The step the pause cut short (an iteration and its check, a panel, a copy,
  an exploiter's check) is flown again from the last save, on the same seeds;
  a panel flown again doesn't snapshot its pilot into the pool twice.
- Every turn ends with a check against the baseline (decided 2026-12-05; it
  was every 10 iterations, whatever the turn), so the screen and the playable
  pilot keep up with every turn, the alignment turn included. From
  2026-12-17 allow turns as short as one iteration so ships can rotate
  sooner when long fights and enforced symmetry make iterations slower.
  Short turns cost more checks. A cached check flies 200 deployments
  which can end early, so fight counts alone overstate its cost relative
  to an iteration's 300 training fights. The default remains 10.
- From 2026-12-14 source edits and rebuilds preserve the playable
  champion and its score. The previous rule also discarded good scores
  after unrelated UI changes. Ignore older game fingerprints, including
  missing ones. For paired comparisons, identify the fight panel by
  harm version, objective, ship, ordered opponents, cells, seeds, decision
  mode, delay and frame cap. Recheck a champion with outdated harm,
  a different panel or incomplete rows. Use the saved harm, seeds and
  row counts for earlier version 4 champions without panel details at
  their original 50 s limit. When Fight Length changes, keep the weights
  and recheck the incumbent before comparing. Keep the full history in
  the training state and show scores from comparable durations together.
  Keep the incumbent if a pair cannot be compared.
- The baseline's half of a check is kept (decided 2026-12-08). On the same
  seeds the baseline flies the same fights the same way, so its results are
  kept in `<models>/baseline_checks/<Ship>.json` under a fingerprint of the
  game. It covers the code and assets under `src`, the simulation runtime
  and numerical settings (D20) and, in the packaged game, the executable.
  A check then flies only the pilot's 200 fights. When
  the game changes, the fingerprint does and the baseline flies again. The
  playable pilot is chosen on the pilot's fights alone, so a stale file could
  only skew the reported difference and pace, never the choice.
- While a run is running or paused, lock the settings, ticks (including
  exploiters) and run order. Hide the per-ship Clear History and Delete
  Pilot buttons. Visible locked controls say so on hover. Confirming
  Clear Schedule ends the run, unticks every ship and sets the run's times to
  zero, but keeps every pilot and its iterations. Delete All also clears it.
- Only the run's length can change while it is under way (decided
  2026-12-09). Run Iterations then moves in whole turns, up freely, and down
  no further than the round after the one under way, so every ship's end
  stays ahead of it and none has flown what would have been its last turn.
  Targets, Remaining and the exploiter phases follow: phases past a shorter
  run's end fall away, and a longer run gains its phases as it reaches them.
  The change is made when the slider is let go (or, wheeled, once the wheel
  has been still for half a second), and logged. The screen and
  the training process each hold the schedule (a lock file beside it) while
  they read, change and save it, and a ship's turn decides whether it was
  the ship's last (for its panel) as the run stands when the turn ends.
- A run can be endless (decided 2026-12-09): the Run Iterations slider's top
  stop, one turn past 1,000, reads Endless. Its ships take turns until it is
  paused and cleared, and exploiter phases keep coming at the configured interval.
  No turn is a ship's last, so its panels come only every `panel_interval`;
  the iteration counts show what is done alone (70, not 70/...), and
  Remaining shows "-". Moving the slider down during the run gives it that
  end, no sooner than the round after the one under way, as when
  shortening a run; an end given past 1,000 is kept, and the slider's scale
  grows to it.
- When every ship reaches its target the run is finished, the log sums it up
  (each ship's iterations and time, the exploiters', the total), and the
  screen unlocks. Its times stay on screen until the next Start, which starts
  a new run; meanwhile the iteration counts and Remaining preview the next
  run as the ticks and sliders stand. A schedule saved before runs (version 1) keeps its
  ships and settings but starts no run.

- One ship already uses all 24 threads. Each iteration takes about 50 s: 48 s
  of fights on the CPU and 2 s of learning on the GPU. Several ships at once
  would share the CPU and finish no sooner.
- Pausing takes about a second (decided 2026-12-06; it used to finish the
  iteration and its check, up to two minutes; until 2026-12-08 it finished
  the fights under way, about 4-8 s). The step under way is dropped unsaved
  (`trainer.Paused`), so its fights' results would be thrown away: the
  workers give them up instead. `trainer.FightPool` gives each worker one
  fight at a time, so none waits queued where it can't be cancelled, and
  asks every 0.1 s whether to pause; then it sets the workers' abandon
  event, and `arena.run_match` gives up its fight within 16 frames (about
  60 ms; `arena.FightAbandoned`). Measured on 24 workers: 0.13 s from the
  pause to the fights given up, 0.6 s for the workers to close, 0.3 s for
  the training process to end. A pause during learning waits for the
  update to finish. The dropped step's time isn't counted in the run's times,
  which are of work kept: each turn counts its time up to its last save, and
  the log says how much was dropped. A pause costs at most the step under way
  (about a minute, two with a check), or a first turn's copy (about ten
  minutes), which is never saved part-way. Training runs in its own process
  (`src/training/ppo/service.py`); the screen is `src/Menus/train_pilots.py`,
  under "Train AI" in the main menu.
- The game's training session (`src/training/ppo/session.py`) keeps
  training running in the background so the player can try its pilots.
  Back leaves the screen immediately without a temporary notice.
  Returning shows the current progress.
  - As of 2026-12-16, show a light-blue “Training:” label followed by
    the active ship's sprite in the upper right on every screen except
    cinematics. This includes Train AI, Melee, battle and Campaign.
    The sprite replaces the ship name and the generic exploiter label. Use the
    battle fleet art at 30 px at 1536×960 and 20 px at 800×500.
    Use the name if the art is unavailable.
    Center the visible lettering and hull on the same horizontal line.
    Measure both at half opacity to ignore transparent padding and
    faint edge pixels. Keep the background transparent.
    On 2026-12-16 the player chose a 25% larger sprite and option C
    to make dark ships visible on black while keeping light hulls distinct.
    The ship has a 1 px black inner outline and a 1 px pale blue outer
    outline (#D0ECFF). The lettering keeps its 2 px black outline.
    Render the lettering, original fleet art and rounded outlines at 4×
    resolution, then downsample them together.
  - Keep “Training Starting...”, “Pausing Training...” and the error
    status “Training Stopped” in the same corner. Opening Train AI
    clears the error. Hide the indicator after a normal stop.
    Train AI processes the session messages for the table. Other
    screens poll through `src/UI/training_cue.py`. Cinematics poll
    the session without displaying the indicator.
  - A battle loads its pilots as it begins, and keeps them to its end: the
    game flies the best checked pilot, which a save may change for the next
    battle. Saves replace files whole, and a replacement is tried again for
    up to a second while the game holds the file open, as Windows requires.
    While training runs the game flies its pilots on one thread.
  - Quitting while training runs (the main menu's Quit, F10 in an outer
    menu or closing the window) asks first, then shows "Pausing Training..."
    until it has stopped. The 2026-12-15 change to F10 reuses that prompt.
    An exit hook pauses it on any other way out, a crash say:
    otherwise the game would wait, unseen, for the rest of the run.
  - Fights always have the default 5 asteroids, whatever the player chooses;
    pilots train over the perception delay's range and with the AI's key
    repeat of 0, and ships always have 64 directions. A pilot's metadata
    records those conditions (`training_game_settings`), so the player's
    Game Settings need no lock while training runs.
- The schedule and each ship's progress survive closing the game. The
  schedule is `pilot_training.json` in the user's data.
- **Incremental training saves (implemented 2026-12-17).** Rewriting all
  previous fight results at every update made writes per turn grow with
  the length of a run. Keep the full training state beside the pilot, split
  as follows so that long runs have bounded checkpoint sizes.
  - `<Ship>-01.ppo.pth` commits each completed iteration. It holds the
    learner, optimizer states, champion with paired scores, current opponent
    scores, timing, progress, and references to the copy and history.
    Skip the extra end-of-turn save and panel staging when neither a panel
    nor a snapshot is due and the iteration has already been saved.
  - `<Ship>-01.copy.npz` holds the immutable baseline copy used to reconstruct
    the frozen teacher. A running exploiter keeps its own copy beside its
    short-lived checkpoint in the pool folder.
  - `<Ship>-01.history.db` stores the main pilot's iteration statistics,
    complete evaluations, panels, retired pool scores and compact chart
    points in SQLite. Commit new rows before replacing the checkpoint.
    Only the database identity and row counts referenced by the checkpoint
    are committed training progress. Replace any uncommitted tail on retry.
    A missing or mismatched history or copy must stop resume.
  - Publish the playable pair after the checkpoint. Replace and back up
    weights only when they change. Keep `completed_batches` matched between
    weights and metadata for existing games. Use `progress.training_iteration`
    for live progress, falling back to `completed_batches` for older saves.
    Repair interrupted publication before advancing the schedule.
  - Accept version 4 training saves with their existing resume checks.
    On the first save keep a byte-for-byte `.ppo.v4.pth` backup, migrate and
    verify its records and write storage version 5. The learner and schedule
    remain version 4. Playable pairs still work without the training files.
    Delete Pilot removes the new files and migration backup as well.
- A ship's first turn moves whatever the user's pilot file holds (an old
  network, or a pilot installed by hand) to `models_backup`, then makes a
  fresh copy of its baseline; Default pilots play no part in training (D12).
  The Yehat prototype is retrained this way, with the new reward (D10),
  rather than continued.
- **Training backends** (updated 2026-12-25). Show the actual simulation backend
  and learner device above the table. Distinguish C++ availability from
  measured use across completed fight batches since Start. Show the
  native percentage for mixed work and a visible warning when the
  accelerator is unavailable. Log the version and fallback cause so a
  performance regression is diagnosable without inspecting processes.
  Right-align the white "Simulation:" and "Learning:" labels so the
  colons line up and start both values at the same position. Use bright
  green for fully native C++ and CUDA, white for C++ ready and CPU,
  yellow for mixed or entirely Python fights with C++ available, and
  red for Python fallback. Keep the whole simulation line hoverable.
- The table spans the screen (decided 2026-12-05). Its columns: Ship, State,
  Run Iterations, Ship Iterations, Damage | vs. Coded, Net vs. Pool, Pace,
  Time and Remaining. The headings are bright yellow on a dark band.
  Keep tooltips brief. Explain units, paired values, timing and restrictions
  where relevant. Buttons and highlights already signal clickability.
  - **Training tooltips (implemented 2026-12-19).** Explain what a score
    or setting means and omit obvious control instructions. Give Damage
    and vs. Coded separate explanations so players can distinguish how
    the game selects the User-Trained pilot from how the latest version
    compares with the coded pilot. Explain the shared opponents and random
    seeds. Use the same reward and pacing explanations for fleet and ship
    settings. Explain exploiter timing, critic warmup and penalty decay
    on their respective sliders.
  - Display units (2026-12-16). To make a full kill easy to interpret,
    show damage equal to harm divided by 1.5. Tell players in the relevant
    tooltips that 1.00 damage equals a kill of a fully healthy 30-point ship.
    Convert before rounding, including historical scores, comparisons,
    margins, chart references, exploiter results, Quiet Cost and new log
    entries. Keep rewards, saved measurements, slider settings, selection
    and the harm version unchanged.
  - Colours (decided 2026-12-06): ticked rows are white; unticked rows are
    grey except for clickable results, which keep their colours. The row training now (a
    ship's, or the exploiters') is white like the others, with a border in
    the headings' yellow inside its band (decided 2026-12-07: light blue text
    stood out too little against white).
  - From 2026-12-13 the two ship scores and their chart dots use the
    central value alone so that colour consistently shows magnitude and
    direction. Shade from white at zero towards green for positive values
    and red for negative ones on a square-root curve. Longer fights put
    several ships above the old colour ceiling. From 2026-12-17 scale
    Damage, vs. Coded and Net vs. Pool independently to the largest
    absolute displayed value in each column, including unticked ships.
    Each chart uses its own full series of central values, independent
    of zoom. Scale the exploiter against each ship's latest exploiter
    result. Use one maximum for both signs and keep displayed zeros
    neutral. Keep the exploiter's confidence rule, the red pace warning
    and plain tooltips.
  - **State** (updated 2026-12-25). Show waiting, paused, done, or the active phase.
    Copying counts rounds of four. Simulating, Checking and Panel count
    fights. Learning counts completed minibatches across all epochs,
    including critic-only batches. Reset the State bar at each transition.
    Learning can now take as long as simulation, so a full fight bar
    should no longer stay on screen during the update.
    While a pause is pending, leave the active phase and counts in their
    usual format for both main and exploiter rows. The disabled "Pausing..."
    button signals the request without changing the text width in State.
  - **Run Iterations** (updated 2026-12-25). Count from each ship's actual
    start so the opening partial turn advances the count and the total
    alongside Time. The denominator is the ship's target minus its start.
    For a ship starting at 47 with 10 per turn and 100 on the slider,
    show 0/103 at 47, 3/103 at 50 and 103/103 at 150. The slider still
    sets the whole turns after alignment. Endless runs include the opening
    iterations in the completed count. Ships outside the run leave the
    column empty. Sum the ships' and exploiters' counts in the total.
  - **Ship Iterations**: done of the ship's target in the run, such as 50/350;
    before a run, what Start would set. A ship with a pilot but not ticked
    shows its iterations alone. Counts have no thousands commas. Align
    each side to the right, including totals, and trim unused leading
    positions across the column. Allow five digits on each side at the
    normal size. Leave a space on either side of the slash when it fits.
  - An iteration counts in both columns, and in the totals, as soon as its
    update is made (decided 2026-12-11), rather than when it is saved: a
    turn's last iteration is saved only after its check, which showed it one
    short for the whole check. A pause during the check drops that iteration,
    and the counts fall back to the saved one when training stops.
  - **Damage | vs. Coded** shows the latest checked pilot's mean damage dealt per
    deployment and its signed difference from the coded pilot on the same
    starts, for example `0.95 | -0.56`. This makes the comparison visible
    without a separate column. Align each number independently around a
    neutral separator and shade each by its own value. Line up the separator
    with the heading's vertical bar. Omit a missing comparison and keep
    the mean in place. Selection still uses the mean. Hover for the latest,
    selected and coded scores. The single Damage chart highlights
    the selected iteration and shows 95% margins on the mean. Draw the
    latest coded mean as an orange dashed line behind the trajectory,
    bars and points. Label its value with a matching dash in the legend.
    Keep the paired gain and margin for release
    checks and diagnostics. Store absolute means and margins in
    compact history from the existing fights, including saved earlier checks
    where available. Omit unavailable margins.
  - **Net vs. Pool** shows mean net damage against the newer half of the
    recent pool versions (D8), without a margin or selection marker.
    Click any score to see its history. Use two decimals throughout.
  - **Pace**: the pilot's P90 with the baseline's in brackets (D11). Hovering
    over it lists the opponents the pilot is quiet against longest, and those
    where it goes over the limit in more fights than the baseline.
  - **Time** and **Remaining**: time spent on the ship in this run (its copy,
    iterations, checks and panels), and an estimate of the time left.
    Both read HHHH:MM:SS, hours past a day included, right-aligned.
    The ship training now counts up every second from the start of its turn,
    copying included, and its time left counts down, but never below what is
    left after the phase under way. Ships not in the run show no time. The
    ships of a run show 00:00:00 until their first turn. The run's times are
    kept in the schedule.
  - **Phase estimates** (implemented 2026-12-24). To adapt to changes in training speed,
    use rolling averages for simulation, learning, checking, panels and
    copying. Count only the phases still due, including partial turns,
    first and final panels and pending checks. Keep main and exploiter
    measurements separate. Keep the last 12 durations per role and phase
    in the schedule. Average samples with the same fight length across
    ships. Include setup in the first phase and saves in the preceding
    phase. Until measurements are available, use existing
    pilot and run averages or the initial defaults. Keep older schedules
    and checkpoints usable. Pausing still discards unsaved work.
    Verification covered the learning bar, rolling times, schedule
    changes and final checks and panels. In an isolated CPU trial with
    synthetic fights, measured phases summed to each main and exploiter
    turn's elapsed time. The focused source suite passed 285 tests and
    skipped six requiring the optional accelerator. CUDA completion was
    tested with simulated events.
- The exploiters have a row of their own, always last and on their own
  band, with their own tick box (which replaced a Train Exploiters
  checkbox). The "Exploiter" name is a button, separate from the tick box.
  Its text is coloured like a ship's row.
  - **Name buttons (implemented 2026-12-18).** Align the Exploiter label
    and button with the ship names, leaving the run number space blank.
    When a row is unchecked or a schedule is running or paused, draw the
    ship and Exploiter buttons with a thin rounded outline and no fill.
    This keeps the row band visible and anchors the override triangles.
  - From 2026-12-18, open a dialog with four integer sliders. First phase
    and phase interval each count 1–1,000 main iterations per ship
    (defaults 20 and 110). Each exploiter trains 4–30 iterations (default
    14). Its baseline penalty half-life is 1–100 iterations (default 7).
    Warn about the first three warmup iterations only in the iterations
    slider tooltip. Restore Defaults changes the draft. OK saves it in
    the schedule, Cancel discards it. Keep the settings on Clear Schedule.
    Older schedules use the defaults. During a running or paused run,
    keep the dialog viewable with editing locked.
  - Preview the phase positions, iteration counts per ship and the
    exploiter shares of all run iterations and estimated time as the
    sliders move. Count main iterations as in Run Iterations, showing a
    range when opening partial turns give ships different totals. For time
    use the run's elapsed time plus the Remaining estimates, including
    copies. For Endless, show long-run shares using the average interval
    and the same iteration rates, ignoring the initial wait and copies.
    With no ships selected, show the per-ship preview without a time
    estimate. With exploiters off, both shares are zero.

  Its Run Iterations count the run's exploiter iterations, every phase's, such
  as 18/56 (2 phases of 2 ships' 14). An exploiter skipped for want of a
  copy counts as done. Its Ship Iterations stay empty (decided 2026-12-09:
  they were shown there until then): each exploiter starts afresh from its
  ship's pilot, so they are the run's alone, with no count since training
  began to add to. While one trains, State names its ship and the
  iteration under way, such as "Vux 5/14 Learning". Show Simulating and
  Learning with the same progress bar units as main pilots, then Checking.
  Otherwise State reads "Waiting (n)", n the ships' training
  iterations, all told, before the next exploiter phase begins; "Done" once a
  run has none left; "Paused" in a paused phase. In place of the ships' checks, on a
  darker band across both scores and Pace, with a tooltip of its
  own saying what they mean there, it shows the newest finished exploiter's
  check (D8) as one line (decided 2026-12-07), such as "ZoqFotPik: +0.06
  ±0.14, best vs Earthling +1.42": the ship whose exploiter it was; its net
  damage minus its baseline's with a 95% margin, that figure alone green when
  it found a weakness (red when worse); and the pilot it gained most
  against, with the gain. Its Time is all the
  exploiters' time in the run, and its Remaining the run's exploiter phases
  left, including one final check per remaining exploiter.
- A totals row under them adds up the run's iterations (ships' and
  exploiters'), the ships' iterations all told, the ships' times and the
  exploiters', and the time left.
- **Log footer (implemented 2026-12-18).** To give the controls more room,
  attach the training log directly below Total as a dark footer one row
  high, with square top corners and rounded bottom corners. Show the latest
  line (from the log file when the screen opens) in the table's monospaced
  typeface two sizes smaller, cut with "..." to fit. Clicking opens the log.
  Hovering shows the path and any line that was cut short.
- **Clear History (implemented 2026-12-17).** When no run is running or
  paused, a small muted red X drawn with two thin strokes follows the Ship Iterations count on a
  trained ship with history to clear. It brightens on hover. Confirm once
  to reset that ship's count, charts, scores, pace, time estimates and
  time in the last run. Keep its ticks, settings and run order. The Damage
  chart starts with the selected champion's score at zero, including its
  margin when available. Keep that point after a new champion wins, subject
  to the usual scoring and duration filters. Leave the table scores and
  pace blank until new results arrive.
  - When any ship has history to clear, draw a matching X beside the
    Ship Iterations heading. **Clear All Histories** asks once and applies
    the same reset to every eligible ship, including unchecked ships.
    Each ship keeps its own champion's score at iteration zero.
  - Use the reset count for targets, turn alignment, panels and log messages.
    Clearing at 143 with 10 per turn gives a first turn from 0 to 10,
    with no seven-iteration alignment turn. Other ships keep their counts.
  - Store the reset point in pilot metadata and filter compact history
    when reading the charts. Keep the playable pilot, learner, optimizer, full training
    records, opponent pool and exploiters intact. Lifetime iterations still
    identify training seeds and snapshots so a new chart can start without
    repeating earlier training.
- A heavy red X on a dark red button at the right of a ship with training
  of its own asks to delete it when no run is under way. Confirming deletes
  the user's pilot, metadata, previous
  save and training state, and the ship's opponent-pool folder (its
  snapshots, exploiter and exploiter checks). User-Trained falls back to the
  Default pilot, if the ship has one, and the ship's next training starts
  from a new copy of its baseline. Delete All (typing "Yes" to confirm)
  does it for every ship, removes the whole pool and clears the schedule.
  The confirmation field shows a blinking caret as soon as it opens.
  Pilots installed by hand, without training state, stay.
- **Sorting the training table (implemented 2026-12-17).** Keep the run
  order separate from the listing so players can compare ships during
  training without changing any turns. Always number ticked ships by run
  order, right-aligned from " 1." to "25.". Unticked ships leave that space
  blank so names line up.
  - Without a running or paused run, open alphabetically, keeping saved
    ticks in place among the other ships. Ticking or unticking never moves
    a row. The heading checkbox selects all ships or none, excluding the
    exploiter. Drag by the handle left of the tick box or sort by a heading.
    Start takes the ticked ships from top to bottom and shows schedule order.
  - During a run, including a pause, only the listing can be sorted. On
    entry show scheduled ships in run order followed by unticked ships
    alphabetically. Resume keeps the current view. On completion
    restore run order so a temporary sort cannot set the next run's order.
    Clear Schedule returns to alphabetical order.
  - During a running or paused schedule, replace the heading checkbox
    with a button that restores the listing to schedule order. Align its
    left edge with the checkboxes and keep a four-pixel gap before Ship.
    Centre a 14-pixel clock with hands at 10:10 and a shorter downward
    arrow together. Anti-alias both. When all rows already match, including
    the alphabetical unticked rows, keep a subtle highlighted border and
    dim the icon. Disable hover feedback, clicks and click sounds until
    the order changes so the button only offers an action when needed.
  - Give Ship, Damage, vs. Coded, Net vs. Pool, Pace, Time and Remaining
    distinct dark bordered heading buttons with yellow text. Sort the
    two halves of Damage | vs. Coded independently. Use the pilot's P90
    for Pace. Sort ticked ships first, then unticked ships, each group
    alphabetically or lowest first. Reverse when already ascending. Keep
    ties at displayed precision stable and blanks last within each group
    in either direction. Exploiter and Total stay below the ships.
    From 2026-12-19, sort `-0.00` before `+0.00` in ascending order and
    reverse them in descending order because their displayed signs differ.
    Use the same distinction for direction arrows. Equal displayed values
    with the same sign stay tied, and both zeros keep their neutral colour.
  - Show an up or down triangle for the current ascending or descending
    order, both when neither direction is clear. Centre the triangle
    within its allotted width and draw it at 8× resolution for smooth
    edges. Mirror the reduced image vertically so both directions have
    equal weight. Cache the single and paired sizes. Keep one clear pixel
    between paired triangles. Determine direction across
    the whole list while ticks are mixed, and within each group once sorted.
    Updated values can change the triangles without moving rows. Keep
    the Ship tooltip brief and explain the run numbers there.
- The rows' bands touch, with no gaps, and text is centred on them by its
  capitals: the font's line leaves room below for descenders, so centring
  the line put the letters high.
- **Column separators (implemented 2026-12-25).** To help follow values
  down the table, centre a 1 px muted blue-grey line (RGB 57, 69, 91)
  in each gap between columns from the headings through Total. Keep the
  checkbox, turn number and ship name together. Leave the combined
  Exploiter results across both scores and Pace undivided. Draw the
  active row's yellow border over the separators.
- The table, headings included, is in the bundled bold monospaced font
  (DejaVu Sans Mono Bold), so numbers keep their places as they change: the
  game's proportional font kerns digit pairs, and a right-aligned clock
  shifted every second. Its size is the largest whose capitals are no taller
  than the screen's other text and whose columns fit each column's widest
  expected entry (such as "99.9s (99.9)"), the exploiters' check getting the
  three columns it spans. Give both score buttons equal widths and centre
  their headings. From 2026-12-25, use spare width first to fit the full
  exploiter ship name in State, then spread the rest between columns.
  At 1536 × 960, allow 27 characters ("Androsynth 29/30 Simulating")
  with 18 px gaps. To keep the table font on narrower layouts or with
  longer counts, shorten only the ship name, ending it with a period.
  Keep at least three identifying letters before reducing the text size.
  Right-aligned text is placed by its glyphs' advances,
  using the same font size and alignment of decimal places across each
  numeric column. On overflow, tighten count spacing first, then shrink
  the affected column's entries together to preserve alignment.
- The controls occupy two rows below the log with the same outside edges
  as the table and a shared centre gap. At 1536 × 960, start the table
  78 px from the top to balance the space around the title. Leave 12 px
  below the footer, 8 px between the two 42 px control rows and 24 px
  below the controls. Keep the title and training indicator in place.
  The top row pairs Damage Taken
  and Cost Exponent (D10) on the left with Pace Limit (5–30 s, Off box
  in its corner) and Quiet Cost (0–0.67 damage per 10 s, D11) on the right.
  Below, place Fight Length (20–300 s, D5), Iterations per Turn (1–50)
  and Run Iterations (each ship's iterations in a run, up to 1,000, or
  Endless at its top) on the left. On the right place Clear Schedule,
  Delete All, Start and Back. Back is blue because training continues
  after leaving the screen. Clear Schedule, whose words are
  long, is wider than the other buttons. Keep the run button the same size
  throughout. Show green Start when a ship is ticked, disabled Start when
  none are ticked, yellow Pause with dark text while running, disabled
  Pausing... during the pause request and green Resume while paused.
- **Per-ship pacing (implemented 2026-12-17).** A fast ship can prolong a
  fight by staying out of reach. A slower ship may spend as long trying to
  catch its opponent. Keep the strip's pacing controls as fleet defaults so
  either ship can be tuned independently without changing the others.
  Each ship name opens a dialog with **Override Default Pacing Settings**,
  the same Pace Limit, Off and Quiet Cost controls, and OK and Cancel.
  With the box unchecked the controls show the current defaults and are
  disabled. OK saves the ship's rule or removes it when unchecked. Cancel
  and Escape discard edits. The pacing override marker is a solid green
  triangle flush with the ship button's top and right edges. Follow the
  button's rounded corner so no strip of button colour shows around it.
  Show it even for Off and overrides equal to the fleet defaults. Hovering
  shows the effective rule even while a running or paused schedule locks
  edits. Keep overrides by ship name across sorting, unchecking and Clear
  Schedule. Existing schedules inherit their saved defaults.
- **Damage rewards (2026-12-18).** The same dialog has a separate
  **Override Default Damage Rewards** checkbox for both Damage Taken
  (0.00–2.00×) and Cost Exponent (0.00–1.00). Both sliders move in
  hundredths. Use the same inheritance, persistence, locking and editing
  rules as pacing. Mirror the green marker in blue at bottom right for
  this group. Show both effective groups on hover.
- **Quiet Cost precision (implemented 2026-12-17).** On both sliders,
  advance one displayed hundredth of damage per wheel notch and snap
  dragging to the same 68 positions, from 0.00 through 0.67. The previous
  0.05 harm step skipped displayed values. Keep the exact training costs
  for the default, maximum and existing saved settings (D11).
- The training log is a file, `pilot_training.log` beside the schedule. The
  screen shows its latest line above the controls; clicking that line opens
  the file. (The log box showed only the last few lines, so it went.)
- This replaces Start All and the coordinated scheduler, which exist to batch
  many ships on the GPU.

Time: about 10 minutes to make a copy and 3 hours for 200 iterations, so about
3 days for all 25 ships on this PC, and about 3¾ with the exploiter phases
(D8) of a 200-iteration run. That needs the GPU build
(`buildgpu.cmd`, `StarAI_Train`): the CPU build (`StarAI_CPUAI`) learns on the
CPU, and in the first packaged run its copy took 14 minutes and each iteration
spent about 60 s learning on top of 50 s of fights, so about 6–7 days. The
fight workers don't use the GPU: the pilot network is a few percent of a
fight's time, and the rest is the game itself.

### D8. Pilots train against a pool of opponents, not only baselines

Pilots that only fight scripts learn to beat those scripts and miss what they
never meet. In play-testing, the Yehat chased a Thraddash into its trail: the
Thraddash baseline only lures slow-turning ships, so the Yehat never met that
trap in training. Training against pilots alone carries the opposite risk:
pilots settling on a few strategies, or going in circles (the Yehat stops
chasing, so the Thraddash stops luring, so the Yehat chases again). These
rules address both:

1. **A pool, not the latest version.** Each ship's opponents are drawn from a
   pool that keeps the baseline and that ship's saved pilot versions. A pilot
   that forgets an old counter then loses to the old opponent that exploits it.
   Cap the pool to keep it affordable: the baseline plus each ship's last 4–5
   versions to start with.
2. **Hard opponents more often.** Draw opponents in proportion to how badly the
   pilot does against them, so training time goes to its weaknesses.
3. **Exploiters.** Short-lived pilots trained only to beat a ship's current
   pilot. Each starts from the copy of the baseline, not from the pilot, so it
   can find a different approach. Finished exploiters join the pool.
4. **Scripted opponents always in the mix.** Half the fights meet a
   scripted pilot and half meet the pool when versions exist. Original
   adds an independent set of tactics to the Coded baseline.
5. **A fixed panel to measure progress.** Every few turns, fly the pilot
   against every pool member and keep the results (the check that ends every
   turn already meets every baseline). A pilot
   that beats recent opponents but loses to older ones is going in circles.
   Real progress is a gain across the whole panel. The training screen shows
   this.

How these are built (`src/training/ppo/league.py`):

- The pool keeps each ship's last 5 saved pilots in
  `<models>/pilot_pool/<Ship>/`. A main pilot is saved into it at the end of a
  turn, if at least 10 iterations have passed since its last snapshot.
- It also keeps 2 older main snapshots per ship (decided 2026-12-05). At one
  snapshot per turn, the newest 5 cover only a ship's last 50–60 iterations, so
  by the end of a run nothing would remind the other pilots of what it did
  earlier. A main snapshot leaving the newest 5 is kept if it is at least 50
  iterations past the last one kept; beyond 2, the oldest kept goes. At
  iteration 200 a ship's pool holds about iterations 50, 100 and 150–200. Kept
  versions are training opponents like any other. Exploiters aren't kept.
- **Revised 2026-12-14 after playtesting.** Original was weaker than
  Coded but used different tactics. To practice against those tactics
  more often, main training now draws 70% Coded and 30% Original among
  scripted opponents. When the opponent ship has pool versions, the
  overall mix is 35% Coded, 15% Original and 50% neural. Otherwise all
  fights use the scripted split. Keep separate scores by ship and
  controller. Coded remains the only copy teacher and scripted reference
  for promotion and release. Keep fixed panels and exploiter selection
  unchanged.
  A quarter of pool picks are uniform and the rest
  are weighted by a softmax of minus the pilot's recent net harm against each
  version (temperature 0.5, an exponential average with weight 0.2 per fight).
- An exploiter trains for the configured length (14 iterations by default)
  from the main pilot's copy, against the
  newest snapshot of every other ship's main pilot (or the baseline where
  there is none), then joins its ship's pool.
  From 2026-12-17, use shorter, more frequent phases to introduce new
  opponents more often at a similar total iteration cost. Keep three
  iterations of critic warmup. Halve the exploiter's penalty for straying
  from the copy after each configured half-life following warmup
  (7 iterations by default). Main pilots keep their 15-iteration
  half-life. Resume saved exploiters at their existing iteration with
  the schedule's settings. At or above the target, proceed directly to the final check.
- Exploiters train between rounds. Start after the first round that reaches
  the first threshold, then at the configured intervals measured from
  that threshold (by default 20, 130, 240, ...). Round each threshold up
  to a complete turn. For intervals shorter than a turn, run one phase
  per round starting at the first threshold.
  Skip a phase that would follow the last round because
  the main pilots would never meet those exploiters. In each phase every
  ticked ship's exploiter trains its full length in schedule order. One cut short by a
  pause continues first, and one unfinished when a run is cleared continues in
  the next run's first phase. With defaults, two iterations per turn and 750 per ship,
  seven phases use 98 exploiter iterations per ship, down from 100 in five
  phases. The first phase uses the latest available snapshots, which for
  fresh ships on two-iteration turns are from iteration 12.
  - Before, after every 5 ship turns one ship (in rotation) trained its
    exploiter for a turn of 10, so an exploiter took 3 exploiter turns to
    finish. An exploiter only joins the pool once finished, so its first two
    turns hunted pilots that kept changing and helped nobody until the third.
    Whole exploiters in a phase hunt the pilots as they stand.
- An exploiter flies fights of its own. From phase 6 the next pool
  insertion number assigns a block of a thousand seeds starting at
  1,000,000. The default 14 iterations use the first 140 positions and
  the maximum 30 use all 300 reserved positions. An endless
  main run reaching iteration 90,000 still skips the original 300 positions
  in every block to preserve its seed sequence and avoid earlier exploiter
  fights. The run start, phase, ship and block identify the learner
  even if paused before its first save. A saved exploiter keeps that
  identity when a later run continues it. Sequence numbers also give
  pool versions their score keys and panel order, so the clock cannot
  change the opponents or merge two same-second saves.
- The default wait of 20 iterations gives every scheduled main pilot time to
  enter the pool before the first exploiter trains. This leaves most of
  the run for the main pilots to answer what the exploiters find.
- A finished exploiter is checked before it joins the pool: it and its ship's
  baseline fly the same fights (the panel's seeds) against every ship's newest
  main pilot. The log gives the difference in net harm (an edge, no clear edge
  or worse than the baseline) and the opponents it gained most against; each
  check is kept in `exploiter_checks.json` in the ship's pool folder. An
  exploiter no better than the baseline found no weakness the baseline doesn't
  already reach. If that is the usual outcome, the next step is to train each
  exploiter until it shows an edge or reaches a cap, as AlphaStar did, instead
  of a fixed number of iterations.
- The panel flies 8 fights per pairing (2 seeds × 4 starting conditions), not
  20–40: with up to 150 pairings (25 baselines and 125 pool versions) that is
  already about 1,200 fights, roughly 3 minutes. 20–40 would take longer than
  a turn of 10 iterations itself. Single pairings are noisy at 8 fights; the
  averages the screen and log show (all baselines, the older half and the newer
  half of the newest pool versions) pool hundreds of fights each.
- The kept older versions join the panel in every third of a ship's panels
  (the first included), which keeps the others to about 3 minutes. Their
  average is logged on its own line ("vs kept older versions"), so the halves
  of the newest versions compare like with like from turn to turn.
- The panel is cut to scale (decided 2026-12-08). Flown after every turn, a
  1,200-fight panel was more than a quarter of a 10-iteration turn (3,000
  training fights), and it decides nothing: it only feeds the screen's Net vs. Pool
  column and the log. Now:
  - It meets only pool versions. The baselines are left to the check that
    ends every turn.
  - It flies on the turn that reaches a multiple of 30 iterations
    (`PANEL_EVERY`), rounded up to whole turns so it lands on the multiples:
    30 for turns of 5, 10 or 15, 35 for turns of 7, 40 for turns of 20 (every
    turn ends on a multiple of the turn). A ship's first turn and its last
    turn of a run always fly one, so Net vs. Pool has a value from the start and
    a run ends with a fresh reading. Otherwise the log says when the next is
    due, and the screen keeps the latest. Net vs. Pool's tooltip gives the
    interval. A ship resumed at an odd count (37, from an earlier run's
    last turn) flies its next on the turn that passes the next multiple.
  - The interval replaced a budget (decided 2026-12-08, the same day): a
    panel once training had flown 8 times its fights since the last. The
    panel grows with the pool, so its interval wandered from every turn to
    27 or 38 iterations, rounded up to turns, and the screen couldn't say
    when. At a full pool (25 ships' 5 versions, 8 fights each, about 1,000
    fights; 1,400 with the kept versions) a panel every 30 iterations costs
    an eighth to a sixth of the 9,000 training fights between them, about
    what the budget did; less early on.

### D9. The user plays against the Yehat before the other 24 ships train

Harm against scripts doesn't show whether a pilot is fun or hard for a person to
beat.

### D10. Damage rewards and quiet cost

Ships can benefit from different incentives to trade damage or preserve
their crew. For main and exploiter PPO updates, scale each side's harm
by `(cost / maximum catalog cost) ** Cost Exponent` in place of the usual
square root, using the damaged ship's cost. Subtract Damage Taken times
own harm from enemy harm, then subtract the unchanged quiet cost. Include
kills, own deaths and signed reversals. Default to 1.00× and 0.50 for
existing and new schedules. Log the effective pair for each turn.
Keep ordinary harm for opponent selection, checks, promotion, reported net
damage and charts so pilots remain comparable across training settings.

The prototype rewarded only harm dealt, so harm taken cost the pilot nothing
directly. In play-testing, the Yehat let Vux limpets stick to it and lost:
limpets cost it only a little later harm in the same fight, while their real
cost (staying slow for the rest of the battle, and dying sooner) went unseen.

- Harm taken is measured the same way as harm dealt (`harm.py`), including
  limpets, which count because they're permanent.
- Net exchange gives the pilot a reason to stay healthy for its next fight.
  Unattributed losses and own gains can make the two scores asymmetric.
- The prototype's Yehat was trained without this. Its later training uses the
  new reward.
- Harm 4 reverses enemy crew credit as the corresponding crew recover.
  Own harm still follows the crew level. Limpet damage prepays part of
  the hull kill on either side. This keeps repaired damage and previously
  paid disabilities from inflating the final score.
- A Utwig that can never raise its shield again (no battery left) is
  disarmed: half its kill, from any cause, on either side (harm spec D18).
  Since then a playable pilot scored under the older harm is checked again
  at its ship's next check before a new pilot is compared with it.
- Staying quiet costs a little (D11). The cost applies only during training.
  Checks retain both dealt and net harm without it.

### D11. Pilots must keep pressing their opponent

Under D10 a pilot that loses its trades can score better by running than by
fighting: running scores about 0, fighting below 0. In a real battle running
only postpones the loss, since nothing times out. In training it pays, because
a default fight stops after 50 s and harm far ahead counts little (γ 0.998: harm 20 s
away counts 38%, 50 s away 9%). It would show where a ship can outrun an
opponent it can't beat, such as a Skiff or Arilou against a Kohr-Ah.
Hit-and-run that keeps dealing harm is good play; running without engaging
isn't.

Decided 2026-12-05 (first "measure it first", then, the same day, build the
rule into training rather than rely on checks):

- **Pressure** is what the baselines are measured by (`deployment.py`): a hit,
  a hit a shield took, a shot on its way, closing in to ram, Mycon
  regeneration, or a crew pickup from Syreen pods. Since 2026-12-08: only
  the ship's own pickups count, any crew it takes from the opponent counts
  even when harm doesn't credit it again, an opponent Utwig's falling
  battery counts, and marines or fighters launched at a cloaked Ilwrath
  don't (harm spec D17).
- **Every ship has a 15 s default pressure warning.**
  Coded confirmation stays at 100 s. PPO checks follow D5.
  The separate 30 s progress warning is diagnostic.
  Its regeneration counts as pressure, so it needs no longer window.
- **The quiet cost.** Each frame a pilot spends in play without pressure
  past its limit costs it `PaceRule.cost_per_frame` of reward
  (`src/training/ppo/rollout.py`). The schedule stores the limit (5–30 s),
  cost (0–1.00 harm per 10 s) and whether the rule is on. The defaults
  remain 15 s and 0.25 harm per 10 s (displayed as 0.17 damage).
  Both the main pilot and its exploiter use the ship's override when
  present and the fleet rule otherwise. Use that rule for their
  training and pace reports. Standalone checks read the saved training rule
  and fall back to the original defaults if absent. Keep each past check's
  recorded limit. The clock input keeps its 15 s unit under any rule,
  so a pilot trained under one
  rule can fly, or train on, under another. The clock input reaches its cap
  at 30 s, so a pilot sees every limit coming; past it the cost per frame is
  flat. The pace limit doesn't scale with Fight Length: a quiet spell is as
  long in any fight. The baselines' screens keep
  their fixed 15 s (`deployment.PACE_LIMIT`). The clock pauses while either side is out of
  play, and a new ship starts afresh. The cost is 0.025 harm per second,
  sized so the baselines would pay little (`work/ppo/quiet_cost.py`, 2,500
  baseline training fights, every pairing and cell). The baselines go over
  15 s in 18% of training fights (Vux 45%, Ilwrath 39%, Arilou 36%; Orz 2%),
  1.85 s past it per fight on average, so they would pay 0.046 harm a fight
  (Vux, the most, 0.11). Quiet from 15 s to the end of a 50 s fight costs
  0.875, about a lost trade. Watching pressure added nothing measurable to
  a fight's time (1.51 s per fight without, 1.45 s with).
- **The quiet clock is an input** (observation schema 9), so the pilot can
  see the cost coming: seconds since its last pressure, over 15, up to 2.
  `deployment.PressureWatch` keeps it on the ship, in training fights, checks
  and panels for every side a pilot flies, and in battles. In a battle, a ship
  flown by a pilot gets the training's event ledger and a watch
  (`battle_ai.PilotPressure`); the watch drops the events it has read. Every
  playable schema includes this clock, including legacy pilots with an input
  wrapper. As of the December 12 coded pilot review, coded tactics that
  use the clock also get a watch in battle and on either side of an arena
  fight. The teacher and its copy must see the same timing signal (see
  CODED_PILOTS_SPEC.md). No model input or reward changes.
- **The checks stay.** Every check against the baseline (after the copy and
  every 10 iterations) compares pace: each fight's longest spell without
  pressure, against the limit the pilot trains under. With the rule off the
  P90s are still shown, but nothing counts as over.
  - The training screen's **Pace** column shows the pilot's 90th percentile
    and the baseline's, in brackets, from the same fights. It is red when the
    pilot is over the limit and quieter than the baseline. Hovering lists the
    opponents it is quiet against longest, and those where it goes over the
    limit in more fights than the baseline.
  - P90 can miss running from only a few opponents (2 of 25 is 8% of fights),
    so the log also gives the share of fights over the limit, pilot against
    baseline, and names the opponents where the pilot goes over it in more of
    their 8 fights than the baseline does.
  - Each iteration's log line gives the quiet cost paid per fight, and each
    panel's line the P90 across all its fights.

### D12. Default pilots ship with the game; the player picks who flies

Decided 2026-12-06.

- **A ship has at most two pilots**: the **Default** pilot released with the
  game, and the player's **User-Trained** pilot. Slots 2 to 4 are gone; the
  file names keep `-01` (`<Ship>-01.pth` and `.json`). The Monte Carlo value
  network code is gone too: a file that isn't a pilot doesn't load.
- **Each player picks who flies** on the fleet screen. The choices are
  Default, User-Trained, Coded (the baseline), Original and Human. Original
  was added 2026-12-14 for independent play against UQM Awesome. It is
  always available alongside Coded, including without PyTorch. A pilot stop
  is offered if even one ship has such a pilot the game can fly; otherwise it
  is greyed out, keeping the layout. Ship by ship, User-Trained falls back to
  Default and then Coded, and Default to Coded. A saved choice
  (`"controller"` in `fleets.json`) is kept while greyed out; the knob shows
  the stop it falls back to. Older files' `"ai": true` read as User-Trained
  and `"baseline"` as Coded.
- **The battle badge says who is flying** with D, U, C, O or the human icon. A
  pilot that fails mid-battle hands over to the coded AI, which shows C; if
  that fails too the ship idles.
- **The ship picker marks pilots** with green dots for Default, amber for
  the player's, blue for Coded and violet for Original.
- **Default pilots live in `pilots/release`** beside `src` (git-ignored):
  source runs fly them, and the AI builds package them at the same place in
  the bundle (`const.DEFAULT_PILOTS_PATH`). The plain build has no PyTorch to
  fly them and packages none.
- **The AI builds choose the Default pilots** (decided 2026-12-09).
  Before PyInstaller, `build.ps1` runs `python -m src.training.release_pilots`
  for StarAI_CPUAI and StarAI_Train, which makes the folder afresh from this
  machine's User-Trained pilots. A ship's Default pilot is the pilot
  User-Trained flies (the one a check chose: `training.playable`) if that
  check clearly beat the baseline. The harm dealt difference less its
  measured half-width must be positive under the current harm and the
  game must be able to fly it. Accept qualifying results from source
  and either AI build, including older results with a different or
  absent fingerprint. No build or source identity is required. A
  recorded margin describes the fights that were flown. Changes to
  gameplay may affect future results without cancelling that margin.
  A ship that fails the release checks falls back
  to Coded for Default. Pilots aren't compared with each other or with earlier Default
  pilots, which may have trained under other conditions; every check is
  against the baseline under the same fixed settings. Every copy is read
  back, and the choice is made from it; a pair that changed while it was
  copied (training may be running) is copied again, up to 3 times, and then
  stops the build, leaving the folder as it was. `manifest.json` records each
  Default pilot's iteration, check and SHA-256, and why each other ship flies
  Coded. The packaged smoke test loads every Default pilot. (From earlier on
  2026-12-09 until this, releasing was a developer's command of its own.)
- **Default pilots play no part in training** (decided 2026-12-09). They are
  a finished version's pilots, for play. Every new pilot starts from a copy
  of its baseline, and the copy is the first champion (D6); a ship without a
  pilot of its own counts from 0 on the training screen. (Training used to
  start from a ship's Default pilot.)
- **Battle ship selection** (2026-12-12). Save absolute net harm against
  each coded ship in the playable pilot's metadata from its own current
  check. Use the strong starting ship against strong and weak opponents
  separately, since a new pick always enters fresh. This reuses existing
  fights and does not change training rewards, promotion or release criteria.

### D13. Pilots see the planet coming

Decided 2026-12-08.

Pilots hit the planet too readily. A hit costs a quarter of the crew aboard
(at least 1), so 0.125·s of harm at full crew and less after, and the planet's
slot showed no expected crew effect: the planet has no `current_damage`.
Seeing a hit coming meant combining distance, closing and lateral speed,
gravity and the hull's size, from situations that come up rarely.

- **Four inputs close the observation** (schema 10, 627 inputs;
  `observation.planet_inputs`), all 0 with no planet:
  - *impact urgency*: 0 when the ship's coasting path doesn't reach the
    planet within the horizon rule 0 looks ahead
    (`engine.planet_horizon_frames`, 1–4 s by ship), rising to 1 for a hit
    next frame. The path is rule 0's (`engine.simulate_planet_pass`): the
    pull, the speed caps and the hull's reach, with rule 0's 20-unit margin;
  - *pass closeness*: how near that path comes to the surface, 1 touching it
    and 0 at 300 units or more;
  - *well depth*: 0 outside the gravity well, 1 at the centre;
  - *hit crew effect*: the crew a hit would cost now, over 10 and negative,
    as object slots give theirs.
- The planet slot's own crew effect stays 0: pilots trained on it read it
  as 0, so filling it in would change what they see.
- **Training carries on.** Pilots and training state of schema 9 gain the
  inputs with zero weights (D2), so every pilot plays as before until it
  learns to use them.
- The baselines don't read the inputs: seeded arena fights are identical
  with and without them, and about 2.5% slower (measured on a busy machine).

### D14. Pilots see confusion and the Pkunk's heart

The secondary input is ineffective throughout confusion, including Supox
reverse thrust, Orz turret mode and maintaining a Utwig shield. A continuing
physical hold takes effect again when confusion ends.

Decided 2026-12-11.

A pilot sees one frame and remembers none, so it couldn't tell Melnorme
confusion from its own turning. A confused pilot didn't know that its turn
and Action 2 presses did nothing for up to 400 frames, and its critic
couldn't tell that being confused is a bad position. The coded Pkunk, which
works confusion out from its recent headings, deals more harm against the
Melnorme for it (2.61 a fight to 2.32). A player sees confusion over the
ship, and the Pkunk's chance of rebirth as the heart on its status panel;
the pilots saw neither.

- **Six inputs close the observation** (schema 12, 633 inputs;
  `observation.status_inputs`), three for the viewer's ship, then three for
  the enemy's, all 0 for an enemy that isn't alive:
  - *confusion time left*: the share of a Melnorme's full confusion still to
    run, 1 when a pulse lands and 0 when the ship isn't confused;
  - *confusion turn*: the way it forces the ship to turn, -1 left and 1
    right, 0 when the ship isn't confused;
  - *rebirth chance*: a Pkunk's chance of rebirth if it dies now, 0 for
    every other ship.
- They belong in the ship blocks, but inputs added anywhere but the end
  would shift every later input and unsettle every pilot.
- Like the rest of a ship's state they are seen at once, with no
  perception delay.
- **Training carries on.** Pilots and training state of schema 11 gain the
  inputs with zero weights (D2), so every pilot plays as before until it
  learns to use them, from fights against a Melnorme or a Pkunk.
- The baselines don't read the inputs: seeded arena fights are identical
  with and without them.
- Considered and left out:
  - the Shofixti's arming: computer-controlled Shofixti are always armed,
    so the input would never change in training, and a human's unarmed
    Shofixti would show pilots a value they had never seen;
  - the time left in a fight: a fight cut off at its length bootstraps from
    the critic (D5), so how long is left doesn't change what a state is
    worth;
  - what an object does on contact beyond crew and battery (confusion,
    limpets, boarding): each ship launches at most one such kind, so the
    enemy's ship type and the object's slot group already say which it is.

### D15. Shields and units heading home

Decided 2026-12-12. Revised 2026-12-13 for the
[deployed unit changes](BATTLE_AND_TRAINING_REVIEW_SPEC.md#deployed-units-2026-12-13).

The coded Utwig and Yehat raised their shields against anything about to
touch them. The shields stop only damage, so that wasted battery on Vux
limpets (`VuxA2.handle_ship_contact` attaches one to any ship, as UQM's
`limpet_collision` does), Melnorme confusion and Chenjesu Dogi, and on Orz
marines and Kzer-Za fighters that could no longer board or fire. A marine
heading home collides only with its own Orz. A fighter heading home
originally never fired. The observation showed them like any other. A pilot saw
one frame of each unit's motion, its own or the enemy's, and the coded Orz
guessed which of its marines were heading home from how they flew.

- **22 inputs close the observation** (schema 13, 655 inputs), after
  D14's six:
  - *shield-bypassing crew loss*: the crew the viewer has lost over its
    life to damage no shield stops (marines aboard), in fifties, so a crew
    drop the shield could have stopped can be told from one it couldn't;
  - for each of the 8 enemy objects outside weapon 1, *when it can next
    attack*: (frames + 1) / FPS until an Orz marine can board (0 frames
    while it launches or flies out), a Kzer-Za fighter can fire (including
    an off-station or return shot), or a Chmmr satellite's laser is ready.
    Zero for an object with no predicted attack, including a returning
    or boarded marine.
  - for each of those 8 and each of the viewer's own 5, *heading home*:
    1 for an Orz marine or Kzer-Za fighter flying back to its ship to be
    recovered (`can_recover_with_parent`).
- The unit inputs follow their object slots, nearest first, so a unit held
  back by the perception delay shows none.
- **Training carries on.** Pilots and training state of schemas 11 and 12
  gain the inputs with zero weights (D2).
- **The baselines read them**, so seeded arena fights change for these
  ships (not yet measured by the harm ranking):
  - the Utwig and Yehat shield only when the shield would stop something:
    a crew loss beyond the bypassing loss, a damaging shot or the
    Androsynth's blazer about to land, a marine able to board, a fighter or satellite able
    to fire within the shield horizon; never for limpets, confusion, Dogi,
    the Syreen's song or the Slylandro's harvest. With the battery to shield,
    the Utwig dodges only what its shield can't stop; both shield ships dodge
    confusion. The Yehat against the Chmmr shields in laser range only while
    the Chmmr can afford a shot;
  - the Orz reads which of its marines are heading home from the input
    (the HARM_REWARD_AND_CHMMR_BASELINE_SPEC's notes from play, item 7);
  - dodging, shields, recoil escape and the Shofixti's laser count
    distinguish a possible return shot from a harmless trip home.
    A returning fighter is no longer pursuing the viewer.
- Review follow-up (2026-12-12). The general dodge rule gives Melnorme
  confusion a positive weight on all ships, since it can remove steering
  for 400 frames. Both evasion and defensive actions exclude an Orz marine
  already aboard or heading home. The Utwig can keep a paid shield
  up at zero energy and absorb a hit before its next renewal. Earthling
  point defense checks laser eligibility, remaining pulses before impact
  or expiry, and whether a surviving hit still weakens the target. A
  returning enemy unit can still be worth destroying to deny recovery.
- The coded Kzer-Za still counts fighters heading home toward the eight it
  keeps out; whether to stop counting them, as the Orz does its marines, is
  for a screen to say.
- Return fire restores UQM's passing shots. Keep the recovery flag
  independent of the attack delay. Estimate a returning fighter's window
  along the route to its parent, bounded by cooldown and remaining life.
  Apply the same rule outside the nearest slots. D16's counts still
  describe flight modes. The schema, slot order and perception delay stay
  unchanged so existing pilots remain playable.

### D16. Readiness, protection and omitted threats (2026-12-12)

Two Chenjesu could show identical inputs even though only one could turn on
the next frame. Schema 14 appends 25 inputs (680 total) to address this and
other information unavailable to a pilot observing a single frame.

- Eleven per ship. Turn steps available after the next tick and stored
  credits are shares of capacity. The additional wait is in seconds.
  Credit and spend progress are in cooldowns. These describe the turn
  mechanism before command restrictions and physical collisions.
- The remaining six per ship give held Melnorme charge through maximum
  (zero if absent), pending Utwig battery in fifties, entry and teleport
  time left in seconds and active and returning marines or fighters in
  eighths. Boarded marines already have their own count.
- The last three describe the earliest attack outside the nearest enemy
  object slots, (frames + 1) / FPS and relative bearing sine and cosine.
  Zero means none predicted. Laser readiness uses the unit estimate.
  Contact uses circular bounds and coasting motion, so steering, gravity
  and subsequent course changes can change the outcome.
- Apply perception delay before inspecting objects for any of these inputs.
  Older models read exactly their original prefix. Training widens with
  zero weights as in D2.

### D17. Faster fights with the same training samples (2026-12-12)

S8 accepted after profiling. Over 250 logged iterations, flying the fights
took 94.4% of the combined fight and learner time. Keep the 300 fights,
their order, seeds, delay draws, opponent probabilities, reward, samples,
checks, pause behavior and learner settings unchanged.

- PPO workers keep one sprite per gameplay heading (64) and skip display
  interpolation for every matchup. Slylandro uses the same cached hull
  dimensions as the game. The game and the calling process keep their
  display settings.
- Workers reuse the compact assets across opponents and turns without
  regrouping fights. The catalog's ship and ability surfaces and masks
  took an estimated 346 MiB in this layout, down from 1,791 MiB at 120 Hz.
  The standard arena asset cache retains its six-type limit.
- Read each opponent's pool once per draw of the iteration's opponents.
  Honor empty pools and make the same random draws in match order.
- Encode occupied slots directly into the zeroed observation. Reuse the
  viewer's wrapped offsets for sorting and encoding. Keep world order
  for ties, including the earliest omitted attack.
- A coded opponent can leave a safe held path alone, or keep a continuing
  zero-cost dodge once it has checked the release margin. Collision queries
  skip empty phases and simplify small grid spans and candidate lists.
  Preserve wrap, ordering, repeated references and intangible contacts.

**Paired check against `2f2508ec` (2026-12-12).** Ran 24 workers with
saved pilots, the same opponent draws and seeds 101100–101102 over all
four starting conditions. Each batch mixed coded opponents and pool
pilots. Wall time for dispatching and returning the fights was

| Batch | Before | After | Time saved |
| --- | ---: | ---: | ---: |
| Yehat, 300 fights | 42.084 s | 37.016 s | 12.0% |
| Orz, 300 fights | 59.493 s | 50.896 s | 14.5% |
| Both | 101.577 s | 87.912 s | 13.5% |

The table shows one paired run per batch, excluding opponent selection,
learner updates and evaluation. A second run with the changes took
36.565 s for Yehat and 50.070 s for Orz, 86.635 s combined.

Also flew each of the 25 pilots against each of the 25 coded opponents
at seed 112345, rotating the starting condition across matchups. All
1,225 fights (1,464,617 samples) matched the original SHA-256 hashes of
observations, actions, rewards, episode ends, final observations and quiet
costs. The repeated batches also matched. All 1,758 source tests passed.

### D18. Compact Slylandro fights and shared combat geometry (2026-12-12)

With the same active battle state, random stream and controls, training
and regular play must agree on combat regardless of display rate, visual
effects or sound. Keep the arena's starting conditions, pilot sampling,
input delays and training rules for death and replacement, subject
to the [warp-in gate](PILOT_EFFECTIVENESS_SPEC.md#warp-in-gate) for
entry timing and visibility. Arena replacements use game entry velocities
and protection. Random velocity applies only to the opening pair.

- D17 originally kept full assets in Slylandro fights because dropping
  interpolation changed the logical hull on 30 of 32 phases. Cache the
  32 sizes from the original 120 Hz layout independently of display
  interpolation. Keep the 16 source masks and their own bounds for
  overlap checks. A blocked animation keeps its previous phase and size.
  This removes the worker exception and corrects the different hull
  sizes in games at lower display rates.
- On small frames, use bit sets for occupied rows and columns of the same
  swept collision grid. Preserve the order of contacts, movement after a
  response, and the existing exact tests. See `COLLISION_PERFORMANCE.md`.
- Pkunk voice selection uses a separate random stream. Choosing a clip
  used to change later combat draws in games with audio.

**Paired check against `148d0b32`.** Timed one run per version with 24
workers and saved pilots, mixing coded and saved opponents at seeds
131700–131702 across all four starting conditions. Times include dispatch
and return of the fights and exclude learner updates and evaluation.

| Batch | Before | After | Time saved |
| --- | ---: | ---: | ---: |
| Slylandro, 300 fights | 46.693 s | 36.594 s | 21.6% |
| Yehat, 300 fights | 36.637 s | 36.337 s | 0.8% |
| Orz, 300 fights | 47.764 s | 46.389 s | 2.9% |
| Combined | 131.094 s | 119.320 s | 9.0% |

Also repeated the 625 pilot versus coded opponent pairings at seed
112345. Across all 1,525 fights, the same fields hashed in D17 matched
for all 1,825,085 samples. Rechecked the 85 fights involving Pkunk
after separating its audio draws.

Compared the compact arena with the regular game simulation using full
assets, effects and recorded audio calls. At each of 24, 48, 72, 96 and
120 Hz, ran 25 scripted pairings covering every ship on both sides for
up to 120 frames or the first death. All 125 comparisons matched.
The source suite passed all 1,765 tests.

### D19. Visible progress history (2026-12-12)

Schema 15 appends two inputs (682 total) for the experiment in
[Pilot effectiveness](PILOT_EFFECTIVENESS_SPEC.md). Keep the first 680
inputs unchanged. Give the pilot elapsed active time since the last
visible advance, divided by 30 seconds and capped at one, and the
number of advancing frames in the last 15 active seconds, divided by
eight and capped at one. Count each decision frame once. No initial
bonus. Keep the clock through pauses and reset with a new viewer.

Only the observed prefix can establish an advance. Track new enemy
crew lows, new limpet highs, visible satellite losses and loss of the
Utwig shield once all pending charge is gone. Repeated damage after
repair cannot advance the same crew low. Changes of visible opponent
and gaps for entry or rebirth establish fresh reference levels. A visible
enemy followed by an empty enemy block and a new arrival indicates the
end of a life. Count that transition once on arrival, keeping the timer
paused in between. Cloaking and teleporting do not empty the block. Do not
inspect hidden events, attribution, future opponents or match duration.
The pilot can misattribute self-inflicted damage or a Pkunk rebirth
and miss an instant replacement by the same type. Evaluate these inputs against the scoring
clock before adopting a tactic. Retain existing fleet lookup keys for
pilots whose new inputs have zero weight.

### D20. Reproducible training performance

2026-12-14. Training will restart, so a new implementation may change
small decimal places, including through single precision. D17's identical
samples remain the control for exact optimizations. For an intentional
numerical change, compare the old and new arithmetic on identical inputs,
bound the error and check the resulting fights as specified in the
[performance plan](TRAINING_PERFORMANCE_SPEC.md#numerical-agreement).
Old trajectories, trained weights and continuation from old checkpoints
are not acceptance criteria for that change. Leave user files intact.

Require repeatable results within each adopted configuration, including
after worker rescheduling and resume. Keep D18 agreement between play and
training, the rules, information available to pilots, sampling, reward and
evaluation design. Record the effective simulation implementation and
numerical settings for controlled performance comparisons. See the
[phase record](TRAINING_PERFORMANCE_PROGRESS.md) for what has landed.

Phase 6 uses PPO state and schedule version 3. Copy initialization and
row selection, critic initialization and each update's permutation have
separate seeded streams (`ppo-v1`). Resume requires the same learner
device, Torch build, thread count and seed recipe, including GPU model
and cuBLAS workspace on CUDA. Older active schedules, learner states and
timestamp-based pools lack this replay information. Refuse them before
continuing training and leave the playable pilot loader unchanged.

Phase 11 supersedes version 3 with state and schedule version 4.
From 2026-12-14, keep version 4 compatible across edits and rebuilds.
Ignore old game identifiers on schedules, learners, metadata, pool
sequences and snapshots. Continue to validate file formats, learner
settings, seed data and opponent order before resuming. Keep historical
pilots playable.

For baseline caching and consistency within a live batch, the
simulation identity includes Python, NumPy, pygame-ce, SDL, the
worker math libraries and CPU features, thread settings, precision and
any external implementation actually loaded. Ignore Python bytecode
and Explorer's `desktop.ini` folder settings in file stamps and hashes.
Explorer metadata is absent from the bundles and does not affect a
fight. Other file changes still invalidate the identity. Each fight
worker must match its parent. A change during a batch invalidates it.
Torch and the learner device remain separate resume requirements because
fight workers use NumPy alone.

[Incremental native rollouts](PPO_NATIVE_ROLLOUT_SPEC.md) apply these
same requirements to optional C++ generation of eligible PPO fights.
The effective implementation and DLL identity are part of live consistency
checking. They do not change version 4 resume compatibility.

### D21. Reflection during copying, PPO and play

2026-12-17. After the [fleet audit](SHIP_MECHANICS_AND_DEFENSE_SPEC.md#reflection-audit),
teach both orientations of a decision. This updates D5 for all four
copy rounds, including student-flown stretches. Pair every sampled
decision with its reflection in the same optimizer update. This replaces
the independent 50% reflection draw to balance each batch exactly.
Draw 2,048 originals as before (or the available count for a smaller
dataset). Append their reflected observations and labels in the same
order on the learner device. Average cross-entropy over all 4,096
examples in a full batch. Take one optimizer and scheduler step.
Keep the existing initialization, row stream, epoch count, recorded
frames and battles. The `copy reflection` random stream is no longer
needed.

Reflect across the vertical world axis. Negate both ships' heading
sines, world x and local right velocities, bearing and turret sines,
confusion directions, every object's bearing sine, right and lateral
velocity, and the omitted attack bearing sine. Swap held left/right
and their countdowns on both ships. Preserve slot order and other
fields. Mirror the teacher label through the 24-action table, including
weapon combinations. Keep thrust and both weapons unchanged.

Pool the first and second moments of both orientations before clipping.
Signed fields have zero mean. Exchanged fields share mean and scale.
Generate reflections on demand for the sampled batch. Continue to
measure agreement and combat on the original examples and starts.
Keep observation schema 15, action schema 1 and training state v4.
Existing copies keep their own rescaling when resumed. Training a new
copy is the point at which augmentation starts.

#### Enforced symmetry in training and play

2026-12-17. Adopt the enforced policy and critic from the experiment
below for all new PPO pilots. This supersedes the earlier decisions
to leave enforcement off after the screens. The reason is consistent
steering in mirrored situations. The 100-iteration trial measured
44.8% more time per run and zero steering disagreement on the probe.

Keep all four paired supervised fits and intermediate student flights
as before. Enable enforcement on the final copy before its agreement
measurement, first playable check and promotion. Main pilots and
exploiters inherit the mode from their copy. Use the same mode for
sampling fights, greedy checks, pool opponents and actual play.

For a marked pilot, standardize and clip once. Run the network on
the row and its reflection together, restore left/right action order
on the second result and average the logits before sampling, argmax
or softmax. This also applies to old and new PPO probabilities,
entropy, KL stopping and the frozen teacher. Average the two scalar
critic values for warmup, advantages, end-of-fight bootstrap and
value loss. Backpropagate through both orientations. Keep one reward,
action and ratio per real decision, and leave the experimental soft
penalty at zero. The distribution respects reflection. Exact greedy
ties still use the usual action order, and sampled turns can differ.

Store `enforce_symmetry` in the pilot architecture, NumPy worker and
pool files, and the copy and champion arrays in v4 state. Rebuild the
reflection maps on the learner or game device. Distinguish matchup
keys for the same weights with different modes. A missing marker
preserves ordinary inference, earlier matchup keys and the earlier
training rule on resume. Existing pilots and checkpoints stay in place.

Verification used a temporary repository. Replaying iteration 41 from
the enforced Yehat trial on CUDA with the production workers and learner
reproduced the recorded statistics and weights exactly across 100 fights
and 46,416 decisions. The game-loaded iteration 100 network had exactly
reflected logits on 4,653 sampled rows. NumPy and CUDA agreed on every
greedy choice. The standard evaluator reproduced all 200 recorded
deployments after export and reload. All 2,420 source tests passed.
A further resume check reproduced the next update and both optimizers
exactly after a round trip through training state.

#### Paired batch check

2026-12-17. Compared random reflection at `cde6f27d` with paired batches
on the same first-round Coded observations for Yehat, VUX, Pkunk and
Chmmr. Used seed 0 across all 100 opponent and strength combinations
per ship, the usual first-round network and row seeds, 12 epochs and
the same unseen decisions as the earlier screen below. Warmed both
methods on CUDA and ran each twice per ship, reversing order on repeat.
All four random controls reproduced the earlier saved first-round
weights. Both methods reproduced their own weights on repeat.

| Across four ships | Random | Paired |
|---|---:|---:|
| Optimizer steps | 2,544 | 2,544 |
| Examples processed | 5,210,112 | 10,420,224 |
| Total fit time, mean of two runs | 21.89 s | 21.88 s |
| Peak allocated GPU memory | 63.1 MiB | 85.9 MiB |
| Mean agreement with Coded | 85.76% | 85.57% |
| Mean steering disagreement | 3.53% | 3.69% |
| Mean absolute right minus left rate | 0.19 pp | 0.21 pp |

Means weight the four ships equally over 44,298 unseen decisions.
The RTX 3090 timings exclude collection and vary with system load.
Pairing doubled examples per draw with similar fit time here. This
short check did not establish faster convergence or less steering
bias. It did not measure combat or change PPO. Local measurements
are in `work/measurements/ppo/reflection/paired`. The 157 targeted
source tests passed.

#### PPO reflection experiment

Keep the production soft penalty weight at zero. For the
offline trial, add a soft penalty on disagreement between the policy
on each training row and its reflection, after undoing the action
permutation. Use the average of the two KL divergences, with gradients
through both predictions. Add squared value disagreement to the critic
loss, including warmup. Weight each addition by 0.05. Require symmetric
rescaling to apply the signed permutation to clipped observations.
Keep the original samples for rewards, advantages, bootstrap, probability
ratios, KL stopping, teacher, entropy and all counters. No reflected
trajectory is assumed to have been sampled by the policy.

Use `work.ppo.reflection_trials` for a short learning screen on Yehat,
VUX, Pkunk and Chmmr. Compare unaugmented training, mirrored copying
alone, and the mirrored copy with the PPO penalty. Use one seed per
round and per iteration, all 25 opponents and all four strength cells.
Keep 50 s copy flights, round one on seed 0 and a second round on seed
10 with the usual 80% student share. These are a reduced sample of D5.
Use six 20 s PPO iterations (three critic-only), the first training seed
of each iteration and the ordinary empty-pool draw. Share battles only
while policies, opponents and starts match. This screen changes no
production fight counts, schedules or opponent draws.

Check copies and final policies at 50 s on the same 200 reserved starts
per ship as the [combat reference](SHIP_MECHANICS_AND_DEFENSE_SPEC.md#combat-reference-after-the-corrections).
Use paired harm dealt as the primary result. Check steering disagreement
and net right minus left frequency on both orientations of the same
unseen Coded frames (seed 78902, every fourth decision in 20 s fights).
Record timings by stage. There are only two training checkpoints for
comparison and one training seed stream per arm. This cannot establish
time to a fixed skill or final release strength.

#### Coded action check

On 2026-12-17, flew all 25 Coded pilots for one 50 s fight per strength
cell (seed 78903, standard starts and delay). For each hull in catalog
order the opponents were 1, 7, 13 and 19 slots ahead, wrapping in
`arena.CELLS` order. A second independent Coded controller received
the reflected observation history, with both controllers reset together.
Only the original commands flew the ship. After reversing the second
controller's action, 311 of 110,507 decisions (0.28%) differed, including
303 steering differences.

Arilou against Chenjesu accounted for 140 differences. At decision
index 361 the original dodge planner compared 219° and 309° while
the reflected planner compared 51° and 141°. Each option predicted
zero loss and 0.125 s turning. Both chose the first equal-cost option
and remembered it. Retain the existing teacher for the comparison.
Mirrored labels can teach a different valid tie choice from a fresh
teacher query. This check samples four opponents per ship.

#### Previous results with random reflection

2026-12-17. These results used the original 50% random reflection
before paired batches. The largest improvement in steering consistency
came from copying. All four copies also agreed more often with unseen
teacher actions. The penalty helped consistency a little further and
reduced the average absolute turn bias, but did not establish a combat
gain. Standard training retains the existing PPO objective.

Ran `.venv\Scripts\python.exe -B -u -m work.ppo.reflection_trials --workers 22`
with OpenBLAS, MKL and OpenMP set to one thread each. The implementation
is in `27a82341`, game prefix `19fc6dbffce3c396`, Torch 2.15.0+cu132,
RTX 3090, deterministic cuBLAS workspace `:4096:8`. The local records in
`work/measurements/ppo/reflection/trials` include the run settings, per-stage
times, pilot weights, update statistics and 4,000 deployment results.
The first four iterations shared identical flights between the two
mirrored branches while their policies matched. Subsequent flights
used each branch's own policy. No installed pilots changed.

Means weight each ship equally. Steering error is the share of paired
observations with different left, neutral or right decisions after
undoing reflection. Bias is the absolute difference between right and
left command rates over both orientations, computed per ship before
averaging. Agreement uses all 24 actions on the original 44,298 sampled
observations. Early loss counts permanent losses with zero output
within 15 active seconds.

| Stage | Harm dealt | Steering error | Bias | Agreement | Early loss |
|---|---:|---:|---:|---:|---:|
| Control copy | 1.101 | 18.46% | 0.53 pp | 78.40% | 24.25% |
| Mirrored copy | 1.161 | 7.53% | 0.22 pp | 82.51% | 20.75% |
| Control after PPO | 1.147 | 19.23% | 0.77 pp | 77.83% | 23.75% |
| Mirrored copy after PPO | 1.170 | 9.03% | 0.78 pp | 81.63% | 20.38% |
| Mirrored copy with PPO penalty | 1.166 | 8.19% | 0.27 pp | 82.29% | 18.88% |

| Ship | Control copy | Mirrored copy | Control PPO | Mirrored then PPO | With penalty |
|---|---:|---:|---:|---:|---:|
| Yehat | 1.522 | 1.572 | 1.618 | 1.613 | 1.643 |
| VUX | 0.156 | 0.163 | 0.138 | 0.200 | 0.177 |
| Pkunk | 0.756 | 0.917 | 0.776 | 0.867 | 0.861 |
| Chmmr | 1.968 | 1.994 | 2.056 | 2.001 | 1.985 |

Paired 95% intervals for harm dealt over 800 starts per comparison
use `arena.paired_difference`. Mirroring gained +0.061 [−0.004, +0.125]
at copy time and +0.023 [−0.035, +0.082] after PPO. The incremental
penalty effect was −0.004 [−0.067, +0.060]. These intervals describe
the selected pilots and starts. They do not measure variation from
independent training runs. In particular, the overall left/right
preference after PPO was about the same with mirrored copying alone.

The two copy fits averaged 14.85 s for control and 14.12 s with
mirroring. Six learner updates averaged 4.85 s, 4.70 s and 5.42 s
respectively. Including collection, mean times through the sixth
update were 148, 137 and 135 s per ship, charging shared flights
to each branch. System load varied during the screen, including
concurrent source tests. Do not infer a speedup from these times.
The final source suite passed 2,407 tests.

#### Enforced reflection screen

2026-12-17. Compare ordinary PPO and enforced reflection in
`work.ppo.enforced_reflection`. This offline screen leaves the training
screen, pilot files in play and PPO defaults unchanged. Start each
pair from the same first-round weights from the paired batch check
above and the same initial critic. Record the effect of switching on
reflection before the first update separately from subsequent learning.

In the experimental arm, evaluate each standardized row and its
reflection together. Undo the left/right action permutation on the
second set of logits and average the logits before sampling, greedy
selection or softmax. Apply this to rollout workers, both sides of the
PPO ratio, entropy, KL stopping, the frozen copy and evaluation. Average
the two critic predictions for advantages, bootstrap and the value
loss. Use the same symmetric normalization as the paired copy. Each
sample has one actual action, reward, advantage and ratio. A full PPO
minibatch of 8,192 decisions therefore evaluates 16,384 network inputs
in the enforced arm. Leave the earlier disagreement penalty off.
The saved experimental arrays are raw weights. The enforced arm needs
the matching inference code even after training.

Use Yehat, VUX, Pkunk and Chmmr. Fly each arm independently with
identical starts and opponent draws from the earlier empty-pool
protocol. Run ten iterations of 100 fights at 20 s per arm and ship,
including the usual three critic-only iterations. Alternate which arm
goes first. Check at 0, 5 and 10 completed iterations on the same 200
greedy deployments against Coded per ship, capped at 50 s. Reserve
seeds 78910 and 78911 across the 25 opponents and four strength cells.
Probe steering on seed 78912 using every fourth Coded decision as
above. Exact ties can still affect greedy action selection.

Measure paired harm dealt per deployment, the change from each arm's
own start and that change per minute of fight collection and updates.
Exclude checks, probes, model export and copy preparation from training
time. Keep the same single training seed stream per arm. Stop after the
iteration 10 checks.

#### Enforced reflection results

2026-12-17. The two arms finished within 0.001 harm dealt per
deployment. Enforced reflection removed the observed left/right
inconsistency at a cost of 37.6% more training time. This screen kept
ordinary PPO and paired copying as the defaults pending further tests.

Ran `.venv\Scripts\python.exe -B -u -m work.ppo.enforced_reflection --workers 22`
at `4070b5b6` with OpenBLAS, MKL and OpenMP limited to one thread each,
Torch 2.15.0+cu132 on the RTX 3090 and deterministic cuBLAS. The screen
took 11 min 41 s, including 8,000 training fights, 4,800 deployments and
400 Coded probe flights. The paired copy fits were already available.
The local records in
`work/measurements/ppo/reflection/enforced/fd6116bcf8564293` include
the settings, raw weights, per-iteration statistics and deployment
results. Verified identical starting weights per pair, unchanged
policies through the critic warmup, seven policy updates each and
identical deployment keys at all three checks. All 161 targeted source
tests passed.

Each entry is mean harm dealt per deployment. The difference is
enforced minus ordinary PPO on the same starts, with paired 95%
intervals from `arena.paired_difference`.

| Iterations | Ordinary | Enforced | Difference over 800 starts |
|---:|---:|---:|---:|
| 0 | 0.7827 | 0.7317 | −0.0509 [−0.0988, −0.0031] |
| 5 | 0.8067 | 0.8077 | +0.0009 [−0.0474, +0.0493] |
| 10 | 0.8501 | 0.8500 | −0.0001 [−0.0547, +0.0544] |

| Ship at iteration 10 | Ordinary | Enforced | Difference over 200 starts |
|---|---:|---:|---:|
| Yehat | 0.830 | 0.891 | +0.061 [−0.050, +0.173] |
| VUX | 0.128 | 0.129 | +0.001 [−0.026, +0.028] |
| Pkunk | 0.794 | 0.760 | −0.033 [−0.152, +0.085] |
| Chmmr | 1.649 | 1.620 | −0.029 [−0.172, +0.114] |

Enforcing symmetry immediately reduced mean harm. It recovered the
gap by iteration 5 and tracked ordinary PPO over the next five
iterations. Comparing each arm to its own start gives gains of +0.0675
and +0.1183 respectively. Pairing these gains by deployment gives a
difference of +0.0508 [−0.0194, +0.1211]. Final net harm differed by
+0.0071 [−0.0572, +0.0715]. These intervals cover variation over
starts for these particular pilots. A single training stream cannot
establish faster learning or equal long-run combat strength.

| Measure | Ordinary | Enforced |
|---|---:|---:|
| Decisions collected | 1,693,681 | 1,693,659 |
| Fight collection | 155.1 s | 210.9 s |
| Learner updates | 20.5 s | 30.7 s |
| Combined training | 175.6 s | 241.6 s |
| Mean iteration | 4.39 s | 6.04 s |
| Peak allocated GPU memory with both learners loaded | 406 MiB | 830 MiB |
| Deployment checks | 106.4 s | 147.1 s |
| Harm gained per iteration from own start | 0.0067 | 0.0118 |
| Harm gained per minute from own start | 0.092 | 0.117 |

Divide the mean gain by the mean training minutes per ship, including
warmup. With those timings held fixed, the difference in gain per
minute was +0.025 [−0.056, +0.107]. Most of the extra time was spent
collecting fights. The learner update time includes CPU work and GPU
synchronization.

On 44,039 held-out Coded observations and their reflections, the
enforced pilot had zero greedy action mismatches at all three checks.
Weighting ships equally, ordinary PPO's steering disagreement rose
from 3.60% to 4.95% to 5.82%. Its final disagreement across all actions
was 7.29%. The mean absolute right minus left command rate on the paired
observations was already small at iteration 10, 0.10 percentage points
for ordinary PPO and zero for enforced reflection. A pilot can turn
equally often in each direction and still make different decisions
in mirrored situations.

#### Yehat clock comparison

2026-12-17. Follow up the four-ship screen on Yehat, which showed the
largest apparent gain from enforcing symmetry. Use the same paired
copy, initial critic, 100 fights of 20 s per iteration, training seed
stream and opponent draws. Replay from the start to preserve the
optimizer history and train both arms through iteration 40. Alternate
the order each iteration on the same workers and GPU. Record each
arm's elapsed time from submitting its fights through learner updates,
GPU synchronization and export of the new policy. Exclude the shared
setup, other arm's work, logging and evaluation.

After training, score every distinct policy on the same 200 fresh
deployments against Coded, with seeds 78913 and 78914, to separate
these results from the starts used to select the ship. Keep the 50 s
cap, all 25 opponents and four strength cells. During critic warmup
the policy is unchanged and retains its initial score.

At each time budget, compare the last policy each arm finished by
that time. Stop the equal-time comparison when the faster arm finishes
40 iterations. Report the two iteration 40 scores separately. For the
average over the shared time, weight each policy's harm by the time it
was available until the next update or the cutoff. Average within each
deployment start before computing paired 95% intervals across starts.
This keeps repeated evaluations of a start together.

#### Yehat clock results

Ran `.venv\Scripts\python.exe -B -u -m work.ppo.reflection_clock --workers 22`
using the previous RTX 3090 setup. The runner and the analysis in
`work.ppo.reflection_clock_report` are in `47e9457f`. The latter takes
the run directory as its argument. Local data, including both final
learner states, are in
`work/measurements/ppo/reflection/clock/fd6116bcf8564293/Yehat`.
Both arms reproduced the original weights and training statistics
through iteration 10. Both final states reloaded with weights matching
the iteration 40 exports. All 163 targeted source tests passed.

| Training measure | Ordinary PPO | Enforced symmetry |
|---|---:|---:|
| Fights | 4,000 | 4,000 |
| Decisions recorded | 1,831,319 | 1,834,646 |
| Collection | 150.47 s | 212.60 s |
| Learner updates | 22.08 s | 35.58 s |
| Elapsed through iteration 10 | 43.44 s | 61.35 s |
| Elapsed through iteration 20 | 86.82 s | 124.40 s |
| Elapsed through iteration 30 | 129.91 s | 186.54 s |
| Elapsed through iteration 40 | 172.82 s | 248.44 s |

Enforcement took 75.62 s longer (+43.8%). Collection accounted for
62.13 s of the difference. At 172.82 s the enforced arm had completed
27 iterations. Iteration 28 finished at 174.02 s.

Scoring 38 distinct policies per arm produced 15,200 deployment
results. Training and scoring together took about 22 min 25 s. Each
score below is mean harm dealt per deployment. Differences subtract
ordinary PPO from enforced symmetry before rounding.

| Seconds | Ordinary iteration | Ordinary harm | Enforced iteration | Enforced harm | Difference and paired 95% interval |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0.659 | 0 | 0.702 | +0.043 [−0.059, +0.145] |
| 30 | 6 | 0.727 | 4 | 0.769 | +0.042 [−0.076, +0.160] |
| 60 | 13 | 0.991 | 9 | 0.926 | −0.065 [−0.186, +0.056] |
| 90 | 20 | 1.000 | 14 | 1.046 | +0.046 [−0.073, +0.165] |
| 120 | 27 | 1.096 | 19 | 1.115 | +0.018 [−0.096, +0.133] |
| 150 | 34 | 1.276 | 24 | 1.297 | +0.021 [−0.119, +0.162] |
| 172.82 | 40 | 1.394 | 27 | 1.192 | −0.202 [−0.348, −0.056] |

Over the entire shared budget, time-weighted mean harm was 0.989
for ordinary PPO and 0.999 with enforcement. The difference was
+0.010 [−0.029, +0.049]. Ordinary PPO pulled ahead late. During the
last 30 s of that budget the means were 1.317 and 1.230, respectively.
The gain per minute from each arm's starting score to the common
cutoff was 0.255 and 0.170, a difference of −0.085 [−0.153, −0.018].
The enforced pilot started 0.043 ahead on these fresh deployments.
On the original screen starts it began 0.058 behind.

At equal iteration counts, enforced symmetry led at 10 (0.946 vs
0.741), 20 (1.162 vs 1.000) and 30 (1.256 vs 1.181). At 40 it
scored 1.283 against 1.394, a difference of −0.111 [−0.270, +0.048].
Scores fluctuated between updates, including a drop from 1.473 to
1.283 on the final enforced update. The enforced arm had zero steering
disagreement at every check. Ordinary PPO ended at 8.00% disagreement
and a 0.83 percentage point rightward bias on the paired probe.

These intervals describe the same 200 starts for one ship and training
stream. They do not account for other training runs or simultaneous
comparisons across checkpoints. This trial retained ordinary PPO. Local
`comparison.html` toggles between equal time and equal iteration.
`matched.csv` and `iterations.csv` contain the corresponding scores.

#### Yehat continuation to iteration 100

2026-12-17. Extend the same clock comparison by 60 iterations per
arm. Keep the original 40-iteration run intact. Restore the policy,
frozen copy, critic, optimizers and seed for each arm. Resume the
iteration number used for opponent draws, fight seeds, minibatches
and the penalty for straying from the copy. Carry forward the separate
elapsed times, including all 40 earlier iterations. Exclude the time
to restore the learners and prepare workers.

Run `work.ppo.reflection_clock --workers 22 --steps 100 --resume-from`
with the 40-iteration directory above. The output goes to the sibling
`Yehat_100` directory. Reuse the existing policy exports and evaluation
panels. Check every new policy on the same 200 deployments. Use
`work.ppo.reflection_clock_report` on the extended directory for the
same comparisons through the first arm's finish and separately at
iteration 100. Retain the time-weighted average and the final 30 s
check to show how sensitive the outcome is to the last update.

#### Yehat clock results at 100 iterations

Used the continuation in `1dc79a14` on the same RTX 3090 and 22
workers. The original 82 policy exports, 76 panels and 80 training
records matched exactly. The two final checkpoints reloaded with both
optimizers and the recorded iteration 100 weights. All 165 targeted
source tests passed, including an exact comparison of resumed and
uninterrupted learner states on a small sample.

| Training measure | Ordinary PPO | Enforced symmetry |
|---|---:|---:|
| Total fights | 10,000 | 10,000 |
| Decisions recorded | 4,626,619 | 4,639,433 |
| Collection | 372.28 s | 528.59 s |
| Learner updates | 55.28 s | 90.60 s |
| Elapsed through iteration 40 | 172.82 s | 248.44 s |
| Elapsed through iteration 60 | 258.98 s | 373.02 s |
| Elapsed through iteration 80 | 343.58 s | 496.54 s |
| Elapsed through iteration 100 | 428.21 s | 619.84 s |

Enforcement added 191.63 s (+44.8%) over 100 iterations. Collection
accounted for 156.31 s of that difference. Iterations 41–100 added
255.39 s for ordinary PPO and 371.40 s with enforcement.

The extension took about 41 minutes including scoring. Each arm had
98 distinct policies by iteration 100. The 39,200 deployment results
include 24,000 new ones. Scores are mean harm dealt per deployment.
The difference is enforced minus ordinary PPO before rounding.

| Seconds | Ordinary iteration | Ordinary harm | Enforced iteration | Enforced harm | Difference and paired 95% interval |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0.659 | 0 | 0.702 | +0.043 [−0.059, +0.145] |
| 60 | 13 | 0.991 | 9 | 0.926 | −0.065 [−0.186, +0.056] |
| 120 | 27 | 1.096 | 19 | 1.115 | +0.018 [−0.096, +0.133] |
| 180 | 41 | 1.403 | 28 | 1.245 | −0.158 [−0.302, −0.014] |
| 240 | 55 | 1.432 | 38 | 1.329 | −0.103 [−0.272, +0.066] |
| 248.44 | 57 | 1.433 | 40 | 1.283 | −0.149 [−0.290, −0.008] |
| 300 | 69 | 1.550 | 48 | 1.452 | −0.098 [−0.269, +0.073] |
| 360 | 83 | 1.702 | 57 | 1.617 | −0.085 [−0.264, +0.093] |
| 420 | 98 | 1.659 | 67 | 1.734 | +0.074 [−0.120, +0.269] |
| 428.21 | 100 | 1.809 | 68 | 1.777 | −0.033 [−0.217, +0.152] |

Ordinary PPO produced the stronger pilot on average during the
shared 428.21 s. Time-weighted mean harm was 1.348 for ordinary PPO
and 1.290 with enforcement, a difference of −0.058 [−0.094, −0.023].
In the final 30 s the means were 1.721 and 1.751, a difference of
+0.030 [−0.069, +0.128]. The pilots finished close. The next enforced
policy (iteration 69) scored 1.811 just 0.166 s after the cutoff,
giving +0.002 [−0.160, +0.164] against ordinary iteration 100.
The gain per minute from each initial score to the common cutoff was
0.161 and 0.151, respectively, a difference of −0.011 [−0.040, +0.019].

At 100 iterations each, the enforced pilot scored 2.048 against
1.809 (+13.2%), a difference of +0.239 [+0.088, +0.389]. Net harm
was 1.489 against 1.199. Ordinary PPO ended with 23.24% steering
disagreement and a 2.95 percentage point leftward bias on 11,626
paired probe observations. Both measures stayed zero with enforcement.

The longer run shows a benefit at a fixed iteration count and no
clear endpoint advantage at equal time. The ordinary run ended before
619.84 s, so this experiment cannot compare the arms at that budget.
The intervals describe the 200 matched starts for this Yehat training
stream. The trial left production settings unchanged. The `Yehat_100`
directory contains `comparison.html`, `matched.csv`, `iterations.csv`
and both final learner states.

## Suggestions (not decided)

S1 to S4 and S7 were settled on 2026-12-04 and are now in D6, D3, D8, D7 and D9.
S5 (fly the baseline unless a pilot clearly beats it) was settled the other
way on 2026-12-05: a ship flies its best pilot (D6).

- **S6. Check that the difficulty slider works.** Measure the pilot at delays of
  0, 5 and 10 with its opponent's delay held at 5. If the differences are small,
  the slider needs another lever, such as sometimes choosing a less likely
  action.
- **S9. Play pilots without PyTorch.** The prototype already flies pilots with
  numpy alone. Adding numpy to the plain build would let it play them, and could
  make the separate CPU AI build unnecessary.
- **S10. Opponents copied from the user's own play.** Record the user's
  battles, then copy that play into opponents for the pool (D8), the way the
  baseline was copied. This brings in tactics people actually use, which
  training against pilots might take a long time to find.
- **S11. Several pilots per ship in the game.** If several versions of a ship
  are about equally strong, pick one at random for each battle. That makes the
  AI harder to beat with one trick, and more varied to play against.

## Before training all 25 ships

Verify that the [warp-in gate](PILOT_EFFECTIVENESS_PROGRESS.md#warp-in-gate)
has passed before the fleet restart.

The [four-ship screen](PILOT_EFFECTIVENESS_SPEC.md#first-neural-screen)
tested D5 and D10 one setting at a time. At [30 iterations](PILOT_EFFECTIVENESS_PROGRESS.md#thirty-iteration-results)
the standard discount improved output against coded pilots. The gain
did not carry over to the rotating challenge across all four ships.
At [60 iterations](PILOT_EFFECTIVENESS_PROGRESS.md#sixty-iteration-results)
reducing the quiet cost helped Yehat and hurt Umgah on fixed starts.
Neither showed a clear rotating gain from reducing the cost. With
standard settings, [Umgah at 100](PILOT_EFFECTIVENESS_PROGRESS.md#umgah-at-100)
improved on both panels over 60. Keep the ordinary trainer, league,
release seeds and installed pilots unchanged. Test transfer to unseen
pilots with independent runs before restarting the fleet.

Changes to any of these after training can cost a ship its skill or mean
retraining it, so settle them first:

1. 64 directions (D1)
2. The delay range and its observation input (D2)
3. The repeat-key delay (D3)
4. The reward (D10) and its quiet cost (D11)
5. Any other observation or action change (the planet inputs are schema 10;
   the alphabetical ship order is schema 11; confusion and the Pkunk's heart
   are schema 12; shields and units heading home are schema 13, and
   readiness and omitted threats are schema 14)
6. The opponent pool (D8) and iterations per turn (D7)

Balance changes to ships or weapons have the same effect, for the ships
involved.

## Phases

**2026-12-18**. Added configurable training damage rewards for main and
exploiter pilots, a paired per-ship override, and two aligned rows of
training controls. Evaluation and historical scoring stay fixed.

**2026-12-18**. Implemented configurable exploiter phases, length and
penalty half-life (D5, D7, D8) so runs can trade off the frequency and
length of exploiter training with a live estimate of the cost. Existing
schedules retain the previous defaults. All 225 targeted source tests
passed. Preview positions and counts matched 1,000 simulated schedules
covering every supported turn length.

**2026-12-17**. Revised D5 and D8 to start exploiters at 20 main
iterations and repeat every 110. All 244 targeted source tests passed.
In a schedule simulation with 25 ships and two-iteration turns, each
ship trained 750 main iterations and 98 exploiter iterations across
seven phases. A temporary exploiter using synthetic fights against one
opponent and enforced symmetry completed three critic-only iterations
and 11 policy updates. The penalty fell from 0.30 at iteration 4 to
0.15 at iteration 11.

**2026-12-17**. Implemented 20-iteration exploiters with a 10-iteration
straying half-life (D5, D8). All 243 targeted source tests passed. A
temporary exploiter with enforced symmetry and synthetic fights ran three
critic-only iterations and 17 policy updates. The penalty weight was
0.30 at iteration 4 and 0.15 at iteration 14. A schedule simulation with
25 ships, two iterations per turn and 750 per ship produced five phases
of 500 exploiter iterations each.

**2026-12-17**. Implemented dynamic score colours, 300 s fights and
one-iteration turns in D5 and D7. The 229 targeted source tests passed.
A headless Androsynth mirror on seed 70000 reached the full 7,200 frames
for a routine check and 14,400 for a final test. The defaults, saved pilot
format and symmetry rules are unchanged.

**2026-12-16**. Implemented the D5 fight limits for training checks,
standalone checks, pool panels and exploiter comparisons. Duration is
part of each comparison and chart history. The [verification record](PILOT_EFFECTIVENESS_PROGRESS.md#2026-12-16-ppo-evaluation-duration)
covers short and long fights and resuming from earlier checkpoints.

| Phase | Work | Depends on | Status |
|---|---|---|---|
| 1 | Play the Yehat pilot from slot 1 (D6, D9) | | Played; findings are in D8 and D10 |
| 2 | Game settings: 64 directions, delay slider, repeat-key delay (D1–D3) | | Done |
| 3 | PPO trainer in the source, with the delay input and the reward (D2, D5, D10) | 2 | Done: `src/training/ppo`, `src/training/pilot_network.py` |
| 4 | Training schedule and screen, opponent pool and panel, pace (D7, D8, D11) | 3 | Done; a 10-iteration Yehat run in the packaged game worked. Quiet cost and clock, the screen's new layout, turns of iterations, runs without catch-up, a check at every turn's end, exploiter phases, and deleting pilots, added 2026-12-05 |
| 5 | Train the ships and release them as Default pilots (D6, D12) | 4, and the user's fights against the Yehat (D9) | Not started |
| 6 | Remove the Monte Carlo code, settings and tests (D5) | 4 | Done: old models still play; checkpoints are `src/training/checkpoint.py` |

A smoke run of phase 3 (the Yehat, in a scratch models folder) made a copy in
4 minutes (4 rounds, 94.5% agreement with the baseline on its latest training
frames) that scored −0.24 ± 0.22 net harm against the baseline, like the
prototype's copy (−0.19 ± 0.18). Two PPO iterations then took 45 s each. (It
learned on the GPU: the source `.venv` has CUDA torch.)

On 2026-12-05 the Yehat trained to its 10-iteration target from the training
screen, in the packaged CPU build and then the GPU build: the copy scored
−0.28 ± 0.22 against the baseline and iteration 10 −0.08 ± 0.22, with an
exploiter at 27 of 30. Both builds start the training process and its workers.
The first try found two faults, both fixed: the training process loaded torch
after limiting threads for the workers, so it learned on one core, and a
turn's clock threw away an unfinished copy, so a copy longer than a turn never
finished.
