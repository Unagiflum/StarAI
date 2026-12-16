# Battle AI Inference Progress

## Phase 1: Dependency And Build Split

Status: Implemented, verification passed.

Completed:

- Added `requirements-cpuai.txt` for the CPU inference build environment.
- Added the CPU AI build command, now finalized as `buildcpu.cmd`, targeting `StarAI_CPUAI` through `.venv-cpuai`.
- Added `StarAI_CPUAI.spec` based on the lightweight spec while allowing PyTorch to be bundled and excluding `torchvision` and `torchaudio`.
- Preserved `build.cmd`; the training build command is now finalized as `buildgpu.cmd`.
- Added static unittest coverage for the build/spec split.

Verification:

- Passed: `.venv\Scripts\python.exe -m unittest tests.test_cpuai_build`
- Passed: `.venv\Scripts\python.exe -m unittest discover -s tests`

Notes:

- CPU PyTorch is installed from the official PyTorch CPU wheel index by `requirements-cpuai.txt`.
- PyInstaller will bundle the installed torch wheel from the active build environment; it does not convert a GPU torch install into CPU torch.

## Phase 2: Battle AI Runtime Skeleton

Status: Implemented, focused verification passed.

Completed:

- Added `src/Battle/battle_ai.py`.
- Implemented `BattleAIManager` with per-player AI ownership, round binding, controller creation, HUD label values, and model-load failure tracking.
- Implemented model slot resolution using `TrainingModelRepository`, including default-slot priority, first-loadable fallback, non-empty checkpoint checks, CPU checkpoint loading, schema checks, and per-match model caching.
- Kept PyTorch optional through `src.training.torch_backend`; missing PyTorch resolves to fallback controls and `None found`.
- Implemented trained-model inference using `encode_observation()`, greedy `select_action_epsilon_greedy(..., epsilon=0.0)`, and the shared action schema.
- Implemented stateful fallback controls that face the enemy, hold forward, and toggle A1/A2 with simulation-RNG-driven probabilities.
- Added focused unit coverage in `tests/test_battle_ai.py`.

Verification:

- Passed: `.venv\Scripts\python.exe -m unittest tests.test_battle_ai`
- Passed: `.venv\Scripts\python.exe -m unittest tests.test_battle_ai tests.test_training_models tests.test_training_orchestration`
- Attempted: `.venv\Scripts\python.exe -m unittest discover -s tests`
  - Failed in pre-existing areas outside Phase 2: `test_collision_pipeline` KzerZa/Orz special-object crew-loss attributes, and `test_train_ai_ui` display-off console `previous_opponent` test doubles.

Notes:

- Phase 2 does not yet wire the manager into the live battle loop; that is Phase 3.
- The existing `INFERENCE_SPEC.md` had local modifications before this phase and was not changed.

## Phase 3: Battle Loop Integration

Status: Implemented, focused verification passed.

Completed:

- Extended `battle.run()` with `player1_ai` and `player2_ai` flags while preserving existing callers.
- Created and bound `BattleAIManager` immediately after `BattleSimulation` creation.
- Fed AI action dictionaries into `BattleSimulation.step()` on each fixed physics step.
- Filtered accumulated player action key changes so AI-owned sides ignore human movement/action inputs while F1 pause and Escape/end-match remain handled before filtering.
- Cleared stale key state and ship controls for AI-owned ships when AI ownership starts.
- Rebound AI controllers and cleared AI-owned input state after `select_next_round()`.
- Added focused unit coverage for AI input filtering and stale-control clearing.

Verification:

- Passed: `.venv\Scripts\python.exe -m unittest tests.test_battle_ai`
- Passed: `.venv\Scripts\python.exe -m unittest tests.test_battle_ai tests.test_battle_entry`
- Passed: `.venv\Scripts\python.exe -m unittest tests.test_battle_ai tests.test_match_ui`

Notes:

- Fleet-selection AI toggle handoff is now covered by Phase 4.
- HUD label drawing remains Phase 5.

## Phase 4: Ship Selection Automation

Status: Implemented, focused verification passed.

Completed:

- Extended `pick_ship.run()` with `player1_ai` and `player2_ai` flags.
- Passed saved fleet AI toggle values from `pick_fleet.run()` into `pick_ship.run()`.
- Passed AI ownership flags from `pick_ship.run()` into `battle.run()`.
- Preserved AI ownership flags when `battle.run()` reopens ship selection after a round ends.
- Added `const.AI_SHIP_SELECTION_DELAY_SECONDS` for the 0.5 second AI selection/continue delay.
- Added `ShipSelectionAutomation` to drive non-blocking wall-clock AI random selection and both-AI auto-Continue.
- AI automation uses existing `ShipSelectionState` alive-ship, survivor-lock, random-lock, and forced-order rules.
- Added focused unit coverage for delayed AI random selection, alive-only selection, both-AI auto-Continue, one-human/no-auto-Continue, and forced-order timing.

Verification:

- Passed: `.venv\Scripts\python.exe -m unittest tests.test_fleet_picker`
- Passed: `.venv\Scripts\python.exe -m unittest tests.test_battle_ai tests.test_match_ui`
- Passed: `.venv\Scripts\python.exe -m unittest tests.test_menu_state tests.test_fleet_picker tests.test_battle_ai tests.test_match_ui tests.test_configuration_registry`

Notes:

- The automation does not block the event loop and Escape/end-match handling remains in the normal event path.
- HUD label drawing remains Phase 5.

## Phase 5: HUD Status Labels

Status: Implemented, focused verification passed.

Completed:

- Extended `BattleDrawOptions` and `draw_battle()` with optional per-player AI labels.
- Threaded `BattleAIManager.label_for_player()` values from `battle.run()` into the battle draw path each rendered frame.
- Rendered AI status text as `AI: <label>` below each AI-controlled player's HUD panel while keeping labels clipped to the player's HUD region.
- Preserved human-controlled behavior by omitting labels when the AI manager returns no label.
- Added focused unit coverage for HUD label text formatting/routing and live battle label handoff.

Verification:

- Passed: `.venv\Scripts\python.exe -m unittest tests.test_battle_ai tests.test_match_ui`
- Passed: `.venv\Scripts\python.exe -m unittest tests.test_battle_ai tests.test_match_ui tests.test_fleet_picker tests.test_battle_entry`

Notes:

- The AI manager continues to expose raw label values such as `Earthling-01` or `None found`; the HUD draw layer owns the visible `AI: ` prefix.
- Pixel-level layout tests were not added because the focused rendering test asserts the label text requested by the HUD path, matching the Phase 5 acceptance criteria.

## Phase 6: End-To-End Verification

Status: Partially verified; remaining blockers are environment/pre-existing test issues.

Completed:

- Re-ran the focused inference, menu handoff, HUD label, and build/static test set.
- Ran full unittest discovery to check for regressions outside the focused Phase 1-5 coverage.
- Ran the lightweight packaged smoke build through `build.cmd -SkipTests`.
- Attempted the training packaged smoke build through the then-current training command; PyInstaller completed, produced the executable and zip, and a direct packaged smoke run exited cleanly.
- Checked the active build environment for CPU AI smoke suitability.
- Added explicit canonical build commands: `build.cmd` for the lightweight build, `buildcpu.cmd` for the CPU PyTorch inference build using `.venv-cpuai`, and `buildgpu.cmd` for the GPU/training build using `.venv`.
- Removed legacy/extra command aliases so only `build.cmd`, `buildcpu.cmd`, and `buildgpu.cmd` are exposed.
- Added an optional `build.ps1 -PythonPath` override so command files can pin the intended virtual environment.

Verification:

- Passed: `.venv\Scripts\python.exe -m unittest tests.test_cpuai_build tests.test_battle_ai tests.test_match_ui tests.test_fleet_picker tests.test_battle_entry tests.test_menu_state tests.test_configuration_registry`
- Failed: `.venv\Scripts\python.exe -m unittest discover -s tests`
  - Same non-inference failures previously observed: `test_collision_pipeline` KzerZa/Orz special-object crew-loss attributes, and `test_train_ai_ui` display-off console test doubles missing `previous_opponent`.
- Passed: `.\build.cmd -SkipTests`
  - Produced `dist\StarAI\StarAI.exe`.
  - Produced `dist\StarAI-windows-x64.zip`.
  - Packaged smoke test completed.
- Timed out after 300 seconds: training packaged build command with `-SkipTests`
  - PyInstaller completed and produced `dist\StarAI_Train\StarAI_Train.exe`.
  - `dist\StarAI_Train-windows-x64.zip` exists.
  - No `build\smoke-data\smoke-test-error.log` was produced.
- Passed direct training smoke check: `dist\StarAI_Train\StarAI_Train.exe --smoke-test` with dummy SDL drivers and isolated smoke data.
- Passed: `.venv\Scripts\python.exe -m unittest tests.test_cpuai_build`
- Confirmed: `.venv-cpuai` has CPU PyTorch installed (`torch 2.7.0+cpu`, CUDA unavailable).

Blocked:

- CPU AI packaged smoke has not yet been rerun after restoring `.venv-cpuai` to CPU torch and adding the canonical `buildcpu.cmd` command. `.venv-cpuai` now has PyInstaller available, so the next verification command is `.\buildcpu.cmd -SkipTests`.
- Manual interactive verification for human-vs-AI, AI-vs-human, AI-vs-AI, pause/resume, exit/end-match, and next-round selection was not performed in this non-interactive run.

Notes:

- No Phase 6 code changes were needed for the inference implementation.
- The lightweight build remains smoke-verified without bundling PyTorch.
- The training build remains launch-smoke verified from the produced executable, but `.\buildgpu.cmd -SkipTests` should be rerun with a longer timeout if a complete wrapper transcript is required.

## Battle and ship selection updates, 2026-12-12

1. Defeated ships keep their fleet slots in both views. The background
   changed from neutral grey to dark red (`#802020`) to clearly distinguish
   defeated slots. The ship stays grayscale and its one-pixel outline
   stays dark grey (`#141414`). Both views scale the
   original art smoothly and preserve partial opacity along the outline
   to soften jagged edges. Living ships and the yellow focus ring are unchanged.

2. The battle's corner instructions are now clickable raised buttons.
   Pause, Resume and Exit use fixed 190 by 50 pixel bounds centered
   horizontally in their sidebars, with 49 pixels on either side. A left click
   released on the same button takes the F1 or Esc path, including audio,
   confirmation and countdown. The training cue stays below Exit.

3. AI picks use the same cached pilot as battle. Confirming the fleets
   refreshes the cache before the first pick. Subsequent rounds keep it.
   The hidden lock covers both AI picks and human random picks. A second
   AI in forced order waits its full delay even when player 1 chooses first.
   The lock overlay leaves defeated slots clear to preserve outline contrast.

All 207 focused source tests passed across match UI, fleet HUD, fleet
picker, menu keys, survivor panel, training session, battle entry and
battle AI. Inspected headless renders of the battle controls and all 25
defeated ships at both sizes. Every outlined icon fit inside its slot.
After changing the background to dark red, checked mixed fleets in both views and
reran the same 207 tests successfully.

### Matchup measurements

The [pilot effectiveness update](PILOT_EFFECTIVENESS_PROGRESS.md)
replaces the harm 3 table described below. Harm 4 retains both columns
of absolute net exchange for live fleet selection. The separate
within-ship comparison of trained pilots now uses deployment output.

Schema 15 preserves all 42 installed lookup keys by hashing the
schema 14 prefix when the two new weights are zero in every neuron.
The live controller records visible progress through the same
`pilot_observation` path as copying and PPO. After the three coded
openings changed, remeasured six directed coded entries and five
trained responses on the original fleet seeds.

The table in `src/Config/fleet_matchups.json` contains absolute mean net
harm per deployment under harm 3. Each pair lists the scores against a
strong and a weak coded opponent, in that order. The candidate always
starts strong. Measurements used seeds 1000 and 1001, default arena
settings, the 50-second limit and natural rebirths, as in pilot checks.
The same ship type can re-enter against a survivor during a deployment.
This score can exceed the harm of a single kill.

- Ran 5,000 coded deployments across all 25 by 25 pairings. Kept the
  2,500 with a fresh candidate. Ran 1,800 deployments for the 18 existing
  Default pilots and 2,500 for the 25 User-Trained pilots. The Kzer-Za
  pilot was identical in both sets, giving 42 distinct trained rows.
- Verified the table against the loaded pilots and both controller chains.
  Progress changed in a Pkunk checkpoint during measurement. Repeating
  its 100 deployments reproduced every score. Legacy rows use the ship
  name and a SHA-256 of the normalized network inputs and weights, so
  saving progress with the same playable pilot preserves its scores.
  Only scores and lookup keys are stored. No pilot files were changed
  by the measurement. Future checks supply the playable pilot's matchup
  row directly in its metadata.
- To repeat the table measurements with the pilots then installed, run
  `python -m work.ppo.fleet_matchups --source coded default user --output scores.json`.
  The tool runs the fresh-candidate cells only. No fights run in the menu.

With one of each coded ship per side, the picker ranked choices on one
seed and was scored on the other. It drew 100 times per full-strength
opponent with selection RNG seed 113. These are repeated choices over the
same fights, not additional independent fights.

| Ranking seed | Scoring seed | Visible opponent | Blind opening | Uniform mean |
|---|---|---:|---:|---:|
| 1000 | 1001 | 2.8607 | 1.9026 | 0.2643 |
| 1001 | 1000 | 2.7459 | 2.0370 | 0.2426 |

Only two seeds and coded opponents were measured. These checks do not
estimate fleet win rates or how a human or trained opponent would fly.

### Source verification

All 1,751 tests passed with `.venv\Scripts\python.exe -B -m unittest discover -s tests`
and dummy SDL video and audio. The lightweight selection check excluded
NumPy and PyTorch. A separate run loaded the installed pilots, checked
the matchup rows against them, and exercised the picker for each of the
25 possible survivors on both sides. With one of each ship on both sides
the median time for both opening picks over 100 runs was 3.25 ms on this
machine, excluding the menu delay. No packaging checks were run.

## Battle HUD, 2026-12-14

The three 35 px ship indicators now render at four times their display
size and scale down with a one-pixel black rim. The Shofixti's full ring
and X change colour together at each A2 stage. Only Umgah's energy wait
and Pkunk's rebirth chance draw partial rings. The heart scales with its
ring, while the battery dashes stay on whole pixels. The survivor panel
shares the same Shofixti and Pkunk indicators.

The battle fleet grid keeps its 4 px outer bevel and 7 by 7 layout.
Reducing the inner gaps to 1 px and the yellow highlight to 2 px gives
ships 29 px on their longer side, up from 25 px. A 1 px dark margin
still separates the highlight from neighbouring slots. The menu focus
and fleet picker spacing are unchanged.

Battle, the fleet selector and the player picker share the Flight crew
pictograms. The human has visible ears and a filled neck with a gap
above the suit collar. The robot has inward-sloping eyes. Only the
letter cut out of its chest changes between Default, User and Coded.
Pygame renders the vector paths once per size, colour and controller.

Checked headless renders on both player colours. All 151 Umgah charge
states keep the same silhouette and black rim. All 25 living sprites and
their outlined defeated versions fit their slots. Verified identical
robot pixels outside the letter at 34, 42 and 54 px.
All 1,993 source tests passed with dummy SDL video and audio.

### Separate ship heading and dimmer defeated ships, 2026-12-14

The ship name, controller icon and optional status indicator now share
a 56 px heading with its own 4 px bevel. The ship view has 31 px above
and below the viewport, including the bevel, a 3 px gap and the 24 px
reserved for the status row. The heading moved up 35 px to keep the
viewport, crew and energy bars, captain and fleet in place.

The ship picker and battle fleet now multiply grayscale brightness by
128/255, down from 150/255. The dark red slots and outlines are unchanged.

Checked headless renders of all 25 ships on both sides with a three-digit
limpet count and enough boarded marines to show the overflow count.
All 25 defeated sprites were darker and fit their slots at both sizes.
All 1,994 source tests passed with dummy SDL video and audio.

## Battle shortcuts and exit confirmation, 2026-12-15

F10 replaces Esc for ending a melee match. This leaves Esc available
for UQM campaign withdrawal and keeps it inactive in live melee.
The red Exit button now reads Exit (F10). F1 and F10 work while
AI pilots fly and during the resume countdown. Cancelling the prompt
preserves a paused game. Ship selection accepts F10 during automation.

Input Keys reserves Esc, F1 and F10. Old bindings remain on disk and
are flagged in the editor. Enter selects the focused control only when
unassigned. F10 in outer menus asks to exit StarAI and reuses the
existing quit prompt if background training is active.

444 focused source tests passed with isolated data and dummy SDL.
Verified mouse and keyboard parity, paused and active cancellations,
held keys, AI control, ship selection and the countdown. Inspected
the full-size battle controls and both compact campaign layouts.

## Shared battle and campaign controls, 2026-12-16

Pause (F1) and Exit (F10) now share one compact column at the top
left so both modes have room for the training indicator on the right.
The buttons keep their positions when Pause changes to Resume and
during the resume countdown. The active training ship uses the battle
fleet sprite at 24 px instead of the fleet grid's 29 px at 1536×960.
Cinematics leave both corners clear.

All 298 focused source tests passed with dummy SDL drivers. Checked
the same training indicator position in the main menu, fleet and ship
selection, Train AI, battle, pause and campaign. Verified all 25 ship
sprites at both sizes and that a completed turn clears from a frozen
battle frame during the resume countdown.
