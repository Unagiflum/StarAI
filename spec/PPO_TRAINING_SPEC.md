# PPO Training Specification

## Status And Authority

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

The prototype is `work/ppo/ppo_prototype.py` on the `ppo-prototype` branch
(worktree `.worktrees/ppo-prototype`, uncommitted). Its runs are in
`C:\Users\Murtaza\StarAI-measurements\ppo`.

## Terms

- **Baseline:** a ship's scripted strategy (`src/training/baseline`).
- **Copy:** a network trained to choose the baseline's actions.
- **Pilot:** a copy improved with PPO.
- **Harm:** the deployment score (`src/training/baseline/deployment.py`): harm
  dealt before the ship is destroyed, capped at 50 s (100 s for the Mycon).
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
- The input is observation schema 8 (622 inputs). Older models (schemas 5–7,
  621 inputs) still play, reading only their first 621 inputs, but can't be
  trained further.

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

### D5. PPO replaces the Monte Carlo network

Remove the Monte Carlo training and every setting only it uses:

- starting epsilon, epsilon floor and epsilon decay
- starting baseline use, baseline floor and baseline decay
- action frame span and frame span multiplier
- replay size and gradient steps
- "Go to epsilon"
- the reward sliders, both schemes: PPO has one fixed reward (D10)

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
| Penalty for straying from the copy | 0.3, halving every 15 iterations, off after 90 |

### D6. PPO pilots go in slot 1 as the default AI

Start with the trained Yehat. Each later ship follows when it is trained.

The Yehat pilot has been in the user's slot 1 since 2026-12-04, for play-testing.
`work/ppo/convert_pilot.py` (on the `ppo-prototype` branch) wrote it as an
ordinary game model. The old network is in
`%LOCALAPPDATA%\StarAI\models_backup`.

- Slot 1 still holds a Monte Carlo network for the other 24 ships. Slots 2 to 4
  are empty.
- Pilots rescale their inputs (a mean and spread per input, clipped at ±10).
  The model file and loader need to support that.
- Battles pick a ship's bundled model first, then its slots in order, and fly
  the baseline if there is none.
- Move the 24 remaining old networks from slot 1 to a backup folder. Ships without a pilot
  yet then fly the baseline instead of a much weaker network.
- A model bundled in `src/Models` hides the user's model in the same slot and
  can't be trained. Shipping pilots with the game needs the user's own model to
  win instead.
- To resume training, a ship also needs its critic and optimizer state. Keep
  that in a separate file from the model the game plays.

### D7. The training screen trains one ship at a time, on a schedule

The user chooses which ships to train and in what order. Ships take turns of
about 10 minutes each, so all of them improve early. The schedule can be paused
to free the CPU, and resumes where it stopped.

- One ship already uses all 24 threads. Each iteration takes about 50 s: 48 s
  of fights on the CPU and 2 s of learning on the GPU. Several ships at once
  would share the CPU and finish no sooner.
- Pausing finishes the current iteration (under a minute), saves, and closes
  the worker processes. Training runs in its own process
  (`src/training/ppo/service.py`); the screen is `src/Menus/train_pilots.py`,
  under "Train AI" in the main menu.
- The schedule, and each ship's progress, survive closing the game. The
  schedule is `pilot_training.json` in the user's data; a ship's training
  state is `<Ship>-01.ppo.pth` beside its model.
- A ship's first turn moves whatever its slot holds (an old network, or a pilot
  installed by hand) to `models_backup`, then makes a fresh copy of its
  baseline. The Yehat prototype is retrained this way, with the new reward
  (D10), rather than continued.
- The screen shows each ship's state (waiting, copying, training, paused,
  done), iterations, and harm against its baseline.
- This replaces Start All and the coordinated scheduler, which exist to batch
  many ships on the GPU.

Time: about 10 minutes to make a copy and 3 hours for 200 iterations, so about
3 days for all 25 ships on this PC. That needs the GPU build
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
4. **Baselines always in the mix.** Start with half the fights against
   baselines and half against the pool. Baselines never drop out entirely: they
   anchor sensible play and stop pilots drifting into strategies that only work
   against other pilots.
5. **A fixed panel to measure progress.** After each turn, fly the pilot
   against every pool member and every baseline and keep the results. A pilot
   that beats recent opponents but loses to older ones is going in circles.
   Real progress is a gain across the whole panel. The training screen shows
   this.

How these are built (`src/training/ppo/league.py`):

- The pool keeps each ship's last 5 saved pilots in
  `<models>/pilot_pool/<Ship>/`. A main pilot is saved into it at the end of a
  turn, if at least 10 iterations have passed since its last snapshot.
- Each training fight meets the baseline with probability 0.5, or else a pool
  version of the opponent ship. A quarter of pool picks are uniform; the rest
  are weighted by a softmax of minus the pilot's recent net harm against each
  version (temperature 0.5, an exponential average with weight 0.2 per fight).
  Ships with no pool versions yet are always met as baselines.
- After every full round of turns, one ship (in turn) trains an exploiter: 30
  iterations from the main pilot's copy, against the newest snapshot of every
  other ship's main pilot (or the baseline where there is none). It then joins
  its ship's pool. An exploiter that doesn't finish in one turn continues after
  the next round.
- The panel flies 8 fights per pairing (2 seeds × 4 starting conditions), not
  20–40: with up to 150 pairings (25 baselines and 125 pool versions) that is
  already about 1,200 fights, roughly 3 minutes. 20–40 would take longer than
  the 10-minute turn itself. Single pairings are noisy at 8 fights; the
  averages the screen and log show (all baselines, the older half and the newer
  half of the pool) pool hundreds of fights each.

### D9. The user plays against the Yehat before the other 24 ships train

Harm against scripts doesn't show whether a pilot is fun or hard for a person to
beat.

### D10. The reward is harm dealt minus harm taken

The prototype rewarded only harm dealt, so harm taken cost the pilot nothing
directly. In play-testing, the Yehat let Vux limpets stick to it and lost:
limpets cost it only a little later harm in the same fight, while their real
cost (staying slow for the rest of the battle, and dying sooner) went unseen.

- Harm taken is measured the same way as harm dealt (`harm.py`), including
  limpets, which count because they're permanent.
- Each fight becomes zero-sum, and the pilot has a reason to stay healthy for
  its next fight in a fleet battle.
- The prototype's Yehat was trained without this. Its later training uses the
  new reward.

## Suggestions (not decided)

S1 to S4 and S7 were settled on 2026-12-04 and are now in D6, D3, D8, D7 and D9.

- **S5. Only promote a pilot that earns it.** Put a pilot in slot 1 only if it
  clearly beats its baseline on unseen deployments. Otherwise the ship keeps
  flying the baseline.
- **S6. Check that the difficulty slider works.** Measure the pilot at delays of
  0, 5 and 10 with its opponent's delay held at 5. If the differences are small,
  the slider needs another lever, such as sometimes choosing a less likely
  action.
- **S8. Speed up the simulation before the 3-day run.** Profile it first.
  Fights take about 95% of training time.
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

Changes to any of these after training can cost a ship its skill or mean
retraining it, so settle them first:

1. 64 directions (D1)
2. The delay range and its observation input (D2)
3. The repeat-key delay (D3)
4. The reward (D10)
5. Any other observation or action change
6. The opponent pool (D8) and turn length (D7)

Balance changes to ships or weapons have the same effect, for the ships
involved.

## Phases

| Phase | Work | Depends on | Status |
|---|---|---|---|
| 1 | Play the Yehat pilot from slot 1 (D6, D9) | | Played; findings are in D8 and D10 |
| 2 | Game settings: 64 directions, delay slider, repeat-key delay (D1–D3) | | Done |
| 3 | PPO trainer in the source, with the delay input and the reward (D2, D5, D10) | 2 | Done: `src/training/ppo`, `src/training/pilot_network.py` |
| 4 | Training schedule and screen, opponent pool and panel (D7, D8) | 3 | Done; not yet run for a full turn |
| 5 | Train the ships and promote them to slot 1 (D6) | 4, and the user's fights against the Yehat (D9) | Not started |
| 6 | Remove the Monte Carlo code, settings and tests (D5) | 4 | Done: old models still play; checkpoints are `src/training/checkpoint.py` |

A smoke run of phase 3 (the Yehat, in a scratch models folder) made a copy in
4 minutes (4 rounds, 94.5% agreement with the baseline on its latest training
frames) that scored −0.24 ± 0.22 net harm against the baseline, like the
prototype's copy (−0.19 ± 0.18). Two PPO iterations then took 45 s each.

Check at the next scheduled packaging run: `StarAI_Train.spec` no longer
excludes numpy, and the training builds now bundle `src.training.ppo` in place
of the old worker processes. Training starts a process with `spawn`, so the
packaged game must start that process correctly; it hasn't been tried
packaged yet.
