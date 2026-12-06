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
  dealt before the ship is destroyed, capped at 50 s. (The Mycon had 100 s
  until 2026-12-05; see D11.)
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
- The input is observation schema 8 (622 inputs). Schema 9 (623 inputs)
  added the quiet clock after it (D11). Older models still play, reading only
  their own schema's first inputs (621 for schemas 5–7, 622 for schema 8), but
  can't be trained further.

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

How the fights become training samples (decided 2026-12-05, after a review of
the first run):

- A decision is recorded whenever the battle flies the pilot's ship: it is
  alive and neither entering nor awaiting rebirth. While an opposing Pkunk
  re-enters, the battle still takes the survivor's controls, so those
  decisions are recorded too. They used not to be: with strong ships against
  a Pkunk, 12% of a fight's frames (3–6 re-entries of 35 frames) went
  unrecorded and their harm was credited to the decision before.
- A fight cut off at 50 s is not terminal: a real battle has no time limit,
  and the pilot can't see the fight's clock. Its last decision bootstraps
  from the critic's value of the observation after the last frame, so its
  reward counts and it is trained on.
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
- **The slot holds the best checked pilot, not the newest** (decided
  2026-12-05). The first run wrote every iteration to the slot, so the game
  flew whatever came last: the Earthling's iteration 10 scored −0.18 ± 0.13
  against its baseline where its copy had scored −0.05 ± 0.12. Now the copy
  plays first. Each check (every 10 iterations, on the same 200 fights) keeps
  each fight's net harm, and a checked pilot replaces the playable one if it
  does at least as well on those fights, fight by fight; a tie plays the
  newer. The newest pilot lives in the training state. The slot's metadata
  names the playable iteration (`training.playable`), and its progress is
  still the training's, which the schedule reads.
- Picking the best of many checks on the same fights flatters the winner, so
  the final-test seeds (2000–2009, 1,000 fights) judge the chosen pilot:
  `python -m src.training.ppo evaluate <Ship> --final`. It checks any pilot
  the game can fly from a slot (bundled, installed by hand or in training);
  it used to refuse all but slots with training state. Each final test is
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

The user chooses which ships to train and in what order. Ships take turns of
10 iterations each (about 10 minutes on most ships), so all of them improve
early. The schedule can be paused to free the CPU, and resumes where it stopped.

- A turn is a number of iterations, not minutes (decided 2026-12-05). With
  10-minute turns, a slow ship fell behind: in the first full run some ships
  reached 15 iterations while the KzerZa had 5. Every ship needs the same
  iterations in the end, so minutes saved nothing. They only left the slow
  ships training alone at the end, against opponents that had stopped
  changing, and held back the exploiters, which wait for every ship (D8).
  A slow ship's turns now take longer instead.
- A turn trains a ship to the next multiple of the turn's iterations (10, 20,
  30, ...), or its target if lower. A turn cut short by a pause finishes at the
  same multiple. A ship's first turn also makes its copy.
- The ship with the fewest iterations goes next; among equals, the next in
  turn order. Level ships go top to bottom, and a ship that falls behind (one
  ticked later, or one from a run with time-limited turns) takes the next turns until it
  is level.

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
- The table spans the screen (decided 2026-12-05). Its columns: Ship, State,
  Iterations, vs Baseline, vs Pool, Pace, Time and Remaining. The headings are
  bright yellow on a dark band and explain themselves when hovered.
  - **State**: waiting, paused, done, or what the ship is doing now, with its
    steps: copying (round of 4), training (fights of the iteration's 300),
    checking against the baseline (fights), the panel (fights), or an
    exploiter (iteration of 30).
  - **Iterations**: done of the target, such as 40/200.
  - **vs Baseline** and **vs Pool**: net harm against the baseline (D10) and
    against the newer pool versions (D8), side by side.
  - **Pace**: the pilot's P90 with the baseline's in brackets (D11). Hovering
    over it lists the opponents the pilot is quiet against longest, and those
    where it goes over the limit in more fights than the baseline.
  - **Time** and **Remaining**: time spent on the ship (its copy, iterations,
    checks and panels) and an estimate of the time left, from the ship's own
    time per iteration, or the other ships' average until it has one.
- A totals row under the ships gives the ticked ships' iterations, the whole
  run's training time (exploiters included, kept in the schedule as
  `elapsed_seconds`) and its estimated time left (with the exploiter turns'
  share).
- The rows are the turn order: ticked ships train top to bottom. A ship is
  dragged by the handle left of its tick box. Clicking the Ship header sorts
  by name, ticked ships first, and clicking again reverses. The box above the
  ticks ticks every ship, or none. The order can't change while training
  runs.
- The controls sit in a strip along the bottom: Iterations per Turn,
  Total Iterations (each ship's target), Train Exploiters, Start and Back.
- The training log is a file, `pilot_training.log` beside the schedule. The
  screen shows its latest line above the controls; clicking that line opens
  the file. (The log box showed only the last few lines, so it went.)
- This replaces Start All and the coordinated scheduler, which exist to batch
  many ships on the GPU.

Time: about 10 minutes to make a copy and 3 hours for 200 iterations, so about
3 days for all 25 ships on this PC, and about 3½ with exploiter turns (D8)
taking a fifth of the time. That needs the GPU build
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
- It also keeps 2 older main snapshots per ship (decided 2026-12-05). At one
  snapshot per turn, the newest 5 cover only a ship's last 50–60 iterations, so
  by the end of a run nothing would remind the other pilots of what it did
  earlier. A main snapshot leaving the newest 5 is kept if it is at least 50
  iterations past the last one kept; beyond 2, the oldest kept goes. At
  iteration 200 a ship's pool holds about iterations 50, 100 and 150–200. Kept
  versions are training opponents like any other. Exploiters aren't kept.
- Each training fight meets the baseline with probability 0.5, or else a pool
  version of the opponent ship. A quarter of pool picks are uniform; the rest
  are weighted by a softmax of minus the pilot's recent net harm against each
  version (temperature 0.5, an exponential average with weight 0.2 per fight).
  Ships with no pool versions yet are always met as baselines.
- After every 5 ship turns, one ship (in turn) trains an exploiter for a turn:
  30 iterations from the main pilot's copy, against the newest snapshot of
  every other ship's main pilot (or the baseline where there is none). It then
  joins its ship's pool. An exploiter turn is a turn's iterations, like a ship
  turn (D7), so an exploiter takes 3 exploiter turns at 10 per turn; one that
  isn't finished continues at the next exploiter turn. (Decided 2026-12-05: one exploiter
  turn per full round of 25 ships gave only 5–6 exploiters in a 3-day run.
  Every 5 turns gives about 25–30, roughly one per ship, for about a fifth of
  the time.)
- The rotation keeps its place when the schedule is saved (decided
  2026-12-05). The screen saves the schedule at every Start and Back, and
  each save used to send the rotation back to the first ship, so with pauses
  only the first few ships would ever get exploiters. A ship taken off the
  schedule passes its place to the next one after it.
- An exploiter flies fights of its own: its seeds start at 1,000,000, a
  thousand apart for each exploiter, past every main pilot's. It used to
  share its main pilot's seeds, so its first iterations replayed the main
  pilot's first fights.
- Exploiter turns wait until every scheduled ship's main pilot has 30
  iterations (or the target, if lower) and a version in the pool, two or three
  rounds in; ship turns before then don't count towards the 5. (Decided
  2026-12-05: an exploiter hunts the other ships' pilots. In the first round
  most ships have none yet, so it would only learn to beat baselines, which the
  main pilots already do; the first run spent its first exploiter turn that
  way. Waiting until 30 iterations matches the exploiter's own training, so it
  isn't hopelessly outmatched, and leaves most of the run for the main pilots
  to answer what it finds. Waiting until halfway was considered and rejected:
  a 30-iteration exploiter would mostly lose to 100-iteration pilots, half the
  ships would get none, and late ones leave little time to respond. The
  established practice, AlphaStar's league, runs exploiters all through
  training.)
- A finished exploiter is checked before it joins the pool: it and its ship's
  baseline fly the same fights (the panel's seeds) against every ship's newest
  main pilot. The log gives the difference in net harm (an edge, no clear edge
  or worse than the baseline) and the opponents it gained most against; each
  check is kept in `exploiter_checks.json` in the ship's pool folder. An
  exploiter no better than the baseline found no weakness the baseline doesn't
  already reach. If that is the usual outcome, the next step is to train each
  exploiter until it shows an edge or reaches a cap, as AlphaStar did, instead
  of a fixed 30 iterations.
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

### D9. The user plays against the Yehat before the other 24 ships train

Harm against scripts doesn't show whether a pilot is fun or hard for a person to
beat.

### D10. The reward is harm dealt minus harm taken, less a quiet cost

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
- Crew a ship wins back counts. Its harm taken follows its crew, so Mycon
  regeneration and Syreen pods it picks up give back harm taken. Damage to the
  opponent counts only when it takes the opponent's crew to a new low, so crew
  the opponent wins back must be taken again before it counts.
- Staying quiet costs a little (D11). The cost is training only: every score
  the screen shows is net harm without it.

### D11. Pilots must keep pressing their opponent

Under D10 a pilot that loses its trades can score better by running than by
fighting: running scores about 0, fighting below 0. In a real battle running
only postpones the loss, since nothing times out. In training it pays, because
a fight stops after 50 s and harm far ahead counts little (γ 0.998: harm 20 s
away counts 38%, 50 s away 9%). It would show where a ship can outrun an
opponent it can't beat, such as a Skiff or Arilou against a Kohr-Ah.
Hit-and-run that keeps dealing harm is good play; running without engaging
isn't.

Decided 2026-12-05 (first "measure it first", then, the same day, build the
rule into training rather than rely on checks):

- **Pressure** is what the baselines are measured by (`deployment.py`): a hit,
  a hit a shield took, a shot on its way, closing in to ram, Mycon
  regeneration, or a crew pickup from Syreen pods by either ship.
- **Every ship has a 15 s pace limit and a 50 s deployment, the Mycon too.**
  Its regeneration counts as pressure, so it needs no longer window.
- **The quiet cost.** Each frame a pilot spends in play past 15 s without
  pressure costs it `QUIET_COST_PER_SECOND` / 50 of reward
  (`src/training/ppo/rollout.py`). The clock pauses while either side is out of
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
  (`battle_ai.PilotPressure`); the watch drops the events it has read. Baseline
  and older models don't read the clock, and get no watch.
- **The checks stay.** Every check against the baseline (after the copy and
  every 10 iterations) compares pace: each fight's longest spell without
  pressure, against the 15 s limit.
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

## Suggestions (not decided)

S1 to S4 and S7 were settled on 2026-12-04 and are now in D6, D3, D8, D7 and D9.
S5 (fly the baseline unless a pilot clearly beats it) was settled the other
way on 2026-12-05: a ship flies its best pilot (D6).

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
4. The reward (D10) and its quiet cost (D11)
5. Any other observation or action change (the quiet clock is schema 9)
6. The opponent pool (D8) and iterations per turn (D7)

Balance changes to ships or weapons have the same effect, for the ships
involved.

## Phases

| Phase | Work | Depends on | Status |
|---|---|---|---|
| 1 | Play the Yehat pilot from slot 1 (D6, D9) | | Played; findings are in D8 and D10 |
| 2 | Game settings: 64 directions, delay slider, repeat-key delay (D1–D3) | | Done |
| 3 | PPO trainer in the source, with the delay input and the reward (D2, D5, D10) | 2 | Done: `src/training/ppo`, `src/training/pilot_network.py` |
| 4 | Training schedule and screen, opponent pool and panel, pace (D7, D8, D11) | 3 | Done; a 10-iteration Yehat run in the packaged game worked. Quiet cost and clock, the screen's new layout, and turns of iterations (slow ships keep level), added 2026-12-05 |
| 5 | Train the ships and promote them to slot 1 (D6) | 4, and the user's fights against the Yehat (D9) | Not started |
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
