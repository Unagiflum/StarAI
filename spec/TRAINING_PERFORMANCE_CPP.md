# Native C++ combat for PPO

**Benchmark complete · 2026-12-19 · Python source `ad3c7afc`**

[Measured results and decision](TRAINING_PERFORMANCE_CPP_RESULTS.md)
show **4.53×** complete generation speed and **94.7×** recorded combat
speed on 24 logical processors. The original protocol follows.

Can a complete native fight generator deliver **5× as many fights per
second** to the existing PPO learner on the same CPU budget? Measure a
single ordered matchup first. The primary result will be warm multicore
wall time from dispatch to ordered, usable [`Fight`](../src/training/ppo/rollout.py)
objects in the parent. Confirm the work with ticks, trainable samples
and outcomes. Report single-core speed, simulation alone, specialization
and projected PPO speed separately.

This is a private experiment. Python remains authoritative.
[Progress and session handoff](TRAINING_PERFORMANCE_CPP_PROGRESS.md)
track the work and the separate permission to benchmark.

**Recommendation.** Prototype Yehat against Earthling. First validate
combat with recorded actions, then generate samples, then let both sides
decide live. Compare a general C++ implementation with a version compiled
for the pair. The biggest uncertainty is how much time remains for combat
after neural inference and sample delivery. A 5× result leaves a total
budget of 20% of Python's time for all three.

## Why this experiment

The [previous investigation](TRAINING_PERFORMANCE_PROGRESS.md) found
several reasons that compiling smaller pieces yielded little.

| Previous evidence | Implication for this test |
| --- | --- |
| [Phase 7](TRAINING_PERFORMANCE_REFERENCE.md#where-one-worker-spends-time) attributed 26.66% of profiled self time to observations, 5.72% to world bookkeeping and 1.74% to wrapped geometry in 12 selected fights. | Costs were spread across subsystems. Even eliminating all observation work at that share would give only 1.36×. Profiling itself changed the timing. |
| [Phase 8](TRAINING_PERFORMANCE_CYTHON.md) compiled four modules together. Median time saved on Mixed Yehat was 1.84% over three blocks, with a 95% interval of −0.44% to +9.73%. The generated C still accessed Python attributes, called object methods and built lists. | A native world that persists for the whole fight tests a different design. The earlier result cannot isolate boundary cost from object overhead or small coverage. |
| [Phase 12](TRAINING_PERFORMANCE_SLOTS.md) sped up slot writing locally but still called Python helpers and converted rows back. [Phase 21](TRAINING_PERFORMANCE_RECORDING.md#what-reaches-the-parent) returned about 482 MB per 300 fights. Delivery overlapped computation then. | Write observations directly into native buffers. Measure the cost of delivering all rows again as simulation gets faster. |
| [Geometry](TRAINING_PERFORMANCE_GEOMETRY.md#d20-reassessment-of-c-distance) found a one-ULP distance change could flip a threshold. [Precision](TRAINING_PERFORMANCE_PRECISION.md) found changes in gravity and Original decisions. | Begin with double precision for combat, check threshold cases directly and measure drift before changing arithmetic. |
| [Phase 23](TRAINING_PERFORMANCE_INTEGRATION.md) kept faster observation reads and suppressed cosmetic thrust markers. Together they saved 10.65% on Mixed. | Rerun the current optimized Python source on every paired workload. Historical timings provide context only. |

Since that study, [PPO D21](PPO_TRAINING_SPEC.md#enforced-symmetry-in-training-and-play)
has enabled reflection for new pilots. Each marked policy evaluates two
rows per decision through a 682 → 512 → 512 → 24 network. That is 623,616
float32 matrix weights per pilot, about 2.38 MiB before biases.
Inference and memory bandwidth could dominate native fights, especially
with two neural pilots. The [old 3.47% inference share](TRAINING_PERFORMANCE_LEARNER.md#worker)
predates enforcement. [D10](PPO_TRAINING_SPEC.md#d10-damage-rewards-and-quiet-cost)
also distinguishes raw harm for league scores from configurable learning
rewards. The old random fixtures lack the required symmetric normalization.

## First matchup

Use **P1 neural Yehat versus P2 Earthling**, with Earthling flown by a
sampled neural pilot, Coded or Original. Both have ordinary inertial
movement and use the shared gravity, wrap, asteroid, death and replacement
paths. Yehat supplies paired projectiles and a refreshable shield.
Earthling adds accelerating tracking missiles, target loss, friendly
fire and multi-target point defence with explicit laser contacts.
Both use energy, cooldowns and competing weapon requests.

This covers several interacting systems while keeping independent units,
boarding, cloaking, transformations and rebirth out of the first port.
The pair occurs in Quick and Mixed. [Phase 19, job 60](TRAINING_PERFORMANCE_ORIGINAL.md#matched-gameplay)
recorded 23 contacts, 1,776 ledger entries and 1,200 trainee samples in
one neural fight. Check object counts, contacts, deaths and decisions
against the current Python all-opponent panel before generalizing.

## What must cross the language boundary

| Python authority | Work to preserve |
| --- | --- |
| [`ShipTraining.iterate` and `FightPool.fly`](../src/training/ppo/trainer.py), [league](../src/training/ppo/league.py) | Python retains job selection, model files, ordered results, cancellation, league updates, learning and saves. The real scheduler issues one fight per available worker. |
| [Rollout](../src/training/ppo/rollout.py) and [arena](../src/training/baseline/arena.py) | A job supplies a battle key, pilots, opponent mode, conditions, horizon, pace and damage weights. Preserve separate delay, speed, battle and controller streams. Run the full horizon through replacements. |
| [Observations](../src/training/observation.py), [schema](../src/training/contracts.py), [progress](../src/training/visible_progress.py) | Construct a shared pre-step view, then respect each viewer's delay, visibility, counts, stable slot ties, omitted threats and history. Each eligible side decides before movement. Original sees zero delay. |
| [Battle step](../src/Battle/battle.py), [world](../src/Battle/world.py), [collisions](../src/Battle/collisions.py) | Apply controls, process ship inputs, refresh tracking, update objects, resolve ordered collisions, replace asteroids, handle death and advance entry. Preserve attribution and object lifetimes across those stages. |
| [Events](../src/training/event_ledger.py), [harm](../src/training/harm.py), [pressure](../src/training/baseline/deployment.py) | Snapshot before the first step, account after each step, then snapshot again. Include defended hits and predicted attacks, quiet time, kill credit, life ends and the post-horizon observation. |
| [PPO learner](../src/training/ppo/learner.py) | Accept ordered arrays through the existing interface. The learner computes values, old action probabilities, advantages, returns and gradients. These remain outside fight generation. |

## Phases

### 1. Freeze the reference and build the comparison tools

- Recheck the revision, local edits, [PPO D1–D21](PPO_TRAINING_SPEC.md)
  and [performance protocol](TRAINING_PERFORMANCE_SPEC.md#measurement-protocol).
  Put all new source, private tests and driver code under
  `work/ppo/native_combat/`. Use fresh ignored directories under
  `work/measurements/ppo/performance/cpp-<run-id>/` for binaries, compiler
  intermediates, test data, checkpoints, logs and results.
- Set `STARAI_DATA_DIR`, temporary paths and dummy SDL audio/video before
  importing `src.const` in every process. Supply explicit private default
  and user pilot directories, pools, schedules, caches and history paths.
  The data override leaves `pilots/release` in place. Validate resolved
  destinations, keep fixtures immutable and separate workers and arms.
  Use real source assets read-only. Leave production, installed packages,
  user settings, trained pilots, saves and packaging untouched.
- Reuse the patterns in [frozen inputs](../work/ppo/performance_inputs.py),
  [frame replay](../work/ppo/performance_replay.py) and
  [combat parity](../work/ppo/performance_combat.py). Generate deterministic,
  nonconstant full-width weights with reflection-compatible normalization
  for development. Prepare fresh private fitted copies for confirmation
  using the current copy and reflection rules. Record training scope and
  weight hashes. Never source a fixture from the user's pilots.
- Export versioned numeric tables from the catalog, contract, reflection
  maps and compact asset manager. Include exact bit masks, canvas offsets,
  logical sizes and animation frames. Round-trip test mask accesses and
  overlaps against pygame. Record source, assets, stack and fixture hashes.
- Extend the existing short-trace approach privately to cover frame zero
  through the final tick. Record stable occurrence IDs, random states,
  chosen and applied controls, state, events, observations and samples.
  Store per-stage digests with a detailed rerun at the first mismatch.
  Verify that instrumentation leaves the reference results unchanged.

**Exit when** two fresh Python runs agree and a deliberately altered field
is diagnosed by job, tick, stage, object and field. No timing yet.

### 2. Replay complete fights in native C++

- Build a private x64 C++17 library with a small C interface. Use a
  standalone native test driver and a Python `ctypes` batch adapter.
  Pass plain descriptors, immutable tables, pilot buffers and output
  spans. A native thread owns its fights, scratch memory and random state.
  No Python objects, callbacks, pygame or Torch inside the tick loop.
- Keep two active ship records and compact, preallocated pools for
  projectiles, shields, lasers, asteroids and events. Keep an ordered
  list of handles with lifetime IDs so slot reuse cannot redirect an old
  missile's ownership. Preserve world order during removal. Split hot
  positions, velocities and bounds into contiguous arrays for scans.
  Keep infrequent metadata separate. Record capacity peaks and grow
  safely or fail the job explicitly on overflow.
- Start with recorded applied controls and a reference opening. Implement
  full seeded initialization next. Arena openings start in play. Ordinary
  replacements use the entry trail. Match Python's MT19937 draws, including
  rejection sampling and replacement placement. Pass initialized generator
  states at job setup where useful and account for that work. Generate
  subsequent draws in C++. Test state advancement independently.
- Use inline movement and ability routines, cached heading data, compact
  swept bounds and word-wise mask operations. Respect [collision order](../COLLISION_PERFORMANCE.md#invariants),
  response movement, exact swept samples, mask centroids and laser hit
  ordering. Validate a simple ordered scan before adding any spatial index.
  Check [missile expiry and shield timing](SHIP_MECHANICS_AND_DEFENSE_SPEC.md)
  and the [warp-in gate](PILOT_EFFECTIVENESS_SPEC.md#warp-in-gate).

**Exit when** replay covers the full horizon including deaths, replacement
and random draws, with all mechanical differences resolved or isolated
in a reproducible failing case. Recorded controls remain a diagnostic.

### 3. Produce complete training samples from recorded decisions

- Reconstruct both 682-field observations, including the 38 object slots,
  readiness, planet inputs, quiet clock and visible progress. Preserve
  Python precision for scripted views and the float32 conversion point
  for neural pilots. Check chosen action indices separately from guarded
  controls. Compare pre-step observations before advancing the world.
- Implement the relevant harm 4 ledger and pressure rules. Track both
  neural sides' watches, normal and weighted rewards, optional own loss
  and the raw arena totals. Credit damage through replacement to the
  last eligible decision. A survivor keeps deciding during the other
  side's absence. A change of hull ends a life.
- Preallocate rows to the horizon, writing the used prefix in order.
  Return float16 standardized observations and optional final observation,
  int64 actions, float32 rewards, ends and optional weighted/taken arrays,
  and total quiet cost. Check empty fights, terminal last samples and
  truncated lives. Preserve the exact number of training rows.

**Exit when** the Python learner accepts the arrays unchanged and agrees
on trainable indices, bootstrap eligibility, rewards and league scores.
Verify a small update from identical private state outside any timer.

### 4. Close the loop with native decisions

- Implement [policy inference](../src/training/pilot_network.py) with
  float32 normalization, clipping, two ReLU layers and logits. Run the
  ordinary and [reflected](../src/training/ppo/reflection.py) rows together
  when marked, restore action order and average logits. Preserve first-index
  ties, greedy mode and seeded Gumbel-max sampling. Cover unmarked mode too.
- First try the installed NumPy OpenBLAS native entry points with matching
  shapes, strides and a single BLAS thread. Verify symbols, integer widths
  and numerical agreement. Test the installed native random library with
  independent PCG64 states against NumPy's actual draws. Keep a portable
  native fallback if required. Charge per-job initialization to dispatch.
  No prerecorded draws or decisions in the complete generator.
- Port only Earthling's reachable [Coded](../src/training/baseline/controller.py)
  and [Original](../src/training/original/__init__.py) paths, including
  avoidance, threat prediction, matchup settings, memory and reset rules.
  Feed them their own observations. Original's random stream survives a
  replacement. Compare each controller first on fixed observation sequences.
- Schedule independent fights in a native worker pool, with results indexed
  by job and no shared random draws. Expose completion and cancellation
  through counters and a stop flag polled at least every 16 ticks. Test
  abandonment, discard and retry. Return owned buffers with safe lifetimes
  through one batch call. A second adapter runs the same core once per
  fight through Python's existing process pool to isolate transport costs.

**Exit when** all three opponent families can finish from live decisions
without Python callbacks, and the differential report below is available.
Identify any incomplete path and exclude it from full-generation claims.

### 5. Prepare optimization and specialization comparisons

Use release builds for correctness and timing. Start with MSVC x64
`/std:c++17 /O2 /GL /MD /DNDEBUG /fp:strict` and link with `/LTCG`.
Verify the toolchain and record exact commands. Keep combat in float64,
integer ticks and explicit round-to-even conversions. Avoid fast math.
Check compiler reports and generated code for inlining and vectorization.
Focus SIMD on independent mask words, observation transforms and inference.
If needed, test batching ready decisions across independent fights with
identical weights, preserving each fight's dependencies, RNG and row order.
Measure fill, packing and tail costs and retest action agreement.

Compare two builds using **one implementation**. The generic build selects
ship capabilities at runtime. The specialized build instantiates the
Yehat/Earthling pair at compile time so unused branches can disappear.
Keep layout, controller mix, network, precision, scheduler and flags fixed.
Ensure the generic build can actually select either implemented hull at
runtime, and inspect optimized output for accidental specialization.
Use identical traces and jobs. Measure incremental gain over generic,
compile time, binary size and fights to repay compilation. Compare that
cost with per-hull dispatch before recommending up to 625 ordered variants.

**Exit when** both release paths have passed the same checks, manifests
and commands are frozen, and the benchmark window can run unattended
after the user confirms training is paused.

### 6. Run one grouped benchmark window

**Ask the user to pause training and wait for explicit confirmation.**
This applies to any timing, profiling, warmups, build-time measurements
or performance screens, including Python alone. Ordinary development,
compilation for correctness and untimed tests can proceed during training.
Prepare the commands and estimate the window first. Run arms sequentially.
Once the last measurement stops, including after an interruption or
failure, immediately tell the user training can resume. Ask again for any
later window. Do analysis and writing after release.

Use the workload and timing protocol below. Profile on separate passes
to explain the remaining time. If a change requires more development,
release the window and group any necessary follow-up measurements.

### 7. Report the decision and cost of extending coverage

Publish paired timings, correctness, unresolved risks, bottlenecks,
reproduction commands and implementation effort. Separate shared engine,
per-hull mechanics, scripted AI, inference, adapter and tests by source
size and work required. Recommend whether to stop, optimize the limiting
component, or validate a second workload. Report useful gains below 5×.

Assess expansion by mechanic, including dense units and ownership
(Orz, Chmmr), Pkunk rebirth, cloak and teleport, form changes, special
energy rules and persistent effects. Require new evidence across 625
ordered pairs, all controller families, long runs, copy, evaluation and
resume before proposing adoption. For gameplay, consider a single shared
native step accepting human or AI controls and emitting render snapshots
and events. Keep entry, fleet aftermath and training replacement policies
explicit. Compare active play against Python at 24/48/72/96/120 Hz with
effects and audio toggles under [D18](PPO_TRAINING_SPEC.md#d18-compact-slylandro-fights-and-shared-combat-geometry-2026-12-12).
Discuss platform builds, debugging, deterministic replay and the cost of
maintaining two engines. Production integration requires a separate decision.

## Differential evidence

1. Compare the same pre-step inputs, then fixed-control fights, then
   unforced fights. Include wrap and half-arena ties, near-tangent masks,
   moving contacts, beam interception, missile acceleration and own-nuke
   grace, shield refresh and expiry, last battery, simultaneous fire,
   asteroid replacement, previous-life projectiles and simultaneous deaths.
   Cover delay 0 and 10, normal and fast starts, the 72-tick opponent-only
   wait, reveal at 22, activation at 35, quiet thresholds and nondefault
   damage weights. Include the 7,200-tick training maximum for drift.
2. Compare ordered state, ownership, timers, random draws, visibility,
   contacts, ledger, pressure, both observations, standardized rows,
   logits, sampled actions and each output array. Seek bit equality,
   including signed zero. Repeat each mode exactly in fresh and reused
   workers, with different counts, submission order and cancellation.
3. Apply [D20 numerical review](TRAINING_PERFORMANCE_SPEC.md#numerical-agreement).
   Report maximum, P99, RMS and signed error by field and units before
   storage. Initial review limits are 0.01 pixel per wrapped position
   update, 0.001 pixel/tick for velocity and `1e-5 + 1e-5 × |reference|`
   for normalized features. Set bounds for other arithmetic before trials.
   Preserve discrete rules, ordering, visibility, RNG use on the same
   branch, legal actions and credit. Explain threshold flips separately.
4. Locate the first divergent tick, field and decision margin. After a
   decision splits, compare paired outcomes instead of bounding later
   positions by one-step error. Report counts, rates and paired shifts
   in contacts, damage, kills, deaths, survival, pace, action distribution,
   samples, life ends and bootstrap by controller and equally weighted
   strength cell. Recheck on held-out seeds. Keep bounded, reproducible
   numerical variants visible in results. Flag mechanical errors and
   unexplained drift as blockers to equivalence.

## Workload and timing protocol

Generate ordered 300-job Python plans with `iteration_seeds`,
`training_matches` and `opponents_for` for a fixed private policy, pool and
scores. Extract the 12 Earthling jobs per plan in order. Retain the full
draw sequence so filtering cannot change opponent selection. Freeze job
inputs, pilot arrays, delays and hashes for every arm. Use all four
strength cells, 64 headings, 24 ticks/s, five asteroids, normal 20% fast
opening draws, zero AI repeat delay and 1,200 ticks per standard fight.

- For development use base 131700 and a small forced grid covering all
  three controllers. Reserve base 141700 for confirmation. Keep evaluation
  seeds out of tuning. Test a populated pool (expected 35% Coded, 15%
  Original, 50% neural) and an empty pool (70% Coded, 30% Original).
  Report realized counts. Use the populated pool, enforced policies and
  general C++ build for the primary comparison. Report the specialized
  build independently against both Python and general C++.
- For one core use three successive plans, 36 fights. Repeat the same
  subset on multiple cores for scaling. For the primary multicore test
  use 25 successive plans, 300 distinct pair jobs and 360,000 ticks.
  This is a single-matchup throughput panel. A real iteration contains
  12 such jobs and 288 against other hulls. Report the small-batch cost too.

| Measurement | Scope |
| --- | --- |
| Simulation only | Start from paired openings, replay identical applied controls through battle steps including events and replacements. Consume final state. Exclude observation, decisions and reward reconstruction on both sides. |
| Complete generation | Start from jobs. Include setup per job, observations, both controllers, sampling, combat, rewards, samples, scheduling, transfers and conversion through the last ordered `Fight`. Compare current `open_pool` / `FightPool.fly(rollout, …)` with native dispatch. |
| Cost breakdown | Use fixed-trace and process-pool adapter comparisons to separate encoding, inference, recording, Python crossings and transport from native threading. Compare generic with specialized directly. Keep diagnostics out of primary timers. |
| PPO projection | Measure a current private Python `ShipTraining.iterate` from restored post-warmup state on CPU and CUDA separately where available. Include normal learning and save. Separate dispatch, setup, checks, copy and other schedule costs. Synchronize GPU timings. |

To test the boundary hypothesis directly, replay the same controls with
Python calling the native step once per tick and with one native call
for the whole fight. Keep the same native state and prepacked inputs.
The difference estimates the cost of repeated calls with minimal conversion.
Compare that with the Python simulation and with the full generator.
Time saved by changing layout and algorithms cannot all be attributed
to the boundary.

Run both simulation and complete generation at both CPU counts. Use a
single pinned logical processor for the serial trial and the same
available CPU set and count for both multicore arms. Verify topology
(historically 16 physical, 24 logical), priority, QoS and one BLAS thread
per worker. Keep learner threads fixed. Record software, hardware, CPU
features, compiler flags and binary hashes. Measure startup, asset loading,
weight packing, compile time, memory peaks, pause latency and worker tails
separately. Include anything repeated each batch in the primary timer.

Warm each arm once outside timing. Check control noise with Python against
itself. Alternate AB/BA on identical inputs with fresh processes, three
pairs for screening and at least five for confirmation of the main
comparisons and credible specialization gains. Extend noisy results to
ten pairs or report uncertainty. Keep all runs and explain any repeated
pair. Use monotonic wall time, paired ratios of total seconds, median,
spread and paired 95% bootstrap intervals over whole pairs (10,000 draws,
seed 131700). Report fights/s, ticks/s, decisions/s and trainable samples/s.
Validate digests outside the timer. For diverging trajectories also report
fixed-work costs and differences in job difficulty and sample counts.

## Interpreting 5×

If native inference and delivery alone consume 20% of Python's generation
time, reaching 5× will require speeding up at least one of those stages.
Report the median, interval and consistency across controllers. Treat an
interval spanning 5× as uncertain evidence for the target. Assess
specialization by the extra full-generation time saved, measurement
noise and build and maintenance costs.

For dispatch share `p`, accelerated fraction of dispatch time `q` and
measured generation ratio `s`, estimate iteration speed as
`1 / (1 - p × q × (1 - 1/s))`. Use measured wall-time shares. Model
the supported pair separately from hypothetical full coverage. Estimate
the pair's effect by replaying the ordered scheduling of a Python batch
with only the 12 relevant job durations changed. Show sensitivity to
worker tail times and avoid assuming 4% of jobs consume 4% of dispatch.
Keep uncovered work at Python speed.

| Historical illustration | Collection / elapsed | If all collection were 5× faster |
| --- | ---: | ---: |
| [Phase 23 CPU](TRAINING_PERFORMANCE_INTEGRATION.md#whole-iterations) | 33.053 / 80.003 s | 1.49× |
| [Phase 23 CUDA](TRAINING_PERFORMANCE_INTEGRATION.md#whole-iterations) | 33.113 / 36.250 s | 3.71× |
| [Enforced Yehat CUDA trial](PPO_TRAINING_SPEC.md#yehat-clock-results-at-100-iterations) | 528.59 / 619.84 s | 3.15× |

The last trial used 100 fights of 20 seconds per iteration and 22 workers.
The first two used 300 fights of 50 seconds before D21. These are
conditional estimates from different workloads. Replace them with
current measurements for the report. See the linked results for the measured comparison.
