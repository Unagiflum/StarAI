# Training performance and reproducible simulation

**2026-12-14 · Reference checkout `b6fbed9a` · Complete**

The [integration report](TRAINING_PERFORMANCE_INTEGRATION.md) records
the two Python improvements retained and the CPU and CUDA results.
[Phase 25](TRAINING_PERFORMANCE_PROGRESS.md#phase-25--scheduled-packaging-verification)
records Windows verification, the Explorer metadata correction and the
release identities to use for fresh runs. Fleet training remains with
the user.

The goal is to shorten the time to train the fleet on Windows while doing
the same training work. Measure CPU fight throughput, a complete PPO
iteration, and the extra time for checks, copies and startup. Compare the
CUDA trainer and CPU trainer separately. Measure compilation and packaging
costs separately too. There is no promised speedup.

## Running phases

The [progress log](TRAINING_PERFORMANCE_PROGRESS.md) links each phase
to its results and reproduction steps. For a repeat of a phase,
start with `AGENTS.md`, this document's shared rules,
the requested section and its predecessor's handoff. Check the current
revision, local edits and relevant active specs. Reconcile intervening
changes before comparing results. Read the actual code at the named entry
points. The paths and counts below describe the reference checkout.

- Complete each phase's tests, measurements and handoff before moving on.
  Keep the scope to the named experiments. Do not start a fleet run or
  a release. Phase 25 still requires an explicit packaging request.
- Follow the numbers in order. Phases 9–22 compare against the best accepted
  implementation so far. Test candidates privately before enabling one
  for users. Reprofile the affected area after a win. If a
  candidate loses, retain the measurements and useful tests, remove that
  experiment's unused production changes and continue from the winner next
  time. A measured negative result completes an experiment.
- A dependency failure blocks only work that requires it. Record the exact
  failing probe, try the documented fallback, and do the independent work.
  Where an optional route is incompatible, show the evidence and name the
  next viable phase. Split an unexpectedly large discovery into a named
  follow-up in the log with a reproducible starting point.
- End by updating the log, including the next command and unresolved risks.
  Update the owning spec in the same change if a requirement changes. Keep
  a compact, tracked summary even when all raw data lives outside Git.

## Authority and scope

[PPO D20](PPO_TRAINING_SPEC.md#d20-reproducible-training-performance)
allows small, reproducible changes in arithmetic because training will
restart. The old D17/D18 hashes describe prior runs. Use a fresh control.
There is no requirement to preserve pilot strength, retrain old pilots or
migrate old training states. Leave existing pilot files, backups, schedules,
pools, release selections and user settings untouched. Keep working
loaders where practical. Reject incompatible state clearly before writing.
A new run must start clean without reading old pool entries or cached scores.

The following rules remain in force.

- [PPO D1–D19](PPO_TRAINING_SPEC.md) governs training. Use the current
  `src/training/ppo` and `src/training/baseline/arena.py` paths. The older
  Monte Carlo, coordinated and multi-training specs are historical.
- [Pilot effectiveness](PILOT_EFFECTIVENESS_SPEC.md) governs harm 4,
  paired checks, high-speed training starts, progress and warp-in.
  Keep 64 headings, 24 simulation ticks/s, five default asteroids, normal
  entry, replacement and rebirth, the current 682 inputs (schema 15) and
  24 actions (schema 1). Read constants from code and record their values.
  Keep the existing delay draws, observation history and action timing.
- [Original pilots](OPTIONAL_CAMPAIGN_SPEC.md#who-flies) use zero delay
  and independent random streams. Main training with a populated pool
  expects 35% Coded, 15% Original and 50% neural. An empty pool gives
  70% Coded and 30% Original. Preserve actual seeded draws, including
  partial pools, score weighting and exploiter fallback. Copy and fixed
  checks keep their own rules.
- Keep [battle corrections](BATTLE_AND_TRAINING_REVIEW_SPEC.md),
  [ship mechanics](SHIP_MECHANICS_AND_DEFENSE_SPEC.md),
  [coded decisions](CODED_PILOTS_SPEC.md) and
  [collision invariants](../COLLISION_PERFORMANCE.md). Preserve control
  limits, hit masks, event attribution, visible information, teacher
  tactics, evaluation objectives, turn schedule, pause and replay.
- No speed credit for dropping frames, reducing observation or action
  frequency, changing the 300 jobs, shortening fights, reordering training
  data, weakening opponents, skipping checks, changing PPO hyperparameters
  or supplying information the controller could not see.

### Project boundaries

Follow [packaging guidance](../PACKAGING.md). Phases 1–24 use source runs,
isolated extension compilation and static checks only. Never invoke
PyInstaller, any application build script, archive creation or packaged
smoke tests in these phases or from the unit suite. Do not trigger
`src.training.release_pilots` on live data. A Cython extension can be
compiled on its own without packaging StarAI.

Use a tracked runner under `work/ppo/` and ignored output under
`work/measurements/ppo/performance/<run-id>/` (called **run directory**
below). Before importing `src.const` in parent or workers, point
`STARAI_DATA_DIR` at a fresh absolute directory there and set SDL video and
audio to dummy for headless runs. Pass distinct temporary
`PilotRepository(default_dir, user_dir)`, `OpponentPool` and schedule paths.
The data override alone does **not** relocate `pilots/release`. Assert all
write paths are inside the run directory. Keep fixture and result paths
distinct, including across workers and benchmark arms. Restore any process
settings after the run. Keep source assets real.

Run targeted tests for the change. Use the following from the repository
root for the full source suite, once per affected environment for upgrades,
shared integration and final verification. During experiments run the
relevant suites in Python and in the candidate mode, then the full primary
suite before keeping a production change. Use an isolated data root.
Never install dependencies, build extensions or launch long benchmarks
from these tests.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv-cpuai\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_collision*.py"
```

## Measurement protocol

The [D17 profile](PPO_TRAINING_SPEC.md#d17-faster-fights-with-the-same-training-samples-2026-12-12)
assigned 94.4% of fight-plus-learner time to flying. That was before
further changes and excludes other work. The older
[arena profile](HARM_REWARD_AND_CHMMR_BASELINE_SPEC.md) used different
controllers. Neither gives today's fraction spent in these four files.
`benchmark_frame.py` measures drawing. `benchmark_collision.py` is a
useful stress test, separate from training throughput.

### Controls and artifacts

Keep four comparisons distinct. Record source revision plus dirty diff
digest, relevant file hashes, runner revision and exact command for both
arms. Use separate processes and immutable inputs. For source comparisons
use a clean known revision in an isolated worktree or a scoped switch
that forces the reference path. Never reset the user's checkout. If a
reference includes local changes, preserve the actual compared sources
privately along with the diff hash.

| Control | Purpose |
| --- | --- |
| E0 | Each original environment on the original simulation, before replacement |
| E1 | The upgraded environments on that same Python simulation, recording any compatibility edits separately |
| R | Upgraded, deterministic Python reference after phase 6, before performance changes |
| A and B | Current accepted control and one candidate, on the same pinned stack |

Save `manifest.json`, `runs.jsonl`, `summary.md`, per-job digests and
optional profiles in the run directory. Include OS, CPU topology, GPU
and driver, RAM, Python executable/version/ABI, package versions, BLAS and
thread settings, compiler/flags, extension hash, backend, dtype, device,
worker count, QoS, assets, game and evaluation identities, seeds, pool,
pilot array hashes, settings and workload definition. Omit credentials,
private configuration and machine-specific paths from tracked summaries.
Keep expensive fixtures reusable with a generator and content digest.
Never rely on a path-only cache for changed weights.

### Workloads

Use `trainer.open_pool`, `FightPool.fly`, `rollout.training_matches`,
`RolloutJob`, `rollout.rollout`, `ShipTraining.opponents_for` and
`league.choose_opponents` for the real path. Freeze the resulting ordered
jobs, pilot bytes, logical opponent IDs and scores. Replay those jobs in
both arms and separately check that the real sampler regenerates them.
Use a deterministic, nonconstant `PilotWeights` fixture per ship, with
finite scales, realistic architecture and distinct actions. Save arrays
once for both stacks. From phase 7 add a fresh temporary trained copy to
test realistic play. Report which fixtures were used.

| Panel | Definition and use |
| --- | --- |
| Quick | Yehat and Orz against Earthling, Chmmr, KzerZa and Orz, all four strength cells, seed 131700, 240 ticks. Rotate Coded, Original and neural in job order. 32 fights for wiring and diagnostics. |
| Mixed | Yehat, Orz and Slylandro each run against all 25 ships, four cells and seeds 131700–131702. Use one frozen temporary pool entry per opponent, normal production draw logic and 1,200 ticks. Three batches of 300. |
| Empty | Repeat one Yehat batch with no pool. Test early training with scripted opponents. |
| Coverage | All 625 ordered trainee/opponent pairs at seed 112345, rotating the four cells by ordered index, against Coded. Include Original and neural in separate targeted replays for all ships. Use seeds 141700–141702 for held-out mixed confirmation. |
| Long | Repeat the quick pairings at 4,800 ticks, including entry, long quiet periods and replacement. Inspect memory and drift. |
| Learn | Restore a private identical post-warmup checkpoint before each measurement. Run an actual `ShipTraining.iterate` with 300 jobs, a policy and critic update and save. Time an end-of-turn check separately, cold and cached. Test a copy round and one exploiter slice separately. |

Use the production draw seed recipe with a recorded ship, role, iteration
and seed base consistent with the job seeds. For Learn use its actual
iteration seeds. Keep check seeds 1000–1001 and final seeds 2000–2009
out of tuning. Any routine check used for timing stays private and never
selects an optimization by its score. For a narrow phase run Quick with
one worker and the relevant full Mixed batch at production worker count.
Screen alternatives with a fixed input trace first. Drop clearly slower
or incorrect prototypes before expensive confirmation and log why.
Use the full panels for integration. Stress cases supplement typical play.
Avoid a full fleet training run.

| Question | Smallest useful run |
| --- | --- |
| Can the code load and repeat? | Quick twice in fresh processes plus the affected edge cases |
| Does a loop save time? | Matched inputs and Quick, then one Mixed batch for viable candidates |
| Does faster simulation improve PPO? | Learn from the same checkpoint, with normal saving and a separate check |
| Is the final choice safe across ships? | Untimed Coverage and Long plus the D18 checks, then timed Mixed and Learn on the selected implementation and control |

Repeat timed comparisons as below. Expensive correctness panels need
repeat and worker-order evidence, without the extra timing repetitions.
Use resumable per-job records for sweeps, matching the complete manifest
before reusing any result. Never combine cached timings into a fresh run.

### Timing and decisions

1. Use a monotonic high-resolution clock. Time from dispatch through the
   final result in input order. Separately time process startup, assets,
   opponent selection, inference, serialization, learning, checks and
   saves. Synchronize CUDA at measurement boundaries. Measure real
   iteration wall time, since the existing `fly_seconds` includes setup
   and `learn_seconds` excludes later checks and saves.
2. Separate profiling, traces, shadow validation and timing. Profile inside
   a worker. Keep a one-worker comparison and a fixed production-size
   comparison (historically 24, verify on this host). Hold power, load,
   priority and thread counts steady. Record cold startup and one untimed
   warmup per arm. Alternate AB/BA on identical inputs, starting with
   three pairs for screening. Confirm contenders with at least five pairs
   on a representative workload, including both orders. Do not discard
   slow runs without a recorded external cause and rerun of the pair.
3. Report paired elapsed seconds, frames/s, decisions/s, samples/s,
   fights/s, total frames and trainable samples, worker tail times and
   peak parent/worker memory. Include device memory for learning, pause
   latency and compile time where relevant. Separate hot and cold results.
   Compare fixed panels by **total** time and publish per-ship results.
   Throughput gain is `A/B - 1` for equal work, time saved is `1 - B/A`.
   Report median paired ratios, spread and paired 95% intervals (resample
   whole run pairs with a recorded seed, never individual frames). Treat
   few pairs as low confidence. For changed trajectories also compare
   fixed input traces and per-frame costs to distinguish cheaper arithmetic
   from easier battles.
4. Estimate the upper bound before a costly prototype. For exclusive time
   share `p` and local speed ratio `s`, estimated overall speedup is
   `1 / (1 - p + p/s)`. Include conversion, allocation, startup and data
   movement. Do not add overlapping profile percentages or multiply
   isolated wins. Compare the combined result directly with R.
5. Prefer the simplest approach with repeatable gains. As planning defaults
   seek at least 2% lower representative fight time for a new code path
   and 5% for an extra runtime/toolchain across its combined uses.
   These guides can be revised with evidence. Confirm gains beyond
   control noise. Recheck a slowdown above 5% on a ship, peak memory
   growth above 10%, or slower cancellation before adoption. Justify
   exceptions with actual time saved, resource costs and maintenance.
   If noise obscures the result, repeat up to ten pairs or mark it
   inconclusive and keep the control. Never trade correctness for speed.

## Numerical agreement

**Within one configuration, require exact replay.** Fix the code, assets,
numerical mode, compiler, dependency stack, hardware, device and learner
thread settings. Given the same inputs, seeds, pool and starting state,
repeat in fresh processes, reuse a warm worker, and change the number
and completion order of fight workers. Require identical ordered results,
even after a pause and replay from the same save. Compare canonical data,
excluding elapsed time, paths, process IDs and file timestamps. Compare
loaded tensors and optimizer state independently of checkpoint encoding.

**Between configurations, measure the difference.** Use exact digests for
pure refactors. Permit small arithmetic changes from dependency upgrades,
native operations or reduced precision only when identified, bounded and
reproducible. No requirement for universal bit equality across Python
versions, devices or old pilots. [PyTorch's reproducibility guidance](https://docs.pytorch.org/docs/stable/notes/randomness.html)
explains the device and version limits. Test CPU and CUDA repeatability
independently.

- For numerical experiments feed both implementations the same recorded
  pre-step states and controls. Compare raw outputs before rounding for
  storage. Report max, P99, RMS and signed bias by field, units and dtype.
  As initial review limits use `abs(error) <= 1e-5 + 1e-5 * abs(reference)`
  for normalized features, 0.01 arena pixel for a single position update
  (shortest wrapped distance) and 0.001 pixel/tick for velocity. Use
  circular error for angles. Specify limits in advance for other changed
  quantities. Investigate outliers and cancellation. Retain wider
  intermediates where needed. Do not widen a limit just to pass a run.
- Counts, indices, bitsets, order, RNG consumption on the same branch,
  tick timers, visibility, protected states, accounting and legal actions
  stay exact. Exercise both sides of every affected threshold. A rounded
  last battery point already affected [Utwig](SHIP_MECHANICS_AND_DEFENSE_SPEC.md#11-utwig-battery-and-pilot-diagnosis).
  Keep exact comparisons or wider math where rounding can bypass a rule.
  A world-coordinate float32 near 8,000 has spacing about 0.00049 pixel.
  Repeated integration, cancellation, floor and mask rounding matter
  more than the display resolution.
- Then fly without forcing actions. For each mismatch class find the first
  divergence, including the input and decision margin. Distinguish a tiny
  change flipping a near tie from a changed algorithm. Count diverging
  fights and first divergent ticks. Do not compare later positions to a
  one-step tolerance once paths split. Check for accumulated drift on Long.
  Screen the fixed panels for paired changes in harm dealt/taken, deaths,
  action mix, contacts, pace, survival and sample counts by family and
  strength. Weight cells equally. Reproduce suspicious shifts on held-out
  seeds. Reject unexplained differences, biased drift, missed contacts
  or changed mechanics. Preserve an edge case as a regression test.
- In each adopted mode the compact arena and normal game must agree on
  gameplay given the same active state, draws and controls. Test D18's
  24/48/72/96/120 Hz cases, audio/effects toggles and compact/full masks.
  Keep intended arena opening and replacement differences. Use the same
  computation for battle, training, copy and evaluation wherever shared.
  No silent switching or mixing of backends within a session or pool.
- Prefer float32 for a measured benefit in arrays, bandwidth or arithmetic.
  Try float64 as a control. Keep integral frame timing and existing
  float16 trajectory storage separate from simulation precision. Avoid
  fast-math, unordered reductions, accidental fused operations, signed
  overflow and platform-dependent integer widths. Record flags and test
  boundary inputs on release optimization settings.

## Implementation phases

### Phase 1. Resolve dependencies and prepare the upgrade

Inventory both environments before changing either. From the repository
root use `py -0p`, each interpreter's `-VV`, `-m pip list`, `-m pip check`
and `-m pip freeze --all`. Verify imported module paths and versions
(including SDL), CPU features, RAM, free disk, GPU/driver, Torch CUDA
runtime, supported architectures and a real tensor operation. Check
Visual Studio Build Tools with the C++ x64 compiler and Windows SDK,
including discovery from a normal shell. Save private rollback inventories.

Recheck these local metadata readings from 2026-12-14 at execution.

| Folder | Python | Torch | NumPy | Pygame distributions |
| --- | --- | --- | --- | --- |
| `.venv` | 3.12.2 | 2.5.1+cu121 | 2.0.2 | pygame 2.6.1 and pygame-ce 2.5.2 |
| `.venv-cpuai` | 3.13.7 | 2.7.0+cpu | 2.5.1 | pygame-ce 2.5.2 |

The CUDA requirements instead pin 2.7.0+cu128 and NumPy 2.5.1. The host
reported an RTX 3090, compute capability 8.6, 24 GiB and driver 610.88.
Two Pygame distributions can share an import name. Use only pygame-ce
in the fresh project environments. Do not uninstall one over the other.

1. Resolve the newest mutually compatible **stable** Windows x64 stack
   at execution. Start at the newest standard GIL-enabled
   [CPython release](https://www.python.org/downloads/windows/) and
   test the latest patch of successive supported minors. Prefer a common
   Python and Torch release across CPU and CUDA, plus matching NumPy,
   pygame-ce, Cython, setuptools, wheel, pip and PyInstaller. Check actual
   [Torch wheels](https://download.pytorch.org/whl/torch/) and
   [CPU/CUDA installation combinations](https://pytorch.org/get-started/previous-versions/).
   Use official indexes and the correct wheel per backend. Test imports,
   ABI, driver and hardware support. Keep the GPU driver and system
   defaults unchanged. Document a necessary version split or pin.
2. Use disposable environments and [pip resolution reports](https://pip.pypa.io/en/stable/cli/pip_install/)
   (`--dry-run --ignore-installed --report`), then install and exercise
   the candidates. Check binary wheel availability before switching.
   Include a tiny standalone Cython compile, import and call in a clean
   child using the selected MSVC toolchain. Scope new interpreters and
   tools to the project or user where possible. Follow actual host
   approval requirements for downloads and system installs.
3. Add `requirements-native.txt` with exact Cython and extension tool
   pins. Keep runtime, packaging and optional profiling/JIT
   dependencies separate. Plan exact CPU/GPU pins and repeatable install
   commands, including transitive versions in the run record. Never
   require Cython at game startup. Keep optional comparison tools from
   forcing a production downgrade.

**Finish** with a tested version matrix, specific compatibility failures,
the dependency file, setup notes, space estimates and rollback instructions.
Keep both active paths available for E0. No package build.

### Phase 2. Capture the original speed and outputs

Create `work/ppo/training_performance.py` with `python -m work.ppo.training_performance`
as the entry, a Windows spawn guard, and the isolation and artifacts above.
Start with `--panel quick|mixed|empty`, `--ship`, `--workers`, `--repeats`,
`--run-id`, `--fixtures` and `--backend python`. Add other panels and
modes in the phases that use them. Keep fixture generation independent
of the production model directories. Make results regenerable from the
manifest. Record a working PowerShell invocation in the log.

Implement this first invocation in phase 2. With no fixture path, generate
the fixtures in the new run directory and print the path for the other arm.

```powershell
.\.venv\Scripts\python.exe -m work.ppo.training_performance --panel quick --workers 1 --repeats 2 --backend python --run-id e0-quick
```

Verify job counts, seeds, all three controller branches, sample shapes,
job order, no writes to live data and stable digests on a repeated Quick
run. Save a small paired input trace including raw observations so that
phases 3 and 4 can investigate drift before the full phase 5 diagnostics.
Capture E0 Quick in both interpreters and Mixed on the main one,
plus at least one full CPU batch. Run the original source suites. Record
any pre-existing failures and keep E0 unchanged. If an original
stack is unusable, preserve the import error and use a separately labelled
reconstruction if feasible.

**Finish** with a repeatability and timing noise estimate, frozen E0 inputs
and evidence each environment can now be upgraded independently.

### Phase 3. Upgrade the CPU environment

Update `requirements-cpuai.txt`, shared packaging pins in
`requirements-build-tools.txt` and any duplicate build-tool reference in
`requirements-build.txt`. Update [PACKAGING.md](../PACKAGING.md) and
`tests/test_cpuai_build.py` with each pin change. Assert the intended wheel
source, backend, exclusions and version agreement. Keep build tools free
of Torch and preserve the plain build's NumPy and Torch exclusions.

For both upgrades, verify the resolved absolute project paths and check
for users of the environment. Keep its old directory intact as a uniquely
named, ignored rollback copy on the same volume. Never delete a working
environment or terminate a user's training. Recreate at the **final path**
with the chosen base Python and tested pins. [Virtual environment scripts](https://docs.python.org/3/library/venv.html)
can embed absolute paths. For rollback, set the failed candidate aside,
restore the old directory to its original path, revert only the phase's
associated changes and verify imports. Retain old base interpreters.
Keep generated environments and native artifacts out of Git.

Do this first for `.venv-cpuai`. Verify `sys.executable`, prefixes, imports,
`pip check`, only pygame-ce, CPU Torch without CUDA, NumPy exchange,
one gradient update, checkpoint save/load, spawned Quick, an extension
probe and source tests. Fix compatibility at its cause. Compare the same
E0 CPU batch to E1 under the numerical rules.

**Finish** with the CPU paths, pins, full suite counts and before/after
measurements. Keep the main environment unchanged.

### Phase 4. Upgrade the CUDA and development environment

Repeat phase 3 for `.venv`. Update `requirements.txt`, the build requirements
and setup notes, keeping `runGPU.cmd`, `runalltests.cmd` and the documented
interpreter paths working. Verify the actual GPU name, Torch build,
`torch.cuda.is_available()`, device allocations, a synchronized forward
and backward pass, optimizer update, saved model reload and worker startup.
Exercise a small private PPO update on CUDA. A CPU fallback cannot pass
the CUDA check. Keep Torch access through `src/training/torch_backend.py`.

Repeat the E0 panels and both source suites. Separate environment changes
from any compatibility edits and record the source revisions. If a wheel
fails, retry the next compatible stack from phase 1 and align shared pins.

**Finish** with E1 comparisons, actual installed inventories, tested setup
commands for both environments and any remaining compatibility issues.

### Phase 5. Build the deterministic fight replay checks

Extend the runner with Coverage, Long and an untimed `--verify` mode.
Hash canonical per-job arrays (field names, presence, dtype, shape and
ordered bytes) for `Fight.observations`, actions, rewards, ends, final
observation, quiet cost and optional taken harm. Include copy labels,
deployment rows, match inputs and ordered scores. Add short diagnostic
traces of raw observations before standardization, chosen controls,
visible progress, ordered state, contact pairs, ledger and RNG state.
Use stable occurrence numbers for objects. Never hash memory addresses.

Compare fresh, warm, reverse dispatch restored to input order, different
hash seeds, one and many workers, and abandoned then retried jobs. Preserve
normal dispatch order outside the diagnostic. Report the first mismatching
job/frame/field and save its replay. Add tests that deliberately perturb
one value, order and an RNG draw. Fix actual simulation nondeterminism
before using these results as a control. Exercise compact versus full
game equality on a small D18 sample now and the full matrix in phase 23.

**Finish** with repeatable Python Quick and one full production batch,
a demonstrated mismatch diagnostic and targeted arena, entry, warp,
Original, deployment, PPO and league tests.

### Phase 6. Make learning and resume repeatable

Trace `ppo/learner.py`, `trainer.py`, `league.py`, `schedule.py` and
`service.py`. Check how `fit_copy`, critic initialization, minibatch
`randperm`, learner reconstruction, opponent scoring and time-derived
exploiter seeds behave across a pause. The current `update` accepts a
generator but `iterate` need not supply one. A fixed fight seed by itself
does not prove the learner repeats.

Use explicit, versioned seed derivation or persist the necessary RNG states
and restore them before their next use. Keep independent ranges and streams
for main, copy and exploiters. Give each new exploiter a reproducible
identity from the run and its logical sequence, stable even before its
first save. Keep timestamped filenames out of decisions. Preserve D8's
pool membership and score updates. Configure deterministic Torch operations
and required device settings before initialization in the training process.
Diagnose unsupported operations, thread dependence and costs. Keep game
startup independent of Torch. Version affected saved state and detect
incompatible resumes before changing files.

Test fresh copy, critic warmup, a real policy update, an exploiter start,
a pause before save and continued versus restored training in private
small fixtures. Compare model, critic, optimizer, scores, next draws and
next sample hashes in independent CPU runs and independent CUDA runs.
Use `test_ppo_training.py`, `test_ppo_league.py` and session tests.

**Finish** with the repeatability evidence, overhead against E1, limitations
by device and a reproducible checkpoint for Learn. If one device cannot
repeat, isolate the failing operation and keep that mode unqualified.

### Phase 7. Profile the upgraded reference

Complete the Learn panel and phase timing. Generate a temporary realistic
copy with the production copy path, separate from the E0 fixtures. Restore
one saved set of weights for comparisons. Measure full-length fights and
a post-warmup policy update. Include copy, uncached/cached evaluation,
checkpoint cost, pause and worker shutdown in separate measurements.
Establish R on both stacks.

Profile representative serial worker fights with `cProfile` and
`pstats` or a compatible sampling profiler. Measure allocations in a
separate pass. Instrument multi-worker stages lightly, measuring overhead.
Split observation context from encoding, Coded/Original from neural
inference, world bookkeeping from object updates, collision candidate
selection from exact testing and responses, learner from result transport.
Attribute nested toroidal calls once. Break down by ship, controller,
object count, phase and worker. Verify how often small grid masks apply.

**Finish** with ranked exclusive costs, call counts, allocations, saturation,
tail time, Amdahl estimates and specific functions to try in later phases.
Save an A/A paired noise run. Explain how much faster a local function
would need to be to matter. Keep the four requested modules in the tests.

### Phase 8. Measure straightforward Cython compilation

Build disposable versions of each requested file as-is under its original
import name in an isolated source tree. Try each in turn and the combination.

| File under `src/` | Inspect |
| --- | --- |
| `training/observation.py` | Context, ship blocks, slot ranking and encoding |
| `Battle/collisions.py` | Phase dispatch, masked pairs and Python callbacks |
| `Battle/world.py` | Snapshot classification, iteration and updates |
| `toroidal.py` | Wrapped deltas and small helper call overhead |

Use the [Cython compilation guide](https://cython.readthedocs.io/en/stable/src/userguide/source_files_and_compilation.html).
Disable unintended annotation-based narrowing for the initial control.
Generate the annotated HTML outside `src`. Verify module origins in the
parent and every spawned process, using real assets and no installed
lookalikes. Record compile errors, any minimal compatibility shim as a
separate variant, tests that rely on patchable Python methods, and Python
operations that remain in the generated code.

**Finish** with per-file Quick and one Mixed batch for viable builds,
combined timing, digests, binary sizes, clean/unchanged/one-file rebuild
seconds and an explanation of losses. Keep the source checkout free of
in-place binaries. Use these builds only for comparison.

### Phase 9. Test a Python-only optimization

Use phase 7 to select one high-cost loop and test a change without a new
dependency. Examples include reusing viewer-independent context without
leaking delayed objects, reducing temporary tuples in slot ranking,
or avoiding repeated capability queries within a stable frame. Verify
existing D17 reuse before adding a cache. Compare against an equally
optimized Python loop in later native experiments.

**Finish** with a before/after profile, allocation counts, exact replay
and paired full-batch timing. Carry forward a simple winner even if
the native experiments later lose.

### Phase 10. Test native wrapped geometry

Create a small optional Cython extension for typed wrapped deltas and
distance in a private namespace. Keep `src/toroidal.py` as a Python
reference and public API. Use typed scalar inputs and a C-level interface
that later loops can call without allocating a Python list on every pair.
Compare a Python-callable wrapper to one batched caller and to Python
alone. Measure copies at the boundary. Start with double precision.
See [Cython's typing examples](https://cython.readthedocs.io/en/stable/src/quickstart/cythonize.html).

Create a standalone development command in `work/ppo/` for building these
extensions only. Put generated C, HTML, objects and binaries in ignored
directories outside `src`, separate by Python ABI, architecture, source,
compiler and flags. Add ignore rules where necessary. A clean checkout
must work without Cython, a compiler or generated files. Limit native
activation to the isolated runner until phase 11.

Test seams on each axis, exact ±half-arena ties (strict `>`), both sides
of ties, negative modulo, coincidence, custom sizes, midpoint switching,
view bounds and asteroid respawn. Preserve current list shapes and
Python rounding. Validate malformed inputs before entering unsafe loops.

**Finish** with standalone and in-caller times, cache rebuild timings,
replay results and the minimal reusable interface. A slow wrapper may
still justify an internal inline helper for phase 12.

**D20 follow-up.** Test the C library distance separately in the
private runner. The original comparison kept Python rounding, which
left the faster arithmetic untested in fights. Allow up to two float64
ULPs on finite arena distances in this trial. Require unchanged seam
ties, spawn clearance, gravity and range decisions, including adjacent
inputs on both sides of the actual thresholds. Keep the exact wrapper
as a separate control.

### Phase 11. Select one backend safely and identify the game

Keep one Python implementation and a narrow optional accelerator.
Design a testable selector with `python`, `native` and `auto` modes.
Use Python by default in development. Force requests in tests and
benchmarks. Fail clearly when forced native is unusable. Auto resolves
once at startup and can use Python before work begins. Report the
selected mode, actual binary identity and fallback reason. Never compile
at import, load from the current working directory by accident, shadow
a source module, or suppress errors inside a selected kernel.

Validate a build manifest against the source/dependency digests, Python
ABI, architecture, backend version and flags. Propagate the selected mode
and precision to the game, training process and spawned workers. Reject
mismatched children before accepting results. Keep optional imports lazy.
For a rejected Cython route keep the comparison mechanism in the runner
and implement only identity changes needed by adopted modes.

Use `trainer.game_fingerprint` and `game_changed` for baseline cache
invalidation and consistency within a running group of fight workers.
Include simulation dependencies, the numerical contract and the code
actually loaded. Identify evaluation panels independently of the build.
From 2026-12-14, source and executable changes must never disqualify
pilots, hide their scores or block resuming saved training. This
supersedes the original portability proof and prevents a UI edit from
invalidating a fleet. See [PPO D7, D12 and D20](PPO_TRAINING_SPEC.md).

**Finish** with source tests for missing/stale/wrong binaries, explicit
fallback, mismatched children, cache invalidation, cross-build resume
and release eligibility using temporary fixtures only. Record cache keys
and the exact commands to force each mode.

### Phase 12. Accelerate observation encoding

Measure `build_observation_context`, `_context_for_viewer`, `_ship_block`,
`_write_object_slots`, `_nearest_objects` and `_encode_object_slot`.
Prototype one typed loop across occupied slots for deltas, bearings,
relative velocities and projection. Compare gathering numeric fields once
and filling a contiguous output with the current list path. Include sorting,
packing, clearing empty slots and conversion to `PilotWeights.standardize`
in timing. Start with wider intermediates. Keep the public list API where
callers expect it. Prevent reused buffers from mutating saved frames.

Test both viewers, hidden and delayed objects, full ordering key and
stable ties, omitted attacks, duplicate references, empty slots, readiness,
planet inputs, cloak, replacement and rebirth. Keep progress once per
viewer/frame. Original uses its own zero-delay `encode_observation`.
Check observations before float16 storage. Run training observation,
perception, warp, Original, baseline and pilot network suites.

**Finish** with calls, allocations and time per observation, conversion
cost, replay traces and a real batch gain or a documented rejection.

### Phase 13. Compare NumPy and a JIT on the same calculation

Use the phase 12 slot loop or one hotter numerical loop from phase 7.
Compare optimized Python, typed Cython where available, [NumPy array
operations](https://numpy.org/doc/stable/user/basics.broadcasting.html)
with preallocated outputs and a serial Numba `njit` implementation
without fast math. Use identical inputs, types, edge cases and return
formats. Include typical small groups and dense cases. Measure collection
of fields from Python objects and conversion back. Time cold compilation,
warm execution, cache hits and simultaneous Windows worker starts.

Check [Numba's supported versions](https://numba.readthedocs.io/en/stable/user/installing.html)
in a disposable environment. On incompatibility, use a separate supported
stack with its own control for exploratory comparison. If infeasible,
record the wheel or compiler failure and still compare NumPy. No JIT
dependency in the game without repeatability, worker memory and packaging
evidence. Preserve the plain build without NumPy.

**Finish** with break-even group sizes, peak memory across workers and
an end-to-end comparison for promising variants. Select one simple
implementation. Keep research-only code outside production imports.

### Phase 14. Evaluate float32 and mixed precision

Run a controlled dtype comparison on the winning numerical loop.
Hold the algorithm fixed. Try float64 intermediates, float32 buffers with
wide accumulators, then float32 arithmetic. Test single-step movement in
isolation if positions are a measured cost. Benchmark native operations
over a typed buffer to avoid per-scalar Python conversion overhead.

Follow [numerical agreement](#numerical-agreement). Add finite-value,
near-zero, large-coordinate, long integration, threshold and tie tests,
including Utwig, gravity boundary seed 533074, contact tangency and timer
expiry. Record precision at each boundary, including existing float32
standardization and float16 recording. Keep double or integral operations
where narrowing fails or provides no practical benefit. Apply the same
test to any new reduced-precision kernel in later phases.

**Finish** with a field-by-field precision table, error distributions,
first divergences, paired behavior and speed results, and one versioned
choice shared by play and training.

### Phase 15. Optimize collision candidate selection

Profile `Battle/collisions.py` and `Battle/collision_spatial_index.py`.
Test typed `_swept_bounds`, `_axis_mask`, `swept_cell_masks` and the
`_dispatch_masked_pairs` loop as one small-frame path. Measure the
cost of extracting masks versus skipped Python calls. Keep response
handlers in Python. Reread changed memberships after a response.

The default axes have 63 cells. The current Python intermediate
`((1 << count) - 1) << start` can exceed 64 bits before wrapping.
Split a wrapped span into two safe unsigned ranges before shifting.
Guard negative indices, full coverage, the last bit and unsupported grid
sizes. Keep the bucket and brute-force paths, intangible contacts and
the original phase, duplicate and stop-after-handled rules.

Test 21, 22 and 23 objects, seam sweeps, dense cells, animated bounds,
movement during a response, lasers and area targets. Compare ordered
contacts and final states to brute force and use shadow validation.
Benchmark normal training distributions plus
`python benchmark_collision.py --counts 50,150,300 --warmups 2 --iterations 7`.
Time with diagnostics off.

**Finish** with differential collision tests, candidate and exact call
counts, sparse/dense medians and P95, and Mixed batch evidence.

### Phase 16. Optimize exact collision geometry

Use `Battle/collision_geometry.py` to isolate one expensive calculation
among `swept_paths_can_overlap`, `swept_overlap_positions`,
`sample_laser_mask_hit` and `segment_circle_intercept`. Test a typed
numeric loop or a cheaper conservative rejection. Keep Pygame's mask
operations, rounding, sample spacing, contact location, nearest-hit order
and frame-local cache invalidation. Compare against the original geometry
directly. Brute force alone shares the exact tests and cannot expose a
mistake in those tests.

**Finish** with fixed and randomized comparison cases including tunneling,
seams, tangencies, stationary objects, rotation blocking and ties. Run
collision geometry, physics, pipeline and response tests and a real batch.

### Phase 17. Reduce world bookkeeping

Measure `Battle/world.py` methods `frame_snapshot`, `collision_snapshot`,
`update_objects` and cleanup separately from time inside `obj.update()`.
Compare Python classification with fewer temporary sets/lists against a
typed classification pass. Reuse immutable category combinations or
scratch space only where lifetime tests prove safety. Avoid persistent
secondary indexes. Never substitute the pre-update snapshot for the
post-update snapshot.

**Finish** with `test_world.py`, collision and battle tests covering
add/remove, repeated objects, same-tick spawns, exclusions, entry stamps,
death, separation, ledgers and held snapshots. Report allocations, small
and large world costs, replay and full batch impact.

### Phase 18. Optimize Coded predictions

In `training/baseline/threats.py` compare `threat_path` and
`first_contact` with a typed scalar rollout. Include the relevant
`flight.py` gravity and thrust functions and `observation_view.py`
extraction only as needed. Compare with a Python alternative such as
sharing repeated inputs for a single decision. Straight paths already
have reuse. A homing path depends on the proposed move. Preserve timesteps,
steering, detection horizon, tie order, damage ranking and dodge release.

**Finish** with prediction and action comparisons against fixed observations
and full fights with KzerZa, Orz, Chenjesu and Androsynth. Run baseline,
fighter interception, deployment and copy tests. Report impact on Coded
decisions, copy generation, Empty and Mixed separately.

### Phase 19. Test Original and a remaining simulation hotspot

Profile Original separately in `training/original/cyborg.py`,
`geometry.py` and `ships.py`. Try one measured improvement in repeated
bearing, `intercept`, `contact` or `can_hit` calculations. Keep side-specific
random streams, memory across decisions, reset behavior and zero-delay
observation. Compare raw decisions and RNG traces on fixed inputs.
Use `test_original.py`, `test_battle_ai.py` and league tests.

If Original has negligible impact, use the experiment budget for the
highest remaining simulation cost from the latest profile. Candidates
include per-object movement, `Battle/battle.py` frame setup, compact
resource loading, `training/visible_progress.py`, `baseline/deployment.py`
or `training/event_ledger.py`. Choose one change. Preserve event order,
active frames and harm accounting. Document any other candidates for later.

**Finish** with the choice justified by exclusive time, a focused comparison,
Original and neural opponent timings and a representative Mixed result.

### Phase 20. Tune worker and thread counts

Keep the same fights, per-fight seeds and returned order. Test one worker,
physical core count, an intermediate count and logical core count after
detecting the machine topology. Compare the existing single-threaded
worker BLAS setup against a controlled alternative if useful. Verify
actual thread counts. `trainer.open_pool` loads Torch before setting
worker defaults. Do not accidentally constrain the CPU learner or start
Torch/CUDA in fight workers. Preserve below-normal priority, Windows QoS,
one outstanding fight per worker, abandonment polling and progress.

**Finish** with a table of worker count, wall time, saturation, memory,
P95 job length, last-worker delay, cancellation and learner time. Repeat
the best case on CPU and CUDA training. Keep a portable default or a
documented option if hardware-dependent. No permanent machine tuning.

### Phase 21. Reduce sample recording and transport overhead

Measure `RecordingPilot.decide`, `fight`, `CopyRecorder`, array stacking,
pickling and `FightPool.fly`. Compare a preallocated per-fight buffer
trimmed to valid rows with today's list and stack. Include result transfer
and parent assembly. If transport is material, compare a bounded shared
memory buffer on a small isolated panel. Size it from workers and horizon.
Use explicit ownership, length, generation and completion. Handle pause,
exceptions, worker death and cleanup on Windows. Keep the simpler path if
copies are cheaper. No per-frame interprocess round trips.

**Finish** with equivalent ordered arrays and scores, tests for zero samples,
several lives, truncated bootstrap, optional taken harm, partial writes and
abort/resume. Record bytes per fight, allocations, throughput and repeated
Long memory use. Reject leaks or unbounded queues.

### Phase 22. Test the learner and inference alternatives

Reprofile the faster simulator. Use `training/pilot_network.py`,
`ppo/learner.py` and `ppo/rollout.py`. Time worker standardization,
NumPy matrix products, host/device copies, `advantages`, minibatching and
updates. Test one leading alternative where it matters, for example a
typed backward GAE loop with exact life boundaries, fewer concatenations
or cached contiguous weight layouts. If GPU learning dominates, compare
an isolated supported Torch compilation experiment including startup,
recompilation and determinism. Keep unsupported JITs out of production.

Check the unchanged teacher penalty, discounts, advantage normalization,
KL stopping, terminal versus cut-off bootstrapping, critic warmup, action
draws and sample order. Compare inputs, losses, gradients, optimizer
state and the next policy step with the phase 6 controls. Repeat from
identical saves. Keep the game and fight workers free of new Torch imports.

**D20 follow-up.** Treat first-epoch reuse of frozen teacher log
probabilities as an explicit float32 numerical experiment. GEMM batch
shape and row position can change rounding. On identical standardized
rows require finite values, absolute log probability error at most
`1e-5 + 1e-5 * abs(reference)`, probability error at most `1e-5` and
absolute mean probability change per action below `1e-7`. Report
changed top choices and inspect their margins. These limits apply to
the teacher, before downstream policy updates amplify differences.
Require exact replay within each mode and exact input fights, score
accounting, teacher weights, critic and critic optimizer across modes
for the first update. Investigate any changed stopping decision.
Measure whole Learn time independently per device, using the 2% guide.
The original exact-refactor result remains on record.

**Finish** with separate CPU and CUDA Learn results, including a post-warmup
update, and the overall iteration gain. No PPO retuning or inference
batching that delays a decision.

### Phase 23. Select and verify the integrated implementation

Freeze the best combination. Remove dormant production experiments and
measure against R, the last accepted control and E0 where comparable.
Turn each expensive optional component off in turn to identify redundant
wins. Use Mixed including held-out seeds, Empty, Long, Coverage and Learn.
Run the full D18 comparison across all five display rates with 25 scripted
pairings at each rate, up to 120 ticks or first death. Add targeted entry,
asteroid and replacement cases. Test cold and warm caches, a real pause,
restart, copy and exploiters in temporary data. Verify both modes and both
source suites. Document observed fallback behavior without native binaries.

**Finish** with a tracked decision table for each route, measured combined
speed and uncertainty, numerical evidence, hardware and memory limits,
setup and rollback instructions. Estimate hours saved for a stated run
including check cadence, copies and exploiters. Mark unmeasured components
explicitly. Calculate break-even training time from extra setup/build
seconds divided by the measured fraction of wall time saved. Do not
claim a fleet result from simulation-only runs. Leave fleet restart to
the user.

### Phase 24. Integrate release configuration and documentation

Only integrate winning extensions. Update `build.ps1`, the relevant
`StarAI*.spec` files, requirements, `PACKAGING.md` and static tests.
Keep the three existing build commands. Prepare extensions for the selected
interpreter before release selection and analysis. Keep incremental native
artifacts separate from PyInstaller's clean directories. Include matching
binaries and [hidden imports](https://pyinstaller.org/en/stable/when-things-go-wrong.html#listing-hidden-imports)
where needed. Make intended release mode explicit. Keep Cython and the
compiler off end-user machines. Keep plain StarAI independent of NumPy
and Torch. Preserve CPU-only and CUDA distinctions and required notices.
Document how to train from source with the winning mode and how to disable it.

**Finish** with static configuration tests including `test_cpuai_build.py`,
source mode and spawned-worker checks, standalone extension clean,
unchanged and single-edit times. No application builds. If no extension
won, document that result and keep packaging simple.

### Phase 25. Scheduled packaging verification only

Run only on an explicit request for **packaging verification**, separately
from routine phase work. Use the repository's scheduled procedure for
plain, CPU AI and GPU training on Windows. Respect its release-pilot
selection and output paths. Use isolated test data and protect existing
release selections. Verify the binaries under test for the replay
independently of pilot eligibility. Confirm missing-import
handling, plain startup without AI dependencies, CPU/CUDA selection,
Default pilot manifest and child processes. Exercise a short private
training step, pause and resume in both AI packages and compare a fixed
replay with the corresponding source configuration.

**Finish** with actual clean and incremental release times, extension
overhead, distribution size, startup and packaged replay results. Compare
to equivalent builds without the extension where available. Report
failures per flavor. Leave this phase pending until explicitly requested.
