# Training performance progress

**Complete** — See the [integrated results](TRAINING_PERFORMANCE_INTEGRATION.md)
and the [Windows verification](#phase-25--scheduled-packaging-verification).
The [follow-up on pilot eligibility](#keep-trained-pilots-across-builds)
supersedes the build restrictions in the phase 11 and 25 records.

Read the [specification](TRAINING_PERFORMANCE_SPEC.md) and
[PPO D20](PPO_TRAINING_SPEC.md#d20-reproducible-training-performance).
Smaller consecutive phases may share a chat at your discretion. For each
phase, update its row, add its handoff below and move the next-chat link.
Use **Measured, kept**, **Measured, rejected**,
**Inconclusive**, **Complete** or **Blocked** as appropriate. Explain
incompatibilities, deferred work and changes of direction. A rejected
optimization does not require another chat to undo.

| Phase | Scope | Status | Evidence to leave |
| ---: | --- | --- | --- |
| 1 | [Resolve dependencies and prepare the upgrade](TRAINING_PERFORMANCE_SPEC.md#phase-1-resolve-dependencies-and-prepare-the-upgrade) | Complete | [Tested pins, setup and rollback](TRAINING_PERFORMANCE_SETUP.md) |
| 2 | [Capture the original speed and outputs](TRAINING_PERFORMANCE_SPEC.md#phase-2-capture-the-original-speed-and-outputs) | Complete | [E0 measurements and replay inputs](#phase-2--capture-the-original-speed-and-outputs) |
| 3 | [Upgrade the CPU environment](TRAINING_PERFORMANCE_SPEC.md#phase-3-upgrade-the-cpu-environment) | Complete | [CPU install and E1](#phase-3--upgrade-the-cpu-environment) |
| 4 | [Upgrade the CUDA and development environment](TRAINING_PERFORMANCE_SPEC.md#phase-4-upgrade-the-cuda-and-development-environment) | Complete | [CUDA install and E1](#phase-4--upgrade-the-cuda-and-development-environment) |
| 5 | [Build the deterministic fight replay checks](TRAINING_PERFORMANCE_SPEC.md#phase-5-build-the-deterministic-fight-replay-checks) | Complete | [Repeatable fights and mismatch diagnostics](#phase-5--build-the-deterministic-fight-replay-checks) |
| 6 | [Make learning and resume repeatable](TRAINING_PERFORMANCE_SPEC.md#phase-6-make-learning-and-resume-repeatable) | Complete | [CPU and CUDA replay and costs](#phase-6--make-learning-and-resume-repeatable) |
| 7 | [Profile the upgraded reference](TRAINING_PERFORMANCE_SPEC.md#phase-7-profile-the-upgraded-reference) | Complete | [Python control R and ranked costs](#phase-7--profile-the-upgraded-reference) |
| 8 | [Measure straightforward Cython compilation](TRAINING_PERFORMANCE_SPEC.md#phase-8-measure-straightforward-cython-compilation) | Measured, rejected | [Per-module Cython results and build costs](TRAINING_PERFORMANCE_CYTHON.md) |
| 9 | [Test a Python-only optimization](TRAINING_PERFORMANCE_SPEC.md#phase-9-test-a-python-only-optimization) | Measured, kept | [Observation reads and new Python control](TRAINING_PERFORMANCE_PYTHON.md) |
| 10 | [Test native wrapped geometry](TRAINING_PERFORMANCE_SPEC.md#phase-10-test-native-wrapped-geometry) | Measured, rejected | [Typed geometry and replay](TRAINING_PERFORMANCE_GEOMETRY.md), [D20 distance reassessment](TRAINING_PERFORMANCE_GEOMETRY.md#d20-reassessment-of-c-distance) |
| 11 | [Select one backend safely and identify the game](TRAINING_PERFORMANCE_SPEC.md#phase-11-select-one-backend-safely-and-identify-the-game) | Complete | [Selection, identities and replay](#phase-11--select-one-backend-safely-and-identify-the-game) |
| 12 | [Accelerate observation encoding](TRAINING_PERFORMANCE_SPEC.md#phase-12-accelerate-observation-encoding) | Measured, rejected | [Slot projection, conversion and flight comparisons](TRAINING_PERFORMANCE_SLOTS.md) |
| 13 | [Compare NumPy and a JIT on the same calculation](TRAINING_PERFORMANCE_SPEC.md#phase-13-compare-numpy-and-a-jit-on-the-same-calculation) | Measured, rejected | [Array costs, break-even sizes and worker starts](TRAINING_PERFORMANCE_ARRAYS.md) |
| 14 | [Evaluate float32 and mixed precision](TRAINING_PERFORMANCE_SPEC.md#phase-14-evaluate-float32-and-mixed-precision) | Measured, rejected | [Precision, error, timing and decision changes](TRAINING_PERFORMANCE_PRECISION.md) |
| 15 | [Optimize collision candidate selection](TRAINING_PERFORMANCE_SPEC.md#phase-15-optimize-collision-candidate-selection) | Measured, rejected | [Typed masks, ordered contacts and full batch costs](TRAINING_PERFORMANCE_MASKS.md) |
| 16 | [Optimize exact collision geometry](TRAINING_PERFORMANCE_SPEC.md#phase-16-optimize-exact-collision-geometry) | Measured, rejected | [Swept contacts, impact and fight comparisons](TRAINING_PERFORMANCE_SWEEPS.md) |
| 17 | [Reduce world bookkeeping](TRAINING_PERFORMANCE_SPEC.md#phase-17-reduce-world-bookkeeping) | Inconclusive | [World lifetime, allocations and batch timings](TRAINING_PERFORMANCE_WORLD.md) |
| 18 | [Optimize Coded predictions](TRAINING_PERFORMANCE_SPEC.md#phase-18-optimize-coded-predictions) | Measured, rejected | [Predictions, decisions, copy generation and full batches](TRAINING_PERFORMANCE_THREATS.md) |
| 19 | [Test Original and a remaining simulation hotspot](TRAINING_PERFORMANCE_SPEC.md#phase-19-test-original-and-a-remaining-simulation-hotspot) | Measured, kept | [Original decisions and headless thrust](TRAINING_PERFORMANCE_ORIGINAL.md) |
| 20 | [Tune worker and thread counts](TRAINING_PERFORMANCE_SPEC.md#phase-20-tune-worker-and-thread-counts) | Measured, rejected | [Worker scaling, cancellation and learner timings](TRAINING_PERFORMANCE_WORKERS.md) |
| 21 | [Reduce sample recording and transport overhead](TRAINING_PERFORMANCE_SPEC.md#phase-21-reduce-sample-recording-and-transport-overhead) | Measured, rejected | [Recording, transfer cost and Long memory](TRAINING_PERFORMANCE_RECORDING.md) |
| 22 | [Test the learner and inference alternatives](TRAINING_PERFORMANCE_SPEC.md#phase-22-test-the-learner-and-inference-alternatives) | Measured, rejected | [Learner and inference](TRAINING_PERFORMANCE_LEARNER.md), [D20 reassessment and follow-up fights](TRAINING_PERFORMANCE_LEARNER.md#d20-reassessment-of-teacher-reuse) |
| 23 | [Select and verify the integrated implementation](TRAINING_PERFORMANCE_SPEC.md#phase-23-select-and-verify-the-integrated-implementation) | Measured, kept | [Combined speed, replay and adoption report](TRAINING_PERFORMANCE_INTEGRATION.md) |
| 24 | [Integrate release configuration and documentation](TRAINING_PERFORMANCE_SPEC.md#phase-24-integrate-release-configuration-and-documentation) | Complete | [Python releases and source training](../PACKAGING.md#simulation-and-source-training), [source checks](#phase-24--integrate-release-configuration-and-documentation) |
| 25 | [Scheduled packaging verification only](TRAINING_PERFORMANCE_SPEC.md#phase-25-scheduled-packaging-verification-only) | Complete | [Three Windows builds, release identity and replay](#phase-25--scheduled-packaging-verification) |

## Handoff template

Copy this section per phase. Keep summaries here and link longer tracked
results by relative path. Give exact rerun commands even if the raw data
is only available locally.

- **Date and phase** — Start revision, local changes, tested revision or
  source digest, environment, device, backend and precision.
- **Change and decision** — What was tested, what remains, what was
  rejected and why. List touched files and any revised requirements.
- **Reproduction** — Commands from repository root, data isolation,
  pinned versions, seed and fixture IDs, run directory and manifest hash.
- **Evidence** — Targeted and full suite outcomes, skips, failures,
  replay hashes or first differences, numerical errors and parity checks.
- **Cost** — Workload, worker count, number of pairs, control and trial
  wall time, throughput, spread, memory, setup or build cost as applicable.
  Label estimates. Distinguish unmeasured items from zero.
- **Next chat** — Starting command, dependencies, rollback path, remaining
  uncertainty and the next phase number.

## Planning record

2026-12-14 · Reference `b6fbed9a`. The plan and PPO D20 were written after
inspecting the current training path, environment metadata and release
configuration. No dependencies, environments, pilots or runtime code were
changed. No timing experiment or packaging verification has run. The
existing performance numbers are historical context. Phase 1 must verify
actual imports and available wheels before selecting pins.

## Phase 1 — Resolve dependencies and prepare the upgrade

2026-12-14 · Started clean at `e199aef6`. Only planning documents changed
since `b6fbed9a`. No runtime, active environment, pilot, driver, build
configuration or requirement in the spec changed.

- **Decision** — Use CPython 3.15.3 x64 with Torch 2.15.0+cpu or
  2.15.0+cu132, NumPy 2.5.5 and pygame-ce 2.5.8 for the later upgrades.
  All 21 package versions in each candidate matched the binary resolution.
  Only the Torch wheel differed. See the [version matrix, exact commands,
  toolchain and rollback](TRAINING_PERFORMANCE_SETUP.md). Added
  `requirements-native.txt`, `work/ppo/probe_environment.py` and
  `tests/test_probe_environment.py` alongside the setup notes and this log.
- **Private evidence** — Under `work/measurements/ppo/performance/`,
  `deps01/` contains the original inventories in `.venv/` and
  `.venv-cpuai/`, hardware and launcher records, the two pip resolutions,
  constraints, install reports and disposable candidates. Final probe runs
  are `deps01b-old-cuda`, `deps01b-old-cpu`, `deps01b-cpu` and
  `deps01b-cuda`. SHA-256 of `deps01/manifest.json` is
  `2a698b60c213b0f9c51b32379770b08c394e7c9d5247964ad470b9c03e48ccf1`.
  Probe source SHA-256 is
  `af7321f401e13b4018b83fc003a4354b63c0ba3b137827a44db65655d4b6d14f`.
- **Verification** — All four passed `pip check`, actual imports, exact
  float32 matrix product and backward pass with NumPy exchange, and
  61 targeted source tests each with no skips. CUDA ran on the RTX 3090
  with explicit synchronization. The standalone Cython C++ builds took
  2.17 s on the CPU stack and 2.00 s on the CUDA stack, one sample each.
  Both imported and executed in clean children. No fight timings, fixtures,
  full suites or packaging in this phase.
- **Risks** — Original inventories matched after testing. The main
  environment has both Pygame distributions and loads pygame-ce 2.5.2.
  Preserve it intact. Both candidates warn about `float(loss)` on a tensor
  requiring gradients in `fit_copy` (`src/training/ppo/learner.py:182`).
  Recheck during the CPU upgrade after recording E0. PyInstaller was
  resolved and installed in the candidates only. Packaging remains untested.
- **Next chat** — Implement training performance phase 2. Keep both active
  interpreters unchanged. Create the runner first, then start E0 from
  the root with the command below. Share the generated fixtures with the
  original CPU interpreter and run both original source suites.

```powershell
.\.venv\Scripts\python.exe -m work.ppo.training_performance --panel quick --workers 1 --repeats 2 --backend python --run-id e0-quick
```

## Phase 2 — Capture the original speed and outputs

2026-12-14 · Started clean at `7d9b0831`. Kept both [original stacks](TRAINING_PERFORMANCE_SETUP.md)
intact. No game, training, requirements or packaging changes. Added the
[runner](../work/ppo/training_performance.py), [fixture generator](../work/ppo/performance_inputs.py),
[records](../work/ppo/performance_records.py) and source tests.

### Reproduce E0

From the project root in PowerShell, use new run IDs on a repeat. To
reuse E0 directly, skip the first command and keep the original fixture
path. Each run has its own pilots, sampler repository, pools and scratch
data. The workers load compact source assets and use the production
priority and QoS requests. All fight computation is on CPU, including
in the CUDA environment. There is no learner or GPU timing in E0.

```powershell
.\.venv\Scripts\python.exe -m work.ppo.training_performance --panel quick --workers 1 --repeats 2 --backend python --run-id e0-quick
$f = 'work\measurements\ppo\performance\e0-quick\fixtures'
.\.venv-cpuai\Scripts\python.exe -m work.ppo.training_performance --panel quick --workers 1 --repeats 2 --backend python --run-id e0-cpu-quick --fixtures $f
.\.venv\Scripts\python.exe -m work.ppo.training_performance --panel mixed --workers 24 --repeats 1 --backend python --run-id e0-mixed --fixtures $f
.\.venv-cpuai\Scripts\python.exe -m work.ppo.training_performance --panel mixed --ship Yehat --workers 24 --repeats 1 --backend python --run-id e0-cpu-mixed --fixtures $f
```

- **Inputs** — Private `e0-quick/fixtures/inputs.json` and 25 synthetic
  float32 pilots (682 → 512 → 512 → 24, schema 15/1). Canonical input
  SHA-256 `0f7d29c6744181db3ab05e978ba8cd14791bd76f72cfe10ebc2991b416a1f44d`.
  Harm 4, 64 headings, 24 ticks/s, five asteroids, normal training
  openings, delays, pace and float16 recording. The per-ship fixture
  supplies both roles. Main iteration 0 uses seed base 131700, fresh scores
  and a single snapshot per hull for Mixed. Each invocation checked the
  seeded draws against the complete frozen plan before dispatch. An
  independent CPU regeneration in `e0-regenerate` reproduced all 25
  pilot files byte for byte and the same plan and input digest.
- **Panels** — Quick rotates Coded, Original and neural in that order
  (11/11/10) at seed 131700. Mixed uses seeds 131700–131702 and drew
  105/44/151 for Yehat, 112/33/155 for Orz, 115/48/137 for Slylandro.
  Empty regenerated 212/88/0 for Yehat. Its sampler was tested without
  timing another batch.
- **Startup** — The initial CPU invocation stopped before creating a run.
  Python 3.13 had already selected spawn, so setting it again raised
  `RuntimeError: context has already been set`. The runner now checks the
  selected method first. This guard is the only runner change since main
  Quick. Each private manifest records the command, Git revision, diff
  digest, individual file hashes and environment. The first runner was
  untracked at capture. Its exact sources are saved alongside the manifest.

### E0 measurements

One fresh pool per repeat, one untimed fight per worker after preloading
the panel's ship sprites. Timed from dispatch through ordered return,
excluding hashing and diagnostic replays. Totals sum per-ship times.
Each Quick repeat covered 7,680 ticks and 7,175 trainable decisions.
Each Mixed row covered 360,000 ticks in 300 fights. Worker memory is the
largest individual peak working set, parent memory is the process peak.

| Stack and workload | Workers | Seconds | Ticks/s | Samples | Samples/s | Fights/s | Worker finish spread (s) | Parent/worker MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main Quick 1 | 1 | 9.324 | 824 | 7,175 | 770 | 3.43 | 0 | 380/130 |
| Main Quick 2 | 1 | 9.330 | 823 | 7,175 | 769 | 3.43 | 0 | 389/130 |
| CPU Quick 1 | 1 | 9.499 | 809 | 7,175 | 755 | 3.37 | 0 | 198/130 |
| CPU Quick 2 | 1 | 9.333 | 823 | 7,175 | 769 | 3.43 | 0 | 204/130 |
| Main Mixed Yehat | 24 | 42.789 | 8,413 | 348,727 | 8,150 | 7.01 | 1.90 | 835/434 |
| Main Mixed Orz | 24 | 54.768 | 6,573 | 343,171 | 6,266 | 5.48 | 4.42 | 835/460 |
| Main Mixed Slylandro | 24 | 39.040 | 9,221 | 348,268 | 8,921 | 7.68 | 1.71 | 835/464 |
| CPU Mixed Yehat | 24 | 42.949 | 8,382 | 348,727 | 8,120 | 6.98 | 2.05 | 653/445 |

Quick medians were 9.327 s on main and 9.416 s on CPU. The ranges were
0.063% and 1.76% of the respective medians. Two repeats give a rough
noise estimate.
Main Mixed finished in 136.597 s. One pass per full batch gives no
confidence interval or evidence of a speedup. Pool startup including
assets and warmup took 0.61–0.88 s for Quick and 4.82/5.12 s for
main/CPU Mixed. All workers reported OMP, MKL and OpenBLAS limits of 1.

The ordered Quick digest, including the first 16 raw inputs, standardized
vectors, logits and actions for three fights per trainee, matched on all
four runs. Those 96 decisions covered all 24 actions. Each diagnostic
replay also matched the timed trajectory. The 300 ordered Yehat Mixed
results matched across stacks. Remaining Mixed ships have only a main
baseline. The protected data and release trees had identical inventories
of file paths, sizes and modification times before and after
the runs (217 files).

| Private run ID | Manifest SHA-256 | Ordered result SHA-256 prefix |
| --- | --- | --- |
| `e0-quick` | `e8ed09f48356a0ba3cc6a71fd62cbacf86f43bc9158973111434cbd2ab86748c` | `b1264d8b88f61009` |
| `e0-cpu-quick` | `6712818b9d704dfd6420b0b678232cfcaa3e5ec7fcd5933d668e2895350372a6` | `b1264d8b88f61009` |
| `e0-mixed` | `d7f48e3d64193bcfa16aad58cffb6c309bd9e8f9e74ec70ac55f6797b26e8764` | Yehat `12ceb702d1719304`, Orz `ac3bdf1e2480cdbf`, Slylandro `fc52c0f0ce7d9639` |
| `e0-cpu-mixed` | `264699728bad8b4d4a4f06b4e259dec264b5d7eb688f39e6043c6af5a99a6ec3` | Yehat `12ceb702d1719304` |

### Verification and handoff

From the root in a fresh PowerShell session, use distinct output names for
retests. Both original environments passed the five targeted tests and
2,029 full source tests each, with no skips or failures. The tests cover
isolation, restoration, pilot generation, ordered draws, rejected changes
to pilot bytes and job order, and trajectory validation. The CPU
suite emitted an existing SQLite ResourceWarning. Running the ten
`test_fleet_defense.py` tests alone with `-W always::ResourceWarning -X tracemalloc=3`
reproduced it and traced the connection to that file's line 73. All ten
passed. No packaging or environment changes were made.

```powershell
$env:SDL_VIDEODRIVER = $env:SDL_AUDIODRIVER = 'dummy'
$env:PYGAME_HIDE_SUPPORT_PROMPT = '1'
foreach ($tag in '.venv','.venv-cpuai') {
    foreach ($kind in 'targeted','suite') {
        $root = (New-Item -ItemType Directory -Path "work/measurements/ppo/performance/e0-$kind-$tag" -ErrorAction Stop).FullName
        $env:STARAI_DATA_DIR = (New-Item -ItemType Directory -Path "$root/data").FullName
        $env:TEMP = $env:TMP = $env:TMPDIR = $root
        $pattern = if ($kind -eq 'targeted') { 'test_training_performance.py' } else { 'test*.py' }
        & ".\$tag\Scripts\python.exe" -m unittest discover -s tests -p $pattern
        if ($LASTEXITCODE) { throw "Failed $kind on $tag" }
    }
}
```

**Next chat** — Start with phase 3. Use the [phase 1 pins and rollback
plan](TRAINING_PERFORMANCE_SETUP.md). Check the absolute paths and running
processes before replacing `.venv-cpuai`. Preserve both original interpreters
and E0 fixtures. After upgrading, compare the CPU runs above with these
commands. Recheck the `fit_copy` warning from phase 1.

```powershell
$f = 'work\measurements\ppo\performance\e0-quick\fixtures'
.\.venv-cpuai\Scripts\python.exe -m work.ppo.training_performance --panel quick --workers 1 --repeats 2 --backend python --run-id e1-cpu-quick --fixtures $f
.\.venv-cpuai\Scripts\python.exe -m work.ppo.training_performance --panel mixed --ship Yehat --workers 24 --repeats 1 --backend python --run-id e1-cpu-mixed --fixtures $f
```

## Phase 3 — Upgrade the CPU environment

2026-12-14 · Started clean at `40104667` after the phase guidance change.
The main environment stayed at E0. Verified absolute paths, free space,
the original freeze, idle processes and the phase 1 hashes. Preserved
`.venv-cpuai.rollback-794a62c7` and the original base interpreter.
Recreated `.venv-cpuai` on the local CPython 3.15.3 base using the
[offline install and rollback procedure](TRAINING_PERFORMANCE_SETUP.md#active-environments).

- **Pins** — All 21 packages match the CPU resolution, including
  Torch 2.15.0+cpu, NumPy 2.5.5 and pygame-ce 2.5.8 alone (SDL 2.32.10).
  The build requirements now include the shared PyInstaller 6.22.3 file.
  Updated the static configuration tests, packaging instructions and
  ignore rules. No application build. Reports are in `e1-install-cpu`.
- **Compatibility** — Reproduced the `fit_copy` warning with
  `-W always::UserWarning`. Changed just the learner's scalar conversions
  for the final loss, KL and distance to `.item()` and made that warning
  fail the learner tests. No change to gradients or fight code. Added
  `--ppo` to the environment probe and tested its isolation and opt-in.
- **Verification** — The CPU probe verified the executable and prefixes,
  `pip check`, imports, absence of CUDA, NumPy exchange, forward and
  backward arithmetic and a private 128-sample PPO update (seed 131700).
  Both networks changed. The playable model and full learner including
  optimizer states reloaded exactly. The standalone C++ extension compiled
  in 2.19 s and passed in a fresh child. The full suite passed 2,029 tests
  with the known SQLite warning. After adding the probe option test, all
  67 targeted tests passed. Phase 4 repeats the expanded suite on both.

### E1 CPU measurements

Used the two phase 3 commands directly above with the original fixtures.
Python backend, float32 policy, float16 samples. Both manifests record
the same source diff SHA-256 `1ea6b41eaa3e2655a8c3b8775427712a5d8f278947acfd9bab672bf2fa8eb552`.
All 32 ordered Quick jobs twice, the 96 traced decisions per repeat and
the 300 Mixed jobs matched E0 exactly, including the pilot arrays,
inputs, sample counts and trajectory digests. The 217 protected files
kept the same names, sizes and modification times.

| Panel | Workers | E0 → E1 seconds | Ticks/s | Samples/s | Fights/s | Finish spread (s) | Parent/worker MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quick 1 | 1 | 9.499 → 8.531 | 900 | 841 | 3.75 | 0 | 226/131 |
| Quick 2 | 1 | 9.333 → 8.509 | 903 | 843 | 3.76 | 0 | 232/131 |
| Mixed Yehat | 24 | 42.949 → 40.939 | 8,794 | 8,518 | 7.33 | 2.00 | 683/448 |

Quick median 8.520 s (Yehat 3.472/3.484, Orz 5.059/5.025).
Cold start with warmup took 0.874/0.844 s for Quick and 5.300 s for
Mixed. Quick parent peak rose by 28 MiB (14%). Rechecked in four fresh
`-B` processes in E0/E1/E1/E0 order with isolated data and SDL. After
importing NumPy, pygame and the trainer, `performance_records.peak_bytes()`
read 45/54 MiB, then 185/213 MiB after `torch_backend.require_torch()`
in both pairs. Kept the upgrade because the increase is fixed at startup
and Mixed grew by 4.6% in the parent and under 1% per worker. These short
before/after runs cannot establish a speedup.

| Private run | Manifest SHA-256 | Result prefix |
| --- | --- | --- |
| `e1-cpu-verified` | `d2449880e46478141d974dd7b215ed91d6da1b3065e1f918c902017f635b4af8` | PPO and native passed |
| `e1-cpu-quick` | `d82f1f716a6b89e5920fed76f76fa9785dc922109af022aede0f47be96c27c22` | `b1264d8b88f61009` |
| `e1-cpu-mixed` | `1ba8fc87598da5a098159f224ed69c93b9a8fdf623875440c4d2c4fd6603ce4b` | Yehat `12ceb702d1719304` |

Use new IDs for repeats. For full discovery use the phase 2 suite
command with a fresh isolated root and no extra Python path.

```powershell
.\.venv-cpuai\Scripts\python.exe -B -m work.ppo.probe_environment --device cpu --native --ppo --run-id e1-cpu-verified
$env:SDL_VIDEODRIVER = $env:SDL_AUDIODRIVER = 'dummy'
$env:PYGAME_HIDE_SUPPORT_PROMPT = '1'
$env:PYTHONPATH = (Resolve-Path -LiteralPath tests).Path
$env:TEMP = $env:TMP = $env:TMPDIR = (New-Item -ItemType Directory -Path 'work/measurements/ppo/performance/e1-cpu-verified-tests').FullName
$env:STARAI_DATA_DIR = (New-Item -ItemType Directory -Path "$env:TEMP/data").FullName
.\.venv-cpuai\Scripts\python.exe -m unittest test_probe_environment test_cpuai_build test_checkpoint test_pilot_network test_ppo_training test_training_performance
```

**Next** — Phase 4. Check `Get-Process -Name python*,StarAI*` and
the main freeze before preserving `.venv`. Use the cu132 resolution,
then run `.\.venv\Scripts\python.exe -B -m work.ppo.probe_environment --device cuda --native --ppo --run-id e1-cuda-verified`.

## Phase 4 — Upgrade the CUDA and development environment

2026-12-14 · Started clean at `365c44c5`. The only production source
change since E0 is phase 3's learner scalar reporting. No additional
compatibility edits were needed. Verified the paths, idle processes,
old inventory and all wheel hashes before moving the intact main
environment to `.venv.rollback-794a62c7`. Kept the original interpreter
and GPU driver. Both active environments now depend on the project-local
`.python-3.15.3` base.

- **Install** — Updated `requirements.txt`, packaging and setup notes and
  static tests. The shared build file from phase 3 includes the new pins.
  Its offline dry run selected the correct CUDA wheel. The recorded
  [setup and rollback commands](TRAINING_PERFORMANCE_SETUP.md#active-environments)
  use the phase 1 CPU and cu132 resolutions. Install reports are in
  `e1-install-cpu` and `e1-install-cu132`. The two verified inventories
  match all 21 pins and differ only in Torch. Each probe directory has
  `list.txt`, `freeze.txt`, `check.txt`, `pyvenv.cfg` and imported paths.
- **CUDA** — Torch 2.15.0+cu132 reported CUDA 13.2 available on the RTX
  3090 (sm_86, 24 GiB, driver 610.88). Verified prefixes, pygame-ce alone,
  SDL 2.32.10, NumPy round trip, synchronized float32 product and gradients.
  The same private PPO probe as phase 3 updated policy and critic on
  `cuda:0`. Exact comparisons passed after reloading the playable model,
  learner and both optimizers. The standalone extension took 2.36 s to
  compile and ran in an isolated child.

### E1 main measurements

Used the original E0 fixtures, draws and production worker count with
Python, float32 policies and float16 samples. Both source diff hashes
were `d90762d87a904bedf7988bad02e6d8370bd8df55def0ed33ddc6f13ff2930bc0`.
Compared every ordered input, trajectory hash, frame and sample count,
plus Quick's raw observations, standardized inputs, logits and actions.
Both Quick repeats and all 900 Mixed fights matched E0 exactly. The
timed fights run in NumPy-only CPU workers. The CUDA learner probe was
separate.

| Panel | Workers | E0 → E1 seconds | Ticks/s | Samples/s | Fights/s | Finish spread (s) | Parent/worker MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quick 1 | 1 | 9.324 → 8.503 | 903 | 844 | 3.76 | 0 | 562/131 |
| Quick 2 | 1 | 9.330 → 8.519 | 902 | 842 | 3.76 | 0 | 567/131 |
| Mixed Yehat | 24 | 42.789 → 42.229 | 8,525 | 8,258 | 7.10 | 1.67 | 1,016/438 |
| Mixed Orz | 24 | 54.768 → 52.306 | 6,883 | 6,561 | 5.74 | 3.15 | 1,016/474 |
| Mixed Slylandro | 24 | 39.040 → 38.146 | 9,438 | 9,130 | 7.86 | 1.56 | 1,016/484 |

Quick median 8.511 s (Yehat 3.463/3.435, Orz 5.040/5.083).
Mixed covered 1,080,000 ticks and 1,040,166 samples in 132.681 s,
down 2.87% from 136.597 s. Cold start including warmup took
0.819/0.823 s for Quick and 5.909 s for Mixed (E0 Mixed 4.82 s).
One Mixed pass gives no confidence interval. Use these numbers as
environment observations only.

The parent peak rose 181 MiB on Mixed (22%). The [fresh-process check](TRAINING_PERFORMANCE_SETUP.md#recheck-the-parent-memory-increase)
reproduced the difference twice before launching workers. E0/E1 peaked
at 44/54–55 MiB before importing Torch and 368/549 MiB after import.
Kept the common tested stack because this cost occurs once per parent
and the largest worker peak grew 4.3% on a 63.8 GiB host. Include startup
and parent memory again when measuring full iterations.

| Private run | Manifest SHA-256 | Result prefix |
| --- | --- | --- |
| `e1-cuda-verified` | `be95d2aa2c6e58917c3e808682788e66df2d37a0d11c72f1315e8196f714abae` | PPO and native passed |
| `e1-cuda-quick` | `142e573e90e5502f7ce9cac626e5b233dd8838122bc9f0b25852ef8007ecbd48` | `b1264d8b88f61009` |
| `e1-cuda-mixed` | `fd3e97a51f392f795ee8b91c1f73593d93f961a6b87b194dc5c743126c6ce1b6` | Yehat `12ceb702d1719304`, Orz `ac3bdf1e2480cdbf`, Slylandro `fc52c0f0ce7d9639` |

### Reproduce the main upgrade checks

Run from the project root after the install, choosing fresh IDs for
repeats. Use phase 3's targeted command on each interpreter in its own
fresh shell and output directory. Run full discovery separately with
the phase 2 isolation settings, using `.\runalltests.cmd` on main and
`.\.venv-cpuai\Scripts\python.exe -m unittest discover -s tests` on CPU.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.probe_environment --device cuda --native --ppo --run-id e1-cuda-verified
$f = 'work\measurements\ppo\performance\e0-quick\fixtures'
.\.venv\Scripts\python.exe -m work.ppo.training_performance --panel quick --workers 1 --repeats 2 --backend python --run-id e1-cuda-quick --fixtures $f
.\.venv\Scripts\python.exe -m work.ppo.training_performance --panel mixed --workers 24 --repeats 1 --backend python --run-id e1-cuda-mixed --fixtures $f
```

**Verification** — Both interpreters passed 68 targeted tests and 2,031
full source tests each with no skips. Both emitted the existing SQLite
ResourceWarning from phase 2. Checked both source launcher paths, imported
`src/main.py` headlessly and verified GPU selection through `torch_backend`.
The main suite ran via `runalltests.cmd`. The 217 protected files retained
their paths, sizes and modification times through both upgrades. No
application packaging or interactive game session ran.

**Next** — Phase 5 adds the untimed verification mode, Coverage and Long.
Keep E0 and E1 immutable. Start with the existing Quick test cases in a
fresh isolated shell using the data and SDL settings above, then compare
the new replay diagnostics against the E1 pilot files and ordered rows.
The E1 timings alone do not establish worker-order or resume repeatability.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_training_performance.py"
```

## Phase 5 — Build the deterministic fight replay checks

2026-12-14 · Started clean at `099b7410`. Used the phase 4 installations,
the original `fixture-v1` pilots and the [E0 input digest](#reproduce-e0).
The effective runner sources in all five runs had SHA-256
`7a616083e275a3a2b9704e6aa0fdefb6877560c7c4fd590161744d521dfdd0b3`
(`performance_inputs.identity` of the manifest's `source.files` entries
under `work/`). The working diff changed as tests were added. Each run
saved its own diff and runner files. No changes to the simulator,
training, dependencies or requirements.

- **Workloads** — Extended `work/ppo/training_performance.py`,
  `performance_inputs.py` and `performance_records.py`. Long reuses
  Quick's 32 fights for 4,800 ticks. Coverage cycles the strength cell
  by the global pair index at seed 112345. Its 625 Coded jobs and two
  extra sets of 25 Original and neural pairings keep their cells when
  filtered by trainee. Each new manifest records the selected jobs. E0 and E1 fixtures stay unchanged.
- **Verification** — `performance_verify.py` runs the selected jobs
  fresh, warm, then reversed on the same pool, back in input order
  before D8 score updates. A new pool changes `PYTHONHASHSEED` from 17
  to 83. A single worker at 17 repeats the batch, pauses inside an
  active fight and retries job zero after confirming `FightAbandoned`.
  Pass more than one worker for the worker-count comparison. The
  diagnostic also checks optional taken harm, teacher labels and observations
  with and without a student, deployment rows and traced replays.
  NumPy workers use the Python backend, float32 policy and float16
  samples on CPU in both installations.
- **Diagnostics** — `performance_replay.py` records initial state, the
  first 32 ticks and the first handled contact if later. A tick includes
  both viewers' raw inputs when available, visible progress, chosen and
  applied control masks, resulting ordered world, contact pairs, ledger
  events and RNG state digests. Objects get first-seen numbers per fight.
  Tick 1 uses the decision at frame 0. A difference saves
  `mismatch.json` and two expanded replays. When a difference outside
  the short traces does not recur in isolation, the original field
  hashes remain available but the exact tick may be unknown.

### Reproduce phase 5

From the root in PowerShell, use new IDs for repeats. A fresh run can
generate the same inputs by omitting `--fixtures`. For an interrupted
verification, add `--resume <prior-run-directory>` with a new run ID.
Reuse requires matching source, environment, workload, all case inputs
and individual record checksums. Invocation spelling, output and fixture
locations and sampler time are excluded from the comparison. Timed runs
reject this option.

```powershell
$f = 'work\measurements\ppo\performance\e0-quick\fixtures'
.\.venv\Scripts\python.exe -m work.ppo.training_performance --verify --fixtures $f --panel quick --workers 4 --run-id p5-quick
.\.venv-cpuai\Scripts\python.exe -m work.ppo.training_performance --verify --fixtures $f --panel quick --workers 4 --run-id p5-cpu-quick
.\.venv\Scripts\python.exe -m work.ppo.training_performance --verify --fixtures $f --panel mixed --ship Yehat --workers 24 --run-id p5-mixed
.\.venv\Scripts\python.exe -m work.ppo.training_performance --verify --fixtures $f --panel long --workers 12 --run-id p5-long
.\.venv\Scripts\python.exe -m work.ppo.training_performance --verify --fixtures $f --panel coverage --ship Slylandro --workers 6 --run-id p5-coverage
```

### Replay evidence

Each run matched across all five passes and the interrupted job retried
exactly. Counts cover the primary fights per pass. The digest includes
all extra checks, ordered score updates and traces. These runs were
untimed, with no reused jobs. They provide no speed estimate.

| Run | Fights + checks | Ticks | Samples | Verification digest prefix | Manifest SHA-256 |
| --- | ---: | ---: | ---: | --- | --- |
| `p5-quick` | 32 + 15 | 7,680 | 7,175 | `ee83a3643d4ae2e8` | `80c7a206524ed835e89b31a1ad4e65176d15b0354948624d942a2977bd1c7c28` |
| `p5-cpu-quick` | 32 + 15 | 7,680 | 7,175 | `ee83a3643d4ae2e8` | `5659aef8d5ba97cc2875921aa32782b6895c1e7cd33d902ff00b6ce398ab99a8` |
| `p5-mixed` | 300 + 9 | 360,000 | 348,727 | `35ff41b11762dd7b` | `531a1bc365a4a634892966800a73e2245bb47277b1693b14f221159a4ab1800b` |
| `p5-long` | 32 + 15 | 153,600 | 141,660 | `b9d5c59bc7955d75` | `9d121c4a88a5156487895bff346c549daba34e8ea329d4284437e87e340192ef` |
| `p5-coverage` | 27 + 9 | 32,400 | 31,019 | `d23853c097f9ee50` | `4a25c90558c4a073acf930236f68ebe2515ba4e54b8e2d98c0c8e4c256c4278e` |

Both Quick runs matched every E1 input and trajectory digest plus the 96
raw trainee observations per stack. All 300 Mixed input and fight hashes
matched E1 (`12ceb702d1719304`). Coverage flew the Slylandro slice here.
The tests checked all 675 planned jobs. The full sweep belongs to phase 23.
On Long, sampling the serial worker's peak working set with `Get-Process`
every two seconds showed 97 MiB after one job, 191 MiB after 16 and
192 MiB after 32 and 47. This short run establishes exact replay through
4,800 ticks, with no claim about longer-term memory use.

Also exercised the ordinary timer path with the phase 4 main Quick command
using `--run-id p5-dispatch`. Both fresh pools reproduced the E1 digest
`b1264d8b88f61009` including standardized inputs, logits and actions.
The runs overlapped other verification work, so exclude their timings
from comparisons.

For a negative control, changed one raw value in a private copy of a
completed Quick record and recomputed its checksum. The resumed comparison
in `p5-negative` stopped at job 36, tick 2, `raw.1[9]` (0 to 1e-10).
Both expanded replays matched each other, as expected for an edit to the
saved result. `tests/test_training_performance.py` also reproduces a state
order change at tick 1 and an extra battle draw at tick 2. The D18 sample
in `tests/test_training_gameplay.py` compared 72 ticks of Slylandro versus
Yehat with the compact arena and full game at 24/48/72/96/120 Hz.

### Source checks and handoff

Both interpreters passed 365 targeted source tests with no skips.
The 217 protected user and release files retained their names, sizes
and modification times. No full suite, environment changes or packaging
in this runner-only phase. Run the checks from the root in a fresh
PowerShell session.

```powershell
$env:SDL_VIDEODRIVER = $env:SDL_AUDIODRIVER = 'dummy'
$env:PYGAME_HIDE_SUPPORT_PROMPT = '1'
$env:PYTHONPATH = (Resolve-Path -LiteralPath tests).Path
foreach ($tag in '.venv','.venv-cpuai') {
    $env:TEMP = $env:TMP = $env:TMPDIR = (New-Item -ItemType Directory -Path ("work/measurements/ppo/performance/p5-tests-" + [Guid]::NewGuid().ToString('N'))).FullName
    $env:STARAI_DATA_DIR = (New-Item -ItemType Directory -Path "$env:TEMP/data").FullName
    & ".\$tag\Scripts\python.exe" -m unittest test_training_performance test_training_gameplay test_baseline_arena test_battle_entry test_warp_visibility test_original test_deployment test_deployment_pilot test_ppo_training test_ppo_league test_ppo_stage6 test_ppo_stage6_transfer test_training_observation test_perception_delay test_visible_progress test_collision_pipeline test_training_session
    if ($LASTEXITCODE) { throw "Failed on $tag" }
}
```

**Next** — Implement training performance phase 6. Keep these fixtures
and the phase 4 environments. Start with the same isolated test settings
and `.\.venv-cpuai\Scripts\python.exe -m unittest test_ppo_training test_ppo_league test_training_session`.
Trace copy initialization, learner RNG, optimizer saves, opponent scoring
and exploiter identity before changing training. Reliable fight retries
alone provide no evidence for CPU or CUDA learner resume.

## Phase 6 — Make learning and resume repeatable

2026-12-14 · Started clean at `a36322e1`. Phase 5 changed only the
diagnostics. The starting production code matched E1 at `099b7410`. Kept the
[phase 4 installations](TRAINING_PERFORMANCE_SETUP.md) and Python backend.
No fleet training, packaging or changes to live pilots or schedules.

### Training changes

- `src/training/ppo/learner.py` and `trainer.py` derive `ppo-v1`
  streams for the copy network and row draws per round, critic
  initialization and the permutation generator per update. Linear
  layers initialize on CPU with its generator restored afterwards.
  The policy, teacher, critic, both Adam states and the learner seed
  survive reconstruction. The D8 draw routine, score updates and
  PPO hyperparameters are unchanged.
- `league.py` assigns the next pool insertion number under D7's
  single writer. A per-pool counter survives evictions and individual
  hull deletion. It orders the panel halves, separates same-second
  snapshots and replaces timestamps in score keys. `service.py` passes
  the scheduled ship's starting iteration and phase. Together with the
  hull and pool position they identify a new exploiter before its first
  save. Only a missing copy skips a ship. [PPO D8](PPO_TRAINING_SPEC.md#d8-pilots-train-against-a-pool-of-opponents-not-only-baselines)
  now explains how endless training avoids the reserved blocks.
- `schedule.py`, `pilot_files.py` and `Menus/train_pilots.py` retain a
  version 2 paused schedule for display and clearing. Start checks
  metadata and the pool without loading Torch. The training service checks
  all scheduled version 3 learner states before advancing the schedule.
  A different device, Torch build, GPU model, learner thread count or
  seed recipe requires a fresh training directory. No pilot migration ran.
  The game still loads playable pilots independently. Phase 11 covers
  broader code and simulation identity.
- Training requests strict deterministic algorithms, highest float32
  matmul precision, cuDNN benchmarking off and CUDA workspace `:4096:8`
  before device initialization. The optional `probe_environment --ppo`
  path uses the same setup. No operation failed on either tested device.

### Reproduce phase 6

Run from the root with fresh IDs. The [learner runner](../work/ppo/performance_learning.py)
shares isolation, hardware and source manifests with
`training_performance.py` and `performance_records.py`. The local Git
object for `099b7410` supplies the E1 learner. All outputs are under
`work/measurements/ppo/performance/`. Each branch has its own data,
schedule, repository, pool and worker scratch directories.

```powershell
.\.venv-cpuai\Scripts\python.exe -B -m work.ppo.performance_learning --device cpu --workers 8 --pairs 5 --run-id p6-cpu
.\.venv\Scripts\python.exe -B -m work.ppo.performance_learning --device cuda --workers 8 --pairs 10 --run-id p6-cuda
```

The small diagnostic trains Yehat against Yehat and Vux in all four
cells. The Vux pool holds two different `fixture-v1` policies from Vux
and Orz. Four copy rounds fly seeds 0, 10, 11, 12 with production copy
length. The checks use 1000 and 1001 privately. Each iteration flies
24 jobs at 400 ticks and three production seeds, starting at 100000.
The exploiter starts at 1002000. Workers use compact assets and NumPy.
Policies and critics are float32 with float16 sample storage.

Fresh processes with ambient Torch and Python hash seeds 17 and 83
independently made the copy and ran three critic-only updates. One
continued and the other paused on the first policy update, immediately
before its check. The latter left the pilot, metadata and learner files
byte-identical to their prior saves. A third process at 91 restored that
save with four workers instead of eight, repeated the lost step and
check, then reloaded both populated optimizers for the next iteration.
All three branches use 16 learner threads. Also reconstructed an unsaved
exploiter twice, ran its first iteration and reloaded it.

Exact comparisons passed within each device for every named tensor,
optimizer state, copy and deployment row, score, draw, job hash,
update statistic and the reloaded playable model. Each `result.json`
records the steps. The next policy batch had 9,055 CPU and 9,174 CUDA
samples and the exploiter had 8,935 and 9,040. The trained copies differ
between devices. No cross-device bit equality is implied.

| Run | Manifest SHA-256 | Replay prefix | Post-warmup state prefix | First updated policy / critic | Policy / critic Adam |
| --- | --- | --- | --- | --- | --- |
| `p6-cpu` | `b3d552bea00b5feca4d773bbaedae28aeafcdebd802c70438438558ac006b370` | `19543657b10bd959` | `5139fa2725a9f3a9` | `bbc6e3fdf07c` / `86592f642c06` | `db0b2fe7f50a` / `e0e21cf7e8b3` |
| `p6-cuda` | `899a9b2523847ff4a719e26de0ed5e6cec738e1088584d3ed98ed24b109cc74d` | `ba1a671a23130009` | `d2cd9fcc09de142b` | `b7dd430b3ac4` / `7eb89ec867cc` | `fcff9ce4476e` / `e245c7610658` |

Both used game and asset SHA-256
`67e832e04c13d72b61066f66987ebb2a14784402371467b845ecb08cdcf1a2f2`
and learner runner SHA-256
`92200010b0853530ce987073cc254ac4d50da0467a5033242d3c8af8f8a37ed1`.
The manifests capture different working diffs as tests and documentation
were added.
For Learn, verify all file hashes in `checkpoint.json` before copying
`continuous/checkpoint/` to a fresh arm. The main state is
`models/Yehat-01.ppo.pth` at iteration 3. It can fly the next full
300 jobs with seeds 100030–100032. Keep the two-hull checks private.
Phase 7 still needs the full production copy and representative pool.

### Cost of repeatability

Timed only `PPOLearner.update` on the same real frozen trajectories
after warmup. Both arms loaded identical tensors. E1 received the same
permutation seed via its optional generator. R created its own generator
inside the timer. All statistics and model and optimizer hashes matched
E1 on every pair. Each process ran one untimed warmup, restored again
and timed one update with CUDA synchronized at both boundaries.
Alternated E1/R and R/E1, resampling 10,000 sets of whole pairs with
seed 131700 for the median R/E1 time ratio. Small sample intervals.

| Device | Samples | Pairs | Median seconds E1 → R | Samples/s E1 → R | Paired overhead | Range | 95% interval | Peak parent MiB E1 → R |
| --- | ---: | ---: | --- | --- | ---: | --- | --- | --- |
| CPU | 8,985 | 5 | 1.0750 → 1.0800 | 8,358 → 8,319 | +0.46% | −1.67 to +0.72% | −1.67 to +0.72% | 486 → 484 |
| RTX 3090 | 9,005 | 10 | 0.0943 → 0.1105 | 95,452 → 81,525 | +14.57% | +5.04 to +27.64% | +8.03 to +26.58% | 1,678 → 1,732 |

Each `timing.json` records the following pairs in seconds, shown in E1/R order.

- CPU — 1.0803/1.0877, 1.0639/1.0653, 1.0846/1.0666,
  1.0728/1.0804, 1.0750/1.0800.
- CUDA — 0.0881/0.1125, 0.0970/0.1030, 0.0919/0.1015,
  0.0882/0.0927, 0.0959/0.1215, 0.0878/0.1042, 0.0983/0.1245,
  0.1013/0.1097, 0.1012/0.1112, 0.0927/0.1161.

The initial CUDA trial showed +16.6% on one pair. The ten fresh pairs
confirmed extra cost. Keep deterministic operation selection for D20.
Median CUDA update time rose by 16 ms on this small batch.
Peak CUDA tensor allocation was 135.7 MiB on both arms. Median cold
Torch import and setup took 0.98 → 1.74 s CPU and 1.16 → 2.02 s CUDA.
The setup boundary includes device configuration for R, while E1
defers some initialization. Exclude process startup, fights, copying,
checks and saves from these ratios. Measure complete iteration time
in phase 7 before estimating a training cost.

Changing only the learner thread count to one took 4.69 s on CPU
and changed the policy, critic and both optimizers. The private
`p6-cpu-threads/probe.py` compared the first critic forward pass on
the frozen batch with 16 and one thread. Of 8,985 float32 values,
12 changed, maximum absolute difference 5.96e−8, P99 zero, RMS
6.73e−10, signed bias +1.15e−11. Bootstrap values were identical,
but first-step clipped gradients differed. The CUDA one-thread probe
matched the 16-thread tensors. Keep learner threads fixed on both.

### Source checks and handoff

For the source checks use the phase 5 isolated PowerShell loop with
`p6-tests-` in the path and this test list on both installations.
Run full discovery separately with fresh isolated data and temporary
paths and no extra Python path. Repeat Quick and Mixed as below.

```powershell
& ".\$tag\Scripts\python.exe" -m unittest test_ppo_training test_ppo_league test_training_session test_train_pilots_ui test_training_performance test_ppo_stage6 test_ppo_stage6_transfer test_probe_environment
& ".\$tag\Scripts\python.exe" -m unittest discover -s tests
$f = 'work\measurements\ppo\performance\e0-quick\fixtures'
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel quick --workers 1 --repeats 2 --run-id p6-quick --fixtures $f
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel mixed --ship Yehat --workers 24 --repeats 1 --run-id p6-mixed --fixtures $f
```

Quick twice (7,175 samples, `b1264d8b88f61009`) and all 300 Mixed
Yehat fights (348,727 samples, `12ceb702d1719304`) matched E1. These
runs overlapped tests so use their digests only. Separate invocations
of the training service validated private copies of the post-warmup
trees with the stop event set. Every checkpoint file kept its hash.
Both phase 4 environment probes also passed with `--ppo` alone in
`p6-cpu-probe` and `p6-cuda-probe`.
All 255 recorded source files and all run result hashes matched the
measurements on recheck. The 217 protected user and release files
retained their names, sizes and modification times.

Both environments passed 210 targeted tests. The first main run
failed the new thread mismatch test because a previous test had already
initialized CUDA without the required workspace. Isolated that CPU
fixture from automatic device selection. The separate CUDA test still
checks rejection of late or inconsistent setup.

Full discovery passed 2,052 tests per installation with no skips.
Both emitted the SQLite ResourceWarning previously traced in phase 2.

**Next** — Implement training performance phase 7. Use the two private
checkpoints as small reference inputs, then create the production copy
and measure the complete Learn panel on both stacks. Start with
`.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel quick --workers 1 --repeats 2 --run-id p7-quick --fixtures work\measurements\ppo\performance\e0-quick\fixtures`.
Profile one worker separately. Keep the timing runs free of other tests.
For rollback keep version 3 files separate and use the pre-phase code
at `a36322e1` with its matching saved data.

## Phase 7 — Profile the upgraded reference

2026-12-14 · Started clean at `c6ba1c07`. Established R on the two
phase 4 installations. See [the reference report](TRAINING_PERFORMANCE_REFERENCE.md)
for commands, manifests, exclusive costs, call counts, allocations,
per-worker timing, paired noise and the next experiments.

- Added `work/ppo/performance_checkpoint.py` for the full Yehat copy,
  production pool and three critic warmups, `performance_learn.py` for
  restored iterations, checks, exploiter, pause and shutdown,
  `performance_stages.py` for worker timing and A/A comparisons and
  `performance_profile.py` for separate serial diagnostics. Extended
  runner source capture in `performance_records.py`.
- Independent repeats matched all 300 ordered fights, scores, update
  statistics, model and optimizer hashes per stack. CUDA took 39.30
  and 38.94 s per iteration with 92% in flight dispatch. CPU took
  147.76 and 80.46 s. Its learner time varied from 46.81 to 112.38 s
  for identical results. Keep both observations and investigate before
  drawing conclusions about CPU learning speed. Cached checks reproduced
  fresh results on both stacks.
- The 12 serial fights used 26.66% of self time in observation, 5.72%
  in world, 3.52% in collisions and 1.74% in toroidal. These shares guide
  the next trials. Three Mixed A/A pairs ranged from −2.56% to +4.84%.
  Do not infer a speedup from this reference measurement.
- Both interpreters passed 451 targeted tests with no skips, including
  the six new tests in `tests/test_training_performance_reference.py`.
  The 217 protected files kept their names, sizes and modification times.
  No production, dependency or spec requirement changes. No full suite
  or packaging. Rollback only requires leaving the private runs unused.

```powershell
$env:SDL_VIDEODRIVER = $env:SDL_AUDIODRIVER = 'dummy'
$env:PYGAME_HIDE_SUPPORT_PROMPT = '1'
$env:PYTHONPATH = (Resolve-Path -LiteralPath tests).Path
foreach ($tag in '.venv','.venv-cpuai') {
    $env:TEMP = $env:TMP = $env:TMPDIR = (New-Item -ItemType Directory -Path ("work/measurements/ppo/performance/p7-tests-" + [Guid]::NewGuid().ToString('N'))).FullName
    $env:STARAI_DATA_DIR = (New-Item -ItemType Directory -Path "$env:TEMP/data").FullName
    & ".\$tag\Scripts\python.exe" -B -m unittest test_training_performance_reference test_training_performance test_baseline_arena test_training_gameplay test_training_observation test_perception_delay test_visible_progress test_original test_deployment test_deployment_pilot test_pilot_network test_world test_mechanics_characterization test_collision_pipeline test_collision_geometry test_collision_spatial_index test_collision_spatial_pipeline test_ppo_training test_ppo_league test_training_session
    if ($LASTEXITCODE) { throw "Failed on $tag" }
}
```

**Next** — Implement training performance phase 8. Keep the Python
source checkout and R inputs intact. Start with this fresh control,
then compile only isolated disposable extensions under their original
imports and check their origins in each process.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel quick --workers 1 --repeats 2 --run-id p8-python-quick --fixtures work\measurements\ppo\performance\e0-quick\fixtures
```

## Phase 8 — Measure straightforward Cython compilation

2026-12-14 · Started clean at `92864bba`. Keep Python reference R.
See [the comparison report](TRAINING_PERFORMANCE_CYTHON.md) for the
commands, private manifests, generated code inspection, per-module
timings, paired ranges and resource use.

- Added `work/ppo/performance_cython.py` and `performance_compare.py`.
  The existing fight runner now accepts an optional import check in each
  process and an untimed validation pass. All four unmodified modules
  compiled without shims. Clean, unchanged and single-file builds took
  6.00, 0.49 and 2.26 s. No binaries or generated files in `src`.
- Three alternating blocks per panel matched the phase 7 Quick and Mixed
  Yehat digests and the trained-copy replays. Confirmed origins and
  hashes in the parents and 450 fight workers. Combined median time
  saved was 2.13% on Quick and 1.84% on Mixed (−0.44 to 9.73%).
  No median cleared the 5% toolchain guide. The slowest control affected
  several estimates together. Do not count any speedup from this screen.
- Both Python installations passed 530 targeted tests each, including
  five new source-only runner checks. The private combined build passed
  504 gameplay and training tests. The 217 protected files retained
  their paths, sizes and timestamps. No full suite, packaging, production
  or dependency changes. Rollback requires only leaving the runs unused.

**Next** — Implement training performance phase 9. Screen the observation
numeric helpers suggested in the [reference report](TRAINING_PERFORMANCE_REFERENCE.md#where-one-worker-spends-time)
on fixed inputs. Preserve D17's existing reuse and compare against R.
Start with a fresh Python control.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel quick --workers 1 --repeats 2 --run-id p9-python-quick --fixtures work\measurements\ppo\performance\e0-quick\fixtures
```

## Phase 9 — Test a Python-only optimization

2026-12-14 · Started clean at `f9719fea`. Adopted the optimized Python
observation reader as the next control. See [the phase 9 report](TRAINING_PERFORMANCE_PYTHON.md)
for commands, timings, profiles, allocations and manifests.

- Avoided repeated sequence and numeric conversions for common built-in
  types in `src/training/observation.py`. Preserved general inputs,
  finite checks, defaults and D17's existing frame-local reuse.
  No new cache, dependency, precision or schema change.
- Added `work/ppo/performance_numbers.py` for fixed reads and extended
  the phase 7 and 8 runners to select private Python encoders. The
  candidate matched 137,074 recorded reads, the serial profile, Quick,
  all trained-copy replays and every Mixed job. The 47-case verification
  repeated phase 5's digest across worker schedules and a pause/retry.
- Median time saved was 4.39% on Quick and 1.58% on Mixed Yehat
  (95% interval 0.85–2.33%). Accepted below the 2% planning guide
  given ten wins in ten full batches, 0.643 s median saved per batch
  and a small local change with stable memory. Keep these CPU fight
  results separate from complete iteration and fleet estimates.
- Passed 315 tests with the private candidate. With the final code both
  installations passed 534 targeted tests each using the phase 8 source
  loop with `p9-tests-` paths. Full primary source discovery passed 2,067
  tests with no skips in a separate private data and temporary directory.
  The previously recorded SQLite ResourceWarning recurred. All 217
  protected files kept their names, sizes and timestamps. No packaging.
  For rollback use the encoder at `f9719fea` and recheck cached results.

**Next** — Implement training performance phase 10. Start with this
control, then compare a private typed wrapped delta and distance
against the unchanged `src/toroidal.py`. Include boundary conversion
cost. Wrapped geometry took 1.89% of the new serial profile, so a
standalone wrapper has limited room to save fight time.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel quick --workers 1 --repeats 2 --run-id p10-python-quick --fixtures work\measurements\ppo\performance\e0-quick\fixtures
```

## Phase 10 — Test native wrapped geometry

2026-12-14 · Started clean at `e6724111`. Keep the phase 9 Python
implementation. See [the geometry report](TRAINING_PERFORMANCE_GEOMETRY.md)
for commands, sources, compiler settings, manifests, timings and tests.

- Added the private `work/ppo/_native/` double-precision helpers,
  `performance_native.py` for isolated builds and `performance_geometry.py`
  for recorded inputs. Extended the comparison and manifest runners.
  Untimed verification and mismatch workers now receive the same
  imports as the parent. No changes to `src`, dependencies or requirements.
- Matched all 15,467 recorded pairs and 6,241 object groups. Retained
  Python distance rounding after the C library changed 2,511 distances.
  Packing and unpacking groups made selection 2.33 times as slow.
  Phase 12 can test the inline axis helper inside a larger loop.
- Three paired screens per panel saved a median 1.88% on Quick and
  1.77% on Mixed Yehat (0.72–1.78%). Both fell below the 5% guide
  for an extra toolchain. Quick, the trained copy, all 300 Mixed jobs
  and the 47-case worker and pause/retry verification matched Python.
- Passed 540 targeted tests with the private extension and 567 on
  each Python installation, with no skips. The initial Python run
  exposed a test double missing the new configuration keyword. Updated
  it to check that the default backend remains Python and reran both
  installations. The 217 protected files kept their names, sizes and
  timestamps. No full suite or packaging. Rollback requires only
  leaving the private runs unused.

**Next** — Implement training performance phase 11. Neither Cython
experiment qualified for production. Keep native selection in the
runner and follow the spec's Python-only path for game identity.
Trace dependency and numerical settings through the baseline store,
champion checks, pool, schedule, resume and release eligibility before
changing their identities. Use private fixtures throughout. Start with
the following source checks from the repository root.

```powershell
$env:SDL_VIDEODRIVER = $env:SDL_AUDIODRIVER = 'dummy'
$env:PYGAME_HIDE_SUPPORT_PROMPT = '1'
$env:PYTHONPATH = (Resolve-Path -LiteralPath tests).Path
$env:TEMP = $env:TMP = $env:TMPDIR = (New-Item -ItemType Directory -Path ("work/measurements/ppo/performance/p11-tests-" + [Guid]::NewGuid().ToString('N'))).FullName
$env:STARAI_DATA_DIR = (New-Item -ItemType Directory -Path "$env:TEMP/data").FullName
.\.venv\Scripts\python.exe -B -m unittest test_training_performance_geometry test_training_performance_cython test_ppo_training test_ppo_league test_training_session test_release_pilots
```

### Phase 10 follow-up under D20

The [C distance trial](TRAINING_PERFORMANCE_GEOMETRY.md#d20-reassessment-of-c-distance)
repeated exactly and matched Quick and Mixed. A one-ULP change still
flipped ship placement and allowed actions at the tested boundaries.
Keep Python. The private runner and tests retain the counterexamples.

## Phase 11 — Select one backend safely and identify the game

The following describes the original phase 11 implementation. See
[Keep trained pilots across builds](#keep-trained-pilots-across-builds)
for the current resume and release rules.

2026-12-14 · Started clean at `e71365de`. Keep phase 9 Python in play
and training. Only the private runner can request phase 10 geometry.
No dependency, precision, gameplay, scoring or sampling changes.

### What identifies a run

- [identity.py](../src/training/ppo/identity.py) hashes source, assets,
  the frozen executable when present, Python/ABI, NumPy, pygame-ce,
  SDL, math and mask binaries, CPU features, worker settings, numerical
  contract and loaded comparison code. It uses relative names and file
  contents. A live check compares paths, sizes, modification times and
  runtime settings. It can miss a same-size edit with restored timestamps.
  The trainer passes the expected digest to the arena initializer.
  Each worker hashes its own game before flying. A change detected before
  returning a batch or saving a learner stops the run.
- The local game key on this Windows x64 host was `549571831a086b11`
  for Python and `a17b033fedb13ea8` for private geometry. Shared assets
  were `52a11c19c0f712ba`. The baseline store uses format 3, local game
  and ship. Its checks, champion comparisons and release eligibility also
  bind the ordered panel, seeds, harm, objective, mode, delay and frame cap.
  The routine Yehat keys were `17fd8067ed279cf8` and `02c5057dfb11ad18`.
  Stale incumbents need a fresh check. Incompatible challengers cannot win.
- [PPO D20](PPO_TRAINING_SPEC.md#d20-reproducible-training-performance)
  now specifies version 4. Version 3 couldn't identify the simulation
  behind opponent scores. The schedule, metadata, main and exploiter
  states, pool entries and sequence now carry the local game key.
  The screen and service check compatibility before training. Keep the
  existing learner device, Torch and seed checks. Use fresh directories
  for new runs. No migration or deletion. Existing pilots remain playable.
- The release manifest records source identity, assets and simulation.
  Both AI specs use `release_pilots.identity_hook` to verify the selection
  against the source at analysis and embed their combined digest. A
  frozen check can share a source evaluation key only with matching
  embedded proof, manifest, runtime and assets. Otherwise it stays local.
  See [packaging notes](../PACKAGING.md#ai-builds-and-the-default-pilots).
  Tested with temporary fixtures and static configuration checks only.
  Whether the final bundles preserve all library hashes remains for phase 25.

### Private selection and verification

The runner defaults to Python. Forced native requires a valid private
build. Auto may fall back before activation and records why. Workers
receive the resolved imports with their hashes, without retrying selection.
The build key for `geometry-v1` adds NumPy and `src/const.py` to the
[phase 10 inputs](TRAINING_PERFORMANCE_GEOMETRY.md#private-build-and-interface).
Rebuild earlier private binaries. The new key starts `6e11a890d1fa7fcb`,
binary SHA-256 `456f0e28c0013b6b`. Clean compilation took 2.604 s.
The comparison runner requires one stable game per arm, with common
source, assets, dependencies, settings, inputs and replays between arms.

Use fresh IDs under `work/measurements/ppo/performance/`. The runner sets
private data and scratch paths before game imports in each process.
Used the [phase 4 installations](TRAINING_PERFORMANCE_SETUP.md), CPU fights,
compact assets, float64 geometry, float32 policies and float16 samples.
The original `fixture-v1` inputs at `0f7d29c6744181db` use seed 131700
for Quick and 131700–131702 for Mixed.

```powershell
$base = 'work\measurements\ppo\performance'
$f = "$base\e0-quick\fixtures"
$build = "$base\p11-geometry"
.\.venv\Scripts\python.exe -B -m work.ppo.performance_native --run-id p11-geometry
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel quick --backend native --geometry $build --workers 2 --run-id p11-native --fixtures $f
if ($LASTEXITCODE) {throw "Native failed"}
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel quick --backend auto --workers 2 --run-id p11-auto --fixtures $f
if ($LASTEXITCODE) {throw "Auto failed"}
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel quick --backend python --workers 1 --repeats 2 --run-id p11-quick --fixtures $f
if ($LASTEXITCODE) {throw "Quick failed"}
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel mixed --ship Yehat --backend python --workers 24 --run-id p11-mixed --fixtures $f
if ($LASTEXITCODE) {throw "Mixed failed"}
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --verify --panel quick --backend auto --geometry $build --workers 4 --run-id p11-verify2 --fixtures $f
```

Each Quick replay matched the phase 10 control on 32 jobs, 7,680 frames,
7,175 samples and raw traces (`b1264d8b88f61009`). The two-worker native
and no-build auto runs took 4.176 and 4.272 s. Auto reported the missing
build and used Python. One-worker Python took 7.939 and 7.979 s after
0.761 and 0.748 s of startup and warmup. Mixed Yehat matched all 300
input and trajectory hashes (`12ceb702d1719304`). Its 24 workers flew
360,000 frames and 348,727 samples in 39.942 s after 5.197 s of startup
and warmup. This was 9,013 frames/s, 8,731 samples/s and 7.51 fights/s,
with 1.922 s finish spread and peak parent/worker memory of 1,097/455 MiB.
These are single-configuration checks. No paired speed claim.

The initial `p11-verify` stopped in a worker's private path check while
siblings created the same parent directory. The runner now validates and
creates that directory before spawning. `p11-verify2` used auto with the
valid build. All nine workers matched the parent's binary. All 236
records matched `p10-verify-python` including the retry, with 47 cases
per pass (`ee83a3643d4ae2e8`). Used four workers fresh, warm, reversed
and with a second hash seed, then one worker with pause/retry.

| Run | Manifest SHA-256 |
| --- | --- |
| `p11-geometry` | `e74e7358836326382d3230fd638e9f85db1a15aa2d350f94f90ee9196f356b8b` |
| `p11-native` | `27dd0d84e844c3c17a4d843dfdea06c064dfd7535281ef18ea47eb80356df2e8` |
| `p11-auto` | `80016cbb8d63b38164a69e37e3b3ed296c82d24903fda1238bb7566eca01d320` |
| `p11-quick` | `043ab286dc2d6d467f049a3feb5aafdbfb38f16f82a79f39b41dd0830b7e54d1` |
| `p11-mixed` | `ae6e5355fcb5230c876f7781bd9a22e872e215792d95d5a4e2f08f674e51078f` |
| `p11-verify2` | `53ae04039589f0eaaf72a7cda2db09b0f7d6dd6955c12c0d44f70292fc2f8ba1` |

All runs used the same production sources. Each kept its working diff
and runner. Only `training_performance.py` changed among the 267 recorded
files between the first runs and the successful worker verification.

### Source checks and handoff

The private tests initially expected a Python profiler frame for a
compiled call, and a new pool double expected the wrong context manager
value. The test now checks the actual geometry call in each instrumented
flight and requires all four Python files in the Python profile. Corrected
the double to match `workers_for`. The private build passed 304 targeted
tests. Both Python installations passed 302 targeted tests each.
Run both blocks in one fresh PowerShell session from the repository
root. The last block uses the isolated binary and the same targeted list.

```powershell
$env:SDL_VIDEODRIVER = $env:SDL_AUDIODRIVER = 'dummy'
$env:PYGAME_HIDE_SUPPORT_PROMPT = '1'
$targeted = 'test_training_performance_geometry test_training_performance_cython test_ppo_training test_ppo_league test_training_session test_release_pilots test_train_pilots_ui test_training_performance_reference test_training_performance test_cpuai_build test_ppo_stage6 test_ppo_stage6_transfer test_training_windows_qos test_baseline_arena'.Split(' ')
foreach ($tag in '.venv','.venv-cpuai') {
    foreach ($kind in 'targeted','full') {
        $env:TEMP = $env:TMP = $env:TMPDIR = (New-Item -ItemType Directory -Path ("work/measurements/ppo/performance/p11-" + $kind + "-" + [Guid]::NewGuid().ToString('N'))).FullName
        $env:STARAI_DATA_DIR = (New-Item -ItemType Directory -Path "$env:TEMP/data").FullName
        Write-Output "$tag $kind $env:TEMP"
        if ($kind -eq 'targeted') {
            $env:PYTHONPATH = (Resolve-Path -LiteralPath tests).Path
            & ".\$tag\Scripts\python.exe" -B -m unittest @targeted
        } else {
            $env:PYTHONPATH = $null
            & ".\$tag\Scripts\python.exe" -B -m unittest discover -s tests
        }
        if ($LASTEXITCODE) { throw "$tag $kind failed" }
    }
}
```

```powershell
$env:PYTHONPATH = (Resolve-Path -LiteralPath tests).Path
@'
import os, tempfile, unittest
from work.ppo import performance_native as native
run = native.new_run("p11-tests-native2")
os.environ.update(native.environment(run))
tempfile.tempdir = str(run)
native.select(run, "native", native.OUTPUT / "p11-geometry")
unittest.main(module=None)
'@ | .\.venv\Scripts\python.exe -B - @targeted
if ($LASTEXITCODE) {throw "Private geometry tests failed"}
```

Full source discovery passed 2,085 tests on each installation with no
skips. Both emitted the previously recorded unclosed SQLite connection
warning. The 217 protected files kept their names, sizes and timestamps.
No application build, packaging or live release selection. To roll back,
use `e71365de` with its matching version 3 directory. Keep version 4
data separate. Regenerate Learn checkpoints for the current game before
resuming training benchmarks. The original frozen fight fixtures and
phase 7 trained copy remain suitable for input replay.

**Next** — Implement training performance phase 12. Start from this
Python control, then capture occupied and empty observation slots for
both viewers. Measure sorting, packing, clearing and standardization
alongside the typed loop. Phase 10 found that copying small groups
outweighed the arithmetic savings. Keep the prototype private.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel quick --backend python --workers 1 --repeats 2 --run-id p12-python-quick --fixtures work\measurements\ppo\performance\e0-quick\fixtures
```

## Phase 12 — Accelerate observation encoding

2026-12-14 · Started clean at `2d728bf7`. Kept the phase 9 Python
encoder and phase 11 game identity. No changes to production, packages
or requirements. See [the slot report](TRAINING_PERFORMANCE_SLOTS.md)
for commands, source and manifest hashes, timing, memory and tests.

- Added the private `_native/_slots.pyx` writer and `performance_slots.py`
  trace runner under `work/ppo`. Extended the standalone builder, geometry,
  comparison, manifest and fight runners to distinguish the two private
  extensions. Only the slot experiment changes the writer. The first
  trial spent the arithmetic savings converting empty slots back to
  Python. The second copied only occupied rows into the fresh list.
- Matched all 1,408 observations from both viewers before storage,
  including the 38,149 empty slots. Both exports matched Python down to
  signed zero. Raw float64 digest `bc111b5a5a1fa5fb`, standardized float32
  `996c80faa22c3918`. All Quick, trained-copy and Mixed job results matched.
  Both implementations reproduced all 236 worker verification records,
  including a real pause and retry.
- Three pairs saved a median 9.13% on fixed slot encoding with conversion
  and standardization, 1.98% on one-worker Quick and **−0.89%** on the
  24-worker Yehat batch (95% interval −1.26 to +2.17%). The candidate
  lost two of three full batches. No evidence of a gain beyond noise
  or of meeting the 5% toolchain guide. Leave the private build unused
  for ordinary play and training. No rollback or state changes needed.
- Passed 734 targeted source tests on each Python installation and
  736 with the private slot build. The phase 11 geometry build passed
  17 binding and comparison tests. No tests skipped. Ran targeted tests
  only, with no application builds or packaging. All 217 files in the
  user and release trees had
  modification times earlier than the first phase 12 run.

**Next** — Implement training performance phase 13. Reuse the filtered
groups in `p12-fixed3/python/trace.json` (SHA-256 `fa26113d3e7ea253`)
and `performance_slots.frames`. Compare Python, typed Cython, preallocated
NumPy and serial Numba on identical inputs, including packing and export.
Typical occupancy here was 6–16 of 38 slots. Include dense cases too.
Check Numba support in a disposable environment. Keep both pinned
installations intact. To regenerate the trace using the phase 12 build
from the repository root, run

```powershell
$base = 'work\measurements\ppo\performance'
.\.venv\Scripts\python.exe -B -m work.ppo.performance_slots --run-id p13-control --build "$base\p12-occupied" --fixtures "$base\e0-quick\fixtures"
```

## Phase 13 — Compare NumPy and a JIT on the same calculation

2026-12-14 · Started clean at `efefd4d4`. Kept the phase 9 Python
encoder, float64 projection and phase 11 game identity. See the
[array comparison](TRAINING_PERFORMANCE_ARRAYS.md) for reproduction,
timings, numerical errors, memory, tests and manifests.

- Added `work/ppo/performance_projection.py` and
  `work/ppo/performance_arrays.py`. Compared Python, phase 12 Cython,
  preallocated NumPy and serial Numba on the same 1,408 observations
  and 312 synthetic cases. Used Numba 0.68.1 and llvmlite 0.50.0 in
  a private venv with matching Python, NumPy and pygame-ce.
- Cython reproduced the raw trace. The array implementations changed
  5,741 float64 values by at most 2.22e−16. All standardized float32
  inputs matched exactly. The first rounding difference is covered by
  `tests/test_training_performance_arrays.py`.
- In the initial three pairs, NumPy took 56.01% longer and Numba
  1.17% longer through standardization. A fresh three-pair repeat put
  NumPy 55.70% behind and Numba 0.19% ahead. Numba's break-even size
  moved from 16 to 12 occupied slots. With 24 simultaneous starts,
  even cache hits used 2,439 MiB of aggregate working set against
  1,000 MiB in the first screen.
- Rechecked the fastest candidate, Cython, with real fights. Median
  savings were 1.65% on Quick and 0.63% on Mixed Yehat (95% interval
  −7.42 to +1.57%). Every trajectory matched. No repeatable gain
  meeting the toolchain guide. No changes to production, dependencies,
  packaging or requirements. Rollback requires only leaving the
  private runs unused.
- Passed 742 targeted tests on each pinned installation, 744 with
  private Cython and 12 in the disposable environment. No skips.
  Ran the compiled JIT separately from unit tests. No full suite
  or packaging. The 217 protected files kept their names, sizes
  and modification times.

**Next** — Implement training performance phase 14. Keep the Python
control. Use the phase 13 packed inputs to isolate the same projection
in a typed loop at float64, narrow storage with wide arithmetic and
float32. Also check motion in isolation. The phase 9 serial profile
recorded 90,598 `apply_verlet` calls (0.091 exclusive seconds) and
181,196 `get_gravity` calls in `src/Objects/object.py` (0.086 s).
Keep the existing numerical contract until the precision and replay
evidence supports changing it. Start with a fresh control from the
repository root.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel quick --backend python --workers 1 --repeats 2 --run-id p14-python-quick --fixtures work\measurements\ppo\performance\e0-quick\fixtures
```

## Phase 14 — Evaluate float32 and mixed precision

2026-12-14 · Started clean at `76442eda`. Kept Python float64 simulation
and observation encoding, float32 policy inputs and float16 recordings.
PPO version 4 and game key `549571831a086b11` are unchanged. See the
[precision report](TRAINING_PERFORMANCE_PRECISION.md) for the commands,
source and manifest hashes, per-field errors, time and replay results.

- Added private Cython buffer experiments in `_native/_precision.pyx`
  and the `performance_precision*.py` runners under `work/ppo`. Extended
  the standalone builder to handle kernels without a shared header.
  No production changes, installation changes or packaging.
- Compared the same 15,355 occupied slots and 47,901 real movement
  steps in all three modes. In three fresh pairs, observation encoding
  through standardization took 7.14% longer than Python with double,
  9.42% longer with mixed and 7.61% longer with single. All lost the
  earlier screen too. Stopped before full-batch confirmation.
- Both narrowed modes changed three synthetic gravity cases and lost
  small motion at large coordinates over 4,800 steps. With only the slot
  projection changed, Original Chmmr saw a stationary opponent as moving
  at tick 94 of Quick job 7. Both modes reproduced that cancellation
  problem in 9 of 12 held-out fights. All 47 fights in each mode
  repeated in reverse job order with four workers. Keep exact velocity
  cancellation and wide geometry in future experiments.
- Passed 535 targeted tests on each pinned installation and 538 with
  the private extension. No skips. Protected file names, sizes and
  modification times matched for all 217 files. No rollback needed.

**Next** — Implement training performance phase 15. Keep the Python
control. Start with `p9-profile/functions.json` and refresh the profile.
The four candidate functions cost 0.551 exclusive seconds in that
profile, with another 0.352 in `collision_extents`. Include mask
extraction and response-driven membership changes in the comparison.
Keep the 63-cell seam and upper-bit cases exact. Start a fresh control
from the repository root.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel quick --backend python --workers 1 --repeats 2 --run-id p15-python-quick --fixtures work\measurements\ppo\performance\e0-quick\fixtures
```

## Phase 15 — Optimize collision candidate selection

2026-12-14 · Started clean at `0963974e`. Kept Python for the small-frame
collision path, PPO version 4 and game key `549571831a086b11`.
The [collision report](TRAINING_PERFORMANCE_MASKS.md) has timings,
commands, manifests, full-frame P95s and dispatch counts.

- Added a private typed index and ordered loop in
  `work/ppo/_native/_masks.pyx`, a fixed-frame and fight comparison in
  `performance_masks.py` and private runner support. The serial profiler
  can now check and reuse the phase 7 exported copy without loading its
  obsolete version 3 learner checkpoint.
- Checked both sides of the 22-object cutoff, negative and wrapped
  indices, full coverage, animated masks, repeated and moved objects,
  stop rules, area damage and lasers. Across nine Mixed fights, both
  builds matched Python's 44,098 ordered physical candidates. All 188
  handled contacts and all nine training payloads matched brute force.
  Quick, trained copies, 300-job Mixed and 236 verification records
  including a pause and retry matched exactly in every configuration.
- The final build saved 28.81% on isolated sparse selection and 32.58%
  on dense selection at 22 objects. The initial build saved a paired median
  1.27% on Mixed Yehat. The second kept the range check entirely in C
  and saved 1.32% on Quick and 2.39% on Mixed (95% interval 2.10–4.41%).
  Neither screen justified a new toolchain. No production or dependency
  changes and no rollback needed.
- Passed 413 targeted tests on each source installation, 414 with each
  private mask build and 22 each with the earlier geometry and slot
  builds. No skips. All 217 protected files retained names, sizes and
  modification times. No application builds or packaging.

**Next** — Implement training performance phase 16. Keep the Python
control. The refreshed `p15-serial/functions.json` recorded 3,649
`swept_overlap_positions` calls (0.01465 s exclusive), 3,649
`swept_paths_can_overlap` calls (0.00715 s) and 224
`sample_laser_mask_hit` calls (0.00995 s). Start with a direct geometry
comparison on frozen inputs. The brute-force path shares these tests.
Use a fresh Quick control from the repository root.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel quick --backend python --workers 1 --repeats 2 --run-id p16-python-quick --fixtures work\measurements\ppo\performance\e0-quick\fixtures
```

## Phase 16 — Optimize exact collision geometry

2026-12-14 · Started clean at `04ef6c14`. Kept the Python sweep,
PPO version 4 and game key `549571831a086b11`. See the
[sweep report](TRAINING_PERFORMANCE_SWEEPS.md) for timings, commands,
manifests and test coverage.

- Tested a private float64 loop in `work/ppo/_native/_sweeps.pyx`.
  The fixed runner compared the first positions of both bodies, contact
  and normal directly with Python. All 4,128 cases matched. Added
  regression tests for unpruned samples, tangency, half-pixel rounding,
  cache invalidation and equal-distance laser targets.
- Saved 75.72% on contact-heavy inputs. The sweep and all its callees
  consumed only 0.45% of phase 15 profiled time. Three pairs saved
  0.16% on Quick and **−0.15%** on 24-worker Mixed Yehat (95% interval
  −0.49 to +1.56%). No repeatable benefit to justify a toolchain.
- Quick, the trained copy, the full 300-fight batch and 236 verification
  records matched, including a pause and retry. Passed 439 targeted
  tests on each pinned installation and 440 with the private build.
  Previous mask, slot and geometry binding suites passed too.
  All 217 protected files retained names, sizes and modification times.
  No production changes, packaging or rollback needed.

**Next** — Implement training performance phase 17. In the 12 jobs of
`p15-serial/functions.json`, world bookkeeping accounted for 6.22% of
exclusive time. The 28,800 calls to `frame_snapshot` cost 1.035 s,
14,400 calls to `update_objects` cost 0.488 s and 28,836 calls to
`remove_dead_collision_objects` cost 0.135 s before callees. Compare
immutable category reuse with typed classification and measure tracking
and collision snapshots separately. Check held snapshots and same-tick
spawns. Start with a fresh Python control.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel quick --backend python --workers 1 --repeats 2 --run-id p17-python-quick --fixtures work\measurements\ppo\performance\e0-quick\fixtures
```

## Phase 17 — Reduce world bookkeeping

2026-12-14 · Started clean at `2c072242`. Kept the current Python
World, PPO version 4 and game key `549571831a086b11`. The [world
report](TRAINING_PERFORMANCE_WORLD.md) has the profile split, fixed
costs, allocation probes, paired timings, commands and manifest hashes.

- Compared immutable category reuse and less work on empty exclusions,
  spawns and cleanup in Python and in a private typed build of the same
  three methods. The early and late snapshots remain separate.
  At 22 objects, collision snapshot peak allocation fell from 7,976
  to 3,356 bytes in both candidates. All fixed groups matched.
- Three Quick pairs saved 1.21% in Python and 2.75% with Cython.
  Five Mixed Yehat pairs saved **0.37%** (95% interval −1.12 to
  +5.15%) and **0.13%** (−0.13 to +3.66%) respectively. The Python
  result was inconclusive. The typed build also fell short of the 5%
  toolchain guide. Neither was adopted.
- All Quick, trained-copy, 300-job and 236 verification records
  matched across implementations, including pause and retry.
  Passed 615 targeted tests on each pinned installation and 616
  with each candidate, plus the four earlier binding suites.
  All 217 protected files retained names, sizes and modification times.
  No production changes, packaging or rollback needed.

**Next** — Implement training performance phase 18. Start with
`p15-serial/functions.json`. The 12 jobs recorded 12,603 calls each to
`threat_path` and `first_contact` (0.713 and 0.160 exclusive seconds),
plus 391,847 calls to `flight.step` (0.453 s). Freeze observations
and proposed moves before comparing Python and typed predictions.
Preserve move-dependent homing paths and the existing reuse of
straight paths. Start a fresh control from the repository root.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel quick --backend python --workers 1 --repeats 2 --run-id p18-python-quick --fixtures work\measurements\ppo\performance\e0-quick\fixtures
```

## Phase 18 — Optimize Coded predictions

2026-12-14 · Started clean at `6188e8bd`. Kept the Python predictor,
PPO version 4 and game key `549571831a086b11`. The [prediction
report](TRAINING_PERFORMANCE_THREATS.md) has timings, confidence
intervals, commands, manifests and the adoption decision.

- Tested a private Python constant-speed homing loop and a typed
  float64 rollout and swept contact test. The new fixed runner
  replays both pilots' observations, resets and proposed moves.
  All 97,506 predictions, 27,578 move outcomes, 9,067 actions and
  4,588 copy labels matched in four full fights with KzerZa, Orz,
  Chenjesu and Androsynth.
- Specialized Python saved 4.54% on those Coded decisions and 3.57%
  on copy generation. Typed saved 36.64% and 22.35%. The earlier
  profile attributed nearly all prediction calls to one Orz mirror
  fight. Extended the comparison runner to cover Empty and select
  the Mixed trainee. Five Mixed Orz pairs saved **5.37%** typed
  (95% interval 2.77–10.81%). Mixed Yehat saved 0.76% and Empty
  Yehat saved 0.94%. The three common blocks across the three
  batches saved 1.47% in Python and 2.63% typed. Neither met the
  planning guide across those workloads.
- All ordered Quick, trained-copy, Mixed, Empty and 236 verification
  records matched, including pause and retry. Passed 699 targeted
  tests on each pinned installation and 701 with each candidate.
  Closed the deployment test's in-memory database and reran its
  ten tests in all four configurations without warnings. No skips.
  All 217 protected files retained names, sizes and modification
  times. No production changes, packaging or rollback needed.

**Next** — Implement training performance phase 19. Use the Python
control. In `p15-serial/functions.json`, Original accounted for
0.237 of 45.083 exclusive seconds (0.53%). Profile Original on its
own and compare its raw decisions and random streams. If its share
remains negligible, look at `build_observation_context` (1.944 s
exclusive) and `_cached_geometry_value` (1.228 s) when choosing one
remaining simulation cost. Keep Original and neural opponent results
separate. Start a fresh control from the repository root.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel quick --backend python --workers 1 --repeats 2 --run-id p19-python-quick --fixtures work\measurements\ppo\performance\e0-quick\fixtures
```

## Phase 19 — Test Original and a remaining simulation hotspot

2026-12-14 · Started clean at `8e335fc7`. Adopted the existing
visual effects setter in `src/training/baseline/arena.py`. See the
[Original and arena report](TRAINING_PERFORMANCE_ORIGINAL.md) for
profiles, commands, manifests, timing intervals and rollback.

- Original used 0.53% of the previous serial profile, with less than
  0.1% in geometry. Chose the largest remaining game function,
  `build_observation_context`, and traced the cost to decorative
  objects. The arena disabled effects on the simulation but left
  both initial ships and their Orz marines generating thrust markers.
  Using the setter eliminates those markers at the source. No change
  to normal play, pilot tactics, physics, arithmetic or sampling.
- The new fixed comparison matched all 6,000 gameplay ticks, 3,600
  Original decisions and their private random states. It removed
  183,279 marker appearances. Three Quick pairs saved 15.14%.
  All five 24-worker Mixed Yehat pairs improved, saving a median
  **5.31%** (95% interval 2.25–7.94%), or 2.177 s per 300 fights.
  Original and neural worker time fell 5.56% and 5.22% respectively.
  All 3,192 timed fight records and the trained-copy flights matched.
- The final game key is `158103aebe401671`. Keep PPO version 4 and
  its checks against stale training data. The full trace includes
  cosmetic objects, so its digest changed. After accounting for
  those markers and their reference numbers, all 236 records matched
  phase 18, including pause and retry. The 12-job serial profile
  retained its gameplay digest `f2a2c0084505dd84`.
- Passed 503 targeted tests per private arm, 504 on each installation
  with the final code and 2,138 in full primary source discovery.
  No skips, packaging or changes to the 217 protected files.
  No new dependency or spec requirement. Restore the arena at
  `8e335fc7` to roll back and recheck the resulting game key.

**Next** — Implement training performance phase 20. Start with the
new Python control and `p19-serial`. Detect topology again before
comparing one, physical, intermediate and logical worker counts.
This host reported 16 physical cores and 24 logical processors.
Measure actual thread use, cancellation and the learner separately
on CPU and CUDA. Use fresh private Learn inputs with the new game
key. Earlier training checkpoints predate the change.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel quick --backend python --workers 1 --repeats 2 --run-id p20-python-quick --fixtures work\measurements\ppo\performance\e0-quick\fixtures
```

## Phase 20 — Tune worker and thread counts

2026-12-14 · Started clean at `326fe4f9`. Kept one fight worker
per logical processor and one OpenBLAS thread per worker. See the
[worker report](TRAINING_PERFORMANCE_WORKERS.md) for commands,
paired timings, memory, thread probes, manifests and tests.

- Added `performance_workers.py`, per-job P95 timing in
  `performance_stages.py` and post-run checks in the stage and Learn
  runners. Detected 16 physical cores and 24 logical processors.
  All 469 workers reported the requested OpenBLAS thread count
  and below-normal priority. None loaded Torch or the CUDA driver.
  All 23 pools passed cancellation, progress and retry checks.
- With one fight worker the 300 jobs took 208.990 s on the
  CUDA trainer. Across five alternating blocks, 24 workers took a
  median 32.882 s for fights and **36.045 s** for the iteration.
  Relative to 24, paired flight time increased 1.33% with 16 workers
  and 1.58% with 20.
  Using 16 reduced summed worker peaks by 1.68 GiB. Two OpenBLAS
  threads saved 1.16% on Mixed (95% interval −2.00 to +1.71%).
  No repeatable gain to justify changing the default.
- Fresh CPU and CUDA saves replayed exactly within each device.
  CPU took 80.343 and 79.946 s at 24 workers, including 46.708 and
  46.669 s for learning. The CUDA update took a median 3.020 s.
  Ordered fights, statistics, both optimizers and saved weights
  matched. Cold and cached checks agreed. Timed the exploiter
  separately. A single-thread CPU learner changed the
  trained state. Keep learner threads fixed at resume.
- Passed 193 targeted tests per installation and thread setting.
  No skips. No changes to production code, requirements, PPO version
  4 or game key `158103aebe401671`. No packaging, rollback or
  changes to the 217 protected files.

**Next** — Implement training performance phase 21. Start with
`p19-serial` and the new `p20-input-cpu` and `p20-input-cuda`
checkpoints. The 24-worker CUDA runs returned 486,792,675 pickled
bytes per batch. Median local serialization and deserialization
took 0.295 s for all 300 results. Median P95 delivery took 5.87 ms
per job. Delivery overlaps flying. Measure assembly and recording
on fixed inputs before considering shared memory. Start a fresh
Python control from the repository root.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel quick --backend python --workers 1 --repeats 2 --run-id p21-python-quick --fixtures work\measurements\ppo\performance\e0-quick\fixtures
```

## Phase 21 — Reduce sample recording and transport overhead

2026-12-14 · Started clean at `1aa708e9`. Keep the current lists,
stacking and process pool. The [recording report](TRAINING_PERFORMANCE_RECORDING.md)
has the private candidate, commands, manifests, tests and timing
intervals. No change to production code, PPO version 4, game key
`158103aebe401671` or dependencies. No rollback needed.

- Compared direct float16 writes to a horizon-sized observation
  matrix against list and stack. Fixed PPO peak allocation fell
  from 3.45 to 1.70 MB and copy from 3.54 to 1.69 MB. All
  1,130 PPO and 1,165 copy decisions matched.
- Three Quick pairs saved 1.02%. Three Mixed Yehat pairs saved
  **0.51%** (95% interval −0.47 to +2.03%). All 1,800 Mixed fight
  records matched, including ordered scores, life ends and bootstrap.
  Both paths sent 481,777,737 bytes per batch. The largest per-worker
  sum of gaps, final drain and parent assembly together stayed below
  0.45% of dispatch. No evidence to justify shared memory.
- Three consecutive Long batches per arm matched. Parent working
  sets returned to about 641 MiB. Worker memory grew across passes
  as more pilots entered the caches. A separate run confirmed every
  tracked observation matrix was released by the end of its batch.
  Longer-term worker memory remains unmeasured.
- All 236 verification records per arm matched phase 19, including
  abandonment and retry. Passed 258 targeted tests on each pinned
  installation with each recorder. No skips, packaging or changes
  to the 217 protected files.

**Next** — Implement training performance phase 22. Reprofile the
phase 19 Python control. Use the `p20-input-cpu` and `p20-input-cuda`
post-warmup checkpoints and the matching `p20-reference-*` runs.
Phase 20 measured about 46.7 s learning on CPU and 3.0 s on CUDA.
In phase 21 the control spent 77 ms assembling the two main arrays
for Mixed. Separate those host costs from device copies, advantages
and minibatch updates before choosing the experiment. Start with a
fresh one-worker control.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel quick --backend python --workers 1 --repeats 2 --run-id p22-python-quick --fixtures work\measurements\ppo\performance\e0-quick\fixtures
```

## Phase 22 — Test the learner and inference alternatives

2026-12-14 · Started clean at `fb26a82a`. Keep the Python worker
and the existing learner. See the [learner report](TRAINING_PERFORMANCE_LEARNER.md)
for the profiles, replay comparisons, fixed timings and rerun commands.
No production changes, dependencies, version changes or rollback.

- The one-worker Quick control and all 12 serial profile jobs
  repeated. Added separate NumPy product and standardization timers
  in `performance_profile.py`. Inference accounted for 3.47% of
  exclusive time in the initial profile.
- Added `performance_update.py` for synchronized profiles, two-step
  replay and fixed updates. At 24 workers, a real post-warmup Learn
  iteration took **80.379 s CPU** and **36.498 s CUDA**, including
  46.755 and 3.049 s learning. Both reproduced phase 20 exactly.
- Tested caching the teacher's log probabilities across epochs.
  Three small fixed pairs saved 13.12% of CPU update time and 7.89%
  on CUDA. Both devices changed policy gradients on the first
  reshuffle and changed policy Adam state. On CPU even rows moving
  between full batches changed. Rejected before full-size timing.
  No overall iteration gain credited.
- Passed 208 targeted tests on each installation, including five
  new probe tests. The other 203 also passed on each with the private
  cache. No skips, packaging or changes to the 217 protected files.

### Phase 22 follow-up under D20

2026-12-14 · Started at `14a803b0`. Keep the production learner.
The [full experiment](TRAINING_PERFORMANCE_LEARNER.md#d20-reassessment-of-teacher-reuse)
bounded the numerical difference and reproduced each mode exactly.
The cache saved **5.97%** across five paired CPU iterations. CUDA
showed no whole-iteration gain in three pairs. Both devices changed
the next policy enough to alter sampled actions in all 300 next
fights and all 300 held-out fights per device.

CPU quality remains inconclusive. Across four minibatch orders, the
cached pilot dealt less net harm on the same held-out Coded subset.
The difference shrank on a balanced 300-fight Coded panel. Independent
starting copies and longer histories would help resolve the risk.
Passed 214 targeted and 203 private-cache tests per
installation. No production or checkpoint changes.

**Next** — Implement training performance phase 23. Freeze the phase 9
observation reads and phase 19 headless effects fix with PPO version 4
and game key `158103aebe401671`. No native component won. Compare
directly with [R](TRAINING_PERFORMANCE_REFERENCE.md) at `92864bba`,
keeping the phase 7 and phase 20 checkpoint trees separate. The
simulation identity changed between them. Include held-out Mixed,
the complete D18 matrix and both source suites. Start with a fresh
Quick run exercising automatic selection without a binary.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel quick --backend auto --workers 1 --repeats 2 --run-id p23-auto-quick --fixtures work\measurements\ppo\performance\e0-quick\fixtures
```

## Phase 23 — Select and verify the integrated implementation

2026-12-14 · Started clean at `d2cd168a`. Keep the phase 9 observation
reads and phase 19 headless effects fix, version 4, game key
`158103aebe401671`. No optional extension or dormant experiment in
production. See the [decision table, timings and reproduction steps](TRAINING_PERFORMANCE_INTEGRATION.md).

- Added `performance_integration.py` and `performance_combat.py` and
  regression tests for matching work, held-out sampling and protected
  replacements near asteroids. All 125 D18 comparisons agreed on both
  installations. Coverage, Long and Quick repeated in all five orders
  and worker configurations. Held-out Mixed and Empty matched R.
- Five pairs against `92864bba` saved 10.65% on Mixed. Whole Yehat
  iterations saved 2.18% on CPU and 4.27% on CUDA. Device-specific
  saves, copy, pause and restart, checks and exploiters reproduced.
  Worker memory over long runs and actual fleet time remain unmeasured.
- Passed 251 targeted tests per installation and both full source
  suites. All 217 protected files unchanged. No release or restart.

**Next** — Phase 24 can use the existing Python path in all three
flavors. Inspect the commands, specs, pins and D12 selection before
adding static checks. Keep native tools private. Start with
`git diff 326fe4f9 HEAD -- src` to confirm the selected game.

## Phase 24 — Integrate release configuration and documentation

2026-12-14 · Started clean at `2c077f67`. No changes under `src/`
since the accepted phase 19 implementation. All three distributions use
the same Python simulation. The [Windows build guide](../PACKAGING.md)
lists the commands, outputs, interpreter setup, training and rollback.

- `build.ps1` reports the interpreter and mode and rejects an in-tree
  extension shadowing a Python module. The two AI builds check the
  installed Torch wheel's CPU/CUDA flavor before D12 release selection.
  The plain build skips this check and release selection. Preserved
  the three launchers, Default pilot identity hooks and notices.
- All three specs exclude the private benchmarks, Cython, pyximport
  and Numba. Kept all dependency pins. Clarified that the standalone
  tools in `requirements-native.txt` are separate from the build tools.
  No extension qualified, so there is no preparation step, incremental
  cache, extension hidden import or binary to bundle. Clean, unchanged
  and one-edit extension times are inapplicable. For comparison the
  [rejected phase 8 probe](TRAINING_PERFORMANCE_CYTHON.md) took 5.998,
  0.490 and 2.261 s respectively.
- Static tests inspect the scripts, specs and pins. The plain source
  check hides the optional packages before capability detection. The
  learner thread test now starts a real spawned worker and compares
  the loaded Python simulation, overrides and fingerprint. Both
  installations passed 126 targeted and 2,166 full source tests each,
  with no skips. PowerShell parsed the script without executing it.
  The 217 protected files retained their names, sizes and modification times.
- Torch reported `2.15.0+cu132` and `2.15.0+cpu`. On each installation
  two Quick passes on four spawned workers retained game key
  `158103aebe401671` and digest `b1264d8b88f61009`. All 16 workers
  warmed on the requested single-thread settings without Torch.
  Manifest prefixes `57b6e3ae38efc5e7` (CUDA) and `db31e743afc03223`
  (CPU), working diff `77d9f99ee910fe24` before final documentation.
  The replay checks ran alongside tests and carry no timing claim.

Reproduce from the root in a fresh PowerShell session with unused
output names. The regular suite runs no packaging commands.

```powershell
$base = 'work\measurements\ppo\performance'
$f = "$base\e0-quick\fixtures"
$env:SDL_VIDEODRIVER = $env:SDL_AUDIODRIVER = 'dummy'
$env:PYGAME_HIDE_SUPPORT_PROMPT = '1'
foreach ($mode in 'cuda','cpu') {
    $exe = if ($mode -eq 'cpu') { '.\.venv-cpuai\Scripts\python.exe' } else { '.\.venv\Scripts\python.exe' }
    & $exe -B -m work.ppo.training_performance --panel quick --backend python --workers 4 --repeats 2 --run-id "p24-python-$mode" --fixtures $f
    if ($LASTEXITCODE) { throw "Replay failed on $mode" }
    foreach ($check in 'targeted','suite') {
        $env:TEMP = $env:TMP = $env:TMPDIR = (New-Item -ItemType Directory -Path "$base\p24-$check-$mode").FullName
        $env:STARAI_DATA_DIR = (New-Item -ItemType Directory -Path "$env:TEMP\data").FullName
        if ($check -eq 'targeted') {
            $env:PYTHONPATH = (Resolve-Path tests).Path
            & $exe -B -m unittest test_cpuai_build test_main_menu test_ppo_training.LearnerThreadTests test_release_pilots test_ppo_league test_training_performance_geometry
            $env:PYTHONPATH = $null
        } else {
            & $exe -B -m unittest discover -s tests
        }
        if ($LASTEXITCODE) { throw "$check failed on $mode" }
    }
}
```

**Next** — Phase 25 only on a separate packaging verification request.
Start with `git status --short --branch` and check the active data
directory and existing release selections before using the
[three commands](../PACKAGING.md#build-the-windows-distributions).
Actual packaged startup, child processes, archives and replay remain
unverified. No application build, release selection or fleet run here.

### Phase 24 follow-up — Recover from a locked ZIP input

2026-12-14 · The user's plain build reached the archive step and
PowerShell's `Compress-Archive` failed on `_internal/base_library.zip`.
Reproduced the sharing violation with its three-argument
`File.Open` while a second reader held the file. The original lock
had cleared by inspection. Its owner is unknown.

- All three commands now use `archive_distribution.py` with ordinary
  shared reads, bounded retries, streamed ZIP64 support and replacement
  only after the staged ZIP closes. The [archive-only retry](../PACKAGING.md#retry-a-failed-zip-step)
  reuses the existing distribution without rerunning selection or the build.
- Read all 1,963 plain distribution files (96,598,044 bytes) into a
  discard sink with the library open for shared reading. A separate
  exclusive lock released after 400 ms succeeded on the third open.
  The existing distribution and the two AI archives were left alone.
- PowerShell parsed `build.ps1`. Ran `python -B -m unittest
  test_archive_distribution test_cpuai_build` with `tests` on
  `PYTHONPATH` and isolated temporary and data directories. All 24
  tests passed per installation. The writer was mocked. Actual archive
  creation and phase 25 verification remain pending.

## Phase 25 — Scheduled packaging verification

These measurements predate the [removal of build restrictions](#keep-trained-pilots-across-builds).

2026-12-14 · Started clean at `508cf905`. The user requested checks on
the existing builds, then authorized private builds of all three flavors
for a fresh run. The user's original `dist`, pilots and schedule stayed
in place. The private workspace used empty pilot data and its own
`pilots/release`. No fleet training was started by the verifier.

### Initial finding and correction

All three original ZIPs matched their installed trees and all three
applications passed their original smoke tests. Both AI executables
selected the right device, started fight workers and resumed training.
Both **failed release identity**. The source hash included the 46-byte
`Objects/Ships/Orz/A3/desktop.ini` containing Explorer view settings.
The packaged trees contained all 1,833 other assets with identical
bytes. The simulation settings and all 11 dependency hashes matched.
The correct D12 fallback kept checks local to each executable. Neither
executable could supply a qualifying check to the next source build.

On the original private checkpoints, the two champion hashes differed
only in the evaluation fingerprint. Comparing the other champion fields
and the ordered outputs identified no numerical difference. This was a
diagnostic only. The corrected builds must pass exact replay including
the evaluation fingerprint. No old score or checkpoint was converted.

- `identity.py` now ignores Explorer's `desktop.ini` at any depth and
  casing, alongside the existing bytecode exclusions. Other INI files,
  code, game assets, dependencies and executable bytes remain covered.
- `build.ps1` names the expected flavor in the packaged smoke test.
  `src/main.py` checks the plain exclusions, CPU or CUDA wheel and the
  embedded D12 proof on the build host before writing a new ZIP.
  Ordinary runtime fallback on another machine is unchanged.
- The source key is now `9ce20785b86b84ea`, assets `b8e6dd267b769b2b`
  and normal Yehat evaluation `34d844e8f45060c9`. Keep version 4,
  the same Python simulation, and the [phase 23 decisions](TRAINING_PERFORMANCE_INTEGRATION.md).
  The changed files invalidate previous run identities. Use the same
  executable, environment and data directory to resume a run.

### Clean distributions

The [scheduled verifier](../work/ppo/performance_package.py) checked
every archive member by name and SHA-256 against the corresponding
folder, including `base_library.zip`. It inspected embedded imports,
notices, flavor and pilot choices, then launched each executable with
dummy SDL drivers in a fresh data directory. Times below are one
launch through smoke-test exit, including asset loading. All hashes
in this section are SHA-256 prefixes.

| Flavor | Files | Folder bytes | ZIP bytes | ZIP hash | Smoke (s) |
| --- | ---: | ---: | ---: | --- | ---: |
| StarAI | 1,963 | 96,598,986 | 74,502,037 | `17e8f8527425cd7b` | 3.927 |
| StarAI_CPUAI | 4,605 | 559,723,220 | 235,171,447 | `8c533974f6e4bdc9` | 5.267 |
| StarAI_Train | 4,633 | 3,180,904,943 | 2,222,801,651 | `bad1ca28a8c61129` | 5.378 |

Plain started without NumPy, Torch or pilots. Both AI builds have the
trainer and service, Python simulation, pygame-ce 2.5.8, NumPy 2.5.5
and Torch 2.15.0 for their device. Both correctly selected Coded for
all 25 ships. No trained Default weights were available in this fresh
fixture. The source release tests separately exercised positive
selection and pilot loading. CPU and CUDA Default manifest hashes
were `92911762157803ce` and `95dde1980b9e27ac`.

### Replay

The verifier passes a private copy of the measurement scripts to the
shipped executable through its multiprocessing entry point. Its import
path includes the bundled libraries and the measurement scripts only.
The executable selects its device automatically and opens the normal
fight pool. Worker initialization verifies each child's local game.
Only the measurement scripts run from outside the bundle.

On each installation the uninterrupted source run used the phase 6
Yehat fixture against Yehat and Vux, four copy rounds, seeds 0/10/11/12,
check seeds 1000/1001 and training seeds starting at 100000. Two fight
workers, one learner thread, 400-tick training cap. The packaged run
paused after the first post-warmup policy update and before the check.
The verifier checked that the three files from the previous save were
unchanged. A fresh process restored the save with one worker and repeated
the dropped step, then ran the next update and an exploiter. Compared
32 copy fights, 48 evaluation fights and 144 training fights per reference,
including ordered samples, weight and optimizer hashes, scores, opponent
draws, champion and playable pilot. These are private correctness fixtures.

| Build | Executable hash | Local game key | Replay digest | Result against source |
| --- | --- | --- | --- | --- |
| CPU | `bd603c7add0450b3` | `05c6d1dcacbcdb41` | `2001cd7f528855e0` | Exact |
| CUDA on RTX 3090 | `e48e6b233b0a8263` | `adec0c294eea88f0` | `1158bd9174c421d8` | Exact |

Both restored processes retained their own local game keys. Both matched
the source proof, the normal evaluation key and all 11 library hashes.
The comparison includes every check label from the reduced replay panel.
It makes no comparison between CPU-trained and CUDA-trained weights.

### Timing and reproduction

Used the [phase 23 host](TRAINING_PERFORMANCE_INTEGRATION.md#comparison-conditions),
64-bit CPython 3.15.3 and PyInstaller 6.22.3. Measured one pass per
flavor with a stopwatch around PowerShell. The elapsed times include
selection for AI, PyInstaller, smoke test and ZIP, excluding source
tests. The second pass reused the analysis directories with no source
edits. It still ran pilot selection and collection. PyInstaller reported
changed exclusions during analysis. Some checks ran concurrently, so
the timings describe this machine's runs only. No winning extension
required compilation. The Python-only builds are the control.

| Flavor | Clean total (s) | Incremental total (s) | PyInstaller clean / incremental (s) |
| --- | ---: | ---: | ---: |
| StarAI | 27.220 | 23.189 | 13.600 / 9.006 |
| StarAI_CPUAI | 111.875 | 108.852 | 70.167 / 70.554 |
| StarAI_Train | 157.215 | 154.173 | 69.920 / 67.997 |

All six builds completed the release smoke test and wrote their ZIPs.
The incremental AI runs regenerated the identity hook. The clean builds
were used for the archive inventory and training replays above.

**Source verification** — Each installation passed 145 targeted tests
and 2,177 full tests without skips. Used the phase 24 isolation commands
with new `p25-*-fixed` directories and OMP, MKL and OpenBLAS thread
counts set to one. Targeted modules were `test_training_performance`,
`test_cpuai_build`, `test_archive_distribution`, `test_release_pilots`,
`test_ppo_training.LearnerThreadTests`, `test_main_menu` and
`test_ppo_league`. PowerShell also parsed the build file cleanly.
Repeated phase 24 Quick with four workers and phase 23 combat on both
installations. Both reproduced `b1264d8b88f61009` twice and
`e5d52985f0cfa05c` over all 125 comparisons and 10,065 ticks.

**Scheduled reproduction only** — Use a fresh private copy of the
matching `src` bytes, `LICENSES`, `LICENSE`, `NOTICE.md`, `StarAI.ico`,
the three specs, `build.ps1` and `archive_distribution.py`. The example
uses the same layout as this run. Start in the repository root in a new
PowerShell session and test the same revision first.

```powershell
$base = 'work\measurements\ppo\performance'
$project = (Resolve-Path "$base\p25-release").Path
$gpu = (Resolve-Path .venv\Scripts\python.exe).Path
$cpu = (Resolve-Path .venv-cpuai\Scripts\python.exe).Path
$env:PYTHONPATH = $null
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:STARAI_DATA_DIR = (New-Item -ItemType Directory "$project\private-data" -ErrorAction Stop).FullName
$env:TEMP = $env:TMP = $env:TMPDIR = (New-Item -ItemType Directory "$project\private-temp" -ErrorAction Stop).FullName
$env:PYINSTALLER_CONFIG_DIR = (New-Item -ItemType Directory "$project\private-pyi" -ErrorAction Stop).FullName
foreach ($name in 'StarAI','StarAI_Train','StarAI_CPUAI') {
    $exe = if ($name -eq 'StarAI_CPUAI') { $cpu } else { $gpu }
    $timer = [Diagnostics.Stopwatch]::StartNew()
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$project\build.ps1" -SkipTests -BuildName $name -PythonPath $exe
    if ($LASTEXITCODE) { throw "Build failed for $name" }
    $timer.Elapsed.TotalSeconds
}
```

For the incremental measurement only, a private copy of the script
replaced `--clean` with `--distpath incremental/dist`, used fresh private
data and temp directories and put the executable check, smoke data and
ZIP under `incremental`. The repository build commands still clean
intermediates. Verify the clean outputs in a new session using the
[scheduled commands](../PACKAGING.md#verify-finished-windows-distributions)
with `--dist work\measurements\ppo\performance\p25-release\dist`.
Use fresh run IDs for repeats.

Under `work/measurements/ppo/performance/`, the `p25-fixed-` manifest
hashes were `6d3a24296ceb17ff` (plain), `5a8efb596dab1433` (CPU)
and `6351b9c1da0ffb63` (CUDA). Verifier hash `98438046f03e257d`.
Earlier `p25-plain-check`, `p25-cpu` and `p25-cuda` runs retain the
original build evidence. The first CPU check stopped at the identity
mismatch after pause, so the restore was run separately on that
checkpoint. The verifier now exercises both branches before reporting
an identity mismatch.

**Closeout** — All 25 phases are accounted for. Long-run memory, full
fleet time and the eventual number of qualifying pilots remain unmeasured.

## Keep trained pilots across builds

2026-12-14 · The phase 11 source comparison could disqualify a fleet
after a menu edit. At the user's request, remove build identity from
release selection, promotion, saved scores and training resume. This
also removes the need for the phase 25 embedded proof. Existing
version 4 training data and older qualifying pilot pairs need no
conversion. See [training and release instructions](../PACKAGING.md#train-for-a-later-release).

- Both AI builds select loadable User-Trained pilots using the saved
  margin under current harm rules. They still verify the model pair,
  record its SHA-256 and load the chosen pilots in the smoke test.
- Resume checks the schedule and learner formats, settings, seeds
  and pool sequence. Older build fields are ignored. For paired
  comparisons, the trainer tracks the ordered fight panel separately.
- The game digest still protects cached baseline results and checks
  that workers in a live batch agree. A rebuild can cost a new set of
  baseline fights without discarding trained pilots or their scores.
- The scheduled verifier still compares packaged replays and checks
  the installed files. This follow-up uses isolated source tests and
  static build checks only.

**Verification** — The initial 169 targeted tests passed. After adding
the manifest inventory test, both `.venv` and `.venv-cpuai` passed
2,176 tests each with `python -B -m unittest discover -s tests`.
An isolated upgrade check used the PPO modules from `b8b8799e` to
save a schedule, both learners, a pool snapshot and a pilot scored
with synthetic fight results. After a menu edit in the temporary
source tree, the current code resumed at iteration 12 without a
champion recheck. Selection and inference loading succeeded before
and after saving again, with the same +0.4 margin.
