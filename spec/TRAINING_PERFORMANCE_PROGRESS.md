# Training performance progress

**Next chat** — Implement [training performance phase 2](TRAINING_PERFORMANCE_SPEC.md#phase-2-capture-the-original-speed-and-outputs).

Read the [specification](TRAINING_PERFORMANCE_SPEC.md) and
[PPO D20](PPO_TRAINING_SPEC.md#d20-reproducible-training-performance).
Run one requested phase. Update the row, add its handoff below and move
the next-chat link. Use **Measured, kept**, **Measured, rejected**,
**Inconclusive**, **Complete** or **Blocked** as appropriate. Explain
incompatibilities, deferred work and changes of direction. A rejected
optimization does not require another chat to undo.

| Phase | Scope | Status | Evidence to leave |
| ---: | --- | --- | --- |
| 1 | [Resolve dependencies and prepare the upgrade](TRAINING_PERFORMANCE_SPEC.md#phase-1-resolve-dependencies-and-prepare-the-upgrade) | Complete | [Tested pins, setup and rollback](TRAINING_PERFORMANCE_SETUP.md) |
| 2 | [Capture the original speed and outputs](TRAINING_PERFORMANCE_SPEC.md#phase-2-capture-the-original-speed-and-outputs) | Ready | Original E0 measurements and replay inputs |
| 3 | [Upgrade the CPU environment](TRAINING_PERFORMANCE_SPEC.md#phase-3-upgrade-the-cpu-environment) | Planned | Working CPU stack and E1 CPU result |
| 4 | [Upgrade the CUDA and development environment](TRAINING_PERFORMANCE_SPEC.md#phase-4-upgrade-the-cuda-and-development-environment) | Planned | Working CUDA stack and E1 comparison |
| 5 | [Build the deterministic fight replay checks](TRAINING_PERFORMANCE_SPEC.md#phase-5-build-the-deterministic-fight-replay-checks) | Planned | Repeatable fights and mismatch diagnostics |
| 6 | [Make learning and resume repeatable](TRAINING_PERFORMANCE_SPEC.md#phase-6-make-learning-and-resume-repeatable) | Planned | Repeatable updates and resume on each device |
| 7 | [Profile the upgraded reference](TRAINING_PERFORMANCE_SPEC.md#phase-7-profile-the-upgraded-reference) | Planned | Profiled Python control R and ranked costs |
| 8 | [Measure straightforward Cython compilation](TRAINING_PERFORMANCE_SPEC.md#phase-8-measure-straightforward-cython-compilation) | Planned | Per-module Cython results and build costs |
| 9 | [Test a Python-only optimization](TRAINING_PERFORMANCE_SPEC.md#phase-9-test-a-python-only-optimization) | Planned | Best simple Python control |
| 10 | [Test native wrapped geometry](TRAINING_PERFORMANCE_SPEC.md#phase-10-test-native-wrapped-geometry) | Planned | Typed delta benchmark and isolated build command |
| 11 | [Select one backend safely and identify the game](TRAINING_PERFORMANCE_SPEC.md#phase-11-select-one-backend-safely-and-identify-the-game) | Planned | Consistent selection and comparison identities |
| 12 | [Accelerate observation encoding](TRAINING_PERFORMANCE_SPEC.md#phase-12-accelerate-observation-encoding) | Planned | Measured observation loop |
| 13 | [Compare NumPy and a JIT on the same calculation](TRAINING_PERFORMANCE_SPEC.md#phase-13-compare-numpy-and-a-jit-on-the-same-calculation) | Planned | NumPy and Numba comparison |
| 14 | [Evaluate float32 and mixed precision](TRAINING_PERFORMANCE_SPEC.md#phase-14-evaluate-float32-and-mixed-precision) | Planned | Precision and error table |
| 15 | [Optimize collision candidate selection](TRAINING_PERFORMANCE_SPEC.md#phase-15-optimize-collision-candidate-selection) | Planned | Ordered candidate selection and timing |
| 16 | [Optimize exact collision geometry](TRAINING_PERFORMANCE_SPEC.md#phase-16-optimize-exact-collision-geometry) | Planned | Exact geometry comparison |
| 17 | [Reduce world bookkeeping](TRAINING_PERFORMANCE_SPEC.md#phase-17-reduce-world-bookkeeping) | Planned | World lifetime and allocation results |
| 18 | [Optimize Coded predictions](TRAINING_PERFORMANCE_SPEC.md#phase-18-optimize-coded-predictions) | Planned | Coded prediction and copy costs |
| 19 | [Test Original and a remaining simulation hotspot](TRAINING_PERFORMANCE_SPEC.md#phase-19-test-original-and-a-remaining-simulation-hotspot) | Planned | Original and residual simulation costs |
| 20 | [Tune worker and thread counts](TRAINING_PERFORMANCE_SPEC.md#phase-20-tune-worker-and-thread-counts) | Planned | Worker scaling and cancellation |
| 21 | [Reduce sample recording and transport overhead](TRAINING_PERFORMANCE_SPEC.md#phase-21-reduce-sample-recording-and-transport-overhead) | Planned | Transfer cost and memory bounds |
| 22 | [Test the learner and inference alternatives](TRAINING_PERFORMANCE_SPEC.md#phase-22-test-the-learner-and-inference-alternatives) | Planned | Learner and inference results |
| 23 | [Select and verify the integrated implementation](TRAINING_PERFORMANCE_SPEC.md#phase-23-select-and-verify-the-integrated-implementation) | Planned | Combined speed, replay and adoption report |
| 24 | [Integrate release configuration and documentation](TRAINING_PERFORMANCE_SPEC.md#phase-24-integrate-release-configuration-and-documentation) | Planned | Documented build setup and static tests |
| 25 | [Scheduled packaging verification only](TRAINING_PERFORMANCE_SPEC.md#phase-25-scheduled-packaging-verification-only) | Separate schedule | Explicitly requested release checks only |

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
