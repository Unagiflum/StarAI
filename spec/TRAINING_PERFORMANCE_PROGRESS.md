# Training performance progress

**Next chat** — Implement [training performance phase 1](TRAINING_PERFORMANCE_SPEC.md#phase-1-resolve-dependencies-and-prepare-the-upgrade).

Read the [specification](TRAINING_PERFORMANCE_SPEC.md) and
[PPO D20](PPO_TRAINING_SPEC.md#d20-reproducible-training-performance).
Run one requested phase. Update the row, add its handoff below and move
the next-chat link. Use **Measured, kept**, **Measured, rejected**,
**Inconclusive**, **Complete** or **Blocked** as appropriate. Explain
incompatibilities, deferred work and changes of direction. A rejected
optimization does not require another chat to undo.

| Phase | Scope | Status | Evidence to leave |
| ---: | --- | --- | --- |
| 1 | [Resolve dependencies and prepare the upgrade](TRAINING_PERFORMANCE_SPEC.md#phase-1-resolve-dependencies-and-prepare-the-upgrade) | Ready | Pinned candidate tools and rollback inventory |
| 2 | [Capture the original speed and outputs](TRAINING_PERFORMANCE_SPEC.md#phase-2-capture-the-original-speed-and-outputs) | Planned | Original E0 measurements and replay inputs |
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
