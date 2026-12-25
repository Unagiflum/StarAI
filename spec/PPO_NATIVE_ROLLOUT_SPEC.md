# Incremental native fight generation

2026-12-19 · Follow-up to the [isolated experiment](TRAINING_PERFORMANCE_CPP_RESULTS.md).
[Progress](PPO_NATIVE_ROLLOUT_PROGRESS.md) records checkpoints and validation.

## Scope and authority

Integrate an optional Windows x64 CPU implementation of PPO training fights
with the existing CPU and CUDA trainers. Keep [PPO D1–D21](PPO_TRAINING_SPEC.md),
the Python battle rules, controller information and event attribution as
the reference. No changes to the AI training objective, save format,
user workflow, application dependencies or live gameplay. The 4.53× result
applied to one homogeneous private batch. Measure the mixed case separately.

## Phases

1. Establish a standalone build and production interface independent of
   private experiments. Generate masks and constants from current compact
   assets and schemas. Fail closed to Python for an absent, stale or
   incompatible accelerator. Validate identity in the parent and workers.
   Use a single general DLL. Never compile during training or tests.
2. Dispatch eligible ordinary RolloutJob fights directly into native
   buffers. Keep unsupported jobs in the Python process pool. Share the
   configured CPU budget, preserve the 300-job plan, each job's seed,
   output order, learner and league inputs. Allow concurrent completion
   and forward progress counts. On pause or error cancel both paths,
   drain in-flight jobs and discard the unfinished step. Preserve the
   existing checkpoint, retry and live change detection rules.
3. Initial expansion targets neural fights among Yehat, Earthling, Supox,
   Spathi and Druuge. Include Earthling Coded and Original only against
   a training Yehat. Authorize individual combinations only after
   differential checks. Preserve delays, reflection and unmarked pilots,
   weighted damage, quiet time, bootstrap, strength cells and replacement.
   Keep the Python path for other cases including copies and evaluation.
   Exercise real mixed source batches with isolated data. Compare ordered
   outputs, pause, resumption, and learner behavior before measuring speed.
4. After explicit training pause confirmation, run paired end-to-end
   mixed trials against optimized Python, including setup, dispatch,
   transfers and ordered Fight delivery. Release training immediately
   afterwards. Use current private fixtures and report coverage and
   uncertainty. Decide on further investment from that evidence.
5. On 2026-12-19 the user requested the remaining PPO fights and
   correctness checks only. Expand in independently buildable groups.
   Use targeted tests while developing and reserve the full suite for
   the final check. No timing or profiling. Preserve the original
   Python controllers where a scripted decision has not been ported.
   A worker may advance a native fight between decisions using only the
   observation and action index, keeping Python objects out of native
   physics. Track this separately from fully native generation.
   Keep Python as the reference and fallback for unverified mechanics.
   Leave shared gameplay, copying, evaluation and packaging verification
   on their existing schedules.

6. Follow-up while packaged training is active. Implement remaining
   speed improvements with targeted correctness checks and separate
   commits. Prioritize removing scripted decisions from the process
   pool and amortizing policy inference across independent fights.
   Preserve controller inputs, memory, per-pilot random draws, per-fight
   results and the configured concurrency budget. Keep the Python
   decision path for any unverified Coded or Original strategies.
   Leave evaluation, copying and gameplay unchanged. Work from source
   with private fixtures only. Do not time or profile while training.

7. On 2026-12-24 the user requested a benchmark of a complete turn
   followed by further optimization. Measure a restored main-pilot
   turn with normal updates and saves, the end-of-turn check and a
   league panel. Report cold baseline work separately. This phase
   extends the previous scope to ordinary PPO evaluation, league
   panels, copying and learner performance. Prioritize changes using
   the measured costs. Preserve the existing strengths, opening and
   perception rules, single-deployment scoring, teacher labels,
   student stretches, row order, objective, optimizer and resume
   behavior. Keep unverified or custom jobs on Python. Validate each
   step against the Python reference, including per-field checks of
   evaluation results and the impact on pilot selection. Leave live
   gameplay, the user's data and packaging unchanged. Get a fresh
   training pause confirmation before each measurement window.

8. On 2026-12-24 the user requested reliable acceleration across frequent
   source changes and distributed Windows builds. This revises the earlier
   packaging scope. A stale fingerprint had silently produced an AI
   release with Python-only fights. Require both AI build commands to
   validate the accelerator under their own interpreter, rebuild a missing
   or incompatible pair, then require native parity before packaging, even
   when the general suite is skipped. Keep the full source fingerprint.
   Only hardware-specific optimizations that cannot run on the builder
   may skip their dedicated checks. Verify a real packaged PPO fight
   against Python and require proof of native execution. Verify the
   validated files in the finished ZIP before publication, including on
   archive retry. The plain release stays free of the accelerator.
   Show simulation coverage and learning device during training. Record
   the accelerator version, fallback reason and actual dispatch counts
   in the training log. Count scripted fights separately.

9. On 2026-12-25 the user requested Windows High QoS for native fights,
   followed by benchmarking and further speed work. Keep below-normal
   scheduling priority and the configured CPU budget. Compare Windows
   management with explicit High QoS on the same private 200-second
   fights with a populated pool. Count grouped fights separately from
   native coverage, including how many fights share opponent weights.
   Check further changes against the same ordered outputs. Preserve
   float32 learning, optimizer state, checkpoint order, pause and retry.

## Compatibility and verification

At runtime, retain Python fallback for an absent or incompatible accelerator
and unsupported jobs. Never require a compiler on the player's computer.
An AI release build must fail if it cannot supply a verified accelerator.
Keep the plain game free of the trainer. Never load a DLL from a pilot or
user data directory. Verify the binary, schema, combat data and numerical
dependencies. A change during a batch invalidates the batch. Preserve
the learner's existing version 4 resume checks. Choose the implementation
before dispatch and do not silently replace a failed result partway through
an update. Keep the source build and test data separate from user pilots,
the packaging tree and the running application.
