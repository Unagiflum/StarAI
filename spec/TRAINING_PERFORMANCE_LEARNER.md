# Phase 22 — PPO updates and worker inference

2026-12-14 · Started clean at `fb26a82a`. **Keep the existing
learner and single-decision NumPy inference.** Reusing the frozen
teacher's outputs changed the policy gradient at the first shuffle
after epoch one on both CPU and CUDA. This was intended as an exact
refactor. The [agreement rule](TRAINING_PERFORMANCE_SPEC.md#numerical-agreement)
rules it out. No production change, new dependency, compilation or
rollback. No iteration speedup credited.

## Where the time went

Windows x64, i9-12900K, 16 physical cores, 24 logical processors,
64 GiB RAM, RTX 3090 with 24 GiB, driver 610.88. Both installations
used Python 3.15.3, NumPy 2.5.5, pygame-ce 2.5.8 and Torch 2.15.0
(CPU or cu132). The learner used 16 threads, deterministic algorithms
and the CUDA workspace `:4096:8` where applicable. Fight workers used
one BLAS thread and compact assets. No Torch imports added to the
game or its workers.

The game key remains `158103aebe401671`, PPO state version 4.
Kept the phase 19 Python simulation, 64 headings, 24 ticks/s, five
asteroids, 20% high-speed starts, harm 4, 682 inputs (schema 15)
and 24 actions (schema 1). The two 512-wide hidden layers use
float32, with float16 trajectories and float64 simulation.

### Worker

The fresh one-worker Quick control took 6.991 and 6.993 s after
0.762 and 0.777 s startup and warmup. Both 32-fight runs reproduced
`b1264d8b88f61009` with 7,680 ticks and 7,175 samples. Yehat took
3.045 and 3.007 s, Orz 3.946 and 3.987 s.

Reprofiled nine frozen Mixed jobs covering Yehat, Orz and Slylandro
against Coded, Original and neural opponents, plus three with the
trained Yehat copy. The first worker profile attributed 1.240 of
35.733 exclusive seconds (3.47%) to neural inference, including
0.999 s in `PilotWeights.logits_from_standardized`. Halving the
whole group would save about 1.74% of profiled time.

The [serial runner](../work/ppo/performance_profile.py) now adds a
separate pass timing each standardization and each NumPy matrix
product. A view intercepts the right operand and passes the same
array layout to NumPy. It leaves bias addition, ReLU, action draws and
recording outside the product timer. Standardization took 0.401 s
for 18,020 calls and 54,027 products took 0.784 s. These diagnostics
include timer overhead and run separately from cProfile. All passes
matched the phase 19 replay `f2a2c0084505dd84`.

### Learn

Restored the [phase 20](TRAINING_PERFORMANCE_WORKERS.md) post-warmup
Yehat checkpoints independently on each installation. Every run
verified the inventory, regenerated the draw plan, warmed 24 workers
and replayed the small phase 6 update. Timed a real
`ShipTraining.iterate` at iteration 3, including the save. Seeds
100030–100032 supplied 300 fights of 1,200 ticks against the 25 hulls
and all four strength cells. Each device used its own learned copy.

| Device | Cold pool s | Fly s | Update s | Save s | Iterate s | Decisions and samples | Learner share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 4.734 | 33.557 | 46.755 | 0.057 | 80.379 | 352,034 | 58.2% |
| CUDA | 4.595 | 33.371 | 3.049 | 0.059 | 36.498 | 352,359 | 8.4% |

| Device | Fly ticks/s | Decisions and samples/s | Fights/s | P95 job s | Tail s | Parent / worker peak MiB | GPU peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 10,728 | 10,491 | 8.94 | 3.305 | 1.218 | 1,802 / 452 | — |
| CUDA | 10,788 | 10,559 | 8.99 | 3.248 | 1.106 | 2,644 / 460 | 926 |

Each row is a fresh control measurement. Both control and profiling
runs reproduced the respective phase 20 ordered fights, opponent
scores, update statistics, teacher, policy, critic and Adam states
(`94e50750bd1e8564` CPU, `dfcf2b19fd734ecc` CUDA). CUDA learning
accounted for a small fraction of the iteration, so the conditional
Torch compilation experiment did not apply.

### Update breakdown

The new [update probe](../work/ppo/performance_update.py) uses local
Python line events on the actual update method. It synchronizes CUDA
at section boundaries and times explicit tensor transfers separately.
Scalar reads stay in their enclosing sections. The following times
include instrumentation and synchronization. Use the preceding table
for end-to-end timing.

| Section | CPU s | CUDA s |
| --- | ---: | ---: |
| Stack inputs and actions | 0.079 | 0.116 |
| Send tensors to device | <0.001 | 0.205 |
| Return critic values to host | <0.001 | 0.001 |
| Old policy, critic, entropy and bootstrap | 5.690 | 0.095 |
| Backward GAE | 0.138 | 0.165 |
| Returns, normalization and trainable indices | 0.005 | 0.005 |
| Shuffling, gathering and widening minibatches | 0.670 | 0.056 |
| Critic updates | 16.330 | 0.861 |
| Policy updates including penalty and entropy | 22.357 | 1.303 |
| Frozen teacher forward and log softmax | 5.551 | 0.335 |
| KL and epoch bookkeeping | 0.052 | 0.051 |
| Setup and statistics | 0.035 | 0.001 |
| Total | 50.907 | 3.193 |

CUDA transferred 489,879,052 bytes to the device and 1,410,616 back.
The CPU calls moved no tensors between devices. Both learners used
eight complete epochs of 8,192-row minibatches with a short last
batch. Each optimizer stepped 344 times on CPU and 352 on CUDA.

## Trial and decision

The frozen teacher sees the same individual rows in every epoch.
The private trial stored its first-epoch log probabilities in a
float32 matrix indexed by original sample number. Later epochs
gathered that matrix with the existing shuffled indices. Nothing was
carried between updates. This costs about 32.2 MiB at 352,000 rows.
Avoiding seven of eight teacher passes with free cache writes and
reads could save at most about 4.86 s on CPU (5.75% of the profiled
iteration) and 0.29 s on CUDA (0.81%). Even eliminating GAE entirely
would save less than 0.5% on either device.

The trial preserved the sampling streams, discount 0.998, GAE λ 0.97,
advantage normalization, three critic-only warmups, teacher penalty
0.3 at the first policy update and KL stop at 0.02. The runner creates
the trial from the installed update in a private directory, checking
the loop and teacher block before substituting them. It records the
generated code and hash. No candidate path enters production.

### Two consecutive updates

From each small phase 6 save, four workers regenerated two real
iterations of 24 fights each (Yehat and Vux, 400 ticks) and the
intervening check. Each arm ran in a fresh interpreter. Compared
ordered results including actions, observations, life ends, bootstrap,
rewards and scores. The learner trace includes critic values, GAE,
normalized advantages, row permutations, teacher outputs, losses,
unclipped gradients and KL. Loaded network and optimizer states were
hashed separately from their file encodings.

All first-update inputs and both initial minibatches agreed. At
minibatch 3 (epoch two), both devices changed the teacher outputs
and the policy gradient. The first different CPU value was for
sample 5,147, action 0, row 17. The direct log probability was
−8.2850084305 and the cached one −8.2850093842. On CUDA, sample
8,102, action 0, row 10 changed from −3.8513290882 to −3.8513293266.
Indices are zero-based. The scalar policy loss first changed at
minibatch 4 on both devices. Final policy parameters and policy
Adam states differed. The CUDA champion weights also differed in the
private check. No check score contributed to the decision.

Recomputed the teacher alongside each read in an untimed replay.
Errors below are cached minus fresh float32 log probabilities,
summarized in float64, including exact matches. Both updates made
16 policy and 16 critic steps. On CUDA all differences involved
a row moving between a full batch and the short last batch. On CPU
6,880 first-update differences were between two full batches. A
cache keyed by sample and batch size would still be unsafe.

| Device and iteration | Changed / values | Max absolute | P99 absolute | RMS | Signed bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU 3 | 15,057 / 1,725,120 | 7.63e−6 | 0 | 1.52e−7 | +5.12e−10 |
| CPU 4 | 8,956 / 1,738,560 | 7.63e−6 | 0 | 8.86e−8 | −1.49e−10 |
| CUDA 3 | 179,880 / 1,728,960 | 7.63e−6 | 1.91e−6 | 4.89e−7 | +1.77e−9 |
| CUDA 4 | 215,567 / 1,761,408 | 1.14e−5 | 1.91e−6 | 5.04e−7 | +6.66e−9 |

All 48 rollout and 16 evaluation records per device matched between
arms. On the next update, the changed policy produced different
old action log probabilities on the same samples. All 16 policy
gradients differed. The permutations, critic losses and gradients,
critic and its optimizer, teacher weights and scores still matched.
Neither run crossed the KL stop. A targeted test forces an early stop
and checks that the remaining epochs still train the critic.

Both two-step traces repeated from the same saves. CPU hashes were
`a0dfc831961a0fbb` (control) and `5daecc2169c4b4ac` (cache). CUDA
hashes were `dfd1977e3f88dbfd` and `014b87b26b833aea`. The controls
also matched the phase 6 checks recorded against this game in phase 20.
An initial probe compared a tuple of successors to its stored JSON
list. Comparing both sides after JSON serialization resolved that
diagnostic issue.

### Fixed update costs

Reused only the newly verified first-update fights, with 8,985 CPU
or 9,005 CUDA samples. Each measurement used a fresh process, one
untimed warmup and the same restored starting state. Synchronization
bracketed the CUDA update. Each arm reproduced its own trace's
statistics and five sets of model and optimizer hashes. Three
alternating pairs only give a low-confidence screen.

| Order | CPU direct / cached s | CUDA direct / cached s |
| --- | ---: | ---: |
| AB | 1.19061 / 1.01112 | 0.11804 / 0.10873 |
| BA | 1.14195 / 0.99213 | 0.11174 / 0.11176 |
| AB | 1.11787 / 1.01408 | 0.11403 / 0.10009 |

Median paired update time saved was 13.12% on CPU (95% interval
9.29–15.08%) and 7.89% on CUDA (−0.01 to +12.22%). The corresponding
update throughput changes were +15.10% and +8.57%. Resampled 10,000
whole pairs with seed 131700. Both intervals span the observed range.
Because the cache failed exact replay, the screen ended here. No
cached 300-fight Learn comparison or extrapolated fleet savings.
**Phase 22 leaves overall iteration performance unchanged.**

## Reproduction

Start at the repository root with the [pinned installations](TRAINING_PERFORMANCE_SETUP.md)
and no thread overrides. Use the frozen E0 fixtures
(`0f7d29c6744181db`), the trained copy from [phase 19](TRAINING_PERFORMANCE_ORIGINAL.md)
and the private checkpoints in the [phase 20 reproduction instructions](TRAINING_PERFORMANCE_WORKERS.md#reproduction).
Use fresh run IDs. All result directories, temporary files, schedules,
pools and repositories stay under `work/measurements/ppo/performance`.
The current serial command includes the additional inference pass.

```powershell
$b = 'work\measurements\ppo\performance'
$py = '.\.venv\Scripts\python.exe'
$cpu = '.\.venv-cpuai\Scripts\python.exe'
$f = "$b\e0-quick\fixtures"
& $py -B -m work.ppo.training_performance --panel quick --backend python --workers 1 --repeats 2 --run-id p22-python-quick --fixtures $f
& $py -B -m work.ppo.performance_profile --run-id p22-inference --fixtures $f --copy-from "$b\p19-serial"
foreach ($device in 'cpu','cuda') {
    $exe = if ($device -eq 'cpu') { $cpu } else { $py }
    $inputs = @('--device', $device, '--reference', "$b\p20-reference-$device")
    & $exe -B -m work.ppo.performance_update @inputs --workers 24 --input "$b\p20-input-$device" --run-id "p22-profile-$device"
    if ($LASTEXITCODE) { throw "Profile failed on $device" }
    & $exe -B -m work.ppo.performance_learn @inputs --workers 24 --input "$b\p20-input-$device" --iteration-only --run-id "p22-learn-$device"
    if ($LASTEXITCODE) { throw "Learn failed on $device" }
    & $exe -B -m work.ppo.performance_update @inputs --workers 4 --verify --pairs 3 --run-id "p22-fixed-$device"
    if ($LASTEXITCODE) { throw "Replay failed on $device" }
}
```

Omit `--pairs 3` for the untimed `p22-steps-*` replay. The
`difference.json` file records the first discrepancy between arms.
A completed experiment can report an inexact candidate. Each
`cache/teacher_errors.json` in the fixed runs gives the full error
summary. The generated cached update SHA-256 begins
`8ba4327616d980ea` on both installations.

| Run | Manifest SHA-256 prefix | Update probe prefix |
| --- | --- | --- |
| `p22-python-quick` | `282fce4187032257` | — |
| `p22-serial` | `d41b92efd1752eb7` | — |
| `p22-profile-cpu` | `4d0405436871638a` | `1bab85e45ea9ad66` |
| `p22-profile-cuda` | `95d91c547cbd269a` | `1bab85e45ea9ad66` |
| `p22-steps-cpu` | `01e059970b92468f` | `1c6cfa7ed9c978c7` |
| `p22-steps-cuda` | `87d9a480a0dcb970` | `1c6cfa7ed9c978c7` |
| `p22-learn-cpu` | `f6708a9f556807f2` | `1c6cfa7ed9c978c7` |
| `p22-learn-cuda` | `153d0c042197df20` | `1c6cfa7ed9c978c7` |
| `p22-inference` | `77c5451f55314025` | `f72cf5ad09bbae61` |
| `p22-fixed-cpu` | `efcbcc1024e20007` | `730c8d4e2f5a4370` |
| `p22-fixed-cuda` | `67f30db67994a362` | `730c8d4e2f5a4370` |

Each manifest includes the actual runner hashes and private source
snapshots, including files before staging. The tracked diff was empty
until the worker probe was added (`0b6708a0f7e607d0`, starting with
the CUDA Learn run). The game source and the code used for the
control Learn measurements stayed unchanged.

## Source verification

Passed 208 tests per installation. The five [probe tests](../tests/test_training_performance_update.py)
cover the actual NumPy call counts and replay, profile cleanup,
critic-only warmup, KL stopping and a controlled change in a short
minibatch. That case makes the gradient mismatch reproducible without
depending on a particular matrix library. The remaining 203 tests
also passed with the private candidate on each installation. No skips.
The ordinary PPO checks alone would have missed the changed gradient.

Use the path variables above in a fresh shell. The five probe tests
exercise both implementations internally.

```powershell
$env:PYTHONPATH = (Resolve-Path -LiteralPath tests).Path
$targeted = 'test_training_performance_update test_training_performance_reference test_training_performance test_training_performance_recording test_ppo_training test_ppo_league test_training_session test_pilot_network test_baseline_arena'.Split(' ')
foreach ($exe in $py,$cpu) {
    $dir = (New-Item -ItemType Directory -Path "$b\p22-tests-$([Guid]::NewGuid().ToString('N'))").FullName
    $env:TEMP = $env:TMP = $env:TMPDIR = $dir
    $env:STARAI_DATA_DIR = (New-Item -ItemType Directory -Path "$dir\data").FullName
    $env:SDL_VIDEODRIVER = $env:SDL_AUDIODRIVER = 'dummy'
    $env:PYGAME_HIDE_SUPPORT_PROMPT='1'
    Write-Output "$exe $dir"
    & $exe -B -m unittest @targeted
    if ($LASTEXITCODE) { throw "Tests failed on $exe" }
}
$env:PYTHONPATH = (Resolve-Path -LiteralPath tests).Path
$targeted = 'test_training_performance_reference test_training_performance test_training_performance_recording test_ppo_training test_ppo_league test_training_session test_pilot_network test_baseline_arena'.Split(' ')
foreach ($exe in $py,$cpu) {
@'
import os, sys, tempfile, unittest, uuid
from work.ppo import performance_update as probe
run = probe.new_run("p22-tests-" + uuid.uuid4().hex)
os.environ.update(probe.environment(run))
tempfile.tempdir = str(run)
from src.training.ppo import learner
learner.PPOLearner.update = probe.cached_update(run)
print(sys.executable, run.name, flush=True)
unittest.main(module=None)
'@ | & $exe -B - @targeted
    if ($LASTEXITCODE) { throw "Cache tests failed on $exe" }
}
```

The existing 217 files under the pilot and game data roots retained
their names, sizes and modification times. No application builds,
packaged tests or fleet runs.
