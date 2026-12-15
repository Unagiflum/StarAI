# Phase 22 — PPO updates and worker inference

**Update.** The [D20 reassessment](#d20-reassessment-of-teacher-reuse)
confirmed a 5.97% whole-iteration CPU saving. A held-out performance
concern remains. Keep the cache private. CUDA showed no overall gain.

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

## D20 reassessment of teacher reuse

2026-12-14, starting at `14a803b0`. This follow-up treats the
changed float32 matrix products as an [intentional numerical mode](TRAINING_PERFORMANCE_SPEC.md#phase-22-test-the-learner-and-inference-alternatives).
It leaves the original exact-refactor decision above on record.
Same machine, installations, copied pilots and phase 20 inputs as
above. Only the learner's frozen teacher evaluation changes. Each
mode still has to replay exactly against itself.

### Teacher output before policy optimization

A separate untimed [shadow run](../work/ppo/performance_teacher.py)
recomputed log softmax and its exponential at the actual row position
in every minibatch. Compared all rows including the identical first
pass. Recorded float32 differences as cached minus direct with
float64 summaries. All were finite and within the predeclared
absolute plus relative log tolerance and absolute probability and
per-action mean tolerances.

| Device and field | Changed / values | Max absolute | P99 absolute | RMS | Mean signed |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU log probability | 297,414 / 67,590,528 | 5.34e−5 | 0 | 3.72e−7 | +9.44e−11 |
| CPU probability | 290,662 / 67,590,528 | 3.64e−6 | 0 | 7.23e−9 | +1.25e−13 |
| CUDA log probability | 27,080 / 67,652,928 | 4.58e−5 | 0 | 1.45e−7 | +5.42e−11 |
| CUDA probability | 26,588 / 67,652,928 | 2.38e−6 | 0 | 2.98e−9 | +3.77e−14 |

Largest absolute mean probability change for any action was
5.85e−11 CPU and 1.17e−11 CUDA. No top teacher choice changed.
A separate 32-shuffle check on the small first update above also
found zero top choices changed over 2,300,160 CPU and 2,305,280
CUDA row visits. Weighting minibatches equally gives a small
directional CUDA effect. Action 6 moved up and 10 down in all
32 trials, with maximum absolute mean across actions 2.28e−9.
Weighting rows equally reduced that maximum to 8.90e−11.
A short batch gets a disproportionate vote under equal batch weights.
These checks cannot establish absence of bias in the trained policy.

### Timed production-sized Learn

Each fresh process restored the same device-specific checkpoint,
warmed 24 workers and ran the phase 6 control warmup. Timed
`ShipTraining.iterate` including allocation, all 300 fights and
the save. Measured startup and cancellation separately. Each pair
held runtime, hardware, input and source signatures fixed. All
replays including the shadow pass matched their own output digests.
The direct learner reproduced phase 20. Device-specific pairs below
are in direct / cache order, in seconds.

| Device and order | Cold | Fly | Update | Save | Whole iteration |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU AB | 4.929 / 4.813 | 34.136 / 33.915 | 46.501 / 41.515 | 0.059 / 0.058 | 80.705 / 75.498 |
| CPU BA | 4.833 / 4.746 | 33.742 / 34.232 | 46.663 / 41.567 | 0.058 / 0.071 | 80.482 / 75.882 |
| CPU AB | 4.942 / 4.640 | 33.612 / 33.671 | 46.494 / 41.620 | 0.059 / 0.056 | 80.186 / 75.363 |
| CPU BA | 4.772 / 4.696 | 33.079 / 34.756 | 46.577 / 42.236 | 0.060 / 0.067 | 79.726 / 77.069 |
| CPU AB | 4.833 / 4.703 | 33.412 / 33.698 | 46.606 / 41.491 | 0.058 / 0.103 | 80.086 / 75.302 |
| CUDA AB | 4.756 / 4.553 | 33.680 / 33.759 | 3.080 / 2.732 | 0.061 / 0.065 | 36.833 / 36.567 |
| CUDA BA | 4.573 / 4.566 | 32.898 / 34.283 | 3.033 / 2.801 | 0.060 / 0.064 | 36.003 / 37.160 |
| CUDA AB | 4.553 / 4.597 | 32.954 / 33.610 | 3.027 / 2.713 | 0.103 / 0.106 | 36.097 / 36.439 |

Resampled whole pairs 10,000 times with seed 131700. The paired
median CPU update saved 10.72% (95% interval 9.32–10.98%).
Overall time saved was **5.97%** (3.33–6.45%), throughput +6.35%.
CUDA saved 10.39% per update (7.63–11.29%) but **−0.95%** overall
(−3.21% to +0.72%), throughput −0.94%. The intervals span the
observed ranges with so few pairs. Flight variation was larger than
the CUDA update gain. Its estimated upper bound was already below
the guide. Keep direct CUDA evaluation.

| Median during 360,000-tick Learn | CPU direct / cache | CUDA direct / cache |
| --- | ---: | ---: |
| Decisions and samples | 352,034 each | 352,359 each |
| Fly ticks/s | 10,710 / 10,615 | 10,924 / 10,664 |
| Fly decisions and samples/s | 10,473 / 10,380 | 10,692 / 10,438 |
| Fights/s | 8.93 / 8.85 | 9.10 / 8.89 |
| Worker tail s | 1.309 / 1.357 | 1.182 / 1.200 |
| Parent peak MiB | 1,803 / 1,803 | 2,656 / 2,646 |
| Largest worker peak MiB | 442 / 443 | 462 / 441 |
| GPU peak MiB | — | 926 / 926 |
| Flight cancellation ms | 119 / 125 | 130 / 121 |

Every worker check passed, including progress and replay of the
first job after cancellation. CPU cancellation ranges overlapped (116–128
and 117–127 ms). Cancellation during a fight does not depend on the
learner. Cache storage at 352,034 rows is 32.2 MiB, with about
132 MiB at 300 × 4,800 decisions. The observed peak barely
changed on CPU.

### After one real update

All input fights, opponent scores, initial entropy, rewards, critic,
critic Adam, teacher and optimizer step counts agreed between modes.
Both ran eight epochs and stayed below the 0.02 KL stop. The policy
and its Adam state differed.

| Device | Policy steps | Final KL direct / cache | Last teacher distance | Direct / cache output digest prefixes |
| --- | ---: | ---: | ---: | --- |
| CPU | 344 | 0.009279 / 0.009161 | 0.009625 / 0.009402 | `94e50750bd1e8564` / `29201accba29981f` |
| CUDA | 352 | 0.009825 / 0.010084 | 0.009870 / 0.012489 | `dfcf2b19fd734ecc` / `1f911884daa0588e` |

Restored both updated policies and [flew them independently](../work/ppo/performance_teacher_flights.py).
Used seeds 100040–100042 for the next iteration and 141700–141702
for held-out confirmation. Kept the same 156 neural, 112 Coded and
32 Original opponents and 75 fights per strength cell. Identical
Gumbel draws on the same pre-decision inputs located the first
different action. Verified the predicted choice against the other
rollout. **All 300 fights differed on each of the four panels.**
These are stochastic training fights with replacements. No results
entered the league or pilot selection.

| Device and panel | Median first tick | Samples direct / cache | Dealt | Taken | Kills | Deaths | Planet hits | Net harm change per fight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU next | 73.5 | 352,189 / 352,376 | 690.8 / 672.7 | 260.3 / 257.2 | 769 / 752 | 227 / 221 | 27 / 27 | −0.050 |
| CPU held out | 74 | 353,644 / 352,606 | 665.0 / 657.9 | 219.8 / 246.8 | 746 / 744 | 186 / 213 | 24 / 37 | −0.114 |
| CUDA next | 45 | 352,342 / 353,041 | 694.5 / 718.9 | 254.1 / 236.3 | 768 / 795 | 222 / 200 | 21 / 22 | +0.141 |
| CUDA held out | 51 | 352,583 / 352,990 | 680.7 / 662.0 | 251.4 / 238.1 | 766 / 745 | 216 / 202 | 31 / 37 | −0.018 |

On the first CPU job at tick 124, input `2dfa710364944c88`, action
5 led 3 by 0.03835 after adding the draw. The cached pilot chose
3 by 0.04823. On CUDA job zero, tick 15, input `ce8c7a1b2d7b3843`,
4 led 5 by 0.25111 and the cached pilot chose 5 by 0.07268. Median
direct margins on those panels were 0.0817 and 0.1006. By this point
hundreds of policy steps had amplified the initial rounding. Some
actions differed on tick zero. The largest aggregate action-frequency
changes were 0.46, 0.52, 0.66 and 0.40 percentage points respectively.
The net harm numbers use dealt minus taken with no quiet cost.

| Total net harm change | Neural | Coded | Original | SS | SW | WS | WW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU next | +0.41 | −21.75 | +6.29 | −9.19 | −6.51 | +5.63 | −4.99 |
| CPU held out | −11.92 | −21.04 | −1.15 | −3.72 | +8.38 | −21.93 | −16.83 |
| CUDA next | +17.80 | +24.65 | −0.22 | +0.88 | +5.08 | +12.01 | +24.26 |
| CUDA held out | −13.99 | +6.63 | +2.02 | +11.45 | +0.37 | +0.34 | −17.50 |

### Checking the Coded result

The default CPU pair did worse against Coded in both panels. Tested
[three further minibatch orders](../work/ppo/performance_teacher_orders.py)
to distinguish the particular trained pair from a consistent effect.
Reloaded the original CPU state separately per arm and verified every
training fight digest, initial tensor and optimizer hash. The paired
permutation streams finished identically. The critic, its Adam state
and teacher matched. No update hit the KL stop. Each row below uses
the same 112 Coded fights per panel. Positive means the cached pilot
dealt more net harm per fight. The last column gives each strength
cell equal weight across the 224 fights.

| Permutation seed | Next | Held out | Combined | Equal cells |
| --- | ---: | ---: | ---: | ---: |
| Production stream | −0.1942 | −0.1878 | −0.1910 | −0.2113 |
| 1308704591 | +0.1020 | −0.0839 | +0.0090 | +0.0214 |
| 1697410188 | +0.1164 | −0.0834 | +0.0165 | +0.0201 |
| 2084003277 | −0.0232 | −0.0859 | −0.0546 | −0.0123 |

All four held-out changes stayed negative after equal cell weighting
(−0.2307, −0.0639, −0.0767 and −0.0311). The panels share one
starting checkpoint, training sample set and evaluation draw. These
are correlated measurements. They cannot establish long-run bias.

Finally flew the production-stream policies against Coded on all 25
hulls and all four strength cells at each held-out seed. The original
112 pairs repeated exactly. The additional 188 averaged **+0.0371**,
giving **−0.0469** across all 300. The three seed totals were +4.14,
+15.35 and −33.55. The first action difference appeared in 299 fights,
with a median tick of 88. Dealt / taken was 835.65 / 468.67 direct
and 817.80 / 464.87 cached. This shows sensitivity to the matchup
sample. It also keeps the four negative held-out results in context.

**Decision.** CPU speed is confirmed on this host. The quality
effect is inconclusive. The output differences have a specific
rounding mechanism, and the evidence does not establish a systematic
teacher error. The persistent held-out drop for this checkpoint is
a reason for caution under D20. Keep both production learners as they
are. A future adoption decision would benefit from independent
starting copies and multi-update histories across ships. Changing
the flight seeds for one learned pair cannot answer that question.
No training settings, game identity, dependencies or user pilots
changed. No fleet run, packaging or promotion.

### Reproduce the reassessment

Use fresh output names on repeat. Keep the phase 20 device-specific
input and reference directories. Every arm ran in a private tree.
Manifests for `p22r-cpu` and `p22r-cuda` begin `07b5c024ce716b15`
and `947dd4239046d7e3`. Frozen comparison signatures begin
`c10fe2719854e49f` and `32fae4d7c95f46e4`. Generated cache source
begins `8ba4327616d980ea` on both. Next, held-out, order and Coded
manifest prefixes are `2a060f7b8722b93a`, `6f0a6ff58d146bc4`,
`c96bd99b5c48c6a0`, `6bfa1b8444b75adb`, `0fdcf5c4f347e60f` and
`6cec614484a2cd08`. Later runner changes add held-out selection,
checks and summaries. Recomputed summaries from the saved raw results.

```powershell
$b = 'work\measurements\ppo\performance'
$py = '.\.venv\Scripts\python.exe'
$cpu = '.\.venv-cpuai\Scripts\python.exe'
& $cpu -B -m work.ppo.performance_teacher --run-id p22r-cpu --device cpu --workers 24 --pairs 5 --shadow --input "$b\p20-input-cpu" --reference "$b\p20-reference-cpu"
& $cpu -B -m work.ppo.performance_teacher_flights --run-id p22r-cpu-next --workers 24 --input "$b\p22r-cpu"
& $py -B -m work.ppo.performance_teacher --run-id p22r-cuda --device cuda --workers 24 --pairs 3 --shadow --input "$b\p20-input-cuda" --reference "$b\p20-reference-cuda"
& $py -B -m work.ppo.performance_teacher_flights --run-id p22r-cuda-next --workers 24 --input "$b\p22r-cuda"
& $cpu -B -m work.ppo.performance_teacher_flights --run-id p22r-cpu-held-next --workers 24 --input "$b\p22r-cpu" --held-out
& $py -B -m work.ppo.performance_teacher_flights --run-id p22r-cuda-held-next --workers 24 --input "$b\p22r-cuda" --held-out
& $cpu -B -m work.ppo.performance_teacher_orders --run-id p22r-orders --input "$b\p20-input-cpu" --comparison "$b\p22r-cpu" --panels "$b\p22r-cpu-next" "$b\p22r-cpu-held-next" --orders 3 --workers 24
& $cpu -B -m work.ppo.performance_teacher_flights --run-id p22r-cpu-coded-next --workers 24 --input "$b\p22r-cpu" --held-out --coded
```

The targeted commands above were repeated with
`test_training_performance_teacher` added to the normal selection.
All 214 targeted tests passed on each installation and the 203
applicable tests passed on each with the private cached method.
The new tests cover probability and per-action limits, non-finite
outputs, exact invariants, short batches, cache lifetime, independent
unforced rollouts and strength-cell weighting. No changes in the
217 protected file entries.
