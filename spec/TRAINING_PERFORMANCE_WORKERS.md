# Phase 20 — Fight workers and learner threads

2026-12-14 · Started clean at `326fe4f9`. **Keep one fight worker
per logical processor and one OpenBLAS thread per worker.**
On this host the current 24-worker pool had the lowest median
iteration time. For a smaller memory footprint, the existing PPO
`train --workers 16` option traded roughly 1% more iteration time for
lower aggregate worker memory. The best count on other CPUs remains
unmeasured. No changes to production code, settings, versions or
dependencies. No migration or rollback needed.

## What was measured

Windows x64 on an i9-12900K. The Windows processor masks identify
eight physical cores with two logical processors each and eight
with one each. That gives 16 physical cores and 24 logical processors.
The comparison includes their midpoint, 20, and a serial diagnostic.
The machine has 64 GiB installed and an RTX 3090 with 24 GiB
and driver 610.88. No affinity, power plan or permanent thread changes.

Both installations used CPython 3.15.3, NumPy 2.5.5, pygame-ce 2.5.8
and Torch 2.15.0 (CPU or cu132). The control kept PPO version 4,
game `158103aebe401671`, deterministic learning, float64 simulation,
float32 networks and float16 trajectories. Kept 64 headings, 24 ticks/s,
five asteroids, 20% high-speed starts, harm 4, 682 inputs (schema 15)
and 24 actions (schema 1). The CUDA learner used cuBLAS workspace
`:4096:8`. No compilation.

The [worker comparison](../work/ppo/performance_workers.py) uses
the [stage timers](../work/ppo/performance_stages.py) and the
[Learn runner](../work/ppo/performance_learn.py). Each arm runs
in a fresh interpreter and private tree, warms all workers with
real assets and one fight each and keeps the production
`trainer.open_pool` and `FightPool.fly` scheduling. One outstanding
fight per worker, the existing progress callbacks, 100 ms polling,
16-tick abandonment checks and Windows high QoS requests all remain
in place. Measurements run sequentially. Each block reverses the
previous order. A changed job, source, machine, learner thread
count or ordered output invalidates the comparison.

**Thread checks.** The control lets `open_pool` load Torch before
setting its worker defaults. After dispatch the runner reuses the
warmup barrier to query every process exactly once. It reads the
thread count from the OpenBLAS DLL already loaded by NumPy using
`scipy_openblas_get_num_threads64_`. It checks process priority,
Torch imports and the CUDA driver module, along with the three
environment settings. All 469 probes matched the requested settings
and the warmed worker IDs across 23 pools. All
workers ran below normal priority with no Torch import or CUDA
driver module loaded. The parent retained 16 Torch threads.

A separate Windows check during CPU input preparation sampled
`Get-Process` thread CPU times three seconds apart. Counting
threads that accumulated over 100 ms, the copy fit used 16 of 43
resident threads. During evaluation each of 24 workers used one
of three resident threads. The process thread totals include idle
threads. The DLL query measures the configured library pool. The
CPU timings below measure actual work.

**Timing definitions.** Fly runs from dispatch through the final
ordered return. Busy is summed in-job process CPU time divided by
worker count and Fly. P95 is the 95th percentile of in-worker job
wall times. Tail spans the first and last workers' final finishes.
Pause includes polling and draining abandoned fights, measured from
a request 250 ms into a fresh batch. Each arm retried its first
job and checked its digest and progress after the pause. Cold includes
pool startup, asset loads and warmup. The tables give medians of
per-run values and maximum parent and individual worker peak working
sets. GPU memory is peak allocated memory during the iteration.
CUDA timers synchronize at both boundaries.

## Worker counts on the same CUDA iteration

Regenerated Learn inputs with the current game on each installation.
Four copy rounds and three full critic warmups used private models,
schedules and 25-entry pools. The initial teacher-only 300 jobs
matched across devices (`0797e52b3e682527`, 345,468 samples). The
learned copies differ between devices. Each ready plan reproduced
its own [phase 7](TRAINING_PERFORMANCE_REFERENCE.md) digest
(`874ada84d7f84483` on CUDA and `cd5554f728dea81c` on CPU).
These are fresh checkpoints. The runners checked the file inventories
and regenerated the draw plan on each restore.

Each Learn measurement first reproduced a small independent
phase 6 update as warmup. Then the real Yehat
`ShipTraining.iterate` at iteration 3 used seeds 100030–100032,
300 jobs against all 25 opponents with four strength cells,
91 Coded, 40 Original and 169 neural opponents. Each flight lasted
1,200 ticks, for 360,000 ticks per iteration. The GPU runs had
352,359 trainee decisions and trainable samples each. All CUDA
updates matched, including ordered jobs (`bf238fffed0e94c0`), scores,
statistics, teacher, policy, critic and both optimizers (combined
`dfcf2b19fd734ecc`). The save is inside the iteration timer.
Result hashing and checkpoint validation are outside it.

| Workers | Runs | Cold s | Fly s | Busy | P95 s | Tail s | Pause ms | Update s | Iterate s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1.630 | 208.990 | 98.9% | 0.864 | 0 | 87 | 3.086 | 212.148 |
| 16 | 5 | 3.341 | 33.261 | 97.9% | 2.196 | 0.965 | 107 | 3.031 | 36.370 |
| 20 | 5 | 3.951 | 33.367 | 96.9% | 2.695 | 1.079 | 119 | 3.102 | 36.482 |
| 24 | 5 | 4.666 | 32.882 | 91.9% | 3.212 | 1.188 | 122 | 3.020 | 36.045 |

| Workers | Ticks/s | Decisions and samples/s | Fights/s | Parent / worker MiB | Sum of worker peaks GiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,723 | 1,686 | 1.44 | 2,641 / 667 | 0.65 |
| 16 | 10,823 | 10,594 | 9.02 | 2,656 / 497 | 6.49 |
| 20 | 10,789 | 10,560 | 8.99 | 2,657 / 486 | 7.32 |
| 24 | 10,948 | 10,716 | 9.12 | 2,656 / 474 | 8.16 |

A sum of process peaks is a conservative estimate. Peaks can occur
at different times and include shared pages. GPU allocation peaked at
926 MiB for the main iteration. All five 24-worker pauses in
these blocks returned within 125 ms.
The 16-worker case saved 1.33 s on startup and about 1.68 GiB
in summed worker peaks. Longer sessions amortize the startup cost.

The serial diagnostic used the full workload once to check ordering
and scale. Only the three competitive pool sizes entered the paired
comparison. The first three blocks screened alternatives. Two
additional blocks followed because the differences were small.
All five used the same source and replay signature
`1a987f175b2e3a29`. The table shows Fly / Iterate seconds.

| Block | Order | 24 workers | 20 workers | 16 workers |
| ---: | --- | ---: | ---: | ---: |
| 1 | 24, 20, 16 | 32.972 / 36.045 | 33.492 / 36.677 | 32.621 / 35.724 |
| 2 | 16, 20, 24 | 32.576 / 35.608 | 32.843 / 36.064 | 33.078 / 36.283 |
| 3 | 24, 20, 16 | 32.834 / 36.052 | 33.367 / 36.430 | 33.261 / 36.473 |
| 4 | 16, 20, 24 | 33.225 / 36.453 | 33.308 / 36.482 | 34.015 / 37.099 |
| 5 | 24, 20, 16 | 32.882 / 35.974 | 33.528 / 36.719 | 33.320 / 36.370 |

Ratios use 24 as the control within every block, including both
confirmation blocks where the runner used 16 as its reference.
Intervals use 10,000 bootstrap draws of whole pairs with seed
131700. With so few
pairs, the 95% intervals span the observed ranges. Positive time
changes mean slower runs. No timed pairs were discarded.

| Workers | Median Fly change (95% interval) | Fly throughput change | Median Iterate change (95% interval) |
| ---: | ---: | ---: | ---: |
| 16 | +1.33% (−1.06 to +2.38%) | −1.32% | +1.17% (−0.89 to +1.90%) |
| 20 | +1.58% (+0.25 to +1.96%) | −1.55% | +1.28% (+0.08 to +2.07%) |

The 24-worker pool flew the batch fastest in four of five blocks.
The 16-worker interval crosses zero. Neither alternative demonstrated
a repeatable gain over the current default.

## Repeating the default with both learners

Each CPU run recorded 352,034 decisions and trainable samples.
The two runs returned identical ordered fights (`68061de3b6bfea1e`)
and learner results (`94e50750bd1e8564`). The additional CUDA
run also matched all earlier CUDA outputs. The comparison covers
the loaded teacher, policy, critic, both optimizer states, scores
and update statistics. The two learners start from their
respective copies, so the timings below describe each device
independently.

| 24-worker run | Fly s | Update s | Save s | Iterate s | Busy | P95 s | Tail s | Parent / worker MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 33.565 | 46.708 | 0.058 | 80.343 | 88.4% | 3.316 | 1.211 | 1,803 / 479 |
| CPU repeat | 33.202 | 46.669 | 0.064 | 79.946 | 88.5% | 3.315 | 1.238 | 1,811 / 440 |
| CUDA repeat | 33.587 | 3.054 | 0.068 | 36.720 | 88.4% | 3.285 | 1.412 | 2,644 / 460 |

CPU dispatch reached 10,725 and 10,843 ticks/s, 10,488 and 10,603
decisions/s and 8.94 and 9.04 fights/s. The CUDA repeat reached
10,719 ticks/s, 10,491 decisions/s and 8.93 fights/s. In the first
CPU run pause took 148 ms, including a 94 ms wait for the poll.
Each main iteration spent about 5 ms choosing opponents and under
1 ms updating scores.

The full repeats additionally timed the private end-of-turn check
without and with the baseline cache. All 200 pilot results and
the evaluation digest matched within device. Both learners had the
same 200 baseline results. The separate first exploiter slice used
seeds 1025000–1025002 and performed a critic-only update. No score
was used to select a worker count.

| Device | Cold check s | Cached check s | Exploiter Fly s | Update s | Iterate s | Samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 21.823 | 10.943 | 38.293 | 18.867 | 57.205 | 357,216 |
| CUDA | 21.674 | 10.797 | 38.370 | 1.625 | 40.039 | 357,725 |

The small replay used four workers continuously and two on
restore after a dropped update. It repeated exactly on CPU
(`14763369197f018d`) and CUDA (`10d866553dc0e3a4`), including the
following step. In the separate phase 6 diagnostic, changing only
the learner to one thread changed both trained networks and Adam
states on CPU. The CUDA tensors still matched. Keep learner threads
fixed for resume on both devices.

## OpenBLAS on Mixed Yehat

In the [phase 19 serial profile](TRAINING_PERFORMANCE_ORIGINAL.md)
neural inference took 3.35% of exclusive time. Even halving that
entire group would save about 1.68% of profiled time. A two-thread
screen checks whether the real batch behaves differently with the
additional library threads competing for the same logical CPUs.

With one fight worker, Quick repeated in 6.954 and 6.864 s on
the control and 6.990 and 6.914 s with two OpenBLAS threads.
The 32 fights per run, 7,680 frames and 7,175 samples reproduced
`b1264d8b88f61009` including the raw inference traces. Replaying
96 fixed standardized inputs from the original Quick run gave
identical values for all 2,304 logits. The Windows activity sample
during two-thread Quick saw one busy thread of eight resident.
A larger configured library pool does not guarantee parallel work.

The Mixed comparison changed only `OPENBLAS_NUM_THREADS` to 2 in
private child processes. This changes the game key to
`405efc36fead91fc`. Kept OMP and MKL at one in the workers. All
six runs matched the frozen ordered digest `12ceb702d1719304`.
Each returned 300 fights at seeds 131700–131702, 360,000 ticks
and 348,727 trainable samples. No learning on this panel.

| OpenBLAS threads | Fly s by block | Busy | P95 s | Tail s | Pause ms | Cold s | Parent / worker MiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 38.692, 38.207, 37.889 | 91.8% | 3.719 | 1.646 | 137 | 5.232 | 1,102 / 452 |
| 2 | 38.242, 37.555, 38.648 | 92.3% | 3.699 | 1.602 | 133 | 5.011 | 1,095 / 452 |

Median rates for one / two threads were 9,422 / 9,414 ticks/s,
9,127 / 9,119 decisions and samples/s and 7.85 / 7.84 fights/s.
The median of paired ratios is different from the ratio of
medians. Paired time saved was 1.16% (95% interval −2.00 to
+1.71%), or 1.18% more throughput. The last block reversed the
gain. The result falls inside the earlier
[A/A noise](TRAINING_PERFORMANCE_REFERENCE.md#repeatability-and-timing-noise)
and below the 2% guide. Keep the existing single-thread defaults.

## Reproduction

Run from the repository root with the [pinned installations](TRAINING_PERFORMANCE_SETUP.md)
and fresh run names. The [frozen E0 inputs](TRAINING_PERFORMANCE_PROGRESS.md#reproduce-e0)
have digest `0f7d29c6744181db`. Start with no OpenBLAS, MKL or OMP
thread overrides. The controller requests a private directory below
`work/measurements/ppo/performance` and isolates SDL, data, temporary
files, repositories, schedules, pools and workers. Keep each timing
command separate. Preparation and small replay overlapped other
setup work here and contribute no comparison times.

```powershell
$b = 'work\measurements\ppo\performance'
$py = '.\.venv\Scripts\python.exe'
$cpu = '.\.venv-cpuai\Scripts\python.exe'
$f = "$b\e0-quick\fixtures"
& $py -B -m work.ppo.training_performance --panel quick --backend python --workers 1 --repeats 2 --run-id p20-python-quick --fixtures $f
foreach ($device in 'cuda','cpu') {
    $exe = if ($device -eq 'cpu') { $cpu } else { $py }
    & $exe -B -m work.ppo.performance_checkpoint --device $device --workers 24 --run-id "p20-input-$device" --fixtures $f
    if ($LASTEXITCODE) { throw "Input failed on $device" }
    & $exe -B -m work.ppo.performance_learning --device $device --workers 4 --pairs 1 --run-id "p20-reference-$device"
    if ($LASTEXITCODE) { throw "Replay failed on $device" }
}
& $py -B -m work.ppo.performance_workers --device cuda --input "$b\p20-input-cuda" --reference "$b\p20-reference-cuda" --run-id p20-scale --pairs 3 --counts 24 20 16
& $py -B -m work.ppo.performance_workers --device cuda --input "$b\p20-input-cuda" --reference "$b\p20-reference-cuda" --run-id p20-confirm --pairs 2 --counts 16 20 24
& $py -B -m work.ppo.performance_workers --device cuda --input "$b\p20-input-cuda" --reference "$b\p20-reference-cuda" --run-id p20-serial --pairs 1 --counts 1
& $cpu -B -m work.ppo.performance_workers --device cpu --input "$b\p20-input-cpu" --reference "$b\p20-reference-cpu" --run-id p20-cpu --counts 24 --pairs 1
foreach ($device in 'cuda','cpu') {
    $exe = if ($device -eq 'cpu') { $cpu } else { $py }
    & $exe -B -m work.ppo.performance_learn --device $device --workers 24 --input "$b\p20-input-$device" --reference "$b\p20-reference-$device" --run-id "p20-full-$device"
    if ($LASTEXITCODE) { throw "Learn failed on $device" }
}
& $py -B -m work.ppo.performance_workers --fixtures $f --run-id p20-blas --counts 24 --pairs 3 --compare-blas
# In a fresh shell with the same path variables, run the alternate Quick check.
$env:OPENBLAS_NUM_THREADS = '2'
& $py -B -m work.ppo.training_performance --panel quick --backend python --workers 1 --repeats 2 --run-id p20-two-quick --fixtures $f
```

For each block use the two `seconds.dispatch` or `seconds.iterate`
values in its `runs.jsonl` with 24 workers first. Append the blocks
from `p20-confirm` after `p20-scale` before applying
[`paired_times`](../work/ppo/performance_learning.py). Each comparison arm
keeps its own manifest, worker probes, startup, per-job digests,
timestamps and cancellation record. The top-level log includes the
arm manifest hashes.

| Directory | Manifest SHA-256 prefix | Working diff prefix |
| --- | --- | --- |
| `p20-python-quick` | `e9b0ec2f11c8dbe9` | clean |
| `p20-input-cuda` | `de2a4c8d98bfc7d9` | clean |
| `p20-input-cpu` | `76050e8836ab2384` | `ce6dbec75674c4e3` |
| `p20-reference-cuda` | `5abb006bd798cc04` | `4afac55d77ac8791` |
| `p20-reference-cpu` | `02a1f91732574c72` | `c6d9d014aa7746d4` |
| `p20-scale` | `a17648241defed47` | `c6d9d014aa7746d4` |
| `p20-confirm` | `c3b0e789073c728c` | `c6d9d014aa7746d4` |
| `p20-serial` | `2d9faa91b1e66a9a` | `c6d9d014aa7746d4` |
| `p20-cpu` | `0532a6731554db2e` | `c6d9d014aa7746d4` |
| `p20-full-cuda` | `03df17df8399bd69` | `c6d9d014aa7746d4` |
| `p20-full-cpu` | `107116580ab63d88` | `c6d9d014aa7746d4` |
| `p20-blas` | `d5a9d40f70c58ec2` | `c6d9d014aa7746d4` |
| `p20-two-quick` | `b694fa6642241260` | `c6d9d014aa7746d4` |

All manifests include the source hashes and a private snapshot of
the benchmark modules, including new files before staging. The
checkpoint inventories start with `673379bdb743a315` (CUDA) and
`1d3474ab2c59d185` (CPU). All game source files stayed unchanged.

## Source verification

The [reference tests](../tests/test_training_performance_reference.py)
exercise topology, job percentiles, worker coverage, incorrect loaded
thread counts despite correct environment strings, learner thread
drift, priority, Torch or CUDA in workers, paired order and changed
outputs. PPO, league, session, arena and Windows QoS tests also cover
the real pool initializer, one outstanding job per worker, progress,
abandonment, exception handling and learner import order.

Passed 193 targeted tests on each installation with the control
and again with the two-thread alternative. No skips. No builds, packaged tests or fleet runs.
All 217 files under the existing pilot and game data roots retained
their names, sizes and modification times.

Use the variables above in a fresh PowerShell session for each
thread setting. Set `$env:OPENBLAS_NUM_THREADS = '2'` for the
alternative. Leave thread settings unset for the control.

```powershell
$env:PYTHONPATH=(Resolve-Path -LiteralPath tests).Path
$targeted='test_training_performance_reference test_training_performance test_ppo_training test_ppo_league test_training_session test_training_windows_qos test_baseline_arena'.Split(' ')
foreach ($exe in $py,$cpu) {
    $dir = (New-Item -ItemType Directory -Path "$b\p20-tests-$([Guid]::NewGuid().ToString('N'))").FullName
    $env:TEMP = $env:TMP = $env:TMPDIR = $dir
    $env:STARAI_DATA_DIR = (New-Item -ItemType Directory -Path "$dir\data").FullName
    $env:SDL_VIDEODRIVER = $env:SDL_AUDIODRIVER = 'dummy'
    $env:PYGAME_HIDE_SUPPORT_PROMPT='1'
    Write-Output "$exe $dir"
    & $exe -B -m unittest @targeted
    if ($LASTEXITCODE) { throw "Tests failed on $exe" }
}
```
