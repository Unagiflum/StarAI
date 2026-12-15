# Phase 21 — Sample recording and result transfer

2026-12-14 · Started clean at `1aa708e9`. **Keep the existing lists,
stacking and process pool transport.** The buffer reduced peak
allocation in the recorder. The 24-worker Mixed comparison saved
0.51% of flight time with a 95% interval of −0.47 to +2.03%.
This falls within the [control variation](TRAINING_PERFORMANCE_REFERENCE.md#repeatability-and-timing-noise)
and below the 2% guide. No change to game code, PPO state version 4,
dependencies or settings. No rollback needed.

The control collects float16 observations in a list and stacks
them at the end of each fight.
The [private candidate](../work/ppo/performance_buffer.py) allocates
one matrix per fight and writes observations directly into it. Only
the valid prefix goes through the pipe. The capacity is the job's
horizon for PPO and 1,200 ticks for the copy. Each row takes 1,364
bytes. Even at 4,800 ticks this reserves at most 6,547,200 bytes per
active fight for observations. Both paths keep the Python lists for
actions, life ends, rewards and optional taken harm, including the
original reward arithmetic before conversion to float32.

## Fixed observations

In the [phase 19 serial profile](TRAINING_PERFORMANCE_ORIGINAL.md),
rollout and recording took 0.31% of exclusive time. Even assigning
all 38.2 ms of NumPy `astype` and 8.7 ms of `stack` to recording
brings the share to only about 0.44% of 35.09 s. Halving that work
would save about 0.22% of profiled time. This estimate excludes
interprocess transport, parent assembly and memory pressure.

The [recording runner](../work/ppo/performance_recording.py)
captured the lists and resets seen by each recorder in Mixed job 37,
Yehat against Chmmr, strong against weak, seed 131700. The PPO fight
used its frozen policy. The copy fight used the student and normal
stretch draws. Both replays checked every chosen action, observation
and saved action or expert label against the corresponding capture.
Digests start with `2cf03f93ab277870` for the 1,130 PPO rows and
`3e83a2cb7f117727` for the 1,165 copy rows.

Five alternating pairs each ran in fresh processes with one warmed
worker. Decide includes model inference or expert decisions and the
loop over the fixed events. Finish covers stacking or slicing and
final array conversions. Total includes recorder setup and the
action check. The fixed replay excludes the simulation, reward
callbacks and final bootstrap computation. Full flights include them.
The table gives medians. The separate allocation pass counts live
traced blocks just before finalization and peak traced bytes through
the return, including the replay harness.

| Recorder | Decide ms | Finish ms | Total ms | Blocks | Peak bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| PPO list | 68.698 | 0.914 | 69.821 | 3,528 | 3,446,399 |
| PPO buffer | 68.494 | 0.094 | 68.727 | 158 | 1,702,739 |
| Copy list | 153.954 | 0.887 | 154.948 | 3,860 | 3,541,880 |
| Copy buffer | 157.744 | 0.030 | 157.891 | 373 | 1,693,248 |

Median paired time saved for finalization was 89.80% for PPO and
96.56% for copy. Total PPO time saved was 4.87% (95% interval
−4.32 to +6.22%). Total copy time increased 3.53% (−2.14 to +12.34%).
The preallocated view still owns its unused capacity until the
worker releases it. Live bytes on return increased from 1,563,112
to 1,658,904 for PPO and 1,622,060 to 1,669,764 for copy.

## Flight comparison

Both arms use the production `trainer.open_pool` and `FightPool.fly`.
Fly includes returning the ordered results. Times exclude a cold pool
start, asset loads and a warmup fight on each worker. The two
implementations ran in alternating order, AB, BA, AB. Intervals
resample the median of whole paired time ratios 10,000 times with
seed 131700. With so few pairs the intervals cover the observed
range. No timed pairs were discarded.

One-worker Quick took 6.925 and 6.907 s on the initial control.
Each comparative run flew 32 fights, 7,680 ticks and 7,175
samples. All matched `b1264d8b88f61009` including the inference
traces. After each timer three more fights matched the frozen
trained copy from `p19-serial` (file `313448c722ddeeba`).

| Quick | Fly s by pair | Median Yehat / Orz s | Cold s | Parent / worker peak MiB |
| --- | --- | ---: | ---: | ---: |
| List | 6.918, 6.862, 6.811 | 3.015 / 3.847 | 0.775 | 642 / 134 |
| Buffer | 6.848, 6.771, 7.006 | 3.002 / 3.846 | 0.781 | 642 / 133 |

Quick saved 1.02% (−2.85 to +1.32%). Median rates for list / buffer
were 1,119 / 1,122 ticks/s, 1,046 / 1,048 decisions and samples/s
and 4.66 / 4.67 fights/s.

### Mixed Yehat

Each run used 24 workers and the 300 real seeded jobs against all
25 opponents with four strength cells and seeds 131700–131702.
All six runs matched `12ceb702d1719304` over 360,000 ticks and
348,727 trainable samples. The comparison including the running
opponent scores matched `b7d9b3a864149504`. Each batch contained
325 life endings and 293 final bootstrap observations.

| Recorder | Fly s by pair | Cold s | P95 job s | Finish spread s | Ticks/s | Decisions and samples/s | Fights/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| List | 39.795, 40.752, 40.207 | 5.210 | 3.968 | 1.776 | 8,954 | 8,673 | 7.46 |
| Buffer | 39.980, 39.925, 40.001 | 5.133 | 3.977 | 1.747 | 9,004 | 8,722 | 7.50 |

The paired throughput gain was 0.52%. The first pair favored the
control. The other two favored the buffer. With no clear contender
after screening, the control stays in place. No fleet estimate or
learner change follows from these flight times.

### What reaches the parent

Each Mixed batch serialized to 481,777,737 bytes in both arms, a
mean of 1,605,926 per fight (range 1,185,845–1,657,814). This counts
the `Fight` payload via the multiprocessing pickler, excluding the
executor envelope and instrumentation. Concatenating the nonempty
observation and action arrays as in `PPOLearner.update` produced
478,453,444 bytes. Timed these two concatenations and a local
encode/decode pass after Fly. Device copies are separate.

| Recorder | Encode / decode ms | Assembly ms | Delivery P50 / P95 ms | Largest sum of gaps ms | Final drain ms | Pause ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| List | 173 / 146 | 77 | 4.90 / 6.68 | 89 | 7.72 | 123 |
| Buffer | 178 / 151 | 76 | 4.54 / 6.02 | 81 | 7.77 | 124 |

The [stage timers](../work/ppo/performance_stages.py) measure
delivery from the worker finishing a job through parent deserialization.
The local serialization probe runs sequentially. In actual flight,
deliveries overlap other work. For each worker, sort jobs by start
time and total the gaps from one finish to the next start. Those
gaps include dispatch, IPC and scheduling. Even counting the largest
such sum in each run, plus the entire final drain and parent assembly,
gave less than 0.45% of Fly in every Mixed run. That is a scale
estimate with the observed scheduling. It cannot isolate contention
within active fights or predict a different worker assignment.
The [phase 20 Learn results](TRAINING_PERFORMANCE_WORKERS.md)
also saw only 5.87 ms median P95 delivery for similar payloads.
Transfer did not justify a shared-memory trial. No new ownership,
cleanup or worker-death protocol is needed.

Peak parent working sets for list / buffer were 1,103 / 1,103 MiB
before assembly and 1,558 / 1,558 MiB including assembly. The largest
individual worker peaks were 447 / 457 MiB. All six pools passed
the thread, cancellation and retry checks. A pause requested 250 ms
into a fresh dispatch took 116–127 ms to return.

### Repeated Long memory

Each implementation used one pool of 24 workers for three successive
32-job Long batches after warmup. Each batch flew 153,600 ticks,
recorded 71,545 Yehat and 70,115 Orz samples and returned
195,546,331 bytes (mean 6,110,823 per fight). All 192 ordered fights
matched, with 342 life endings and 30 final bootstrap observations
per batch. The fight digest was `bde82762ac89d681`, and including
scores it was `593e6144a1e67e71`.

The table shows Windows working sets in MiB after dropping results
and collecting garbage between batches. The last column gives the
highest parent and individual worker peaks, including assembly.
Summed worker readings include shared pages.

| Recorder | Fly s by batch | Parent MiB | Sum of worker MiB | Peaks MiB |
| --- | --- | --- | --- | --- |
| List | 22.022, 21.251, 21.135 | 640.9, 641.2, 641.0 | 2,842, 2,970, 3,029 | 1,011 / 156 |
| Buffer | 21.762, 21.129, 20.739 | 640.7, 641.2, 640.9 | 2,801, 2,965, 3,003 | 1,011 / 152 |

Startup with warmup took 14.03 / 14.05 s. Median rates were
7,228 / 7,270 ticks/s, 6,666 / 6,705 samples/s and 1.51 / 1.51
fights/s. The median spread between worker finishes was
10.46 / 10.65 s. The pool only had eight more fights than workers.
These are memory diagnostics with one pool per implementation.

Worker working sets grew in both pools. A separate `--check-release`
run tracked the observation matrices by weak reference, following
NumPy views to their backing arrays. All 96 matrices per arm were
released in both the workers and parent by the end of their respective
batches. The ordered digest including scores matched the uninstrumented
Long runs. The sum of cached pilot counts across workers rose from
50 to 72 in the control and 50 to 75 with preallocation. That explains
some of the growth. The three passes do not establish a steady state
for all other worker allocations. This check overlapped tests and
contributes no comparison timings.

## Verification

The untimed Quick replay checked 47 cases with four workers fresh,
warm, in reverse order and under a different hash seed, then
serially with a real abandonment and retry. All 236 records per
arm matched each other and the phase 19 control, including taken
harm, expert and student copies, evaluation and traces. The digest
remains `937cf270fa76de4d`. The candidate registered its own game
key `14f297ff48f4a24d` before loading the trainer and workers.
Production remains `158103aebe401671`.

[Source tests](../tests/test_training_performance_recording.py)
cover empty fights and copies, multiple lives, terminal and
cut-off observations, optional taken harm, incomplete writes,
abort and retry, view ownership and release, pickled lengths and
out-of-order worker timing. The existing league tests cover progress,
one outstanding fight per worker, failure and cancellation.
The final run added a check that the lifetime probe detects a retained
backing array. All 258 targeted tests passed on both pinned installations
with both recording paths. No skips. The 217 existing pilot and game
data files retained their names, sizes and modification times.
No production changes, packaging, new dependencies or compilation.

## Reproduction

Windows x64 on the i9-12900K with 16 cores, 24 logical processors
and 64 GiB installed. The timing runs used CPython 3.15.3, NumPy
2.5.5, pygame-ce 2.5.8 and Torch 2.15.0+cu132 in the parent. CPU
fight workers ran below normal priority with high QoS requested
and one OpenBLAS thread. No learner or GPU timing in this phase.
The fixed replay arms inherited the capture worker thread settings.
The Quick and Mixed parents retained 16 Torch threads.

Kept float64 simulation, float32 inference, float16 sample storage,
64 headings, 24 ticks/s, five asteroids, 20% fast starts, harm 4,
682 inputs (schema 15) and 24 actions (schema 1). The
[frozen E0 inputs](TRAINING_PERFORMANCE_PROGRESS.md#reproduce-e0)
hash to `0f7d29c6744181db`. Each arm regenerated the plan in its
own repository, pool and data tree before using the saved jobs.
Mixed drew 105 Coded, 44 Original and 151 neural opponents.

The manifests retain the exact commands, hashes and copies of
the measurement sources, including files before staging. The
buffer source was `0baad625e31a0338` throughout. The runner gained
current working sets after the fixed run and a check for missing
worker measurements after Mixed. The fixed run started with a
clean tracked diff. Subsequent runs recorded `a4405351b2bd0fc4`
for the [working set probe](../work/ppo/performance_records.py).

| Run | Manifest SHA-256 prefix | Recording runner |
| --- | --- | --- |
| `p21-python-quick` | `be4be0a8a9fc6fdf` | Original runner |
| `p21-fixed` | `d80dffada9b385a3` | `5bfdf6630a8c7216` |
| `p21-quick` | `537920a991f06083` | `e3efd3f196128c30` |
| `p21-mixed` | `3b3f7ec1f500e294` | `e3efd3f196128c30` |
| `p21-verify` | `d876a26f9dc0e1e2` | `98ae8811532a6f59` |
| `p21-long` | `abbf1ff8eb84a086` | `98ae8811532a6f59` |
| `p21-retention` | `85ad570a30cba603` | `fbe560e7d4a99da5` |

Run from the repository root with fresh names. Keep timing commands
separate. The untimed verification can overlap source tests.

```powershell
$b = 'work\measurements\ppo\performance'
$py = '.\.venv\Scripts\python.exe'
$cpu = '.\.venv-cpuai\Scripts\python.exe'
$f = "$b\e0-quick\fixtures"
& $py -B -m work.ppo.training_performance --panel quick --backend python --workers 1 --repeats 2 --run-id p21-python-quick --fixtures $f
& $py -B -m work.ppo.performance_recording --run-id p21-fixed --panel fixed --fixtures $f --pairs 5
& $py -B -m work.ppo.performance_recording --run-id p21-quick --panel quick --fixtures $f --profile "$b\p19-serial"
& $py -B -m work.ppo.performance_recording --run-id p21-mixed --panel mixed --fixtures $f --workers 24
& $py -B -m work.ppo.performance_recording --run-id p21-verify --panel verify --fixtures $f --workers 4
& $py -B -m work.ppo.performance_recording --run-id p21-long --panel long --fixtures $f --workers 24
& $py -B -m work.ppo.performance_recording --run-id p21-retention --panel long --fixtures $f --workers 24 --check-release
```

For the source checks, keep the path variables above.

```powershell
$env:PYTHONPATH = (Resolve-Path -LiteralPath tests).Path
$targeted = 'test_training_performance_recording test_training_performance_reference test_training_performance test_ppo_training test_ppo_league test_training_session test_training_windows_qos test_baseline_arena test_pilot_network test_harm_reward test_event_reward_update'.Split(' ')
foreach ($exe in $py,$cpu) {
    foreach ($mode in 'python','buffer') {
@'
import os, sys, tempfile, unittest, uuid
from work.ppo import performance_recording as recording
run = recording.new_run("p21-tests-" + uuid.uuid4().hex)
os.environ.update(recording.runner.environment(run))
tempfile.tempdir = str(run)
mode = sys.argv.pop(1)
if mode == 'buffer':
    recording.candidate()(run)
print(sys.executable, mode, run.name, flush=True)
unittest.main(module=None)
'@ | & $exe -B - $mode @targeted
        if ($LASTEXITCODE) {throw "Tests failed on $exe $mode"}
    }
}
```
