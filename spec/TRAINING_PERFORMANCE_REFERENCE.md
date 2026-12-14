# Training performance phase 7 — Python reference R

2026-12-14 · Started clean at `c6ba1c07`. This is the Python reference R
for subsequent experiments. No game code, training settings, dependencies
or requirements changed. No pilot promotion, fleet run or packaging.

## Reproduce R

Use the [phase 4 installations](TRAINING_PERFORMANCE_SETUP.md) with their
normal learner thread settings. Run these from the root, one command at a
time on an otherwise idle machine. Use new run IDs and point subsequent
commands at the matching input directories. The runners create private
data, scratch, pilot, pool and schedule paths before loading the game.
Each learn run copies the saved tree after checking its inventory and
checks the copy again before use. Keep the generated directories private.

```powershell
$base = 'work\measurements\ppo\performance'
$f = "$base\e0-quick\fixtures"
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel quick --workers 1 --repeats 2 --run-id p7-quick --fixtures $f
.\.venv\Scripts\python.exe -B -m work.ppo.performance_checkpoint --device cuda --workers 24 --run-id p7-input-cuda --fixtures $f
.\.venv-cpuai\Scripts\python.exe -B -m work.ppo.performance_checkpoint --device cpu --workers 24 --run-id p7-input-cpu --fixtures $f
foreach ($device in 'cuda','cpu') {
    $tag = if ($device -eq 'cuda') {'.venv'} else {'.venv-cpuai'}
    & ".\$tag\Scripts\python.exe" -B -m work.ppo.performance_learn --device $device --workers 24 --input "$base\p7-input-$device" --reference "$base\p6-$device" --run-id "p7-learn-$device"
    if ($LASTEXITCODE) { throw "Failed on $tag" }
    & ".\$tag\Scripts\python.exe" -B -m work.ppo.performance_learn --device $device --workers 24 --input "$base\p7-input-$device" --reference "$base\p6-$device" --iteration-only --run-id "p7-repeat-$device"
    if ($LASTEXITCODE) { throw "Failed on $tag" }
}
.\.venv\Scripts\python.exe -B -m work.ppo.performance_profile --fixtures $f --input "$base\p7-input-cuda" --run-id p7-serial
.\.venv\Scripts\python.exe -B -m work.ppo.performance_stages --fixtures $f --panel mixed --ship Yehat --workers 24 --pairs 3 --run-id p7-noise
```

The E0 `fixture-v1` arrays and seeded panel still hash to
`0f7d29c6744181db3ab05e978ba8cd14791bd76f72cfe10ebc2991b416a1f44d`.
Use [phase 2](TRAINING_PERFORMANCE_PROGRESS.md#reproduce-e0) to regenerate them and [phase 6](TRAINING_PERFORMANCE_PROGRESS.md#reproduce-phase-6)
for the optional small reference checkpoints. The game and assets hash is
`67e832e04c13d72b61066f66987ebb2a14784402371467b845ecb08cdcf1a2f2`.
The manifest includes the original command and `performance_records.py`
now snapshots every `performance_*.py` runner, including files being added.

Windows x64, i9-12900K, 24 logical processors and 16 learner threads.
Each of the 24 compact NumPy fight workers used one BLAS thread. Python
3.15.3, pygame-ce 2.5.8, NumPy 2.5.5 and Torch 2.15.0 CPU or cu132
on an RTX 3090 with driver 610.88. Kept harm 4, 64 headings, 24 ticks/s,
five asteroids, 20% high-speed starts, 682 inputs (schema 15), 24 actions
(schema 1), two 512-wide hidden layers, float32 networks and float16
samples. All times in seconds unless specified.

## Production copies and warmup

`performance_checkpoint.py` ran Yehat's unmodified `make_copy` with
seeds 0–2, 10–11, 12–13 and 14–15. Its four fits included all previous
rounds. The first 300 teacher-only jobs matched across stacks
(`0797e52b3e682527`, 345,468 samples). The first fit gave different
weights and the student participated in the next 600 fights. Treat
the devices as independent references. Their common 200 baseline
deployments matched (`5eee513129395a05`).

| Device | Copy wall | Recording inside wall | Fight dispatch | Fit times in order | Copy check | Save | Final rows | Peak parent MiB |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| CPU | 357.35 | 1.50 | 95.55 | 27.55, 52.13, 66.24, 90.22 | 22.18 | 0.040 | 1,031,462 | 3,082 |
| CUDA | 165.43 | 1.52 | 96.81 | 5.14, 8.86, 11.96, 14.63 | 24.06 | 0.046 | 1,030,941 | 3,892 |

Excluding the separately timed batch diagnostics, copy took about
355.86 s on CPU and 163.91 s on CUDA. Peak memory includes the three
subsequent critic warmups. The 25-entry pool holds one E0 snapshot
per hull. Real D8 draws and score updates on 900 full fights starting
at seed 100000 prepared the first policy update. The checkpoint plan
hashes are `cd5554f728dea81c` (CPU) and `874ada84d7f84483` (CUDA).
Each `checkpoint.json` includes file and weight hashes, scores,
delays and logical draw plan for the main and exploiter measurements.

## Full Learn measurements

`performance_learn.py` first reproduced the matching phase 6 checkpoint,
24 jobs and update in a separate tree. It then ran a timed
`ShipTraining.iterate` from iteration 3 with normal saving. Loaded
and saved tensors, scores, the actual opponent paths and the regenerated
plan were verified outside the timer. CUDA timing boundaries synchronize.
All main runs drew 91 Coded, 40 Original and 169 neural opponents,
seeds 100030–100032. The separate exploiter slice was its first
critic-only iteration against the newest main snapshot of each hull, seeds
1025000–1025002. Each iteration flew 360,000 frames.

| Device and run | Dispatch | Update | Save | Iterate | Samples | Frames/s | Samples/s | Fights/s | CPU busy | Tail s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU main | 35.30 | 112.38 | 0.071 | 147.76 | 352,034 | 10,199 | 9,973 | 8.50 | 89.5% | 1.30 |
| CPU repeat | 33.58 | 46.81 | 0.052 | 80.46 | 352,034 | 10,721 | 10,484 | 8.93 | 95.6% | 1.18 |
| CPU exploiter | 39.34 | 42.92 | 0.032 | 82.31 | 357,216 | 9,150 | 9,080 | 7.63 | 96.5% | 0.78 |
| CUDA main | 36.10 | 3.09 | 0.101 | 39.30 | 352,359 | 9,973 | 9,761 | 8.31 | 84.7% | 1.69 |
| CUDA repeat | 35.80 | 3.06 | 0.062 | 38.94 | 352,359 | 10,057 | 9,843 | 8.38 | 86.3% | 1.26 |
| CUDA exploiter | 41.27 | 1.66 | 0.028 | 42.97 | 357,725 | 8,722 | 8,667 | 7.27 | 89.4% | 1.35 |

Rates use dispatch time. Trainable samples equalled recorded decisions.
Busy is worker process CPU time divided by 24 times dispatch wall time.
Tail is the spread between workers' final finishes. The first runs spent
5–6 ms choosing opponents and under 1 ms updating scores. The 20.2 MiB
learner checkpoint plus playable model and metadata are included in the
main save. Peak process working sets include startup and the small warmup.

| First main | Pool startup / with warmup | Verify and restore files | Load learner | Parent / largest worker MiB | CUDA allocation MiB | Delivery P50 / P95 ms | Final drain ms |
| --- | --- | ---: | ---: | --- | ---: | --- | ---: |
| CPU | 0.79 / 4.68 | 0.397 | 0.038 | 1,804 / 433 | — | 4.60 / 6.20 | 2.14 |
| CUDA | 0.76 / 4.30 | 0.589 | 0.059 | 2,645 / 460 | 926 | 4.45 / 7.11 | 2.44 |

Delivery runs from worker return through parent deserialization, including
instrumentation and queue waits. Transfers overlap other fights. A
separate parent pickle round trip over all results took 0.34 s for 464 MiB
CPU and 0.30 s for 464 MiB CUDA. Do not add these times to dispatch.

| Device | Main job digest | Full update digest | Uncached / cached check | Check digest | Exploiter digest | Pause / shutdown |
| --- | --- | --- | --- | --- | --- | --- |
| CPU | `68061de3b6bfea1e` | `94e50750bd1e8564` | 22.77 / 11.20 | `b0939b92925a58f3` | `2a8a964243adef14` | 0.129 / 0.313 |
| CUDA | `bf238fffed0e94c0` | `dfcf2b19fd734ecc` | 23.70 / 12.29 | `84daf2bdc36cc723` | `b0f5ef6a30d00f3b` | 0.132 / 0.361 |

Each main digest repeated in a second process, covering ordered fights,
stats, scores, policy, teacher, critic and both optimizer states. The
private end-of-turn checks used seeds 1000 and 1001. Both runs flew the
same 200 updated-pilot deployments, first with 200 baseline deployments,
then reopening their disk cache. Ordered pilot rows and check summaries
matched. Pause was requested 250 ms into another real batch. About
78 ms of latency was waiting for the next poll.

The CPU learner took 112.38 and 46.81 s with identical outputs and
16 threads. Both measurements stand. The cause of the variation is
unresolved. Dispatch accounted for 24–42% of the CPU iteration and
92% on CUDA. Treat the CPU times as an observed range. Before selecting
a CPU learner change in phase 22, repeat from `p7-input-cpu` with fresh
IDs and record parent CPU time and external load as well as wall time.

## Where one worker spends time

`performance_profile.py` ran the Mixed jobs at zero-based indices
37, 154, 60, 445, 384, 337, 694, 664 and 746. These nine repeated the
E1 CUDA installation's Mixed digests. Three more used those same Yehat
matchups with the trained CUDA copy as player one. All 12 fought for
1,200 ticks on CPU. Plain, object count, cProfile, whole-fight allocation
and sampled call allocation passes matched exactly, digest
`f2a2c0084505dd84`. The sample deliberately includes dense Orz fights.
It estimates local costs on these matchups, with no fleet weighting.

| Player | Plain seconds | Ticks/s | Samples | Mask frames of 3,600 | Context / encoding share |
| --- | ---: | ---: | ---: | ---: | --- |
| Yehat | 3.401 | 1,059 | 3,355 | 2,393 | 8.53% / 18.99% |
| Orz | 4.540 | 793 | 3,483 | 1,450 | 9.75% / 16.62% |
| Slylandro | 3.285 | 1,096 | 3,320 | 2,436 | 8.60% / 17.99% |
| Trained Yehat | 2.196 | 1,640 | 3,495 | 3,429 | 5.97% / 20.05% |

The four fights per opponent family took 4.518 s Coded, 4.028 s Original
and 4.875 s neural in plain serial play. Across the sample there were
4,302 Coded, 4,376 Original and 18,009 neural decisions, including
13,653 trainee decisions. On Coded fights the Coded and shared view
group took 16.62%, on Original fights Original took 1.64% plus shared
views, and on neural fights inference took 3.58%. Different matchups,
object counts and decision histories preclude a direct speed comparison.

cProfile took 49.77 s compared with 13.42 s plain. The 48.54 s of
pstats self time includes builtins and library functions as their own
group. Each function belongs to one group, including nested wrapped
calls. The context category includes construction and filtering. Encoding
includes shared numeric helpers. Object methods are separate from
world iteration. Collision geometry includes shape tests outside
pair dispatch. Read `functions.json`, `breakdown.json` and each
`job-*/worker.prof` for the sites and callers.

| Exclusive group | Calls | Share | Fight speed at 2× local | Local speed for 2% less time |
| --- | ---: | ---: | ---: | ---: |
| runtime and libraries | 108,497,403 | 26.58% | 1.153× | 1.08× |
| observation encoding | 13,501,238 | 18.05% | 1.099× | 1.12× |
| observation context | 5,687,800 | 8.61% | 1.045× | 1.30× |
| exact geometry | 7,602,694 | 7.34% | 1.038× | 1.37× |
| objects | 5,339,601 | 7.29% | 1.038× | 1.38× |
| Coded and shared views | 5,108,801 | 7.16% | 1.037× | 1.39× |
| collision candidates and phases | 3,927,209 | 7.12% | 1.037× | 1.39× |
| world bookkeeping | 3,055,267 | 5.72% | 1.029× | 1.54× |
| other game | 2,272,680 | 2.82% | 1.014× | 3.45× |
| neural inference | 54,050 | 2.68% | 1.014× | 3.95× |
| harm and pressure | 1,777,319 | 2.29% | 1.012× | 7.94× |
| wrapped geometry | 2,096,430 | 1.74% | 1.009× | — |
| dispatch and responses | 846,034 | 0.97% | 1.005× | — |
| arena | 57,197 | 0.92% | 1.005× | — |
| Original | 156,102 | 0.49% | 1.002× | — |
| rollout and recording | 93,231 | 0.24% | 1.001× | — |

Amdahl estimates assume unchanged work elsewhere and no new overhead.
A dash means even removing the cost could not save 2% of fight time.
By file, observation took 26.66%, world 5.72%, collisions 3.52% and
toroidal 1.74%. The spatial index added a separate 3.78%. Halving all
observation work would save an estimated 13.3% of serial fight time,
or roughly 12% of the measured CUDA iteration if the same share held
across workers. Confirm with actual batches before claiming a gain.

**Experiments to try**

- Start phase 9 with observation numeric conversion. `_number`
  (2,318,953 calls), `_finite_float` (2,591,624) and `_vector`
  (1,277,607) together took 7.36% exclusive. A fast path for common
  finite built-in values needs about 1.37× locally to save 2%.
  Preserve the fallback, defaults and delay semantics. Existing D17
  shared ship blocks already avoid repeating viewer-independent work.
- `build_observation_context` alone took 4.10% on 14,411 calls.
  It would need 1.95× for 2%. Phase 12 should include the 309,179
  `_encode_object_slot` calls and 26,698 `_write_object_slots` calls.
  Phase 10's `wrapped_delta` returned 1,959,879 lists yet used just
  1.66%. Test it inside a larger loop.
- The actual mask path ran on 9,708 of 14,400 ticks (67.4%).
  Instrumenting `_run_collision_phases` left `CollisionMetrics` off.
  For 7–10, 11–15, 16–22 and 23–156 objects, mean collision frame
  times in this pass were 82, 105, 151 and 266 µs over 2,123, 4,334,
  3,251 and 4,692 frames. Keep the bucket cases in phase 15.
  Measure `collision_extents`, `_ordered_spatial_candidates` and
  `_dispatch_masked_pairs` (85,098 calls) alongside mask construction.
  Phase 16 should examine `_cached_geometry_value` (2,199,781 calls,
  2.51%). Phase 17 should examine `World.frame_snapshot` (28,800 calls,
  2.11%) and its two different classifications per tick.

**Allocation observations**

Separate tracemalloc passes saw a median peak of 4.32 MiB per fight
and 9,011 live traced blocks at return, including the trajectory.
On calls 100, 300, 500, 700, 900 and 1,100 where reached, the median
peak bytes / live blocks at return were 9,736 / 103 for encoding,
3,576 / 23 for context, 5,836 / 54 for collision snapshots,
3,266 / 51.5 for mask construction and 6,532 / 2 for neural logits.
These are sampled Python traces, including small measurement costs.
They exclude allocations already freed from the live counts and do not
measure every native allocator.

## Repeatability and timing noise

One worker ran Quick twice in 8.862 and 8.819 s after 0.610 and
0.615 s startup and warmup. Yehat took 3.543 and 3.593 s, Orz 5.318
and 5.227 s. Both 7,680-tick runs returned 7,175 samples and the
phase 6 digest `b1264d8b88f61009`.

`performance_stages.py` used three independent triples on the frozen
Yehat Mixed batch. A and B both used Learn's per-job timestamps, peak
memory, CPU time and parent receipt stamp. Plain called
`FightPool.fly(rollout.rollout, ...)` directly. Each fresh process warmed
its own 24 workers, then flew the same ordered 300 jobs. All nine
runs reproduced 360,000 frames, 348,727 decisions and trainable samples,
digest `12ceb702d1719304`.

| Order | A | B | Plain | B/A time change | A/plain time change |
| --- | ---: | ---: | ---: | ---: | ---: |
| A, B, plain | 41.179 | 40.636 | 39.969 | −1.32% | +3.03% |
| Plain, B, A | 41.162 | 43.155 | 40.333 | +4.84% | +2.06% |
| A, B, plain | 40.374 | 39.339 | 39.605 | −2.56% | +1.94% |

The median B/A time change was −1.32% and the median A/plain change
was +2.06%. The 95% bootstrap intervals were −2.56 to +4.84% and
+1.94 to +3.03%, spanning each observed range. Resampled whole pairs
10,000 times with seed 131700. These are low-confidence screens.
The apparent cost of instrumentation falls within A/A variation.
Avoid comparing instrumented and plain timings to claim a win.

Median plain throughput was 9,007 ticks/s, 8,725 decisions and samples/s
and 7.51 fights/s. Startup with warmup took 4.69–5.25 s. Instrumented
runs saw 87.6–96.1% worker CPU occupancy, 1.83–2.07 s finish spread
and up to 449 MiB per worker. Parent peak was about 1,104 MiB.
Subsequent changes need their own paired runs and a gain beyond noise.

## Private evidence

Each row names a directory under `work/measurements/ppo/performance/`.
The two Learn runs, their repeats, profile and noise runs share runner
source digest prefix `b51cbb4408850681` using the phase 5 hash recipe.
Quick preceded the manifest file discovery change. The CPU fixture
generator also captured an earlier, unused `performance_learn.py`
before its context manager cleanup. Both preparation runs used
`performance_checkpoint.py` with SHA-256 prefix `70d4cdbd6ece8d42`.
Rechecked the private runner snapshots and all game source files.

| Run | Manifest SHA-256 |
| --- | --- |
| `p7-quick` | `006d76a1fdfea8af093f06b646c156752c7b1d01ce314e8ae40bfe020776d1d9` |
| `p7-input-cpu` | `c367c2cfc7afb358c1e86fbc629778594ac7619abcc03da0682d795e2abe45d1` |
| `p7-input-cuda` | `daadd9250c4f73798ad4f1c081bfc8116d3bf2cd19fcf08ac7e215f0984650c2` |
| `p7-learn-cpu` | `0fac2fe7bb445054ee4869b5192e00328f9d2f6df53cf3b384fd88d5b05f9cd4` |
| `p7-repeat-cpu` | `706986bc5bdeef87c63adeff22d1c4df1e489c112186f90d6141397b1b0262b1` |
| `p7-learn-cuda` | `8dc5bb2992439159aab58433d84a09a1489afe9e7183b0d58cd40b2a5d681f3a` |
| `p7-repeat-cuda` | `35ca1889ab53fc15c10dcf581b269fbfa19410321e9897562cf0d54f0cf0b52b` |
| `p7-serial` | `cb714cbd04a0e7ff4ac9fbd512aa0d36da1afec2be6629b0736f86a14629ed3f` |
| `p7-noise` | `1164b49eb684c0ec7b76832634d40c692dd18c456e8ba87c65c49505f590b2e7` |
