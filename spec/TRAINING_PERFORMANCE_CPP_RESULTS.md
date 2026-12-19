# Native C++ combat for PPO · results

**19 December 2026 · Yehat versus Earthling · Measured revision `1f666924`**

**Complete generation was 4.53× faster.** The general C++ build delivered
300 usable fights in 11.06 s versus 50.10 s for optimized Python on the
same 24 logical processors. All five ratios were below the 5× target.
The 95% paired interval was 4.45–4.61×. The experiment supports a
focused follow-up on neural inference before committing to a fleet rewrite.

| Question | Answer |
| --- | --- |
| How fast is combat with the same controls? | 94.7× on 24 logical processors and 123.9× on one. This excludes policy decisions and sample generation. |
| Does compiling the matchup help? | About 0.4% additional throughput in the large batch. No consistent gain across batch sizes or CPU counts. Keep one general build. |
| What about the existing Python worker pool? | Running the native generator once per fight through it gave 1.96×. Native batch dispatch was 2.30× faster again on the same first three trials. |
| Would users see 4.53× faster PPO? | Porting this pair alone projects about 1.01× CPU or 1.03× CUDA. Extending the same speedup to **all** collection projects 1.42× CPU or 3.31× CUDA. These are scenarios. The PPO controls ran in Python. |
| Did the engines agree? | The measured builds changed one observation element in one populated fight. The prototype now checks trackability during entry. Both corrected builds matched all 336 saved Python fight outputs in untimed checks. |

The [plan](TRAINING_PERFORMANCE_CPP.md) explains the choice of this
matchup and the [progress log](TRAINING_PERFORMANCE_CPP_PROGRESS.md)
records the build IDs, pause and resume. Python remains authoritative.
Production, dependencies, existing pilots and saves were left untouched.

## Workload and controls

The match combines inertial flight, gravity, wrapping, asteroids, pixel
masks, swept contacts, paired guns, shields, tracking missiles, own-fire
rules, lasers and replacement. It has no autonomous fighters, boarding,
transformations or cloak. This gives us interacting systems to test
without having to port the most unusual hulls first.

The training pilot flew Yehat. Earthling used a sampled neural pilot,
Coded or Original. A private mirrored fit per hull used all four strength
cells against the other hull and enforced the current reflection rule.
These fits used 4,565 and 4,450 expert decisions. They are deliberately
small and do not represent a mature league. Other ships in the roster
controls used deterministic private synthetic snapshots.

- Froze 25 successive 300-job plans per pool with base 141700, fixed
  policy and initial scores. Selected all 12 Earthling jobs per plan
  **after** the full opponent draw. Each fight ran 1,200 ticks with
  ordinary randomized delays and starts. The primary panel is 300
  distinct jobs against the same hull. It spans 360,000 ticks, 698,938
  decisions and 340,062 trainable rows.
- Timed warmed dispatch through the last ordered [Fight](../src/training/ppo/rollout.py).
  Included per-job setup, initial random states, play, observations,
  decisions, rewards, sample buffers, scheduling, transfers and Python
  conversion. The optimized reference used `open_pool` and `FightPool.fly`.
  C++ received a batch of descriptors, produced buffers with native
  threads and made no Python calls inside the tick loop.
- The simulation-only comparison replays the same applied controls from
  seeded openings through events, death and replacements. It includes
  dispatch, job setup and tape handling on both sides. Python also
  transports the tapes through its process pool and looks up action
  dictionaries. These ratios describe the delivered replay workload.
  A separate minimal crossing test holds native state and inputs fixed.
- Windows x64, Core i9-12900K, 16 physical cores, 24 logical processors,
  64 GB RAM, RTX 3090. One logical processor pinned to mask `0x1` or
  all 24 on `0xffffff`. The recorded processes agreed on affinity and
  below-normal priority. Both requested high QoS. The Windows query
  returned no readable throttling state. NumPy OpenBLAS used one thread,
  and the learner used eight CPU threads on both devices.
- Python 3.15.3, NumPy 2.5.5, pygame-ce 2.5.8, Torch 2.15.0+cu132.
  Both DLLs used MSVC 14.29 x64 C++17, `/O2 /GL /MD /DNDEBUG /fp:strict`
  and `/LTCG`. Combat uses doubles. Inference uses float32 and
  native OpenBLAS and PCG64/Gumbel routines from the installed NumPy
  distribution. Training observations use binary16.
- All 79 scheduled fresh-process runs completed. Warmed once per arm,
  then alternated order by round. Five rounds for primary and serial
  measurements, three for secondary comparisons. No outliers removed.
  Means below are per batch. The headline ratio divides summed Python
  seconds by summed native seconds. Medians and ranges use individual
  pairs. Intervals use 10,000 whole-pair percentile bootstrap draws with
  seed 131700. With three to five pairs these intervals describe this
  window only. They cannot quantify variation across machines or rosters.

## Measured throughput

### Complete fight generation

| Logical CPUs | Jobs and pool | Pairs | Python s | General s | Ratio | Median and range | 95% interval |
| ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 36 populated | 5 | 42.162 | 13.987 | 3.014× | 3.045 (2.906–3.075) | 2.955–3.063 |
| 24 | 36 populated | 3 | 6.065 | 1.460 | 4.153× | 4.259 (3.718–4.551) | 3.718–4.551 |
| 24 | **300 populated** | **5** | **50.101** | **11.056** | **4.532×** | **4.516 (4.412–4.654)** | **4.454–4.610** |
| 24 | 12 populated | 3 | 2.315 | 0.698 | 3.318× | 3.282 (3.255–3.421) | 3.255–3.421 |
| 24 | 36 empty | 3 | 5.041 | 0.937 | 5.381× | 5.437 (5.257–5.450) | 5.257–5.450 |

The scripted-only sample cleared 5× with 30 Coded and 6 Original jobs.
The corresponding 36 populated jobs had 17 Coded, 7 Original and 12
neural opponents. The 12-job sample had just 3 neural opponents. The
two pools change opponent behavior as well as inference cost. There
were no separately timed pure-controller panels. The Python self-control
on 36 jobs returned 0.994× (0.988–1.003). On the same first three
36-job rounds, going from one to 24 logical processors improved Python
throughput 6.93× and native throughput 9.62×.

| Path | Logical CPUs | Jobs | Fights/s | Ticks/s | Decisions/s, both sides | Trainable rows/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Python | 1 | 36 | 0.85 | 1,025 | 1,981 | 959 |
| General | 1 | 36 | 2.57 | 3,089 | 5,970 | 2,890 |
| Specialized | 1 | 36 | 2.56 | 3,069 | 5,932 | 2,871 |
| Python | 24 | 300 | 5.99 | 7,186 | 13,951 | 6,788 |
| General | 24 | 300 | 27.14 | 32,562 | 63,219 | 30,759 |
| Specialized | 24 | 300 | 27.24 | 32,690 | 63,467 | 30,879 |

### Simulation only

| Logical CPUs | Jobs | Python s | General s | Ratio | Median and range | 95% interval | Ticks/s Python → general |
| ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | 36 | 9.5741 | 0.07725 | 123.94× | 124.76 (119.68–126.44) | 121.56–126.06 | 4,512 → 559,239 |
| 24 | 36 | 1.0494 | 0.01242 | 84.50× | 83.81 (82.76–87.09) | 82.76–87.09 | 41,165 → 3,478,243 |
| 24 | 300 | 8.0678 | 0.08518 | 94.72× | 95.09 (91.34–97.18) | 92.78–96.54 | 44,622 → 4,226,419 |

### Primary paired times

Seconds for the same 300 jobs. The complete and replay columns are
separate passes. Odd rounds used Python, general, specialized within
each comparison. Even rounds reversed the order.

| Round | Complete Python | General | Specialized | Replay Python | General | Specialized |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 48.23075 | 10.93291 | 10.91365 | 7.89356 | 0.08301 | 0.08211 |
| 2 | 49.28862 | 10.91498 | 10.92228 | 7.93950 | 0.08474 | 0.08664 |
| 3 | 51.95269 | 11.16422 | 11.10408 | 8.16267 | 0.08400 | 0.08343 |
| 4 | 50.52366 | 10.95604 | 10.95483 | 8.00870 | 0.08289 | 0.08265 |
| 5 | 50.50760 | 11.31092 | 11.16843 | 8.33457 | 0.09125 | 0.08961 |

## Where the time goes

**The next useful target is neural inference.** The general build needs
to go from 11.056 s to 10.020 s per 300 jobs to reach 5×. That means
saving 1.036 s, or 9.37% of its time. Even the entire native replay
pass takes only 0.085 s.

Three paired diagnostic rounds on 24 logical processors provide the
following comparisons. These are separate wall times. Differences
include scheduling and changes in overlap.

| Work per 300 jobs | Mean s | What changes |
| --- | ---: | --- |
| Native simulation from recorded controls | 0.0839 | Seed, step, handle collisions and replacements, return final state |
| Native recording from the same controls | 0.2097 | Also encode both views, normalize, account for pressure and rewards, store and deliver samples |
| Native live decisions and batch dispatch | 11.0040 | Add both policies, sampling and scripts, remove forced controls |
| Same native core through Python workers | 25.3622 | One native call per job, separate address spaces and serialized output |
| Python live generation | 49.8240 | Existing optimized worker path |

Using recorded decisions removed 98.1% of native live wall time in
these comparisons. The primary workload requires 340,062 trainee and
167,411 opponent neural decisions. Each invokes three dense layers over
two reflected rows. The first follow-up should gather ready rows across
independent fights with identical weights and evaluate larger matrices.
Retain a separate RNG per pilot and compare pre-sampling logits and action
margins. Include packing, synchronization, tail batches and the smaller
number of identical pilots in a real mixed iteration. These measurements
do not separate BLAS, memory traffic, sampling and script time. The
experiment did not measure memory bandwidth directly.

**Crossing the language boundary has a measurable but limited direct
cost.** On one logical CPU, 43,200 advances in 36 fights took 89.32 ms
through one ctypes call per tick and 74.54 ms with one call per fight
(1.198×, interval 1.186–1.207). The difference is about 0.34 µs per
extra Python loop iteration and call with prepacked inputs. It cannot
explain seconds of savings by itself. The [earlier Cython experiments](TRAINING_PERFORMANCE_CYTHON.md)
retained dynamic Python objects and partial coverage. Here the entire
state, collision scans, controllers and recorder stay native. The design
changes together, so the experiment cannot assign separate causal shares
to object layout, algorithms and compilation.

**The delivery architecture matters.** The process adapter achieved
1.965× over Python (1.889–2.032), while changing from that adapter to
native threads contributed another 2.305× (2.289–2.336). These differences
include worker scheduling, weight sharing, output ownership and memory
locality as well as transport. Avoid assuming the whole difference is
pickling. The populated batch alone contains about 442 MiB of
observation rows before other arrays.

Median parent peak working set was 997 MiB for Python and 528 MiB for
native batch delivery. The Python workers' individual peaks summed to
about 2,531 MiB. The adapter also peaked near 997 MiB in the parent with
1,688 MiB summed across workers. Summed peaks double-count shared pages
and may occur at different times. Median pool setup plus the first
24-job warmup was 6.33 s for Python, 4.26 s for the adapter and 0.97 s
for general. Loading the general DLL and packing both policies separately
took medians of 1.51 ms and 9.12 ms. Compact manager setup was about 21–22
µs. Lazy reads are folded into warmup. The cold asset cost was not
isolated. A single native cancellation returned in 12.2 ms after
the first job completed. There is no latency distribution.

### Specialization

The same source selects either hull at runtime in general and fixes
the order at compile time in pair. Link maps confirm distinct hull
routines for input and ship features. Both share most code, including
collision logic and inference. Large-batch specialization saved a mean
43.2 ms per 300 live fights, winning four of five trials. General time
divided by specialized time was 1.0039× (median 1.0018, interval
1.0001–1.0086). Specialized speed relative to Python was 4.549×
(4.477–4.625). On one logical CPU it was 2.995× against Python and
0.994× against general. The 12-job ratio against general was 0.999×.
Replay alone on 24 processors gave 1.003× over general (0.989–1.014).

Mean release builds took 1.290 s general and 1.226 s specialized across
three pairs, including toolchain setup and link, excluding table export
and disassembly. The DLLs were 1,222,144 and 1,225,728 bytes. If an extra
pair build always saved the large-batch mean, its compilation would pay
back after roughly 8,500 fights. The smaller batches do not support
that extrapolation. The observed gain is comparable to control variation.
Maintaining and distributing up to 625 variants has little justification.

## Correctness

The [development grid](TRAINING_PERFORMANCE_CPP_PROGRESS.md#correctness-before-timing)
covered exact checked fields over 21,600 ticks per build. In the measured
window the Python reference repeated exactly. All replayed final-state
records matched, as did the three native sample-generation passes with
recorded controls. Across unforced fights both builds and the Python
process adapter repeated the same single differing digest in every
applicable run. The difference appeared in 13 logs for one job.

| Populated stratum | Jobs | Trainable rows | Life ends | Bootstraps | Different Fight hashes per live batch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neural opponent | 140 | 165,050 | 86 | 138 | 0 |
| Coded | 115 | 124,534 | 392 | 102 | 1 |
| Original | 45 | 50,478 | 104 | 40 | 0 |
| Strong vs strong | 75 | 87,820 | 63 | 74 | 0 |
| Strong vs weak | 75 | 87,754 | 65 | 74 | 0 |
| Weak vs strong | 75 | 82,451 | 221 | 66 | 1 |
| Weak vs weak | 75 | 82,037 | 233 | 66 | 0 |

These are two partitions of the same 300 jobs. Job-by-job action
histograms for the trainee, sample counts, life ends, bootstrap presence,
quiet cost and net harm agreed. The empty-pool panel matched 36/36,
including 39,479 samples and 108 life ends. The digest covers the full
learner input. The reference state checks include ordered bodies, positions,
velocities, timers, crew, energy, quiet clocks, RNG cursor and event counts.
They do not establish equivalence of every transient contact, full ledger
payload or render event across the roster.

### Isolated discrepancy and correction

- Zero-based job 118, seed 141792, weak Yehat against strong Coded
  Earthling, perception delays 0 and 7. The source of the split was a
  **discrete controller bug**. All checked observations and logits agreed
  through tick 1140 before action selection. The newly revealed Yehat
  was 125.69 pixels away with 13 entry ticks left. Python's
  [point defence](../src/training/baseline/strategies.py) checks
  [trackability](../src/training/baseline/engine.py). C++ only checked
  distance and requested A2 for ticks 1140–1152. The first masks were
  5 and 21. The same error reproduced on fixed Python observations.
- That request caused no beam hit or state change in the compared physics
  fields. The held button did enter the observation. On tick 1153,
  trainee row 1013, column 112, the standardized feature was −0.35757
  versus 2.63197. Before storage, column 112 across 1,060 decisions
  had maximum absolute error 2.98954, P99 0, RMS 0.09182 and signed
  mean +0.00282. Stored binary16 values were −0.357666 and 2.6328125.
  This was the only differing element among that fight's 1,060 × 682
  stored inputs. Maximum absolute error 2.99048, P99 0, RMS 0.003517
  and mean signed error +0.00000414. This exceeds the feature tolerance.
- The changed input affected 24 logits in one decision. Peak absolute
  deviation was 0.33568. Across all trainee logits for this fight,
  P99 was 0, RMS 0.00533 and mean signed error +0.0000707.
  The sampled winner remained action 1, ahead of
  action 3 by 0.69535 in Python and 0.64459 in C++. All trainee action
  indices, rewards, ends, bootstrap values and outcomes matched. No
  later trajectory split occurred.
- [The correction](../work/ppo/native_combat/coded.hpp) requires a
  trackable hull for this request and keeps incoming projectiles eligible
  independently. [Native edge checks](../work/ppo/native_combat/edges.cc)
  cover both cases. Both rebuilt variants reproduced the fixed and live
  trace for job 118 and all 336 Python Fight hashes across the two panels.
  These checks reused the discovered case and are regression evidence.
  The **timings apply to the original builds only**. A fresh panel is
  appropriate for any next performance study.

## PPO impact

Ran three [private restored controls](../work/ppo/native_combat/projection.py)
per device after three real critic warmup iterations. Used the current
`ShipTraining.iterate` with 300 full-roster Python fights, learning and
saving, and synchronized CUDA timers. Each device reproduced its own
learner and optimizer hashes and statistics across all three restores.
Each iteration trained on 343,815 samples. Periodic checks, full copy
creation and other schedule work were outside this steady-state iteration.

| Device | Dispatch s | Learn s | Save s | Other s | Total mean s | Three totals s | Dispatch share |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| CPU | 48.603 | 80.045 | 0.107 | 0.027 | 128.782 | 126.225, 125.140, 134.982 | 37.74% |
| CUDA | 47.959 | 5.526 | 0.073 | 0.028 | 53.586 | 54.134, 53.851, 52.773 | 89.50% |

**Only one matchup is implemented.** The actual Earthling jobs were
indices 60–71 with 7 neural, 4 Coded and 1 Original opponent. In a
separate recorded Python pass they accounted for 4.51% of summed CPU
worker service and 4.56% in the CUDA control. Replay the ordered jobs
on 24 workers and assign the next job to the earliest free worker.
Include observed gaps in launch order. Only divide the 12 relevant
durations by the hypothesized speedup. Other jobs stay unchanged.

| Assumed dispatch improvement | CPU projected s and speedup | CUDA projected s and speedup |
| --- | ---: | ---: |
| Only 12 jobs at process-adapter rate, 1.96× | 127.76 · 1.008× | 52.57 · 1.019× |
| Only 12 jobs at small-batch rate, 3.32× | 127.33 · 1.011× | 52.12 · 1.028× |
| Only 12 jobs at large-batch rate, 4.53× | 127.13 · 1.013× | 51.93 · 1.032× |
| Hypothetical whole roster at 4.53× | 90.90 · 1.417× | 16.21 · 3.306× |
| Hypothetical whole roster at 5× | 89.90 · 1.433× | 15.22 · 3.521× |

With dispatch share `p` and modeled fractional dispatch saving `g`,
iteration speedup is `1 / (1 − p × g)`. For the 12-job model, use
`g = 1 − replayed_span / baseline_span`. For full coverage at rate
`s`, use `g = 1 − 1/s`. These are illustrative transfers of measured
batch rates to job costs. No mixed Python and native trainer was built.
Adding a second scheduler or queue can reduce the benefit further.

The original traced queue spanned 47.82 s on CPU and 48.25 s on CUDA.
Time from final job start to final completion was 2.64 and 2.83 s.
The unaccelerated replays gave 47.82 and 48.23 s. Under 4.53× for
the 12 jobs they gave 46.19 and 46.57 s, about 3.4% off dispatch.
Using no gaps or median gaps changes the dispatch saving by under
0.05 percentage points. As a sensitivity check, cyclically rotating
all 300 recorded service times with their hulls and no gaps placed
the 5th–95th percentiles at 2.65–4.49% CPU and 2.92–4.00% CUDA.
These percentiles describe alternative queue orders. The
large-batch rate is optimistic for a 12-job subset with more neural
opponents than the measured small panel.

## Engineering decision

**Retain the isolated general prototype. Test inference batching before
expanding.** Reaching 5× on the populated panel appears plausible given
the 9.37% additional time saving required, but it has not been demonstrated.
If batching clears the threshold while preserving control agreement,
test a dense, independent-unit matchup next. A whole-roster decision
needs representative workloads with varied policy weights and real
mixes of opponents. Avoid forecasting a blanket 95× improvement from the
combat replay result.

The measured revision added 2,886 source lines including harnesses.
Approximate counts from `git diff --stat ad3c7afc 1f666924` follow.

| Component | Lines | Extension cost |
| --- | ---: | --- |
| Core and world | 644 | Shared wrap, gravity, RNG, masks, ordered collisions and replacement. Both hulls' timers, weapons and defence are interleaved with this code. |
| Observation and rewards | 284 | Reuse schema and sample storage. More object classes, hidden state and credit cases need independent checks. |
| Scripted Earthling controllers | 309 | Only the reachable Coded and Original paths for this enemy. Many choices are opponent-specific. |
| Neural policy | 42 | Shared 682 → 512 → 512 → 24 architecture. Recheck normalization, BLAS layout, sampling and reflection on other platforms. |
| Native API and Python adapter | 307 | Batch descriptors, per-job state, worker scheduling, cancellation and output lifetime. |
| Fixtures, driver, checks, compilation, isolation and measurement | 1,300 | These tools can serve further pairs. Coverage remains the major engineering cost. |

The private implementation uses a bounded pool of 64 bodies, stable
lifetime IDs, ordered pointer lists, packed masks, inline operations
and preallocated sample arrays. It explicitly fails on overflow. Before
larger battles, exercise high object counts and design safe capacity
growth. Test Orz marines and Chmmr satellites for targeting, ownership
and cleanup, Pkunk rebirth for life boundaries, cloak and teleport for
visibility, Mmrnmrhm transformations for state transfer, and special
energy and persistent effects for reward attribution. Porting every
matchup independently would duplicate both mechanics and tactical rules.

A shared authoritative C++ engine is feasible in design, with a single
step taking human or AI controls and emitting stable events and render
snapshots. Keep training replacement, fleet aftermath and presentation
policies explicit. The prototype only proves feasibility for one headless
pair. It omits full render and audio events, campaign state and many hull
behaviors. Require regression traces across all 625 ordered pairs,
controller families, long fights, copy, evaluation, save and resume.
For gameplay verify entry, combat and aftermath at 24/48/72/96/120 Hz
and across effects and audio toggles. Budget for native builds, library
distribution, crash diagnostics and deterministic replay on each target
platform. Maintaining two authoritative rule sets would invite drift.
Keep Python as the oracle through a staged migration and decide on a
cutover only after those checks. This experiment changes no production path.

## Reproduction and provenance

All IDs use the private ignored `work/measurements/ppo/performance/cpp-`
prefix. The timed window `a327ebac7c01` used builds `9a0df734026e`
and panel `7b3b369a3fbe`. The frozen game identity starts
`8aa89d221035a7d0` and the asset identity starts `a4d2209e26374aad`.
The [session log](TRAINING_PERFORMANCE_CPP_PROGRESS.md) gives build
commands and hashes. The [offline analysis](../work/ppo/native_combat/results.py)
reads the saved trials, verifies their schedule and differences and writes
a new private JSON summary. It requires no training pause.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.native_combat.results a327ebac7c01
```

The original binary and source hashes refer to the measured revision.
Use the corrected build ID for the untimed regression commands in the
session log. Any further timing requires a new confirmed pause.
