# Phase 13 — Python, Cython, NumPy and Numba on observation slots

2026-12-14 · Clean start at `efefd4d4`. Keep the phase 9 Python reader
and phase 11 identity. None of the private experiments changed the game,
the training installations or the plain build.

## Inputs and experiment

Used Windows x64 on an i9-12900K (16 cores, 24 logical processors,
64 GiB). CPU only. [Numba's version table](https://numba.readthedocs.io/en/stable/user/installing.html#version-support-information)
lists Python 3.15 and NumPy 2.5 for 0.68.1. A disposable venv ran
the same CPython 3.15.3, NumPy 2.5.5 and pygame-ce 2.5.8 as the
[primary installation](TRAINING_PERFORMANCE_SETUP.md), plus Numba
0.68.1 and llvmlite 0.50.0. The first PyPI connection failed with
WinError 10013. The authorized retry installed binary wheels and
`pip check` passed. The disposable environment matched the phase 12
game fingerprint `549571831a086b11` and loaded the existing Cython
binary `1d2f509c4d2fce2b`. No Torch needed for the fixed inputs.

The [runner](../work/ppo/performance_arrays.py) takes the
[phase 12](TRAINING_PERFORMANCE_SLOTS.md) Python trace
`fa26113d3e7ea253` and frozen Yehat pilot. It checks both file hashes.
The trace covers the first three Quick jobs at seed 131700, one per
opponent family. Both viewers contributed 1,408 observations in total,
with 15,355 occupied and 38,149 empty slots. Occupancy ranged from 6
to 16. The sweep adds eight deterministic examples at each size 0–38,
including wrapped ties, equal keys, coincidence, near-zero displacements,
negative angles and both sides of the 20-pixel inverse-distance cap.

The [four writers](../work/ppo/performance_projection.py) take the same
filtered groups and return fresh 682-element lists. They clear empty
slots, restore the other fields, rank targets, gather the selected
fields and apply the same float64 projections. Python calls the
production helpers. Cython uses the phase 12 nearest, project and
occupied-row export functions. The other two use Python ranking and
pack displacement, velocity and five shared fields into a preallocated
38 × 9 float64 array. Both write 13 values per occupied row, convert
the live slice to a list and copy each group into its assigned slots.
NumPy uses array operations with preallocated output and temporary
expressions. Numba uses a serial `njit` loop with fast math and
parallelization disabled. Classification and computation of the five
shared fields are outside these timers. Full fights include both.

## Fixed inputs

Used three blocks in fresh processes, reversing the order of all four
arms in the middle block. Every timer had an untimed warmup, then six
passes of the trace or 64 passes per synthetic size. Timed the complete
path directly. Component measurements reuse ranked objects or detached
copies of packed data and outputs. The ranking timer includes ship axes
and scale. The write timer includes any packing, projection and export.
The combined timer includes the real `PilotWeights.standardize`.

| Median µs per recorded observation | Python | Cython | NumPy | Numba |
| --- | ---: | ---: | ---: | ---: |
| Rank and prepare | 3.790 | 2.666 | 3.922 | 4.123 |
| Pack | — | 0.821 | 5.037 | 5.189 |
| Project packed input | — | 4.849 | 18.892 | 1.040 |
| Export | — | 1.946 | 2.357 | 2.266 |
| Write selected rows | 10.037 | 7.928 | 27.332 | 9.147 |
| Encode to list | 16.633 | 13.495 | 34.671 | 16.146 |
| Combined | 33.502 | 30.445 | 53.168 | 33.384 |
| Peak process MiB including diagnostic data | 167.9 | 168.3 | 170.9 | 230.3 |

| Arm | Combined µs in block order | Median paired time ratio to Python (95% interval) | Same ratio at 38 occupied |
| --- | --- | --- | --- |
| Python | 33.502, 32.998, 34.079 | 1 | 1 |
| Cython | 30.445, 31.024, 30.225 | 0.909 (0.887–0.940) | 0.791 (0.787–0.819) |
| NumPy | 50.441, 53.266, 53.168 | 1.560 (1.506–1.614) | 1.221 (1.172–1.381) |
| Numba | 34.987, 33.384, 32.821 | 1.012 (0.963–1.044) | 0.900 (0.893–0.921) |

All intervals here and below use 10,000 resamples of whole pairs
with seed 131700. Three pairs give low confidence. The range of
paired ratios is also the interval. A ratio of separate medians can
differ from the median paired ratio.

**Break-even size** is the first occupied count from which the median
paired time for encoding to a list stays below Python through 38.
The measurement includes ranking and both conversions. This is a
synthetic sweep of whole observations. No single group contains 38
objects. Full curves are in `timing.json`.

| Occupied | 0 | 1 | 4 | 6 | 11 | 16 | 24 | 38 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python µs | 2.05 | 3.39 | 6.83 | 9.26 | 15.42 | 21.46 | 31.21 | 45.41 |
| Cython µs | 2.98 | 4.07 | 6.64 | 8.39 | 13.00 | 17.74 | 22.72 | 33.12 |
| NumPy µs | 2.46 | 23.90 | 26.26 | 29.68 | 41.34 | 39.76 | 47.05 | 58.92 |
| Numba µs | 2.47 | 4.33 | 7.42 | 9.60 | 17.71 | 20.21 | 26.77 | 38.66 |

Cython crossed at 4, Numba at 16 and NumPy never crossed in this
screen. Just 7 of 1,408 real observations reached 16. Numba spent over seven times
as long packing and exporting as in the compiled loop. Neither new
candidate showed a representative gain. Only Cython qualified for
a repeat of the end-to-end screen.

### Independent repeat

After tightening the validation of empty and malformed observations
and clarifying the diagnostic counts, repeated the whole fixed-input
screen with the same projection code. Each arm reproduced its raw and
standardized hashes, first differences and field errors. Kept the
timing blocks separate. Cython again crossed at 4 and NumPy never
crossed. Numba crossed at 12 this time. Its break-even point varied
with the run and its typical combined time remained close to Python.

| Repeat | Combined µs in block order | Median paired time ratio to Python (95% interval) |
| --- | --- | --- |
| Python | 32.937, 33.063, 34.474 | 1 |
| Cython | 30.151, 30.779, 30.023 | 0.915 (0.871–0.931) |
| NumPy | 51.282, 50.952, 54.157 | 1.557 (1.541–1.571) |
| Numba | 33.132, 32.999, 32.492 | 0.998 (0.943–1.006) |

## Numerical differences

Required byte equality for all copied fields, unused slots and
standardized float32 inputs, plus finite values and a raw float64
screen of `1e-14 + 1e-14 × abs(reference)`. Python and Cython matched
the captured raw lists exactly. NumPy and Numba matched each other.
Both changed only the three fields that use the length of the
displacement. At observation index 2, the first differing enemy ship
inverse distance was 0.08222429505713685 → 0.08222429505713684.
The displacement (−403.0534349085601, 1147.4559839961626) is precisely
the first [phase 10 distance rounding case](TRAINING_PERFORMANCE_GEOMETRY.md#rounding-check).
An untimed Python replay replacing only `math.hypot(x, y)` with
`float(np.hypot(x, y))` reproduced the entire array trace digest.
Kept a regression test for that input.

| Sample and scaled float64 field | Changed | Max absolute | P99 absolute | RMS | Signed bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trace inverse distance | 2,254 | 2.22e−16 | 5.55e−17 | 1.56e−17 | −3.41e−20 |
| Trace closing speed | 1,769 | 2.22e−16 | 8.33e−17 | 1.72e−17 | +3.60e−20 |
| Trace lateral velocity | 1,718 | 1.67e−16 | 5.55e−17 | 1.30e−17 | −3.30e−20 |
| Sweep inverse distance | 318 | 1.39e−17 | 6.94e−18 | 1.64e−18 | −9.19e−20 |
| Sweep closing speed | 270 | 5.55e−17 | 2.78e−17 | 3.82e−18 | +1.60e−19 |
| Sweep lateral velocity | 216 | 4.16e−17 | 2.78e−17 | 3.71e−18 | −2.16e−20 |

Distributions cover occupied rows only, 15,355 and 5,928 respectively.
All other raw fields and all standardized values had zero error. The
trace raw SHA-256 prefixes were `bc111b5a5a1fa5fb` for Python and Cython,
`b9f82c3aeffa9a90` for the arrays. All four gave `996c80faa22c3918`
after standardization. The sweep gave `17525ee056d2e290` and
`b161316a5197dfb5` raw, `c036dd1915b72aab` standardized. Each arm
repeated its own hashes. No NumPy or JIT variant was used in a fight.

## Windows startup and memory

Measured the time from the first spawn through the last worker's first
12-slot result. Separate worker directories kept all caches, game data
and temporary files private. Each worker requested below-normal priority
and high QoS, with one BLAS and one Numba thread. All requests succeeded.
For cache hits, copied the one-worker cold cache to each private worker
before starting the timer. Checked the compiled signature and actual
hit or miss for every process. A single cold worker took 0.696 s,
including 0.168 s to import and configure Numba and 0.280 s on the
first call including compilation. Across the three warm-cache timing
workers, the median first call took 0.114 s.

| 24 simultaneous starts | Wall s | Ready spread s | Median first call ms | Sampled aggregate peak MiB | Largest worker MiB at first result |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python | 0.738 | 0.174 | 0.083 | 1,000 | 41.9 |
| Cython | 0.717 | 0.142 | 0.079 | 1,027 | 43.0 |
| NumPy | 0.728 | 0.132 | 0.213 | 1,003 | 42.0 |
| Numba, 24 misses | 1.860 | 0.183 | 658.365 | 2,735 | 114.3 |
| Numba, 24 hits | 1.443 | 0.120 | 270.499 | 2,439 | 101.9 |

One group per startup condition. Sampled the sum of current working
sets about every 10 ms after launching the workers, holding them at a
barrier through the last sample. Shared pages can count more than once
and short peaks can be missed. These processes load the projection
and game modules without the arena assets, learner or full trace.
Even cached, the JIT took an extra 0.705 s and about 1.4 GiB of
aggregate working set compared with Python.

## Flight comparison and decision

Rechecked the fastest fixed-input implementation with
[the existing comparison runner](../work/ppo/performance_compare.py)
on the primary environment. It uses Torch 2.15.0+cu132 in the parent
and NumPy CPU policies in compact workers. The controls were the
`fixture-v1` plan `0f7d29c6744181db`, 64 headings, 24 ticks/s, five
asteroids, 20% fast starts, harm 4, schema 15 observations, schema 1
actions and float16 trajectory storage. Cython used game key
`3f92f1ac0b12d85d`. Alternated AB/BA/AB in separate processes,
with one untimed warmup per worker and dispatch through final ordered
return timed. Kept all pairs.

| Panel | Python/Cython seconds by pair | Median time saved (95% interval) | Throughput gain |
| --- | --- | --- | ---: |
| Quick, 1 worker | 8.334/8.206, 8.270/8.133, 8.225/8.071 | 1.65% (1.54–1.87%) | 1.68% |
| Mixed Yehat, 24 workers | 41.839/41.181, 41.533/41.270, 40.490/43.494 | 0.63% (−7.42 to +1.57%) | 0.64% |

| Python → Cython | Median seconds | Frames/s | Trainee decisions and samples/s | Fights/s | Startup with warmup (s) | Finish spread (s) | Peak parent / largest worker (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Quick | 8.270 → 8.133 | 929 → 944 | 868 → 882 | 3.87 → 3.93 | 0.798 → 0.782 | 0 → 0 | 641.1 / 133.0 → 641.7 / 133.3 |
| Mixed | 41.533 → 41.270 | 8,668 → 8,723 | 8,396 → 8,450 | 7.22 → 7.27 | 5.386 → 5.512 | 1.792 → 1.832 | 1,098.8 / 456.8 → 1,099.5 / 454.7 |

Rates use median totals. Memory uses maxima. Quick ship medians were
3.359 → 3.312 s for Yehat and 4.917 → 4.821 s for Orz. Every Quick
pass reproduced the 32 fights, 7,680 frames and 7,175 samples at seed
131700, including the raw trace digest `b1264d8b88f61009` and separate
untimed trained-copy checks. Every Mixed pass matched all 300 ordered
jobs at seeds 131700–131702, 360,000 frames and 348,727 samples,
batch digest `12ceb702d1719304`. All worker imports matched their
parents.

**Decision — keep Python.** The phase 9 profile put the four slot
functions at 1.419 of 44.501 exclusive seconds. Even halving those
functions alone would save about 1.6% of serial fight time. Python
avoids Numba's memory and startup costs. NumPy lost even on dense
groups. Cython's fixed-input saving again failed to translate into
a repeatable Mixed improvement above the 5% toolchain guide. The last
Mixed pair took 3.004 s longer with Cython, with no identified cause
to exclude it. This agrees with the decision in phase 12. No adoption,
confirmation run, learner timing or fleet estimate.

## Reproduction

Run in a fresh PowerShell session at the repository root. Use new run
IDs throughout on repeat. Reuse the [private slot build, trace and
fixture instructions](TRAINING_PERFORMANCE_SLOTS.md#reproduction)
and [phase 7 trained copy](TRAINING_PERFORMANCE_REFERENCE.md).
The phase 12 capture must match the loaded game. In this run pip
resolved llvmlite 0.50.0. To repeat after the index changes, append
`llvmlite==0.50.0` to the install command. The private pip report
records all four wheel digests.

```powershell
$base = (Resolve-Path -LiteralPath 'work\measurements\ppo\performance').Path
$py = ".\.venv\Scripts\python.exe"
$build = "$base\p12-occupied"
$trace = "$base\p12-fixed3"
$private = (New-Item -ItemType Directory -Path "$base\p13-env").FullName
$env:TEMP = $env:TMP = $env:TMPDIR = $private
& $py -B -m venv "$private\jit"
if ($LASTEXITCODE) {throw "venv failed"}
$jit = "$private\jit\Scripts\python.exe"
& $jit -B -m pip install --only-binary=:all: --disable-pip-version-check --no-cache-dir --retries 1 --timeout 30 --report "$private\packages.json" numpy==2.5.5 pygame-ce==2.5.8 numba==0.68.1
if ($LASTEXITCODE) {throw "Wheel install failed"}
& $jit -m pip check
if ($LASTEXITCODE) {throw "Incompatible wheels"}
& $jit -B -m work.ppo.performance_arrays --workers 24 --capture $trace --build $build --run-id p13-arrays
if ($LASTEXITCODE) {throw "Slot comparison failed"}
$f = "$base\e0-quick\fixtures"
& $py -B -m work.ppo.performance_compare --run-id p13-quick --slots $build --fixtures $f --panel quick --workers 1 --profile "$base\p7-serial"
if ($LASTEXITCODE) {throw "Quick comparison failed"}
& $py -B -m work.ppo.performance_compare --run-id p13-mixed --slots $build --fixtures $f --panel mixed --workers 24
if ($LASTEXITCODE) {throw "Mixed comparison failed"}
& $jit -B -m work.ppo.performance_arrays --workers 24 --capture $trace --build $build --run-id p13-repeat
if ($LASTEXITCODE) {throw "Slot repeat failed"}
```

The runners establish private scratch and game data directories and
dummy SDL drivers before game imports. All outputs stay under
`work/measurements/ppo/performance/`. Commands and file hashes are
in each manifest. All digests here use SHA-256. The slot build,
constants, worker game, assets, settings and profiles were unchanged
since phase 12. Source snapshots include the new benchmark files.
No application build, packaged tests or live release selection.

| Run | Manifest SHA-256 |
| --- | --- |
| `p13-arrays` | `514cc9625beb42afe1cbf9cf30b5978a446c6a12d36bd9dd12f76fa33b9be08f` |
| `p13-quick` | `50b7ff9a9bd7690af43e799f8a281a2fa37c64eba3ff113353df1113c4e5e529` |
| `p13-mixed` | `559a1434eec1fca6fe2b8e8dea49a5c5b1ef041d86a6d4c68ad8ffc9bbb1705f` |
| `p13-repeat` | `0b2219088f288aec81711ade3b9d20739c77b9a3b69617d94caaa56adf75c5e3` |

## Source checks

[The new tests](../tests/test_training_performance_arrays.py) cover
the undecorated serial loop and the vectorized path without importing
Numba or compiling any extensions. The same comparisons exercise
Cython when started with the private binding. Only the explicit
benchmark command compiles Numba. The tests include reuse after a
dense frame, scattered groups, duplicate targets, stable ordering,
the first rounding difference, malformed observations and the
break-even calculation.

Both pinned installations passed 742 targeted tests each. The private
Cython build passed 744. In the disposable environment, all 12 focused
tests passed. No tests skipped. No full source suite was needed for the
private experiment. All 217 user and release files retained their
paths, sizes and modification times.

Run in the same session with fresh private paths.

```powershell
$targeted = 'test_training_performance_arrays test_training_performance_slots test_training_performance_geometry test_training_performance_cython test_training_performance_reference test_training_performance test_training_observation test_perception_delay test_warp_visibility test_visible_progress test_training_gameplay test_original test_baseline_arena test_baseline_shields test_baseline_specials test_baseline_strategy test_baseline_units test_pilot_network test_battle_ai test_battle_entry test_deployment test_deployment_pilot test_fighter_interception test_coded_pilots test_ppo_training test_ppo_league'.Split(' ')
$env:PYTHONPATH = (Resolve-Path -LiteralPath tests).Path
$env:SDL_VIDEODRIVER = $env:SDL_AUDIODRIVER = 'dummy'
$env:PYGAME_HIDE_SUPPORT_PROMPT = '1'
foreach ($tag in '.venv','.venv-cpuai') {
    $env:TEMP = $env:TMP = $env:TMPDIR = (New-Item -ItemType Directory -Path "$base\p13-tests-$([Guid]::NewGuid().ToString('N'))").FullName
    $env:STARAI_DATA_DIR = (New-Item -ItemType Directory -Path "$env:TEMP\data").FullName
    Write-Output "$tag $env:TEMP"
    & ".\$tag\Scripts\python.exe" -B -m unittest @targeted
    if ($LASTEXITCODE) {throw "Tests failed on $tag"}
}
@'
import os, tempfile, unittest
from work.ppo import performance_native as native
run = native.new_run("p13-tests-occupied")
os.environ.update(native.environment(run))
tempfile.tempdir = str(run)
native.select(run, "native", native.OUTPUT / "p12-occupied", native.SLOTS)
unittest.main(module=None)
'@ | & $py -B - @targeted
if ($LASTEXITCODE) {throw "Private slots failed"}
$env:TEMP = $env:TMP = $env:TMPDIR = (New-Item -ItemType Directory -Path "$base\p13-tests-$([Guid]::NewGuid().ToString('N'))").FullName
$env:STARAI_DATA_DIR = (New-Item -ItemType Directory -Path "$env:TEMP\data").FullName
& $jit -B -m unittest test_training_performance_arrays test_training_performance_slots
if ($LASTEXITCODE) {throw "Disposable environment failed"}
```
