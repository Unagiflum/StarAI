# Phase 15 — Collision candidate selection

2026-12-14 · Started clean at `0963974e`. **Keep the Python index.**
The final typed path cut the median paired time for a 300-fight batch
by 2.39% (0.954 s). This falls short of the 5% guide for introducing
a native toolchain. The prototype remains under `work/ppo` for reuse
if another phase independently justifies that toolchain.
No production, checkpoint, package or dependency changes.

## Scope and cost estimate

[The profile runner](../work/ppo/performance_profile.py) first refused the
old version 3 checkpoint (`--input $base\p7-input-cuda`). The new
`--copy-from` option checks the frozen input hash, file and policy from
`p7-serial`. It loads only that export. PPO's version 4 state check stays
in force. The refreshed worker profile reproduced the phase 9 signature
`f2a2c0084505dd84` on nine Mixed jobs and three trained Yehat repeats.
The five passes for each job agreed. The plain jobs took 13.152 s.
A separate density pass counted 9,708 small frames (1.171 s of collision
handling) and 4,692 bucket frames (1.288 s).

| Function | Calls | Exclusive seconds |
| --- | ---: | ---: |
| `_swept_bounds`, both paths | 186,780 | 0.171 |
| `_axis_mask` | 222,480 | 0.130 |
| `swept_cell_masks` | 111,240 | 0.089 |
| `_dispatch_masked_pairs` | 85,098 | 0.168 |
| `_PhysicalCellMasks.from_groups` | 9,708 | 0.205 |
| `collision_extents`, both paths | 186,780 | 0.355 |

The first four cost 0.558 of 45.083 profiled seconds, close to the
previous 0.551 s. Even counting all bucket bounds, doubling their speed
would save about 0.62% of profiled time, or 0.85% with construction.
This estimate excludes savings in callees and interpreter overhead.
The full paired runs decide the result.

The [private extension](../work/ppo/_native/_masks.pyx) fuses swept
bounds and both axis masks. It uses the same float64 displacement,
half-arena tie rule, current dimensions and mask canvas. Each unsigned
64-bit axis has 63 cells. It normalizes negative first cells, returns
full coverage before shifting and splits a wrapped range at the seam.
Unsupported layouts and grids retain the general index. Each distinct
body has one membership, including duplicate references. The typed loop
reads both memberships after each Python response. It keeps phase order,
outer activity checks, unique pairs, distant intangible dispatch and
stop rules. Above 22 objects, with diagnostics or on custom grids,
the existing caller selects buckets.

## Correctness and work done

The [mask runner](../work/ppo/performance_masks.py) recorded dispatches
in a separate untimed worker. Supplying collision metrics would disable
the small-frame path. The nine frozen Mixed indices were 37, 154, 60,
445, 384, 337, 694, 664, 746. Each trainee faced Coded, Original and
neural opponents for 1,200 ticks each. Both spatial implementations used
masks for 6,279 frames and buckets for 4,521.

| Counter | Brute force | Python | Typed |
| --- | ---: | ---: | ---: |
| Physical candidates dispatched | 1,013,498 | 44,098 | 44,098 |
| Exact solid sweep calls | 293,990 | 550 | 550 |
| Projectile impact calls | 473,030 | 1,672 | 1,672 |
| Laser hit queries | 22,007 | 22,007 | 22,007 |
| Handled physical contacts | 188 | 188 | 188 |

Both builds matched every ordered candidate hash from Python
(`jobs.json` prefix `3610f2fbf751f4ac`). Each spatial run skipped
969,400 dispatches relative to brute force. Every implementation
agreed on the tick, ordered world indices and outcome of every handled
contact and on all nine learner payloads. The source tests compare
final states and sound calls
against brute force and a separate shadow-validated bucket pass. They
exercise 21/22/23 objects, animated bounds, seams, repeats, movement
during ignored responses, area hits and laser blocking.

## Fixed costs

Three fresh Python/typed pairs ran in AB/BA/AB order. Each component had
one warmup then 500 passes over 22 projectiles with filled 12 × 12 masks,
seed 131700. Extraction includes cached-geometry setup, size and mask
lookups and conservative extents. Construction includes extraction. The
scan includes phase setup with an already built index. The combined timer
includes both. These component timers return ignored outcomes without
mutating objects. Each row is an independent measurement.

The first build used an integer expression for the ±2⁵² range check.
Inspection of generated C showed two temporary Python floats and
three Python comparisons per axis in the common case, despite typed
floor, signed modulo and unsigned shifts. The second build gives
the same limit an explicit C double type. The guard falls back to
Python before converting out-of-range values. The generated C for the
second build uses direct double comparisons.

| Component, µs per frame | Python | Initial typed | Paired B/A (95% interval) |
| --- | ---: | ---: | ---: |
| Sparse extents | 22.19 | 22.63 | 1.016 (0.975–1.291) |
| Sparse construction | 47.14 | 34.57 | 0.733 (0.706–0.743) |
| Sparse scan | 12.95 | 7.49 | 0.574 (0.567–0.582) |
| Sparse combined | 61.66 | 42.75 | 0.706 (0.690–0.721) |
| Dense extents | 22.08 | 22.37 | 0.997 (0.978–1.015) |
| Dense construction | 47.75 | 34.67 | 0.724 (0.719–0.742) |
| Dense scan | 23.83 | 13.49 | 0.570 (0.562–0.584) |
| Dense combined | 73.32 | 48.45 | 0.660 (0.605–0.668) |

| Component, µs per frame | Fresh Python | Final typed | Paired B/A (95% interval) |
| --- | ---: | ---: | ---: |
| Sparse extents | 22.07 | 22.50 | 1.005 (0.993–1.028) |
| Sparse construction | 46.49 | 34.33 | 0.735 (0.703–0.738) |
| Sparse scan | 12.90 | 7.43 | 0.573 (0.569–0.616) |
| Sparse combined | 61.04 | 43.27 | 0.712 (0.695–0.724) |
| Dense extents | 22.10 | 22.62 | 1.013 (0.985–1.051) |
| Dense construction | 46.89 | 34.25 | 0.716 (0.713–0.730) |
| Dense scan | 22.98 | 13.43 | 0.585 (0.575–0.597) |
| Dense combined | 72.51 | 48.89 | 0.674 (0.612–0.693) |

Full-frame timings use the projectile scenes in
[`benchmark_collision.py`](../benchmark_collision.py), rebuilt before
each measurement. These use the benchmark's own sizes and responses.
Two warmups and 31 iterations per case, diagnostics off. Entries are
medians of each process's median and P95 in microseconds. The control
at 23 exercises the same bucket implementation in both processes.

| Distribution | Objects | Python median / P95 | Initial typed | Fresh Python | Final typed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sparse | 21 | 87.7 / 92.8 | 66.5 / 73.6 | 88.1 / 94.1 | 67.8 / 75.7 |
| Sparse | 22 | 91.5 / 95.9 | 69.5 / 77.7 | 92.8 / 96.4 | 69.3 / 75.5 |
| Sparse | 23 | 139.8 / 145.4 | 141.7 / 146.2 | 140.5 / 145.1 | 141.8 / 157.1 |
| Dense | 21 | 502.7 / 695.7 | 499.6 / 680.0 | 534.9 / 719.4 | 486.0 / 689.6 |
| Dense | 22 | 532.8 / 842.3 | 518.4 / 826.4 | 551.0 / 863.9 | 537.5 / 845.2 |
| Dense | 23 | 753.4 / 1003.6 | 765.5 / 1038.7 | 757.3 / 1014.7 | 775.8 / 1047.8 |

The native limit removed the temporary objects. Construction medians
changed by less than 0.5 µs between builds on both scenes. With separate
controls, the paired intervals overlap. There is no clear incremental
speedup from the guard alone. On the final build, extracting geometry
alone costs about two thirds of the index construction time. The largest
fixed-run working set was 45.0 MiB.

## Fight timing

Windows x64, Core i9-12900K, 16 cores, 24 logical processors and
64 GiB. Primary CPython 3.15.3, NumPy 2.5.5, pygame-ce 2.5.8,
Torch 2.15.0+cu132 in the parent. CPU fights with compact assets,
one BLAS thread per worker, below-normal priority and high QoS.
Version 4 Python identity `549571831a086b11`, initial private build
`312ed21b79aa3391`, final private build `eb0043c3bbaf8d0a`. Seed base 131700,
input hash `0f7d29c6744181db`, trained export `313448c722ddeeba`.
64 headings, 24 ticks/s, five asteroids, harm 4, 682 inputs (schema 15),
24 actions (schema 1), float32 policy and float16 recordings.

The initial Python control took 8.252 and 8.202 s on Quick. Each
subsequent comparison ran three independent pairs in AB/BA/AB order
with a warmup per worker. All timed values cover dispatch through
ordered results. Retained every pair. The 95% intervals use 10,000
whole-pair bootstrap resamples with seed 131700. With three pairs
they span the observed range and confidence is low. The two builds
have separate controls.

| Build and panel | Seconds Python/typed in pair order | Median time saved | 95% interval | Throughput gain |
| --- | --- | ---: | --- | ---: |
| Initial Quick | 8.420/8.209, 8.379/8.137, 8.323/8.341 | 2.50% | −0.21 to +2.88% | 2.57% |
| Initial Mixed | 41.460/40.787, 40.061/39.960, 40.834/40.317 | 1.27% | +0.25 to +1.62% | 1.28% |
| Final Quick | 8.374/8.194, 8.261/8.238, 8.254/8.145 | 1.32% | +0.28 to +2.15% | 1.34% |
| Final Mixed | 40.719/38.926, 39.535/38.704, 39.892/38.938 | 2.39% | +2.10 to +4.41% | 2.45% |

| Python → typed | Median s | Frames/s | Trainee decisions and samples/s | Fights/s | Startup with warmup s | Worker finish spread s | Peak parent / largest worker MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Initial Quick | 8.379 → 8.209 | 917 → 936 | 856 → 874 | 3.82 → 3.90 | 0.820 → 0.818 | 0 → 0 | 641.8 / 133.7 → 642.7 / 133.8 |
| Initial Mixed | 40.834 → 40.317 | 8,816 → 8,929 | 8,540 → 8,650 | 7.35 → 7.44 | 5.549 → 5.321 | 2.040 → 1.841 | 1,099.1 / 457.7 → 1,099.7 / 452.7 |
| Final Quick | 8.261 → 8.194 | 930 → 937 | 869 → 876 | 3.87 → 3.91 | 0.790 → 0.788 | 0 → 0 | 642.3 / 133.6 → 642.3 / 133.8 |
| Final Mixed | 39.892 → 38.926 | 9,024 → 9,248 | 8,742 → 8,959 | 7.52 → 7.71 | 5.118 → 5.196 | 1.733 → 1.683 | 1,099.8 / 453.5 → 1,099.7 / 456.4 |

Rates use each arm's median total. Memory figures are maxima.
Quick medians were 3.333 → 3.306 s for Yehat and 4.991 → 4.903 s for
Orz in the first screen. The second yielded 3.387 → 3.317 s and
4.916 → 4.877 s respectively.

- Quick used one worker for 32 fights, 7,680 frames and 7,175 samples.
  The ordered digest including raw traces was `b1264d8b88f61009`.
  Each arm also replayed the three trained-copy fights after timing.
- Mixed used the 24-worker production default on the Yehat batch
  across seeds 131700–131702, 300 fights, 360,000 frames, 348,727
  samples and batch digest `12ceb702d1719304`. All 300 timed workers across both
  screens matched the parent modules and thread settings.
- Python and both builds matched all 236 untimed verification records,
  including the serial pause and retry. Each 47-case pass returned
  `ee83a3643d4ae2e8` across fresh, warm and reversed work, hash seeds
  17 and 83, and one versus four workers.

Both builds won their three Mixed pairs. The first saved a paired
median 0.518 s, the second 0.954 s. The latter exceeds the 2% guide
for a code path. The [prior control runs](TRAINING_PERFORMANCE_REFERENCE.md#repeatability-and-timing-noise)
varied from −2.56% to +4.84% in elapsed time. Even the best observed
saving here fell below the separate 5% toolchain guide. Stop before
confirmation and keep the current Python implementation. These are CPU
fight timings. They do not establish a whole-iteration or fleet gain.

## Larger scenes

The collision benchmark covers only the unchanged bucket path and
brute force. Two warmups and seven timed runs per case used fresh
scenes built outside the timer. Diagnostics were off during timing.
Counts come from the separate diagnostic scene. The
count parameter is the number of targets for lasers and area effects.
Physical scans can terminate early. Dense laser and area queries
sometimes cost more than a direct scan.

| Scenario | Count | Possible | Candidates brute → spatial | Brute median / P95 ms | Spatial median / P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| projectiles sparse | 50 | 1225 | 1225 → 0 | 4.618 / 4.634 | 0.289 / 0.320 |
| projectiles sparse | 150 | 11175 | 11175 → 0 | 40.451 / 40.840 | 0.823 / 0.926 |
| projectiles sparse | 300 | 44850 | 44850 → 0 | 163.408 / 167.002 | 1.609 / 1.642 |
| projectiles dense | 50 | 1225 | 1040 → 345 | 4.234 / 4.741 | 2.500 / 3.113 |
| projectiles dense | 150 | 11175 | 8846 → 2594 | 27.974 / 31.874 | 14.274 / 16.385 |
| projectiles dense | 300 | 44850 | 32109 → 9637 | 80.814 / 86.420 | 41.305 / 45.050 |
| special objects sparse | 50 | 1225 | 1225 → 0 | 8.330 / 8.462 | 0.302 / 0.336 |
| special objects sparse | 150 | 11175 | 11175 → 0 | 75.052 / 77.189 | 0.825 / 0.907 |
| special objects sparse | 300 | 44850 | 44850 → 0 | 298.708 / 315.577 | 1.621 / 1.813 |
| special objects dense | 50 | 1225 | 948 → 316 | 5.844 / 6.904 | 3.184 / 3.836 |
| special objects dense | 150 | 11175 | 7651 → 2274 | 33.768 / 35.322 | 15.896 / 17.273 |
| special objects dense | 300 | 44850 | 27930 → 8422 | 87.663 / 89.040 | 43.940 / 46.344 |
| lasers sparse | 50 | 300 | 300 → 45 | 0.828 / 0.847 | 0.504 / 0.511 |
| lasers sparse | 150 | 2700 | 2700 → 120 | 6.607 / 7.149 | 1.363 / 1.537 |
| lasers sparse | 300 | 11100 | 11100 → 235 | 26.796 / 27.465 | 2.641 / 2.899 |
| lasers dense | 50 | 300 | 300 → 214 | 0.871 / 1.015 | 1.233 / 1.290 |
| lasers dense | 150 | 2700 | 2700 → 2196 | 7.089 / 7.451 | 8.405 / 8.635 |
| lasers dense | 300 | 11100 | 11100 → 8889 | 28.007 / 28.650 | 30.593 / 31.914 |
| area damage sparse | 50 | 216 | 216 → 216 | 0.204 / 0.286 | 0.351 / 0.434 |
| area damage sparse | 150 | 1944 | 1944 → 1944 | 1.435 / 1.499 | 1.856 / 1.972 |
| area damage sparse | 300 | 8125 | 8125 → 91 | 5.677 / 5.773 | 1.469 / 1.526 |
| area damage dense | 50 | 216 | 216 → 216 | 0.202 / 0.208 | 0.348 / 0.357 |
| area damage dense | 150 | 1944 | 1944 → 1944 | 1.413 / 1.468 | 1.868 / 2.074 |
| area damage dense | 300 | 8125 | 8125 → 7500 | 5.652 / 5.843 | 9.273 / 9.359 |

## Verification and provenance

The targeted selection passed 413 tests on each pinned Python
installation, and 414 on each private build including its binding
and grid checks. The earlier geometry and slot builds each passed
22 binding and comparison tests. No skips. The tests run against source,
with extensions compiled separately. All 217 files under the pilot
and game data roots kept their names, sizes and modification times.
No application builds, package tests, learner timing or fleet runs.

Cython 3.3.2, MSVC 14.29 x64, `/O2 /GL /DNDEBUG /MD /fp:strict`.
The two clean standalone builds took 2.298 and 2.336 seconds.
SHA-256 prefixes for the binaries were `2150490f79b5627b` and
`00a508c847c484c4`. Each run keeps its source snapshot, file hashes,
diff and dependencies privately. The final kernel source prefix is
`80aa7e988a0c9752`, the mask runner `a71a859242781458`. The paired
runs used source diff prefixes `5b57f54ccb896653` and `02c1ef0c51dacd3e`.
The earlier fixed screen used `fa937fb1cb685ac7` with the same initial
kernel and runner. The stress CSV prefix is `8238c75a06566ca5`.

| Private run | Manifest SHA-256 prefix |
| --- | --- |
| `p15-python-quick` | `e16e541ab47dc5a0` |
| `p15-serial` | `160d916bc0396e79` |
| `p15-masks` | `8e2c0404221c1eb5` |
| `p15-fixed` | `fe8f7837f5b56041` |
| `p15-quick` | `a828438aa07f1031` |
| `p15-mixed` | `6b39c78fdb36344c` |
| `p15-wide` | `38f05f7eec5738a1` |
| `p15-wide-fixed` | `4b53fce18cf9500c` |
| `p15-wide-quick` | `53c25a85620edfa3` |
| `p15-wide-mixed` | `90cbd4209cfe0e83` |
| `p15-verify-python` | `cf19a51d03d135b3` |
| `p15-verify-masks` | `e54d8777ae4dc2c2` |
| `p15-verify-wide` | `787363800da17eec` |

## Reproduction and sources

Run from the repository root in a new PowerShell session. Use fresh
IDs for each run under `work/measurements/ppo/performance`. The
[phase 7 profile](TRAINING_PERFORMANCE_REFERENCE.md) supplies the
exported trained copy. Pilot files, sampler directories, game data
and worker temporary directories are private. The real fixture
hashes and opponent draws are verified on each flight run.

```powershell
$base = 'work\measurements\ppo\performance'
$py = '.\.venv\Scripts\python.exe'
$f = "$base\e0-quick\fixtures"
$build = "$base\p15-wide"
& $py -B -m work.ppo.training_performance --panel quick --backend python --workers 1 --repeats 2 --run-id p15-python-quick --fixtures $f
& $py -B -m work.ppo.performance_profile --run-id p15-serial --fixtures $f --copy-from "$base\p7-serial"
& $py -B -m work.ppo.performance_native --kernel masks --run-id p15-wide
& $py -B -m work.ppo.performance_masks --run-id p15-wide-fixed --build $build --fixtures $f
& $py -B -m work.ppo.performance_compare --run-id p15-wide-quick --masks $build --fixtures $f --panel quick --workers 1 --profile "$base\p15-serial"
if ($LASTEXITCODE) {throw "Quick failed"}
& $py -B -m work.ppo.performance_compare --run-id p15-wide-mixed --masks $build --fixtures $f --panel mixed --workers 24
if ($LASTEXITCODE) {throw "Mixed failed"}
& $py -B -m work.ppo.training_performance --verify --backend native --masks $build --panel quick --workers 4 --run-id p15-verify-wide --fixtures $f
& $py -B -m work.ppo.training_performance --verify --backend python --panel quick --workers 4 --run-id p15-verify-python --fixtures $f
```

The source suite never imports a private binary by default. To run
the targeted modules on each installation and on the private build
use the same variables as above.

```powershell
$env:PYTHONPATH = (Resolve-Path -LiteralPath tests).Path
$collision = (Get-ChildItem tests/test_collision*.py).BaseName
$targeted = $collision + 'test_training_performance_geometry test_training_performance_slots test_training_performance_cython test_training_performance_reference test_training_performance test_world test_training_gameplay test_battle_ai test_battle_entry test_baseline_arena test_ppo_training test_ppo_league test_original test_fighter_interception'.Split(' ')
@'
import os, tempfile, unittest, uuid
from work.ppo import performance_native as native
run = native.new_run("p15-tests-masks-" + uuid.uuid4().hex)
os.environ.update(native.environment(run))
tempfile.tempdir = str(run)
native.select(run, "native", native.OUTPUT / "p15-wide", native.MASKS)
unittest.main(module=None)
'@ | & $py -B - @targeted
if ($LASTEXITCODE) {throw "Private collision tests failed"}
$env:SDL_VIDEODRIVER = $env:SDL_AUDIODRIVER = 'dummy'
$env:PYGAME_HIDE_SUPPORT_PROMPT = '1'
foreach ($tag in '.venv','.venv-cpuai') {
    $env:TEMP = $env:TMP = $env:TMPDIR = (New-Item -ItemType Directory -Path "$base\p15-tests-$([Guid]::NewGuid().ToString('N'))").FullName
    $env:STARAI_DATA_DIR = (New-Item -ItemType Directory -Path "$env:TEMP\data").FullName
    & ".\$tag\Scripts\python.exe" -B -m unittest @targeted
    if ($LASTEXITCODE) {throw "Tests failed on $tag"}
}
$env:TEMP = $env:TMP = $env:TMPDIR = (New-Item -ItemType Directory -Path "$base\p15-stress").FullName
$env:STARAI_DATA_DIR = (New-Item -ItemType Directory -Path "$env:TEMP\data").FullName
& $py -B benchmark_collision.py --counts 50,150,300 --warmups 2 --iterations 7 | Tee-Object -FilePath "$env:TEMP\stress.csv"
```

The commands use the final source. To repeat the initial comparison
from a private checkout, omit the `index_limit` declaration and replace
its guard with `if not (-2**52 <= a <= b <= 2**52):`. The initial mask
build was `p15-masks`, followed by `p15-fixed`, `p15-quick`,
`p15-mixed` and `p15-verify-masks`. Each run also keeps the exact
compared source bytes.

For the additional private binding tests use the same test launcher
with the three modules `test_training_performance_geometry`,
`test_training_performance_cython` and `test_training_performance_slots`.
Use `p12-occupied` with `native.SLOTS` and `p11-geometry` with
`native.GEOMETRY` in separate processes.
