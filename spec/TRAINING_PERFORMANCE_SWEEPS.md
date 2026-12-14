# Phase 16 — Exact collision geometry

2026-12-14 · Started clean at `04ef6c14`. **Keep the Python sweep.**
The typed loop saved 75.72% on deliberately contact-heavy inputs.
On a 300-fight Yehat batch it lost two of three pairs and took
0.15% longer at the paired median. The interval includes zero and
falls well short of the 5% guide for a new toolchain. Stop after
screening and keep the prototype under `work/ppo` for comparison.

## Why this loop

The [phase 15 worker profile](TRAINING_PERFORMANCE_MASKS.md) uses the
same geometry source (`959011cf61514ab4`). Across nine Mixed flights
and three trained-copy replays, `swept_overlap_positions` called the
exact sample predicate 11,142 times. The following totals come from
the 12 `p15-serial/job-*/worker.prof` files. Inclusive times overlap.

| Function | Calls | Self seconds | Including callees |
| --- | ---: | ---: | ---: |
| `swept_overlap_positions` | 3,649 | 0.01465 | 0.20483 |
| `swept_paths_can_overlap` | 3,649 | 0.00715 | 0.04788 |
| `sample_laser_mask_hit` | 224 | 0.00995 | 0.01464 |
| `segment_circle_intercept` | 0 | 0 | 0 |

Even eliminating the entire first row would save only 0.45% of
45.083 profiled seconds. Doubling its speed would save about 0.23%.
This estimate is specific to the profile mix and includes instrumentation
overhead. The 8.06% share for all exact geometry includes other work
such as rotation checks and geometry lookups.

The [private Cython loop](../work/ppo/_native/_sweeps.pyx) keeps the
existing swept-path rejection, step size, first sample at `1 / steps`
and endpoint at `steps / steps`. It reads dimensions and masks once
per accepted pair, wraps both positions separately at every sample
and skips distances outside either axis of the enclosing square.
A single missing mask uses the strict circular overlap test. Two masks
also allow the wider diagonal-radius test, then require Pygame pixel
overlap. The loop uses Python `math.hypot` and ties-to-even rounding
on the full mask canvas. It keeps no state across calls or responses.
Both the geometry and response modules must bind the same function.
The experiment leaves solid sweeps, rotation checks, lasers, contact
estimation and response order in Python.

## Direct comparison

The [fixed runner](../work/ppo/performance_sweeps.py) compares the
original geometry directly with the candidate in separate processes.
It records both first-contact positions, contact point and normal
for each case, including misses. Both paths matched all 1,868 hits
and 2,260 misses, with output digest `9fbd04d806d42cf3` and frozen
input file `11d1c74663b90a46`.

- 32 fixed cases cover tunneling, tangency and both adjacent floats,
  equal motion, stationary bodies, corner crossings and half-arena
  ties with missing, full, padded and empty masks.
- 4,096 seeded cases vary both velocities, dimensions, odd padding,
  mobility and target history, including sweeps near seams.
- The source tests also compare 160 cases with the unpruned Python
  sample predicate. They check unchanged positions, an invalidated
  mask, a half-pixel tie and equal-distance laser blockers in both
  orders. The existing geometry and Slylandro suites cover rotation
  blocking and shape changes.

Each process ran one untimed warmup and five timed passes over the
same inputs, opening a fresh geometry cache for each pass. Impact
calculation and diagnostics ran separately. Mean times per pass (ms)
were 138.901/33.725, 137.352/33.412 and 136.606/33.052 (Python/typed).
Median time saved was **75.72%** (95% interval 75.67–75.80%).
Peak working sets were 62.7 and 62.5 MiB. This synthetic mix includes
many more long sweeps and close contacts than ordinary fights.

## Fight results

The clean Quick control took 8.238 and 8.198 s. Each paired screen
then used fresh processes in AB/BA/AB order, warming every worker
once. Timers span dispatch through the final ordered result. All
pairs are included. Intervals use 10,000 whole-pair bootstrap draws
with seed 131700. With only three pairs these span the observed
range and confidence is low.

| Panel | Python/typed seconds in pair order | Median paired saving | 95% interval | Throughput gain |
| --- | --- | ---: | --- | ---: |
| Quick | 8.293/8.280, 8.231/8.302, 8.266/8.166 | +0.16% | −0.86 to +1.21% | +0.16% |
| Mixed Yehat | 40.181/39.556, 40.225/40.421, 39.890/39.949 | −0.15% | −0.49 to +1.56% | −0.15% |

| Panel | Median s | Frames/s | Decisions and samples/s | Fights/s | Startup with warmup s | Worker finish spread s | Peak parent / largest worker MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Quick Python | 8.266 | 929 | 868 | 3.87 | 0.799 | 0 | 642.1 / 133.1 |
| Quick typed | 8.280 | 928 | 867 | 3.86 | 0.807 | 0 | 641.5 / 133.7 |
| Mixed Python | 40.181 | 8,960 | 8,679 | 7.47 | 5.398 | 1.706 | 1,098.2 / 451.9 |
| Mixed typed | 39.949 | 9,012 | 8,729 | 7.51 | 5.256 | 1.659 | 1,098.3 / 455.4 |

Rates use each arm's median elapsed time. The median of paired ratios
can have a different sign from the ratio of separate medians.

- Quick used one worker for 32 fights, 7,680 frames and 7,175
  trainee decisions. Median Yehat times were 3.369 → 3.345 s and
  Orz times 4.884 → 4.906 s. The ordered digest including traces
  was `b1264d8b88f61009`. Each process also replayed the three
  trained-copy flights after timing.
- Mixed used 24 workers for 300 Yehat fights against all 25 ships
  and seeds 131700–131702, with 360,000 frames and 348,727 samples.
  The ordered batch digest was `12ceb702d1719304` every time.
  All 150 timed workers across both panels loaded the expected
  modules and reported single-threaded BLAS settings.
- All 236 verification records matched across implementations,
  including the pause and retry. Each 47-case pass had digest
  `ee83a3643d4ae2e8` with fresh, warm and reversed work, hash seeds
  17 and 83, and one versus four workers.

## Conditions and verification

Windows x64, Core i9-12900K, 16 physical cores, 24 logical and 64 GiB
of RAM. CPython 3.15.3, NumPy 2.5.5, pygame-ce 2.5.8 and Torch
2.15.0+cu132 in the parent. CPU fights with compact assets, one BLAS
thread per worker, below-normal priority and high QoS requested.
64 headings, 24 ticks/s, five asteroids, harm 4, 682 inputs (schema 15)
and 24 actions (schema 1). Float64 simulation, float32 policy and
float16 recordings. Seed base 131700, frozen inputs `0f7d29c6744181db`
and trained export `313448c722ddeeba`. Python game key
`549571831a086b11`, private key `6cf7b64a10fc4fc8`.

The standalone build took 2.420 s with Cython 3.3.2 and MSVC 14.29
x64, `/O2 /GL /DNDEBUG /MD /fp:strict`. Binary size 58,368 bytes,
SHA-256 prefix `d10481a915fa1ad9`. Kernel source `f8d1ae92aea12295`,
fixed runner `3fcb9442047932d9`. Private manifests preserve source
snapshots and file hashes. The builder and fixed comparison used
diff `ee079f79a078f54f` before staging new files and adding tests.
The paired runs used `a7c31aaadd5c845b`.

| Private run | Manifest SHA-256 prefix |
| --- | --- |
| `p16-python-quick` | `d26b4822820e11a3` |
| `p16-sweeps` | `07b4e591f36854c8` |
| `p16-fixed` | `483878ccd92c42b6` |
| `p16-quick` | `d2a2a7155d7b4be0` |
| `p16-mixed` | `3f1ccaa9f202207d` |
| `p16-verify-sweeps` | `a91a18579e9ba8d2` |
| `p16-verify-python` | `689ff3aff88bc2e9` |

Targeted tests passed on both pinned installations (439 each) and
with the private sweep (440). The existing private mask, slot and
wrapped-geometry builds passed 22, 23 and 23 binding and comparison
tests respectively. No skips. All 217 files under the pilot and game data
roots kept their names, sizes and modification times.
No changes to production code, dependencies, game identity or PPO
version 4. No application builds, packaging, learner timing or fleet
runs. Rollback only requires leaving the private build unused.

## Reproduction

Run in a fresh PowerShell session at the repository root. Use new IDs
under `work/measurements/ppo/performance`. The [phase 15
report](TRAINING_PERFORMANCE_MASKS.md#reproduction-and-sources)
describes the frozen fixtures, private trained export and test launcher.

```powershell
$base = 'work\measurements\ppo\performance'
$py = '.\.venv\Scripts\python.exe'
$f = "$base\e0-quick\fixtures"
$profileRun = "$base\p15-serial"
& $py -B -m work.ppo.training_performance --panel quick --backend python --workers 1 --repeats 2 --run-id p16-python-quick --fixtures $f
& $py -B -m work.ppo.performance_native --kernel sweeps --run-id p16-sweeps
$build = "$base\p16-sweeps"
& $py -B -m work.ppo.performance_sweeps --run-id p16-fixed --build $build
if ($LASTEXITCODE) {throw "Fixed comparison failed"}
& $py -B -m work.ppo.performance_compare --run-id p16-quick --sweeps $build --fixtures $f --panel quick --workers 1 --profile $profileRun
if ($LASTEXITCODE) {throw "Quick failed"}
& $py -B -m work.ppo.performance_compare --run-id p16-mixed --sweeps $build --fixtures $f --panel mixed --workers 24
if ($LASTEXITCODE) {throw "Mixed failed"}
& $py -B -m work.ppo.training_performance --verify --backend native --sweeps $build --panel quick --workers 4 --run-id p16-verify-sweeps --fixtures $f
if ($LASTEXITCODE) {throw "Private verification failed"}
& $py -B -m work.ppo.training_performance --verify --backend python --panel quick --workers 4 --run-id p16-verify-python --fixtures $f
if ($LASTEXITCODE) {throw "Python verification failed"}
```

Use the phase 15 targeted test commands, adding `test_slylandro`
to `$targeted`. Change the private test selection to
`native.OUTPUT / "p16-sweeps", native.SWEEPS` and use fresh test
directories. Run the three binding modules listed there separately
for `p15-wide`, `p12-occupied` and `p11-geometry`.
