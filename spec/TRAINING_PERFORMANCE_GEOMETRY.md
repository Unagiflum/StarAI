# Phase 10 — Native wrapped geometry

2026-12-14 · Started clean at `e6724111`, the phase 9 Python control.
Used the [main installation](TRAINING_PERFORMANCE_SETUP.md) on Windows
x64, CPU fights, compact assets and single-threaded worker libraries.
Game and assets SHA-256 starts with `d8b3a7d842b38c1b`. The unchanged
`fixture-v1` inputs start with `0f7d29c6744181db`. The control has 64
headings, 24 ticks/s, five asteroids, 682 inputs (schema 15), 24 actions
(schema 1), harm 4, float32 policy weights and float16 training samples.

The [phase 9 profile](TRAINING_PERFORMANCE_PYTHON.md#before-and-after-profile)
measured 1,959,879 delta calls and 28,112 distance calls. All of
`src/toroidal.py` accounted for 1.89% of exclusive time. Even doubling
the speed of the entire file would save about 0.95% of that serial
workload. The profile excludes any savings in the caller.

## Private build and interface

Only the runner binds `wrapped_delta` and `wrapped_distance` to the
extension in fresh interpreters, before consumers import either name.
The rest of [toroidal.py](../src/toroidal.py), including midpoint
modulo, camera movement and view bounds, runs as written. Normal
imports always use Python.

- [performance_native.py](../work/ppo/performance_native.py) stages
  [the wrapper](../work/ppo/_native/_geometry.pyx) and
  [the shared include](../work/ppo/_native/wrapped.pxi) in a new
  ignored run directory. The subdirectory key hashes both sources,
  the compile recipe, Python version, ABI, architecture, tool versions,
  compiler and linker paths and digests, includes and flags. The existing
  ignore rule covers the C, annotated HTML, objects and binary.
- A later Cython loop can use `include "wrapped.pxi"` and call
  `axis(start, end, size)` twice, then `distance(dx, dy)` if needed.
  The generated C uses inline doubles. The axis operation keeps both
  exact half-size ties and makes at most one correction. The distance
  helper calls Python's `math.hypot` with the GIL to preserve rounding.
  Neither helper constructs a Python list. The scalar delta wrapper
  creates a fresh two-element list.
- The batch accepts contiguous float64 rows of four coordinates in
  start/end order. It checks the buffer and width, positive finite size
  and finite displacements, retains bounds checks and allocates its
  own output. This experiment is for ordinary arena coordinates.
  It does not qualify conversions from arbitrary Python numeric types.
- Built with Cython 3.3.2, MSVC 14.29.30133, Windows SDK 10.0.19041.0,
  `/O2 /GL /MD /fp:strict` and `/LTCG`. Discovery took 1.159 s.
  Fresh build commands took 2.589 s clean, 0.470 s unchanged and
  2.491 s after adding a comment to the staged include in a new key.
  The unchanged run kept the binary timestamp and SHA-256. Used the
  150,016-byte clean binary `dc2dfed1aad24d8b` for all reported timings.
  The command builds one extension per run. The unchanged timing uses
  that same run's build directory.

The initial compiler probe used a class name missing in this setuptools
version. The working command uses its compiler factory. An early
`.pxd` prototype compiled but raised `NameError` for `math` in the first
distance trace. Switching to an include binds the import in the caller.
The following measurements use a fresh build and fresh traces.

## Fixed inputs

[performance_geometry.py](../work/ppo/performance_geometry.py) captured
the first three Quick Yehat flights against Coded, Original and neural
opponents at seed 131700. All three jobs matched the untraced control.
Saved the viewer position, target positions, ordering fields and slot
limit at each call to `_nearest_objects`. The trace `dae5feb23f3b82d6`
contains 15,467 pairs in 6,241 groups of 1–10 targets. Of those groups,
3,429 had a single target.

Ran each arm in its own process with an untimed warmup, reversing
the order in the middle of three blocks. Each measurement replayed
the trace 50 times. The flat delta and distance rows compute each
operation on all 773,350 pairs. The caller row uses the actual groups,
including stable sorting and truncation. The Python and wrapper arms
use the real caller. The batch arm packs one array per group and
restores object and delta pairs before the same sort. All arms matched
the float64 bytes for deltas (`65c97ecda2d7b13a`) and distances
(`f826206039cef568`) and the ordered selected indices and deltas
(`ae27ff07ad58a5b4`). All four error statistics were zero.

| Operation | Python ms | Wrapper ms | Batch including copies ms | Wrapper / Python | Batch / Python |
| --- | ---: | ---: | ---: | --- | --- |
| Delta | 141.06 | 102.11 | 215.39 | 0.716 (0.655–0.732) | 1.506 (1.408–1.544) |
| Distance | 174.19 | 111.20 | 221.57 | 0.638 (0.614–0.639) | 1.250 (1.224–1.302) |
| Nearest objects | 357.90 | 334.91 | 850.31 | 0.908 (0.870–0.953) | 2.334 (2.211–2.411) |

Times are medians. Ratios are paired medians with 95% intervals.
For all three-pair screens here, the interval spans the observed range
(10,000 resamples of whole pairs with seed 131700). Confidence is low.
Peak process memory was 64.7, 64.8 and 69.2 MiB respectively.

The flat packed loop took 10.55 ms for deltas and 69.10 ms for
distances, including output allocation. Packing alone took 153.45 ms.
Converting results to Python lists took 48.03 and 6.07 ms respectively.
These are separate timings. The table measures the complete calls
directly. Dropped the packed caller before flight timing. A larger
loop in phase 12 could reuse the arithmetic without crossing the
Python boundary separately for every group.

### Rounding check

Required exact results before using a distance to make any decision.
The diagnostic C library `hypot` took 12.26 ms on packed inputs but
changed 2,511 of 15,467 float64 distances. Maximum and P99 absolute
error were 9.095 × 10⁻¹³ arena pixels, RMS 1.856 × 10⁻¹³ and signed
bias +9.891 × 10⁻¹⁶. The first difference was pair 14 (zero-based),
with delta (−403.0534349085601, 1147.4559839961626) and Python
distance 1216.1855559906105. Even one rounding step can flip a
comparison at equality. Kept the C library variant out of all fights.
The regression suite includes a separate example from a seeded
100,000-pair preliminary probe.

## Fight replays and decision

The initial Quick control repeated in 8.219 and 8.172 s. Then
[performance_compare.py](../work/ppo/performance_compare.py) alternated
Python/wrapper, wrapper/Python and Python/wrapper in fresh processes
with warmup. Measured dispatch through ordered return. All 150 timed
fight workers matched their parents' import paths and hashes.

| Panel | Paired seconds Python/wrapper | Median time saved | 95% interval | Median throughput gain |
| --- | --- | ---: | --- | ---: |
| Quick, 1 worker | 8.011/7.861, 8.086/7.907, 7.958/7.912 | 1.88% | 0.57–2.21% | 1.92% |
| Mixed Yehat, 24 workers | 40.651/40.360, 41.229/40.499, 40.586/39.862 | 1.77% | 0.72–1.78% | 1.80% |

| Panel | Median seconds Python → wrapper | Frames/s | Decisions and samples/s | Fights/s | Cold with warmup (s) | Finish spread (s) | Peak parent / largest worker (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Quick | 8.011 → 7.907 | 959 → 971 | 896 → 907 | 3.99 → 4.05 | 0.593 → 0.602 | 0 → 0 | 644.8 / 130.8 → 644.6 / 130.2 |
| Mixed | 40.651 → 40.360 | 8,856 → 8,920 | 8,578 → 8,641 | 7.38 → 7.43 | 4.849 → 5.049 | 1.956 → 1.817 | 1,100.3 / 455.6 → 1,099.8 / 448.9 |

Rates use each arm's median total. Paired percentages use each pair's
ratio. The Quick ship medians were 3.275 → 3.199 s for Yehat and
4.752 → 4.708 s for Orz. Each Quick panel repeated 32 fights, 7,680
frames and 7,175 samples, digest `b1264d8b88f61009` including raw
traces. The three additional trained-copy replays in each arm matched
the phase 7 reference. Each Mixed batch repeated 300 fights, 360,000
frames and 348,727 samples, ordered batch digest `12ceb702d1719304`.
Checked individual input and trajectory hashes across arms too.

The untimed verification now passes the selected imports to all pools,
including mismatch diagnostics. With the extension, fresh, warm,
reversed and second-hash-seed runs on four workers and a single-worker
pause/retry matched the Python 47-case digest `ee83a3643d4ae2e8`.
The parent and all nine verification workers recorded the clean binary.
Compared the stored records to a fresh Python verification after the
runner change. All 236 matched, including the retried fight.

**Decision — retain phase 9 Python.** The wrapper won all six pairs
but saved only 0.724 s per Mixed batch at the paired median. Even the
best pair fell short of the 5% guide for adding a toolchain. The
[phase 7 A/A range](TRAINING_PERFORMANCE_REFERENCE.md) is larger
than the measured gain. End this screen without a confirmation run
or production switch. These measurements cover CPU fight dispatch
only. They do not establish a complete training speedup.

## Reproduction

Run in a fresh PowerShell session at the repository root with new
run IDs. Use the [phase 4 environments](TRAINING_PERFORMANCE_SETUP.md),
the E0 fixtures and the [phase 7](TRAINING_PERFORMANCE_REFERENCE.md)
serial run for trained-copy replays. The runner sets temporary and
game data paths under each run before importing the game. It uses the
real source assets. No build command runs during tests.

```powershell
$base = 'work\measurements\ppo\performance'
$f = "$base\e0-quick\fixtures"
$build = "$base\p10-geometry"
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel quick --workers 1 --repeats 2 --run-id p10-python-quick --fixtures $f
.\.venv\Scripts\python.exe -B -m work.ppo.performance_native --run-id p10-geometry --measure-rebuilds
.\.venv\Scripts\python.exe -B -m work.ppo.performance_geometry --run-id p10-fixed --build $build --fixtures $f
.\.venv\Scripts\python.exe -B -m work.ppo.performance_compare --run-id p10-quick --geometry $build --fixtures $f --panel quick --workers 1 --profile "$base\p7-serial"
.\.venv\Scripts\python.exe -B -m work.ppo.performance_compare --run-id p10-mixed --geometry $build --fixtures $f --panel mixed --workers 24
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --verify --geometry $build --panel quick --workers 4 --run-id p10-verify --fixtures $f
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --verify --backend python --panel quick --workers 4 --run-id p10-verify-python --fixtures $f
```

### Targeted tests

```powershell
$gameTests = @(
    'test_training_performance_geometry','test_training_observation','test_perception_delay',
    'test_visible_progress','test_training_gameplay','test_original','test_baseline_arena',
    'test_deployment','test_deployment_pilot','test_pilot_network','test_world',
    'test_mechanics_characterization','test_collision_pipeline','test_collision_geometry',
    'test_collision_spatial_index','test_collision_spatial_pipeline','test_collision_contract',
    'test_collision_dispatch','test_collision_responses','test_collision_sounds',
    'test_collision_physics','test_asteroid_spawning','test_battle_ai','test_battle_entry',
    'test_warp_visibility','test_ppo_training','test_ppo_league','test_ship_placement',
    'test_launch_geometry','test_laser_drawing'
)
$env:PYTHONPATH = (Resolve-Path -LiteralPath tests).Path
@'
import os, tempfile, unittest
from work.ppo import performance_native as native
run = native.new_run("p10-tests-native")
os.environ.update(native.environment(run))
tempfile.tempdir = str(run)
native.imports(native.OUTPUT / "p10-geometry", True)(run)
unittest.main(module=None)
'@ | .\.venv\Scripts\python.exe -B - @gameTests
if ($LASTEXITCODE) {throw "Private geometry tests failed"}
$env:SDL_VIDEODRIVER = $env:SDL_AUDIODRIVER = 'dummy'
$env:PYGAME_HIDE_SUPPORT_PROMPT = '1'
foreach ($tag in '.venv','.venv-cpuai') {
    $env:TEMP = $env:TMP = $env:TMPDIR = (New-Item -ItemType Directory -Path ("work/measurements/ppo/performance/p10-tests-" + [Guid]::NewGuid().ToString('N'))).FullName
    $env:STARAI_DATA_DIR = (New-Item -ItemType Directory -Path "$env:TEMP/data").FullName
    & ".\$tag\Scripts\python.exe" -B -m unittest test_training_performance_cython test_training_performance test_training_performance_reference @gameTests
    if ($LASTEXITCODE) {throw "Failed on $tag"}
}
```

### Private records

Each run keeps the runner sources, file hashes and working diff.
The manifest changed between the initial control, trace, timed panels
and verification as the tooling was added. Each paired fight comparison
required identical sources and inputs throughout. The module hashes
and import paths identify the selected implementation separately.

| Run | Manifest SHA-256 |
| --- | --- |
| `p10-python-quick` | `4c9abae5fe6e1075b17b5eb1ed43597052bc3f8098bf4bfe26c469c3214f963b` |
| `p10-geometry` | `bd5338cb45c13920155341368bc5b9ea882756cf59f3f116dce2462fddc82846` |
| `p10-fixed` | `e401bd23b0c67bcdbfddd0fbb113032fa570163de2e2eb9d297a4d928bc8cb74` |
| `p10-quick` | `0a398639587908e0926a7ad806fd7067bfd41c7d2fd772bf0cf6d0901537b3c8` |
| `p10-mixed` | `e7500b1fe74b98f8c33fe62c27d2394f181a4f98e8fc534eb50941b3254e74b6` |
| `p10-verify` | `d9f9e1c9b90838b0264f7c9c2419269b9b17e535f250571df4e45b709d8956f1` |
| `p10-verify-python` | `1eb95edc596944c95cab101a306de871139d44ab1f2a36e359c0c6bb32bbc159` |

## D20 reassessment of C distance

2026-12-14, starting at `34463528`. **Keep Python distance.** The
original packed-array comparison left open whether one ULP of error
was harmless in play. The [follow-up](TRAINING_PERFORMANCE_SPEC.md#phase-10-test-native-wrapped-geometry)
allowed two ULPs and required unchanged decisions. This private
kernel replaces only `wrapped_distance`, including its internal wrapped
subtraction. All other bindings remain Python. No production or save
change.

On the [phase 22 host](TRAINING_PERFORMANCE_LEARNER.md#where-the-time-went)
the strict rebuild took 2.668 s. The C variant took 2.621 s clean,
0.435 s unchanged and 2.201 s after an edit. Extension SHA-256
prefixes were `de75ea674d8fdb4a` and `46cb6bd41e15684f`. Replayed
`dae5feb23f3b82d6` with 6,241 groups, 50 passes and three fresh
four-arm blocks, reversing the middle block. The final scalar
distance median time ratio to Python was 0.2585 (95% paired
interval 0.2572–0.2695, seed 131700), about 3.87× faster. The
earlier 5.6× comparison assumed already packed arrays. Across the
12 phase 22 worker profiles, all 28,112 calls to `wrapped_distance`
accounted for only 0.033 of 35.671 s inclusive (0.09%).

The same 2,511 of 15,467 float64 distances changed in every block.
Maximum and P99 absolute error were 9.095e−13 pixel, RMS 1.856e−13,
mean signed error +9.891e−16 and maximum error one ULP. Python and
C distance hashes began `f826206039cef568` and `c0566de00ac62c12`.
Displacements and nearest selections matched.

Called the game predicates on 4,096 first-quadrant radius points
and the two adjacent representable x coordinates per point. Counts
describe stress inputs, **not frequencies in play**.

| Predicate | Cutoff in pixels | Newly allowed | Newly blocked |
| --- | ---: | ---: | ---: |
| Ship separation | ≥ 2,000 | 29 | 1,143 |
| Spawn clear of gravity | > 1,020 | 197 | 7 |
| Shofixti second action | ≤ 720 | 173 | 295 |

At (719.996174749983, 2.3469864490627006) relative to the ship,
Python returned 720.0000000000001 and C returned 720.0, allowing
the action. On the synthetic gravity inputs the C decisions agreed
with `PlayerObject.get_gravity`, while Python disagreed in 204
cases. Movement computes distance separately. This does not establish
a real spawn issue. The changed legal actions alone disqualify the
trial. Guarding each threshold is hard to justify given its time share.

### Unforced results

Using the frozen E0 jobs, all 32 Quick fights and the three trained
copy probes matched per arm. The four-worker verification reproduced
`937cf270fa76de4d` for all 47 jobs fresh, warm, reversed, with a
different hash seed and serially, matching phase 19. Game identities
were `158103aebe401671` and `20230cf2f13c9624`.

| Quick, one worker | Cold Python / C s | Yehat s | Orz s | Total s |
| --- | ---: | ---: | ---: | ---: |
| AB | 0.781 / 0.801 | 3.036 / 3.056 | 3.975 / 3.877 | 7.010 / 6.933 |
| BA | 0.769 / 0.768 | 2.982 / 3.040 | 3.898 / 4.013 | 6.880 / 7.054 |
| AB | 0.793 / 0.777 | 3.083 / 3.033 | 4.016 / 3.953 | 7.099 / 6.986 |

Median time saved was 1.10% (95% interval −2.53% to +1.58%).
A diagnostic 24-worker Mixed pair matched all 300 Yehat fights,
360,000 ticks and 348,727 decisions and samples, digest
`12ceb702d1719304`. Python / C took 5.252 / 5.405 s cold and
39.616 / 39.742 s hot, 9,087 / 9,058 ticks/s, 8,803 / 8,775
samples/s and 7.57 / 7.55 fights/s. Worker tail was 1.635 / 1.788 s,
parent peak 1,098 MiB for both. No confirmation after the decision
failure.

### Reproduction

Use fresh run IDs on repeat. Manifests under the private performance
root for exact, hypot, boundaries, quick, mixed and verify begin
`51abf84bd64cf8f2`, `0dc94f0af78915d9`, `c6515f25f5d11796`,
`73adf0f4d94bfbbf`, `db473bd83a9c94cc` and `9dff524f9cd6503c`.
The final boundaries run adds the action and movement probes to
`p10r-fixed` (`879b1f39138e8ff7`).

```powershell
$b = 'work\measurements\ppo\performance'
$py = '.\.venv\Scripts\python.exe'
$cpu = '.\.venv-cpuai\Scripts\python.exe'
$f = "$b\e0-quick\fixtures"
$trial = "$b\p10r-hypot"
& $py -B -m work.ppo.performance_native --kernel geometry --run-id p10r-exact
& $py -B -m work.ppo.performance_native --kernel hypot --run-id p10r-hypot --measure-rebuilds
& $py -B -m work.ppo.performance_geometry --run-id p10r-boundaries --build "$b\p10r-exact" --hypot "$b\p10r-hypot" --fixtures $f
& $py -B -m work.ppo.performance_compare --run-id p10r-quick --hypot $trial --fixtures $f --panel quick --workers 1 --profile "$b\p19-serial"
if ($LASTEXITCODE) {throw "Quick comparison failed"}
& $py -B -m work.ppo.performance_compare --run-id p10r-mixed --hypot $trial --fixtures $f --panel mixed --workers 24 --pairs 1
if ($LASTEXITCODE) {throw "Mixed comparison failed"}
& $py -B -m work.ppo.training_performance --run-id p10r-verify --hypot $trial --fixtures $f --panel quick --workers 4 --verify
if ($LASTEXITCODE) {throw "Verify failed"}
```

The source tests passed 592 per Python installation and 594 with
the strict wrapper. With the private C trial 590 of 592 passed.
The existing exact-distance assertions at the range and signed
tie probes failed by one ULP. Kept both tests unchanged. The new
tests cover all three gameplay predicates and private binding.
File names, sizes and write times for 217 pilot and user files
were unchanged.

```powershell
$env:PYTHONPATH = (Resolve-Path -LiteralPath tests).Path
$cases = 'test_training_performance_hypot test_training_performance_geometry test_training_performance test_training_observation test_perception_delay test_visible_progress test_training_gameplay test_original test_baseline_arena test_deployment test_deployment_pilot test_pilot_network test_world test_mechanics_characterization test_collision_pipeline test_collision_geometry test_collision_spatial_index test_collision_spatial_pipeline test_collision_contract test_collision_dispatch test_collision_responses test_collision_sounds test_collision_physics test_asteroid_spawning test_battle_ai test_battle_entry test_warp_visibility test_ppo_training test_ppo_league test_ship_placement test_launch_geometry test_laser_drawing test_computer_control'.Split(' ')
foreach ($mode in 'python','cpu','geometry','hypot') {
    $exe = if ($mode -eq 'cpu') { $cpu } else { $py }
@'
import os, sys, tempfile, unittest, uuid
from work.ppo import performance_native as n
mode=sys.argv.pop(1)
run=n.new_run('p10r-tests-'+uuid.uuid4().hex)
print(mode,run.name,flush=True)
os.environ.update(n.environment(run))
tempfile.tempdir=str(run)
if mode in ('geometry','hypot'):
    directory = 'p10r-exact' if mode == 'geometry' else 'p10r-hypot'
    n.imports(n.OUTPUT/directory, True, n.KERNELS[mode])(run)
unittest.main(module=None)
'@ | & $exe -B - $mode @cases
    Write-Output "$mode exit $LASTEXITCODE"
}
```
