# Phase 12 — Observation slots

2026-12-14 · Started clean at `2d728bf7`. The phase 9 Python encoder
remains the control. Used the [main installation](TRAINING_PERFORMANCE_SETUP.md)
on Windows x64, i9-12900K, Python 3.15.3, NumPy 2.5.5, pygame-ce 2.5.8
and Torch 2.15.0+cu132 in the parent. Fights used CPU, compact assets
and one BLAS thread per worker. The original `fixture-v1` pilot and
opponent plan digest starts `0f7d29c6744181db`. Kept 64 headings,
24 ticks/s, five asteroids, 682 inputs (schema 15), 24 actions (schema 1),
harm 4 and the 20% fast start setting.

## Private experiment

The [phase 9 profile](TRAINING_PERFORMANCE_PYTHON.md#before-and-after-profile)
put 1.419 of 44.501 exclusive seconds in the slot writer, nearest selection,
ordering key and slot encoder. Doubling just those functions' speed
would save about 1.6% overall. Wrapped deltas and dot products offer
additional savings. Most observation work, including building the frame
context, lies outside this loop.

- [The Cython writer](../work/ppo/_native/_slots.pyx) receives the
  already filtered context. It calls the Python classification, readiness,
  unit, omitted-attack and shared object helpers. The typed nearest pass
  uses phase 10's inline axis correction and the existing stable sort
  key, reusing the displacements. The projection loop takes each occupied
  offset, displacement, velocity and five shared fields once. It writes
  a fresh, zeroed, contiguous block of 38 × 13 float64 values. Kept
  Python distance rounding and the two angle reductions.
- The first version converted all 494 numbers back to Python. On three
  pairs (`p12-fixed2`), combined median time rose 4.1%. At the first
  sampled encode of the first job it retained 465 blocks against 47.
  The second version exports only occupied rows into the caller's
  cleared list. It reuses the five shared fields and allocates no
  persistent buffer. All subsequent fight comparisons use this version.
- [The builder](../work/ppo/performance_native.py) takes one kernel per
  invocation. Its `slots-v1` key adds the observation, contract and
  toroidal source hashes to the phase 11 toolchain inputs. The private
  importer registers the binary with the game identity before its first
  use. The ordinary game never imports the prototype. The earlier
  `p11-geometry` manifest still validates as geometry.
- Used Cython 3.3.2, MSVC 14.29.30133, Windows SDK 10.0.19041.0,
  `/O2 /GL /MD /fp:strict` and `/LTCG`. Discovery took 1.155 s and
  clean compilation 2.953 s. Build key `59042154795ca38b`, 186,368-byte
  binary `1d2f509c4d2fce2b`. Game fingerprints start `549571831a086b11`
  for Python and `3f92f1ac0b12d85d` for the slot experiment.

## Observation cost

[The trace runner](../work/ppo/performance_slots.py) flew the first
three Quick Yehat jobs (Coded, Original and neural) on one worker per
arm. Profiling, allocation sampling, timing and capture each used a
separate flight. All trajectories matched the uninstrumented control. The first
runner attempt stopped before flying because unpickling a job imported
the encoder too early. Now the spawned process selects the implementation
before reconstructing jobs from the frozen plan.

| Control function | Calls | Exclusive ms across three flights |
| --- | ---: | ---: |
| `build_observation_context` | 723 | 46.48 |
| `_context_for_viewer` | 1,408 | 5.15 |
| `_ship_block` | 2,794 | 7.93 |
| `_write_object_slots` | 1,408 | 28.28 |
| `_nearest_objects` | 6,241 | 6.66 |
| `_encode_object_slot` | 15,355 | 31.22 |

Compiled calls lack separate Python profiler entries. In a separate
instrumented flight pass, the writer including its callees averaged
41.77 → 37.76 µs per observation, and the enclosing `encode_observation`
averaged 80.30 → 77.92 µs. This includes the filter and ship blocks
but excludes context construction and the caller's history update.
The writer is part of the enclosing time. Both measurements used
one pass.

The five sampled Python and native encodes retained a median 47 → 48
live blocks, 6,728 → 6,752 bytes, with peak traced bytes 7,760 → 12,088.
The extra temporary array holds 3,952 bytes. Three context samples
retained 19 blocks and peaked at 3,192 bytes in both modes. These
tracemalloc snapshots count live blocks at return. The sampler wraps
the normal encoder binding. Original has its own zero-delay binding,
included in the separate timers and raw trace.

### Fixed inputs

The complete captures matched byte for byte, digest `fa26113d3e7ea253`.
They contain 688 observations from player one and 720 from player two,
15,355 occupied slots (6–16 per observation) and 38,149 empty slots.
Each replay checked all 682 values including signed zero against the
original list after any visible progress update. The float64 raw digest
was `bc111b5a5a1fa5fb`. Applying the same frozen Yehat pilot's
`PilotWeights.standardize` to every list gave float32 digest
`996c80faa22c3918`. Maximum, P99, RMS and signed bias were zero at
both boundaries, before float16 recording.

Each process warmed up before six passes of the trace. Reconstructed
the numeric fields of the visible groups, preserving order and limits.
The timed path includes allocating a zeroed list and restoring its
non-slot fields, sorting, packing where needed, encoding, conversion
and standardization. The fixed replay holds classification, own
fields and non-slot values constant. Real flights include their costs.

| Operation | Python µs/obs | Cython µs/obs | Median paired B/A and 95% interval |
| --- | ---: | ---: | --- |
| Ranking | 3.24 | 2.21 | 0.653 (0.652–0.705) |
| List through slot encoding | 16.00 | 13.60 | 0.831 (0.828–0.855) |
| List to standardized float32 | 16.19 | 16.30 | 1.010 (1.005–1.010) |
| Combined | 32.91 | 29.90 | 0.909 (0.895–0.921) |

Paired combined times in µs were 33.031/29.575, 32.902/29.897 and
32.913/30.299. Separate native medians were 0.825 µs to pack, 4.726
to clear and project, and 1.720 to export occupied rows. Converting
the entire block took 3.622 µs. Repeating the combined calculation
with that full conversion on the final binary took 33.45 µs.
Peak fixed-replay process memory was 107.1 → 111.5 MiB, including
the additional inputs retained for component timers.

## Fight timing and decision

The initial Python Quick repeats took 8.094 and 8.136 s after startup
and warmup of 0.773 and 0.753 s. Each paired screen used AB/BA/AB
in fresh processes. Timed dispatch through ordered return with one
untimed warmup per worker. Intervals use 10,000 resamples of whole
pairs with seed 131700. With three pairs the intervals span the
observed range and confidence is low. Kept all runs.

| Panel | Python/slots seconds | Median time saved | 95% interval | Throughput gain |
| --- | --- | ---: | --- | ---: |
| Quick, one worker | 8.038/8.012, 8.134/7.972, 8.147/7.939 | 1.98% | 0.32–2.56% | 2.02% |
| Mixed Yehat, 24 workers | 40.678/39.794, 39.868/40.369, 39.530/39.884 | −0.89% | −1.26 to +2.17% | −0.89% |

| Median Python → slots | Seconds | Frames/s | Trainee decisions and samples/s | Fights/s | Startup with warmup (s) | Finish spread (s) | Peak parent / largest worker (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Quick | 8.134 → 7.972 | 944 → 963 | 882 → 900 | 3.93 → 4.01 | 0.784 → 0.772 | 0 → 0 | 641.1 / 133.3 → 641.5 / 133.6 |
| Mixed | 39.868 → 39.884 | 9,030 → 9,026 | 8,747 → 8,744 | 7.52 → 7.52 | 5.311 → 5.161 | 1.829 → 1.707 | 1,098.9 / 452.1 → 1,098.7 / 456.0 |

Rates use each arm's median total. The paired ratios use individual
times. Quick ship medians were 3.309 → 3.265 s for Yehat and
4.805 → 4.708 s for Orz. Memory columns report maxima.

- Every Quick run reproduced 32 fights, 7,680 frames and 7,175 samples
  at seed 131700, digest `b1264d8b88f61009` including raw traces.
  The three extra trained-copy flights after each timer matched phase 7.
- Each Mixed run reproduced all 300 ordered input and trajectory hashes,
  360,000 frames and 348,727 samples across seeds 131700–131702,
  batch digest `12ceb702d1719304`. All 150 timed workers across the
  two panels loaded their parents' chosen modules and thread settings.
- Both arms matched all 236 untimed verification records, including
  the interrupted fight's retry. The 47-case digest `ee83a3643d4ae2e8`
  held on four workers fresh, warm, reversed, with a changed hash seed
  and on one worker with a pause. These cases cover raw decisions,
  progress, deployment and copying as well as the learner arrays.

**Decision — keep Python.** The new writer saved 9.13% on the fixed
slot calculation with standardization. Quick saved 0.161 s at the
paired median. In the real 24-worker batch the candidate lost two
pairs and took 0.354 s longer at the paired median. Even the best
pair fell short of the 5% guide for a toolchain and stayed within the
[phase 7 control variation](TRAINING_PERFORMANCE_REFERENCE.md#repeatability-and-timing-noise).
The screen offers no evidence for adopting the extra dependency.
Stopped before confirmation or learner timing. These CPU flight
measurements cannot establish a fleet training gain.

## Reproduction

Use fresh IDs under `work/measurements/ppo/performance` and run from
the repository root in a new PowerShell session. The measurement
commands set private temporary and game data paths before imports
in both parent and workers. The fixed trace uses the original fixture
files. The Quick comparison also needs the [phase 7 trained copy](TRAINING_PERFORMANCE_REFERENCE.md).
The fixed runner measures both export methods on the final build.

```powershell
$base = 'work\measurements\ppo\performance'
$f = "$base\e0-quick\fixtures"
$py = ".\.venv\Scripts\python.exe"
$build = "$base\p12-occupied"
& $py -B -m work.ppo.training_performance --panel quick --backend python --workers 1 --repeats 2 --run-id p12-python-quick --fixtures $f
& $py -B -m work.ppo.performance_native --kernel slots --run-id p12-occupied
& $py -B -m work.ppo.performance_slots --run-id p12-fixed3 --build $build --fixtures $f
& $py -B -m work.ppo.performance_compare --run-id p12-quick --slots $build --fixtures $f --panel quick --workers 1 --profile "$base\p7-serial"
& $py -B -m work.ppo.performance_compare --run-id p12-mixed --slots $build --fixtures $f --panel mixed --workers 24
& $py -B -m work.ppo.training_performance --verify --backend native --slots $build --panel quick --workers 4 --run-id p12-verify --fixtures $f
if ($LASTEXITCODE) {throw "Slot replay failed"}
& $py -B -m work.ppo.training_performance --verify --backend python --panel quick --workers 4 --run-id p12-verify-python --fixtures $f
if ($LASTEXITCODE) {throw "Python replay failed"}
```

### Targeted source tests

The two source installations each passed 734 tests. The private slot
build passed 736, including dense and sparse projection comparisons
and invalid buffer checks. Tests cover both viewers, full ordering
and ties, duplicate references, omitted attacks, delayed and hidden
objects, cloak, progress, readiness, planet inputs, replacement,
rebirth and the lifetime of saved observations.

The normal tests require no extension. To repeat the private tests,
select the previously built extension before importing the same list
of tests. Run these lines in the same session as the commands above.

```powershell
$targeted = 'test_training_performance_slots test_training_performance_geometry test_training_performance_cython test_training_performance_reference test_training_performance test_training_observation test_perception_delay test_warp_visibility test_visible_progress test_training_gameplay test_original test_baseline_arena test_baseline_shields test_baseline_specials test_baseline_strategy test_baseline_units test_pilot_network test_battle_ai test_battle_entry test_deployment test_deployment_pilot test_fighter_interception test_coded_pilots test_ppo_training test_ppo_league'.Split(' ')
$env:PYTHONPATH = (Resolve-Path -LiteralPath tests).Path
@'
import os, tempfile, unittest
from work.ppo import performance_native as native
run = native.new_run("p12-tests-occupied")
os.environ.update(native.environment(run))
tempfile.tempdir = str(run)
native.select(run, "native", native.OUTPUT / "p12-occupied", native.SLOTS)
unittest.main(module=None)
'@ | & $py -B - @targeted
if ($LASTEXITCODE) {throw "Private slots failed"}
$env:SDL_VIDEODRIVER = $env:SDL_AUDIODRIVER = 'dummy'
$env:PYGAME_HIDE_SUPPORT_PROMPT = '1'
foreach ($tag in '.venv','.venv-cpuai') {
    $env:TEMP = $env:TMP = $env:TMPDIR = (New-Item -ItemType Directory -Path "$base\p12-tests-$([Guid]::NewGuid().ToString('N'))").FullName
    $env:STARAI_DATA_DIR = (New-Item -ItemType Directory -Path "$env:TEMP\data").FullName
    & ".\$tag\Scripts\python.exe" -B -m unittest @targeted
    if ($LASTEXITCODE) {throw "Tests failed on $tag"}
}
```

The phase 11 geometry build also passed its binding and comparison
tests after the builder change. Repeat separately using the original
private build or rebuild it with the default kernel.

```powershell
$targeted = 'test_training_performance_geometry','test_training_performance_cython'
@'
import os, tempfile, unittest
from work.ppo import performance_native as native
run = native.new_run("p12-tests-geometry")
os.environ.update(native.environment(run))
tempfile.tempdir = str(run)
native.select(run, "native", native.OUTPUT / "p11-geometry", native.GEOMETRY)
unittest.main(module=None)
'@ | & $py -B - @targeted
if ($LASTEXITCODE) {throw "Private geometry failed"}
```

### Private evidence

Every run kept the source revision, working diff and hashes of the
runner sources, including the new files before they were staged.
The initial build and trace used the full export. The final Quick
and Mixed comparisons used identical runner files and checked the
game identity per arm. Prefixes above refer to SHA-256.

| Run | Manifest SHA-256 |
| --- | --- |
| `p12-python-quick` | `5b3441386048725ac0680b54294b621f43900770d0a256c01744ed029cd69417` |
| `p12-slots` | `fcbf03dec0d7aeb264d6b72bd2faa9a6289c9bc2531924977932ce4ccefefeb2` |
| `p12-fixed2` | `255570505c9151509614af021b47b639b1e0b03437f40061f7a1a2e80f3d1cf3` |
| `p12-occupied` | `6145ffe0148bff2bd9de8193404720eeafc7418e54e98bc9afbb556f8f97046a` |
| `p12-fixed3` | `68ee19f46d6625edbe9f8b563f8265706d241a5b2fdc851bfcf3a042fd5f5244` |
| `p12-quick` | `e31d3dd1f43405942422d7e66a5cd3efd7f75b37a6276f7a2f32df4707e83bd7` |
| `p12-mixed` | `97e920a890ee910e89c6c1070e495eb36b6cae03e70432055ce87e30b7384ae2` |
| `p12-verify` | `996b59cc7f09589ad7aa358d72ec9b0a37d89eb53e77cc87322df949cf58920c` |
| `p12-verify-python` | `4692f0ab9a343e43f5923d99dd17b5c3e04d713dc15292fa4146bbb05037102a` |
