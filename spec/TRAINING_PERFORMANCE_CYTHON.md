# Phase 8 — Compiling unmodified Python modules

2026-12-14 · Started clean at `92864bba`. Used the
[phase 7 Python control](TRAINING_PERFORMANCE_REFERENCE.md) and its
Windows x64 main installation. All timing here measures CPU fights.
There was no learner or GPU work in the timers.

## Reproduction

Use fresh run IDs under `work/measurements/ppo/performance/`. Keep the
generated files there. The inputs are the [phase 2](TRAINING_PERFORMANCE_PROGRESS.md#reproduce-e0)
frozen fixtures and the phase 7 serial run containing the trained CUDA
copy. Run one command at a time from the repository root.

```powershell
$base = 'work\measurements\ppo\performance'
$f = "$base\e0-quick\fixtures"
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --panel quick --workers 1 --repeats 2 --run-id p8-python-quick --fixtures $f
.\.venv\Scripts\python.exe -B -m work.ppo.performance_cython --run-id p8-build
.\.venv\Scripts\python.exe -B -m work.ppo.performance_compare --run-id p8-quick --build "$base\p8-build" --fixtures $f --panel quick --workers 1 --profile "$base\p7-serial"
.\.venv\Scripts\python.exe -B -m work.ppo.performance_compare --run-id p8-mixed --build "$base\p8-build" --fixtures $f --panel mixed --workers 24
```

The standalone build copies the four files byte for byte to `stage/`,
assigns the original dotted module names, writes C and annotated HTML
to `generated/` and puts the binaries in `lib/`. Used CPython 3.15.3,
Cython 3.3.2, setuptools 84.2.1, MSVC 14.29.30133 and Windows SDK
10.0.19041.0. Used language level 3 and disabled
[`annotation_typing`](https://cython.readthedocs.io/en/stable/src/userguide/source_files_and_compilation.html#compiler-directives)
to avoid narrowing values based on hints. Release flags included
`/O2 /GL /MD` and `/LTCG`. No source edits or compatibility shims.

Each invocation starts a new build interpreter. Clean compilation and
linking took 5.998 s, unchanged 0.490 s, then 2.261 s to rebuild just
the touched copy of `toroidal.py`. Checked the changed binary timestamps
and the three compiler logs. The measurements include tool discovery
and exclude staging and hashing.

| Module | Bytes | Binary SHA-256 prefix | Operations still using Python in generated C |
| --- | ---: | --- | --- |
| observation | 380,416 | `4ee4cf8bd9cff3c7` | Context constructs objects through calls. Ship blocks still call numeric helpers. Slot ranking builds tuple keys and sorts lists. Encoding calls math functions, builds three tuples and returns a list. |
| collisions | 356,352 | `fbb12012dc9bbbeb` | Phase dispatch reads attributes and calls handlers. Mask tests use two object-level AND operations and check truth values. |
| world | 156,672 | `f92bede50985fb81` | Snapshot classification makes sets and accesses object attributes. The update loop still calls each object's update and spawn methods. |
| toroidal | 97,792 | `268ed956dd0b325f` | Four indexed reads, object subtraction, absolute values, conditional additions and a new two-element list per delta. |

These are static sites in generated code. A branch may skip some of them.
For example, `_encode_object_slot` has nine `__Pyx_PyObject_FastCall`
sites, `_dispatch_masked_pairs` has 15 `__Pyx_PyObject_GetAttrStr` sites
and `frame_snapshot` has 28. Compiling the surrounding control flow
leaves much of that work intact. The [serial profile](TRAINING_PERFORMANCE_REFERENCE.md#where-one-worker-spends-time)
also puts an upper bound of 1.74% on the exclusive wrapped geometry time
in those fights.

## Paired measurement

Each block uses one fresh Python control shared across five separate
comparisons. Order was Python, observation, collisions, world, toroidal,
all four, then the reverse in block two, then forward in block three.
Each arm gets its own process, worker pool, private copies of the pilots,
regenerated opponent plan, warmup and single timed pass. The parent and
every worker resolve all four modules by absolute filename and verify
their hashes before accepting work. The game still loads the real
checkout assets. The runner records the selected files separately from
the ordinary game fingerprint. No results go to production caches.

Timing covers dispatch to ordered return. Quick adds the two ship batch
times. Its raw observation traces and three additional 1,200-frame
trained-copy fights run outside the timer. Paired time saved uses
`1 − B/A` and throughput gain uses `A/B − 1`. The 95% intervals resample
10,000 sets of whole pairs with seed 131700. With three pairs the
intervals span the observed ranges. The five comparisons share controls,
so their results are correlated.

### Quick, one worker

Before compilation the handoff control repeated in 8.557 and 8.527 s.
All 18 paired runs also reproduced the phase 7 Quick digest
`b1264d8b88f61009`, 32 fights, 7,680 frames and 7,175 trainee decisions
and samples. The extra trained Yehat flights reproduced all three
phase 7 digests on every pass, `5ed362aecee7a1b6` against Coded,
`a70df0a7a16dcb01` against Original and `abd623ae603b87ed` against
neural. They supplied another 3,495 samples per pass.

| Compiled | Seconds in block order | Median Yehat / Orz | Time saved | 95% interval | Throughput gain | Frames / samples / fights per s |
| --- | --- | --- | ---: | --- | ---: | --- |
| None | 8.528 / 8.227 / 8.353 | 3.410 / 4.944 | — | — | — | 919 / 859 / 3.83 |
| observation | 8.322 / 8.200 / 8.140 | 3.353 / 4.848 | 2.41% | 0.32 to 2.56% | 2.47% | 937 / 875 / 3.90 |
| collisions | 8.422 / 8.415 / 8.360 | 3.385 / 4.983 | −0.07% | −2.29 to 1.24% | −0.07% | 913 / 853 / 3.80 |
| world | 8.400 / 8.341 / 8.297 | 3.360 / 4.967 | 0.68% | −1.39 to 1.49% | 0.68% | 921 / 860 / 3.84 |
| toroidal | 8.415 / 8.273 / 8.254 | 3.335 / 4.939 | 1.19% | −0.56 to 1.32% | 1.21% | 928 / 867 / 3.87 |
| All | 8.346 / 8.235 / 8.101 | 3.361 / 4.874 | 2.13% | −0.10 to 3.02% | 2.18% | 933 / 871 / 3.89 |

Rates use each variant's median total seconds. The individual ship
medians can come from different runs. Median pool startup including
warmup ranged from 0.600 to 0.622 s, maximum parent and worker peaks
were 645.3 and 131.1 MiB, and one worker has zero finish spread.

### Mixed Yehat, 24 workers

All 18 batches reproduced the ordered phase 7 digest `12ceb702d1719304`
over 300 fights, 360,000 frames and 348,727 trainee decisions and
samples each. Checked the per-job inputs and result digests independently.
Across Quick and Mixed, all 450 spawned fight workers matched their
parents' origins and hashes. All requested one thread for OpenMP, MKL
and OpenBLAS. The parent retained 16 Torch threads.

| Compiled | Seconds in block order | Time saved | 95% interval | Throughput gain | Frames / samples / fights per s |
| --- | --- | ---: | --- | ---: | --- |
| None | 40.788 / 41.141 / 43.279 | — | — | — | 8,750 / 8,476 / 7.29 |
| observation | 39.429 / 41.450 / 43.303 | −0.05% | −0.75 to 3.33% | −0.05% | 8,685 / 8,413 / 7.24 |
| collisions | 40.339 / 41.139 / 41.025 | 1.10% | 0.01 to 5.21% | 1.11% | 8,775 / 8,500 / 7.31 |
| world | 39.645 / 40.811 / 40.211 | 2.80% | 0.80 to 7.09% | 2.88% | 8,953 / 8,672 / 7.46 |
| toroidal | 39.659 / 40.353 / 39.758 | 2.77% | 1.92 to 8.14% | 2.85% | 9,055 / 8,771 / 7.55 |
| All | 40.038 / 41.323 / 39.070 | 1.84% | −0.44 to 9.73% | 1.87% | 8,991 / 8,710 / 7.49 |

| Compiled | Median startup with warmup (s) | Median finish spread (s) | Peak parent / largest worker (MiB) |
| --- | ---: | ---: | --- |
| None | 4.984 | 2.078 | 1,100.8 / 458.0 |
| observation | 4.886 | 2.030 | 1,101.1 / 449.2 |
| collisions | 4.838 | 1.788 | 1,101.8 / 456.9 |
| world | 4.719 | 1.762 | 1,100.7 / 448.8 |
| toroidal | 4.723 | 1.712 | 1,101.0 / 452.0 |
| All | 4.817 | 1.916 | 1,100.8 / 452.5 |

**Decision — keep R.** No median reached the 5% guide for an extra
toolchain. No variant qualified for adoption or a confirmation run.
The combined build was 0.44% slower on the reverse pass. The apparent
9.73% saving in block three coincided with the slowest Python control.
That same block gives an 8.14% saving for toroidal alone, much larger
than its entire share in the serial profile. Workloads and concurrency
differ, and the shared control makes the comparisons sensitive to load
drift. Kept all runs. These low-confidence screens do not establish a
speedup or rule out a gain from a separately typed inner loop.

## Targeted verification

Run the same gameplay tests against the ordinary source and the private
combined build. In Python mode include the runner tests, including the
phase 7 test that expects Python function entries in cProfile. The
tests themselves never invoke the compiler.

```powershell
$gameTests = @(
    'test_training_observation','test_perception_delay','test_visible_progress',
    'test_training_gameplay','test_original','test_baseline_arena','test_deployment',
    'test_deployment_pilot','test_pilot_network','test_world','test_mechanics_characterization',
    'test_collision_pipeline','test_collision_geometry','test_collision_spatial_index',
    'test_collision_spatial_pipeline','test_collision_contract','test_collision_dispatch',
    'test_collision_responses','test_collision_sounds','test_collision_physics',
    'test_asteroid_spawning','test_battle_ai','test_battle_entry','test_warp_visibility',
    'test_ppo_training','test_ppo_league'
)
$env:PYTHONPATH = (Resolve-Path -LiteralPath tests).Path
@'
import os, tempfile, unittest
from work.ppo import performance_cython as c
run = c.new_run("p8-tests-native")
os.environ.update(c.environment(run))
tempfile.tempdir = str(run)
c.imports(c.OUTPUT / "p8-build", "all")(run)
unittest.main(module=None)
'@ | .\.venv\Scripts\python.exe -B - @gameTests
if ($LASTEXITCODE) { throw "Combined tests failed" }
$env:SDL_VIDEODRIVER = $env:SDL_AUDIODRIVER = 'dummy'
$env:PYGAME_HIDE_SUPPORT_PROMPT = '1'
foreach ($tag in '.venv','.venv-cpuai') {
    $env:TEMP = $env:TMP = $env:TMPDIR = (New-Item -ItemType Directory -Path ("work/measurements/ppo/performance/p8-tests-" + [Guid]::NewGuid().ToString('N'))).FullName
    $env:STARAI_DATA_DIR = (New-Item -ItemType Directory -Path "$env:TEMP/data").FullName
    & ".\$tag\Scripts\python.exe" -B -m unittest test_training_performance_cython test_training_performance test_training_performance_reference @gameTests
    if ($LASTEXITCODE) { throw "Failed on $tag" }
}
```

The combined run passed all 504 gameplay tests, including patching
`World.frame_snapshot`, `World.snapshot`, `_dispatch_collision_pair`,
`_spawn_replacement_asteroids` and `ToroidalSpatialIndex`. No test
required a change to accommodate the compiled modules.

## Private evidence

The comparison directories contain one manifest, import inventory,
startup log, per-job results and timings for each arm. The build
manifest includes hashes of the generated C, annotated HTML, staged
sources, binaries and clean compiler log. Input SHA-256 starts with
`0f7d29c6744181db` and game and assets with `67e832e04c13d72b`.

| Run | Manifest SHA-256 |
| --- | --- |
| `p8-python-quick` | `8b2d52def5a84bdf029c7a07a55d9bcfc259339441d92488cb30216daf87a964` |
| `p8-build` | `1c3f0523dd3d836631cf1cb3590a6e78e7fee53a3ecfbaf92c967c9d1f37c06e` |
| `p8-quick` | `4529480404fcce9526b89b552b4b0ec5139e8f451335175d8fc87ce9af6f25f3` |
| `p8-mixed` | `fa0edff4d70f8634c357881bd838e43348cb6d01f22ada865858a974e189f82f` |
