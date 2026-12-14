# Phase 17 — World bookkeeping

2026-12-14 · Started clean at `2c072242`. **Keep the current Python World.**
The Python candidate saved a median 0.151 s per 300-fight batch and
the typed candidate saved 0.054 s. Both intervals include a loss.
The Python candidate lost two pairs. Compared directly with it,
the typed candidate took 0.24% longer at the paired median.
Neither result justifies a new production path or compiler dependency.
The five comparison blocks are complete. Both experiments stay under `work/ppo`.

## Cost before the change

The [phase 15 worker profile](TRAINING_PERFORMANCE_MASKS.md) used
the same `src/Battle/world.py` (SHA-256 prefix `2dfcaa61f4f1b84f`).
The 12 serial jobs included the three controller families for each
of Yehat, Orz and Slylandro and three replays with a trained Yehat.
In 45.083 profiled seconds, 6.22% of exclusive time was in that file.
Halving that cost would save about 3.11% overall. This estimate
excludes changes to time inside Python builtins and other callees.

| Operation | Calls | Self seconds | Seconds with callees |
| --- | ---: | ---: | ---: |
| Tracking `frame_snapshot` | 14,400 | 0.262 | 0.472 |
| Post-update `frame_snapshot` | 14,400 | 0.773 | 1.657 |
| `collision_snapshot` including that second row | 14,400 | 0.008 | 1.665 |
| `update_objects` | 14,400 | 0.488 | 5.026 |
| Direct `obj.update()` calls inside it | 539,197 | — | 3.892 |
| `remove_dead_collision_objects` | 28,836 | 0.135 | 0.666 |
| `finalize_collision_frame` | 14,400 | 0.070 | 0.795 |

The caller records in `p15-serial/job-*/worker.prof` distinguish
`_update_tracking_lists` from `collision_snapshot` as the caller of
`frame_snapshot`.
Subtracting only the direct `update` calls from `update_objects` leaves
1.135 seconds for bookkeeping, including drains, spawns, removals
and ledger work. Finalization includes two cleanup calls. Inclusive
times overlap.

## Compared implementations

The [private methods](../work/ppo/_native/world_methods.py) are shared
by the Python candidate (reuse) and the [Cython candidate](../work/ppo/_native/_world.pyx)
(typed). Both classify a fresh ordered list before updates and another
after them. A held frame retains all its lists and its own dictionary.
The only shared category values are immutable combinations keyed by
the collision role. Each pass looks up the object's current role.
Area emitters and collision eligibility remain separate. Once the type
and ability kind are known, the classifier can call the object's
own life check directly.

The update pass avoids the empty exclusion set for the default tuple,
checks identities for exclusions, drains ordinary objects directly and
publishes spawns only after all updates. Test doubles keep the optional
drain hook. Cleanup records removals in world order and only filters
the list when it finds a death. Both finalization passes remain.
The typed build specializes list iteration and dictionary access.
It still calls Python methods and uses Python objects throughout.

## Fixed worlds and allocation probes

The [fixed runner](../work/ppo/performance_world.py) starts with two
ships, a planet and five asteroids. Larger cases add a repeating
mix of projectiles, special objects, lasers and area abilities.
Each object has a no-op update returning true. The update timer
uses the tracking snapshot. Cleanup times one call with no deaths.
These isolate the common bookkeeping costs. Real fights include
movement, deaths and spawns.

Each cell lists control / reuse / typed. Times are median microseconds
per call over three fresh processes per implementation. Each process
warmed each stage once, then averaged 12,000, 6,000 or 1,000 calls
for 8, 22 or 150 objects respectively. A separate `tracemalloc`
probe after collection held the returned frame and measured peak
and live bytes for a single call. These exclude prebuilt constants,
earlier frames and the scene itself.

| Objects | Operation | Microseconds | Peak bytes | Live bytes |
| ---: | --- | --- | --- | --- |
| 8 | Tracking | 1.193/1.219/1.159 | 1648/1648/1648 | 1648/1648/1648 |
| 8 | Collision | 4.694/3.108/2.699 | 4320/2288/2288 | 4104/2256/2256 |
| 8 | Update | 1.338/0.808/0.825 | 384/112/112 | 168/112/112 |
| 8 | Cleanup | 0.911/0.244/0.253 | 352/0/0 | 120/0/0 |
| 22 | Tracking | 3.030/2.966/2.814 | 2144/2144/2144 | 2144/2144/2144 |
| 22 | Collision | 14.124/8.132/7.536 | 7976/3356/3356 | 7544/3320/3320 |
| 22 | Update | 3.298/2.081/2.171 | 384/112/112 | 168/112/112 |
| 22 | Cleanup | 2.096/0.551/0.429 | 656/0/0 | 120/0/0 |
| 150 | Tracking | 20.200/18.535/17.281 | 5952/5952/5952 | 5952/5952/5952 |
| 150 | Collision | 99.023/53.584/48.215 | 40336/14088/14088 | 40120/13648/13648 |
| 150 | Update | 20.171/13.499/14.002 | 384/112/112 | 168/112/112 |
| 150 | Cleanup | 11.491/2.620/1.868 | 2864/0/0 | 120/0/0 |

Collision snapshots retained 49/39/39, 79/58/58 and 285/161/161
traced blocks including probe overhead. Every tracking, collision
and combined group matched (digest `4a4133ec8910bdec`). Fixed process
peaks were 48.6/48.6/48.9 MiB.

## Paired CPU fight results

The clean Python Quick control took 8.315 and 8.295 seconds. Each
comparison block then used three new processes in control/reuse/typed
order, reversing on alternate blocks. Every worker warmed up before
timing. Timers span dispatch to ordered return. All pairs are included.
Intervals resample 10,000 sets of whole pairs with seed 131700.
These are small samples.

| Panel | Control / reuse / typed seconds, in block order |
| --- | --- |
| Quick | 8.338/8.100/8.038, 8.238/8.138/8.096, 8.204/8.134/7.979 |
| Mixed Yehat | 40.391/40.240/40.337, 39.968/40.416/39.949, 41.751/39.603/40.223, 40.194/40.216/39.510, 40.303/39.763/40.357 |

| Panel and candidate | Median paired time saved | Range | 95% interval | Throughput gain |
| --- | ---: | --- | --- | ---: |
| Quick reuse | 1.21% | 0.85–2.86% | 0.85–2.86% | 1.23% |
| Quick typed | 2.75% | 1.72–3.61% | 1.72–3.61% | 2.82% |
| Mixed reuse | 0.37% | −1.12 to +5.15% | −1.12 to +5.15% | 0.38% |
| Mixed typed | 0.13% | −0.13 to +3.66% | −0.13 to +3.66% | 0.13% |

| Panel | Median s | Frames/s | Decisions and samples/s | Fights/s | Startup with warmup s | Finish spread s | Peak parent / largest worker MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Quick control | 8.238 | 932 | 871 | 3.88 | 0.798 | 0 | 642.2 / 133.5 |
| Quick reuse | 8.134 | 944 | 882 | 3.93 | 0.788 | 0 | 641.6 / 133.4 |
| Quick typed | 8.038 | 956 | 893 | 3.98 | 0.796 | 0 | 642.2 / 133.2 |
| Mixed control | 40.303 | 8,932 | 8,653 | 7.44 | 5.422 | 1.875 | 1,099.0 / 457.6 |
| Mixed reuse | 40.216 | 8,952 | 8,671 | 7.46 | 5.276 | 1.754 | 1,098.9 / 452.9 |
| Mixed typed | 40.223 | 8,950 | 8,670 | 7.46 | 5.332 | 1.796 | 1,099.5 / 454.3 |

Quick used one worker, 32 fights, 7,680 frames and 7,175 samples.
Median Yehat times were 3.372/3.321/3.268 s and Orz times were
4.877/4.813/4.770 s. All nine Quick results including traces matched
`b1264d8b88f61009`. The three trained-copy replays after each timed
run matched too. Mixed used 24 workers and 300 Yehat fights against
all 25 ships, with 360,000 frames and 348,727 decisions and samples.
Every batch matched `12ceb702d1719304`. Checked the ordered per-job
records and all 369 workers' module origins and single-thread settings.
The largest saving for both candidates came in the third block,
which also had the slowest control. Rates use separate arm medians.
The decision uses the individual paired ratios.

The local difference was substantial at 22 objects, where reuse cut
peak collision allocation by 58% and collision classification time
by 42%. It did little for tracking. The earlier serial profile saw
7–156 objects and a world bookkeeping share ranging from 4.94% for
trained Yehat to 6.84% for fixture Yehat. A fixed call with inert
objects cannot predict the cost of a 24-worker batch. The observed
Mixed savings were below both planning guides and within the variation
seen in the [reference timing runs](TRAINING_PERFORMANCE_REFERENCE.md#repeatability-and-timing-noise).

## Replay and verification

All 236 records were identical across the three implementations.
Each 47-case pass produced digest `ee83a3643d4ae2e8` with fresh,
warm and reversed jobs, hash seeds 17 and 83, and one versus
four workers. The serial worker also abandoned and retried a fight.
These checks include copy generation, evaluation, trajectory arrays,
trace data and ordered scores.

The [world tests](../tests/test_world.py) hold early and late snapshots
across mutations, change roles and eligibility, repeat references, exclude
equal but distinct objects by identity, and check both cleanup passes.
They confirm that a same-tick spawn enters collision processing with
a copied position, frame stamp and ledger before its first update.
The collision physics and battle suites cover separation, entry,
death, replacements and compact versus full gameplay.

Passed 615 targeted tests on each pinned installation and 616 in
each of the two private modes. Additional binding checks passed for
sweeps and masks (23 each), slots and wrapped geometry (24 each).
No skips. The normal suite never activates a private build.
All 217 files under the pilot and game data roots retained names,
sizes and modification times. No production, dependency or packaging
changes. PPO state version 4 remains current. No learner or fleet
timings. Rollback only requires leaving the private methods unused.

## Conditions and reproduction

Windows x64, Core i9-12900K with 16 physical cores and 24 logical
processors, 64 GiB RAM. CPython 3.15.3, NumPy 2.5.5, pygame-ce 2.5.8
and Torch 2.15.0+cu132 in the parent. Workers requested below-normal
priority and high QoS. Compact CPU fights, float64 simulation,
float32 policy, float16 storage, 24 ticks/s, 64 headings, five
asteroids, harm 4, 20% high-speed starts, 682 inputs (schema 15)
and 24 actions (schema 1). Seed base 131700, frozen fixture digest
`0f7d29c6744181db` and trained export `313448c722ddeeba`. Control
game key `549571831a086b11`, private Python `bb9a549519cb8f42`
and private typed `b4aeddf59c5b1485`.

The standalone Cython 3.3.2 build used x64 MSVC 14.29 with
`/O2 /GL /DNDEBUG /MD /fp:strict` and took 2.230 s. The binary
was 61,440 bytes (`6bfbfe06705598a7`). Sources were `57a76fb11287320e`
for the shared methods and `f3003ca54e6b266e` for the typed declarations.
The fixed runner was `bffdfeee229c315b`. The build and fixed cases
used diff `e3171eef8d6960e8` before adding tests. Quick used
`9a127c6c968a0c51` and Mixed used `0cc534958700c2ed` after staging
the new files. Verification added a fixed-scene regression test
(diff `a116d1346e469215`). Private runs preserve source snapshots and full
hashes including files that had yet to be staged.

| Private run | Manifest SHA-256 prefix |
| --- | --- |
| `p17-python-quick` | `244ffb7b10506a01` |
| `p17-world` | `a863264186e78c61` |
| `p17-fixed` | `198693709b616101` |
| `p17-quick` | `00035a64d6aa0499` |
| `p17-mixed` | `5a5c0097062f808c` |
| `p17-verify-python` | `974a93188ea54770` |
| `p17-verify-reuse` | `473143f73cff9a84` |
| `p17-verify-world` | `546d51ee847bcc0c` |

Use fresh IDs from the repository root. The [phase 15 report](TRAINING_PERFORMANCE_MASKS.md#reproduction-and-sources)
describes the isolated test launcher, original fixtures and private
export used here.

```powershell
$base = 'work\measurements\ppo\performance'
$py = '.\.venv\Scripts\python.exe'
$f = "$base\e0-quick\fixtures"
$profileRun = "$base\p15-serial"
$build = "$base\p17-world"
& $py -B -m work.ppo.training_performance --panel quick --backend python --workers 1 --repeats 2 --run-id p17-python-quick --fixtures $f
& $py -B -m work.ppo.performance_native --kernel world --run-id p17-world
& $py -B -m work.ppo.performance_world --run-id p17-fixed --build $build
if ($LASTEXITCODE) {throw "Fixed world comparison failed"}
& $py -B -m work.ppo.performance_compare --run-id p17-quick --world $build --fixtures $f --panel quick --workers 1 --profile $profileRun
if ($LASTEXITCODE) {throw "Quick failed"}
& $py -B -m work.ppo.performance_compare --run-id p17-mixed --world $build --fixtures $f --panel mixed --workers 24 --pairs 5
if ($LASTEXITCODE) {throw "Mixed failed"}
& $py -B -m work.ppo.training_performance --verify --backend python --panel quick --workers 4 --run-id p17-verify-python --fixtures $f
if ($LASTEXITCODE) {throw "Control replay failed"}
& $py -B -m work.ppo.training_performance --verify --world-python --panel quick --workers 4 --run-id p17-verify-reuse --fixtures $f
if ($LASTEXITCODE) {throw "Python candidate replay failed"}
& $py -B -m work.ppo.training_performance --verify --backend native --world $build --panel quick --workers 4 --run-id p17-verify-world --fixtures $f
if ($LASTEXITCODE) {throw "Typed replay failed"}
```

For targeted tests add `test_battle_names test_slylandro test_event_reward_update test_harm_reward test_asteroid_spawning test_perception_delay test_chmmr test_orz_abilities`
to the phase 15 list. In fresh processes select the Python candidate
with `native.world_python()(run)` or the typed candidate with
`native.select(run, "native", native.OUTPUT / "p17-world", native.WORLD)`.
The binding checks also use `p16-sweeps` with `native.SWEEPS` in
addition to the three builds in phase 15.
