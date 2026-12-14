# Phase 14 — Float32 and mixed precision

2026-12-14 · Started at `76442eda` with a clean working tree.
**Keep the shared Python implementation.** Both narrower variants
changed a gravity decision and an Original pilot's controls. Packing
and standardizing observations also took longer in all three typed
variants. The experiment lives under `work/ppo`. No game, training,
dependency, checkpoint or packaging change.

## What was compared

The [phase 9 profile](TRAINING_PERFORMANCE_PYTHON.md) attributed
0.638 of 44.501 exclusive seconds to 309,179 calls of
`_encode_object_slot`. The 90,598 `PlayerObject.apply_verlet` and
181,196 `get_gravity` calls cost another 0.177 s exclusive. Halving
those three costs alone could save about 0.92% of serial fight time.
This screen tests the numerical choices for future work as well.

The [private Cython loops](../work/ppo/_native/_precision.pyx) use the
same formulas for all three storage and arithmetic combinations.
The [runner](../work/ppo/performance_precision_trials.py) compares each
one directly to Python. The [buffers](../work/ppo/performance_precision.py)
retain the pre-storage output. Mixed uses an explicit copy to float32.
All typed arms include finite input checks. No fast math or parallel
reduction. Inspected the generated C for float operands, divisions and
the float math calls. MSVC emitted narrowing warnings for constants,
diagnostic branch codes and conversions in the generated specializations.

| Field or operation | Accepted control | Double | Mixed | Single |
| --- | --- | --- | --- | --- |
| Filtering, stable rank, wrapped displacement and axes before packing | Python, float64 math | Same | Same | Same |
| Packed displacement, object and viewer velocities, rotation, axes, scale | float64 | float64 | float32 | float32 |
| Hypot, angle reductions, sine, cosine, inverse distance, four velocity projections | Python float64 | C float64 | C float64 | C float32 |
| Projected and copied slot fields exported to list | float64 | float64 | float32 | float32 |
| Presence and expiry flags | exact 0 or 1 | Same | Same | Same |
| Movement position, velocity, planet center, radius and force buffers | float64 | float64 | float32 | float32 |
| Gravity, wrap, position and velocity intermediates | float64 | float64 | float64 | float32 |
| Frame, heading index, timer ticks, counters, action masks, order | integral | Same | Same | Same |
| Policy input, standardization, clipping, network | float32 | Same | Same | Same |
| Recorded observation and bootstrap | float16 | Same | Same | Same |
| Trainee action, reward, life end | int64, float32, float32 | Same | Same | Same |

Typed motion is confined to isolated probes. All flights use Python physics.
The production choice remains PPO version 4 with precision
`python-float64/numpy-float32/trajectory-float16`, game
`549571831a086b11` on the primary installation. Keep the same arithmetic
in play, copy, checks and training. No migration or rollback needed.

## Paired cost

Windows x64, i9-12900K, 16 cores, 24 logical processors, 64 GiB.
CPython 3.15.3, NumPy 2.5.5, pygame-ce 2.5.8, Torch 2.15.0+cu132
in the parent, CPU fights. Cython 3.3.2 and MSVC 14.29 x64 with
`/O2 /GL /DNDEBUG /MD /fp:strict`. Clean standalone build 3.076 s,
binary SHA-256 prefix `196f5a1cf6e43ca0`. No application build.

The fresh one-worker Python Quick runs took 8.326 and 8.269 s plus
0.783 and 0.807 s for startup and warmup. Yehat took 3.402 and
3.351 s, Orz 4.924 and 4.917 s. Both returned `b1264d8b88f61009`
for 32 fights, 7,680 frames and 7,175 samples. Median rates were
926 frames, 865 trainee decisions and samples, and 3.86 fights per
second. Peak parent and worker working sets were 649.6 and 133.1 MiB.

Used the [phase 13 inputs](TRAINING_PERFORMANCE_ARRAYS.md) from both
viewers in the first three Quick jobs. The nine packed fields now
travel with eight viewer values per occupied row so a single call
can project the entire trace. The complete per-observation timer
includes real Python ranking, packing, projection, list export and
standardization with the frozen Yehat pilot. It excludes classification
and creation of the five shared fields in every arm. Timed six passes
after warmup. Packed timers use 50 passes with inputs already prepared.
Each block ran in fresh processes, in table order, reverse order, then
table order. Below-normal priority, high QoS and one BLAS thread.
All pairs retained. Ratios are candidate elapsed time divided by control
time. The 95% intervals use 10,000 whole-pair resamples with seed 131700.
With three pairs they equal the range and confidence is low.

| Arm | Median list µs | Combined µs per observation in block order | Median ratio to Python (95% interval) |
| --- | ---: | --- | --- |
| Python | 16.992 | 32.857, 34.031, 34.131 | 1 |
| Double | 19.677 | 37.878, 36.191, 36.567 | 1.071 (1.063–1.153) |
| Mixed | 20.509 | 37.945, 37.238, 37.269 | 1.094 (1.092–1.155) |
| Single | 19.534 | 36.319, 36.620, 35.869 | 1.076 (1.051–1.105) |

| Arm | 15,355 slots, ms | Ratio to double | 47,901 steps, ms | Ratio to double |
| --- | --- | --- | --- | --- |
| Double | 1.530, 1.471, 1.486 | 1 | 2.005, 1.977, 2.023 | 1 |
| Mixed | 1.477, 1.490, 1.473 | 0.991 (0.966–1.013) | 2.145, 2.151, 2.154 | 1.070 (1.065–1.088) |
| Single | 1.578, 1.532, 1.525 | 1.032 (1.026–1.041) | 2.010, 1.966, 2.019 | 0.998 (0.995–1.003) |

Peak process MiB in table order were 104.9, 151.9, 151.3 and 151.6.
The typed processes also held the motion and error diagnostics.
An earlier independent screen gave combined time ratios of 1.063,
1.088 and 1.056. Kept the blocks separate. The repeat removed the
angle diagnostic on standardized fields, where independent offsets
and scales have already changed the sine/cosine pair. Every remaining
error statistic and output digest reproduced.

## Same-input error

Applied the [specified limits](TRAINING_PERFORMANCE_SPEC.md#numerical-agreement)
before trajectory storage. Both narrowing variants passed the feature
limits on all 1,408 real observations and 312 synthetic ones spanning
0–38 occupied slots. Count, selection, expiry flags, unused slots and
non-slot fields stayed exact. The table lists maximum absolute error,
P99 absolute error, RMS and signed bias, in that order, for all 15,355
occupied real slots. Units are encoded values except for circular
bearing in radians. Omitted zero-error fields include battery effect
on this trace. The sweep also exercised nonzero battery effects.

| Field | Mixed before output cast | Mixed after cast | Single |
| --- | --- | --- | --- |
| Timer, seconds | 7.95e-8, 3.97e-8, 1.02e-8, +9.27e-11 | Same | Same |
| Sine | 5.01e-8, 3.08e-8, 9.73e-9, −4.30e-11 | 5.56e-8, 3.94e-8, 1.68e-8, +1.73e-11 | 6.44e-7, 4.18e-7, 1.34e-7, −7.26e-9 |
| Cosine | 4.53e-8, 2.85e-8, 8.47e-9, +1.36e-10 | 5.82e-8, 3.99e-8, 1.76e-8, +8.97e-11 | 6.90e-7, 3.84e-7, 1.18e-7, −8.59e-9 |
| Bearing | 5.08e-8, 3.56e-8, 1.29e-8, +1.51e-10 | 7.33e-8, 4.72e-8, 1.76e-8, +2.00e-10 | 7.18e-7, 4.91e-7, 1.78e-7, −2.58e-8 |
| Inverse distance | 7.71e-8, 2.39e-8, 4.97e-9, +1.35e-11 | 9.99e-8, 3.77e-8, 7.82e-9, −1.04e-11 | 2.03e-7, 5.04e-8, 1.02e-8, +2.89e-11 |
| Forward | 3.31e-8, 2.11e-8, 7.15e-9, +8.05e-11 | 6.25e-8, 2.79e-8, 8.96e-9, +1.60e-10 | 9.85e-8, 4.37e-8, 1.30e-8, −6.16e-11 |
| Right | 3.40e-8, 1.80e-8, 6.16e-9, +8.58e-11 | 5.29e-8, 2.52e-8, 7.51e-9, +4.39e-11 | 1.04e-7, 3.58e-8, 1.05e-8, −5.10e-11 |
| Closing | 3.10e-8, 1.49e-8, 5.48e-9, +2.00e-10 | 4.36e-8, 2.33e-8, 7.74e-9, +2.50e-10 | 1.09e-7, 4.74e-8, 1.41e-8, +2.16e-10 |
| Lateral | 2.77e-8, 1.55e-8, 5.33e-9, +3.86e-10 | 4.46e-8, 2.02e-8, 6.57e-9, +4.48e-10 | 1.00e-7, 3.98e-8, 1.14e-8, +3.35e-10 |
| Crew effect | 5.96e-9, 5.96e-9, 1.66e-9, −8.00e-10 | Same | Same |
| Hit points | 1.43e-8, 1.43e-8, 2.71e-9, +2.55e-10 | Same | Same |

Double reproduced the [phase 13 hypot differences](TRAINING_PERFORMANCE_ARRAYS.md#numerical-differences)
in inverse distance, closing and lateral speed. At most 2.22e-16 in
5,741 changed fields. Same standardized and recorded bytes as Python.
Mixed first changed forward velocity from 0.1111793874476869 to
0.11117938378377402 before the output cast. The first exported change
in both narrower modes was the first enemy bearing sine, from
−0.5175630269223586 to −0.5175630450248718 or −0.51756352186203.

| Arm | Changed standardized values | Max error | Changed float16 values | Max error | First recorded change in job 0 |
| --- | ---: | ---: | ---: | ---: | --- |
| Mixed | 28,390 | 4.77e-7 | 13 | 3.05e-5 | Tick 90, friendly A1 slot 3, right velocity |
| Single | 53,202 | 9.80e-7 | 50 | 4.88e-4 | Tick 45, friendly A1 slot 2, sine |

The first recorded differences crossed half-precision rounding
boundaries. The winning sampled logit margins stayed above 0.0687
and 0.5121 respectively. The runner retains per-field distributions
at every stage and the exact paired margins.

### Movement

Captured the real before and after vectors for all 32 Quick fights
and both gravity branches for each step. No branch changed on the
captured inputs. Double matched Python on every step, edge and long
integration. The following uses the same four error statistics with
shortest wrapped position errors in pixels and velocity in pixels/tick.

| Field | Mixed before output cast | Mixed after cast | Single |
| --- | --- | --- | --- |
| x | 2.46e-4, 2.39e-4, 1.01e-4, +9.16e-7 | 4.82e-4, 4.08e-4, 1.37e-4, −2.26e-8 | 4.82e-4, 4.09e-4, 1.38e-4, +8.12e-9 |
| y | 2.46e-4, 2.39e-4, 1.07e-4, −1.14e-7 | 4.85e-4, 4.16e-4, 1.47e-4, −3.20e-6 | 4.85e-4, 4.16e-4, 1.47e-4, −3.25e-6 |
| vx | 4.33e-6, 2.33e-6, 7.83e-7, +8.22e-10 | 7.25e-6, 2.33e-6, 8.19e-7, +4.13e-10 | 7.25e-6, 2.33e-6, 8.19e-7, +4.68e-10 |
| vy | 3.97e-6, 2.33e-6, 8.25e-7, +5.82e-8 | 7.34e-6, 2.33e-6, 8.43e-7, +5.87e-8 | 7.27e-6, 2.33e-6, 8.43e-7, +5.85e-8 |

The old Chmmr spawn from seed 533074 moved from radius 1,020 to
1,019.5, as expected. Both narrower modes failed three nearby tests.
At x = 5020.000000000001, y = 4000, narrowing x to 5020 activated
gravity and moved x to 5019.5 with vx = −1. The predecessor of 4100
rounded up onto a radius-100 planet's inner boundary. Starting at
5021.00001 with vx = −1 flipped only the second gravity check.
A 0.0001 pixel clearance at y = 7005.0001 also became a tangent hit
when narrowed before the production contact test.

Integrated three isolated tracks over 4,800 steps. Both narrower modes
lost the entire small drift starting at (7999, 7000), leaving 0.48 and
0.96 pixel errors. In the seam-crossing case both reached 0.363 pixel
maximum component error. On a radius-500 orbit mixed reached 0.174
pixel and 0.00764 pixel/tick, single 0.294 and 0.0132. These describe
accumulation, separate from the one-step limits. No narrowed motion
was used in a fight.

## Unforced replay

The [flight runner](../work/ppo/performance_precision_flights.py) uses
the same projection on one selected row at a time for diagnostics only.
It leaves classification, delays, stable ordering, side-specific RNGs
and the rest of the game alone. No actions were forced. Traces include
raw observations, chosen and applied controls, contacts, post-step
state, events and RNG digests. Compared numerical inputs only on the
common prefix. Each mode repeated all 47 ordered results with a fresh
four-worker pool processing the jobs in reverse after the one-worker
pass. A repeat with per-cell summaries reproduced every job record.

The 32 Quick fights used seed 131700. Three 1,200-tick trained Yehat
fights came from the [phase 7 copy](TRAINING_PERFORMANCE_REFERENCE.md),
one per opponent family. When the first diagnostic run stopped on a
changed Chmmr decision, added 12 targeted 240-tick Yehat versus Original
Chmmr fights on seeds 141700–141702, crossing all four strength cells.
These held-out checks deliberately isolate the affected controller.

| Arm and private game key | Fights with changed trainee float32 input | Changed trajectory digests, Quick / trained / held-out | Fights with changed gameplay, same order |
| --- | ---: | --- | --- |
| Double `ead24d246514222f` | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Mixed `002947590122b284` | 47 | 30 / 3 / 12 | 1 / 0 / 9 |
| Single `b84027de024c4f1f` | 47 | 32 / 3 / 12 | 2 / 0 / 9 |

**First changed decision.** Quick job 7, weak Yehat versus weak
Original Chmmr, tick 94. In the ship frame Chmmr's own velocity was
(33.52670919198667, −10.047873942081315). Python's relative velocity
canceled it exactly for the stationary Yehat. The pilot uses zero
degrees for that zero vector. Mixed reconstructed the target velocity
as (−4.84e-7, +1.40e-6) and single as (−4.84e-7, +7.63e-7).
Their apparent target directions were 109.03° and 126.34°.
With Chmmr traveling at −16.68°, the signed margin inside its 90°
test changed from +73.32° to −35.71° and −53.03°. The chosen and
applied mask went from 18 to 2. An exact cancellation had been lost
well before a neural decision could change. Full float64 accumulation
could not undo input rounding.

Every other gameplay split had the same stationary target and changed
Original Chmmr's special request first. Single also changed Quick job
22, weak Orz versus strong Chmmr, tick 165, mask 20 to 4. The table
gives the first divergent ticks on the held-out panel. Strength order
is trainee then opponent. A dash means no split.

| Seed | Strong/strong | Strong/weak | Weak/strong | Weak/weak |
| --- | --- | --- | --- | --- |
| 141700 | — | — | 75 | — |
| 141701 | 145 mixed, 148 single | 82 | 135 | 122 |
| 141702 | 180 | 143 | 156 mixed, 155 single | 143 |

**Paired outcomes.** The following are mean candidate minus Python
per fight, with each cell reported independently. The final column
counts opponent decisions requesting the special, mixed then single.
All other columns agree between the two candidates except where shown.
The per-arm `behavior.json` files contain the complete mask counts.
All Coded, neural and trained-copy gameplay results matched, as did
the other Original Quick cells. No changes to kills, deaths, planet
hits or quiet costs. These small samples provide no estimate of strength.

| Original cell | Pairs | Dealt | Taken | Samples | Still ticks | Contacts | Special requests |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Quick weak/weak | 3 | +0.000794 | 0 | 0 | −0.333 | +0.333 | +1 / +1 |
| Quick weak/strong, single only | 2 | 0 | +0.013681 | 0 | −0.500 | +1.500 | 0 / +4.5 |
| Held strong/strong | 3 | 0 | +0.014593 | 0 | +0.667 | +0.667 | +0.333 / +0.667 |
| Held strong/weak | 3 | 0 | 0 | 0 | 0 | −0.667 | −8 / −8.333 |
| Held weak/strong | 3 | +0.001984 | 0 | +1 | 0 | +0.667 | −4 / −4.333 |
| Held weak/weak | 3 | 0 | 0 | 0 | 0 | 0 | −5 / −4.667 |

Held-out totals were 2,414 → 2,417 trainee samples, 257 → 259 contacts
and 15 deaths in every arm. The three trained fights kept 3,495 samples
and 310 contacts. No comparisons to a one-step tolerance after a split.

All typed implementations lost the fixed-input screen. Narrowing also
failed the boundary and behavior checks. Stopped before expensive
confirmation on Mixed, full Long or Learn. No claim of a training gain.
Future reduced-precision loops need the same checks, especially when
two representations of one velocity must cancel.

## Reproduction and source checks

Use the primary [pinned installation](TRAINING_PERFORMANCE_SETUP.md),
the [phase 12 trace](TRAINING_PERFORMANCE_SLOTS.md#reproduction) and
the frozen pilot and trained-copy inputs. Run in a fresh PowerShell
session from the repository root with new run IDs. All measurements
write to private run directories with dummy SDL, isolated data and
scratch space, real assets and separate pilot, pool and schedule paths.
The fixture-v1 plan was `0f7d29c6744181db`, observation trace
`fa26113d3e7ea253`, movement trace `2128fb1467c72885`. Verified 64
headings, 24 ticks/s, five asteroids, 20% fast starts, harm 4, 682
inputs (schema 15) and 24 actions (schema 1).

```powershell
$base = (Resolve-Path -LiteralPath 'work\measurements\ppo\performance').Path
$py = ".\.venv\Scripts\python.exe"
$fixtures = "$base\e0-quick\fixtures"
& $py -B -m work.ppo.training_performance --panel quick --backend python --workers 1 --repeats 2 --run-id p14-python-quick --fixtures $fixtures
if ($LASTEXITCODE) {throw "Control failed"}
& $py -B -m work.ppo.performance_native --kernel precision --run-id p14-build
if ($LASTEXITCODE) {throw "Extension failed"}
& $py -B -m work.ppo.performance_precision_trials --build "$base\p14-build" --capture "$base\p12-fixed3" --fixtures $fixtures --run-id p14-final
if ($LASTEXITCODE) {throw "Fixed comparison failed"}
& $py -B -m work.ppo.performance_precision_flights --build "$base\p14-build" --profile "$base\p7-serial" --fixtures $fixtures --run-id p14-final-replay
if ($LASTEXITCODE) {throw "Flight comparison failed"}
```

The private manifests include exact commands, source snapshots, file
hashes and the tracked diff digest. New runner files were still
untracked during the first screen, so use their individual hashes too.
Both final comparisons used the following SHA-256 prefixes.

| Source under `work/ppo` | SHA-256 prefix |
| --- | --- |
| `_native/_precision.pyx` | `8bfb3ebdacff7684` |
| `performance_native.py` | `5abc13a34d5b3dc0` |
| `performance_precision.py` | `10427cfe67aa9cf1` |
| `performance_precision_trials.py` | `64f8f32e6ee57861` |
| `performance_precision_flights.py` | `9c92289ff868ac3b` |

| Run | Manifest SHA-256 |
| --- | --- |
| `p14-python-quick` | `4bf86ee1bf8f5d37d5f9e0d111859ed1d6782cf034ddb1793a84e46a9298dc43` |
| `p14-build` | `562c17fa5374c7f1c5f1b632c2a4cf36fd3addfe3877533be373655532e005f9` |
| `p14-fixed` | `c2465096e725dc0d5181e8889337ddb421c64cd2946543817665c1763cb3b9e3` |
| `p14-replay` | `8cd3e9638e74691a1096f54fdabca24352e5633c04cfa9b1ac7ec3d023d8af41` |
| `p14-final` | `cf10b2070f9d0f46e45faf37077da74208113291fcd8e933cd584bea08b6ff90` |
| `p14-final-replay` | `1c2fd6bbdc0a92118a99f1f724845113bf49d5bd18bf7cba9ae547df1e1e6af1` |

[Focused regression cases](../tests/test_training_performance_precision.py)
include malformed and non-finite data, signed angular errors, occupied
and empty slots, stable ties, the Chmmr cancellation, Utwig's last
point in both player slots, integral expiry, tangency, wrapped motion
and long drift. Tests never compile an extension. Both pinned Python
installations passed 535 targeted tests each. The private extension
passed 538. No skips. No production changes, full suite, packaging or
live pilot selection. All 217 protected files retained names, sizes
and modification times.

Run the targeted checks in the same session.

```powershell
$targeted = 'test_training_performance_precision test_training_performance_arrays test_training_performance_slots test_training_performance_geometry test_training_performance_cython test_training_performance_reference test_training_performance test_training_observation test_perception_delay test_warp_visibility test_visible_progress test_training_gameplay test_original test_baseline_arena test_baseline_shields test_pilot_network test_battle_ai test_battle_entry test_fighter_interception test_coded_pilots test_ppo_training test_ppo_league test_utwig test_utwig_decisions test_shield_timing test_gravity_trials test_ship_placement test_ship_mechanics test_collision_geometry test_collision_physics test_collision_pipeline test_collision_responses'.Split(' ')
foreach ($tag in '.venv','.venv-cpuai') {
    $env:PYTHONPATH = (Resolve-Path -LiteralPath tests).Path
    $env:SDL_VIDEODRIVER = $env:SDL_AUDIODRIVER = 'dummy'
    $env:PYGAME_HIDE_SUPPORT_PROMPT = '1'
    $env:TEMP = $env:TMP = $env:TMPDIR = (New-Item -ItemType Directory -Path "$base\p14-tests-$([Guid]::NewGuid().ToString('N'))").FullName
    $env:STARAI_DATA_DIR = (New-Item -ItemType Directory -Path "$env:TEMP\data").FullName
    Write-Output "$tag $env:TEMP"
    & ".\$tag\Scripts\python.exe" -B -m unittest @targeted
    if ($LASTEXITCODE) {throw "$tag failed"}
}
@'
import os, tempfile, unittest
from work.ppo import performance_native as native
run = native.new_run(os.path.basename(os.environ['TEMP']) + '-probe')
os.environ.update(native.environment(run))
tempfile.tempdir = str(run)
native.select(run, "native", native.OUTPUT / "p14-build", native.PRECISION)
unittest.main(module=None)
'@ | & $py -B - @targeted
if ($LASTEXITCODE) {throw "Private precision tests failed"}
```
