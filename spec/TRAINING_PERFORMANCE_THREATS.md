# Phase 18 — Coded predictions

2026-12-14 · Started clean at `6188e8bd`. **Keep the current Python
predictor.** Typed prediction saved 22.35% on four demanding copy
fights and 5.37% on Mixed Orz. Its benefit on Yehat was under 1%.
Across the three production-size batches the paired median saving
was 2.63%, below the guide for an extra toolchain. The simpler
Python candidate saved 1.47%. Both experiments stay in `work/ppo`.

## Why these functions

The [phase 15 profile](TRAINING_PERFORMANCE_MASKS.md) used the same
`src/training/baseline/threats.py` (SHA-256 prefix `d56b507040e42224`).
The 12 jobs in `p15-serial` took 45.083 profiled seconds. Each function
ran 12,603 times. `threat_path` used 0.713 seconds exclusively and 1.163
with callees. `first_contact` used 0.160 and 0.239 seconds respectively.
These sibling calls together accounted for 1.94% of exclusive time and
3.11% including callees. Doubling their speed would save about 1.55%
of that workload. They used 40.2% of the 3.488 seconds inside the
4,302 Coded decisions. A copy flight with two Coded pilots can spend
much more time predicting than a training flight with a neural opponent.

The [Python experiment](../work/ppo/_native/homing.py) specializes the
constant-speed homing loop when there is no gravity to apply. It
reconstructs the initial velocity even on a tick without a turn and
retains it between turns. It uses the existing contact test and falls
back to the general path for every other case.

The [Cython experiment](../work/ppo/_native/_threats.pyx) uses scalar
doubles for every path and swept contact. It keeps Python's `hypot`
at range thresholds and Python rounding for changing-speed turns.
The prediction still returns both position lists for interception.
Both experiments leave the ship flight, observations, timing, ranking,
and dodge release in the existing Python code. They reuse straight
paths only for the same final tick. Each proposed move gets its own
homing prediction.

## Predictions, actions and copy generation

The [fixed runner](../work/ppo/performance_threats.py) recorded four
teacher-only `copy_rollout` fights with compact assets, both ships
strong, seed 131700 and 1,200 frames each. The first ship is being
copied. Each replay used the same raw observations, including the
training delays drawn for that pairing. It kept separate pilot memories
and replayed the nine resets in order. It also replayed the move inputs
independently, clearing the straight-path cache between passes and
preserving reuse within a decision. All diagnostics ran outside the
timers.

| Pairing | Delays | Decisions | Proposed moves | Predictions | Labels | Path and contact digest | Copy digest |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| Orz vs KzerZa | 5/3 | 2,256 | 6,521 | 22,856 | 1,163 | `c0dccdd1db395aa3` | `d436a54db50afd3e` |
| Chenjesu vs Orz | 1/9 | 2,151 | 6,342 | 11,457 | 1,165 | `7a520341375204a9` | `aa44bfb6fc9bc782` |
| Earthling vs Chenjesu | 10/7 | 2,295 | 5,769 | 7,078 | 1,095 | `c53e5ea48cfea839` | `13bb8f96505fcb2f` |
| KzerZa vs Androsynth | 4/8 | 2,365 | 8,946 | 56,115 | 1,165 | `b9cb599139436f7e` | `9d9af91003b557e9` |

Every coordinate and closest approach matched at float64 precision,
along with each path length and first contact tick. All 27,578 move
outcomes matched, including damage, clearance, removal and hit order.
All 9,067 actions and dodge memory entries matched, including 1,571
decisions with an active dodge. Uninstrumented copy fights reproduced
every float16 observation and int64 label.

The order throughout is control / specialized Python / typed. Each
block started fresh processes in that order, reversing on the second
block. Times below are seconds. The prediction timer includes preparing
the returned lists. The decision timer covers both pilots on frozen
inputs. The copy timer runs from dispatch through ordered return of
all four observation and label arrays on one warmed worker. These are
separate, overlapping measurements.

| Pairing | Median prediction seconds | Median decision seconds |
| --- | --- | --- |
| Orz vs KzerZa | 0.573/0.524/0.185 | 1.198/1.127/0.756 |
| Chenjesu vs Orz | 0.292/0.275/0.095 | 0.879/0.864/0.638 |
| Earthling vs Chenjesu | 0.146/0.140/0.050 | 0.591/0.565/0.460 |
| KzerZa vs Androsynth | 1.344/1.259/0.464 | 2.238/2.106/1.250 |

| Work | Block 1 | Block 2 | Block 3 |
| --- | --- | --- | --- |
| Predictions | 2.367/2.202/0.797 | 2.359/2.198/0.803 | 2.326/2.227/0.782 |
| Decisions | 4.922/4.674/3.115 | 4.896/4.674/3.102 | 4.833/4.630/3.095 |
| Copy | 8.302/8.000/6.435 | 8.143/8.007/6.468 | 8.240/7.946/6.399 |

Median copy startup including a warmup fight was 3.948/3.895/3.519 s.
Peak parent and worker memory across these runs reached 552.3 and
321.8 MiB respectively, including the frozen inputs. Median copy
throughput was 583/600/746 frames, 1,100/1,133/1,409 decisions,
557/573/713 labels and 0.49/0.50/0.62 fights per second. This sample
deliberately concentrates homing work. KzerZa vs Androsynth alone
produced 58% of the predictions. The four flights measure label
generation, excluding fitting, later student rounds and copy checks.

## Fight batches

A fresh Python control took 8.297 and 8.285 seconds on Quick.
The comparison used the same alternating blocks as the fixed runs.
Each arm used a new process and warmed every worker before timing
dispatch through the final ordered return. All pairs are included.

Quick had one worker, 32 fights, 7,680 frames and 7,175 samples.
Median Yehat times were 3.377/3.366/3.310 s and Orz times were
4.959/4.863/4.434 s. Each arm also reproduced the three trained-copy
flights from [phase 15](TRAINING_PERFORMANCE_MASKS.md) after the timer.
Quick used 11 Coded opponents, 11 Original and ten neural.

The production-size runs used 24 workers and 300 fights per batch
against all 25 ships for 360,000 frames. Each arm verified the seeded
draws and fixture bytes before replaying the ordered jobs. Mixed Yehat
drew 105 Coded, 44 Original and 151 neural opponents. Empty Yehat
drew 212 Coded and 88 Original. Mixed Orz drew 112 Coded, 33 Original
and 155 neural. I added that second Mixed batch because the Orz
mirror fight at index 445 accounted for 12,531 of the 12,603 calls in
the earlier profile. The other two Coded cases with predictions had
61 and 11 calls.

| Panel | Block 1 | Block 2 | Block 3 |
| --- | --- | --- | --- |
| Quick | 8.463/8.324/7.741 | 8.274/8.207/7.738 | 8.336/8.175/7.865 |
| Mixed Yehat | 42.067/40.523/40.303 | 39.761/39.930/40.367 | 41.239/39.797/40.926 |
| Empty Yehat | 34.993/34.011/33.733 | 33.992/33.889/34.395 | 33.492/33.431/33.176 |
| Mixed Orz | 50.116/48.322/45.140 | 48.326/47.234/46.639 | 48.949/48.633/46.320 |

Both candidates warranted two more Orz pairs. These took
51.129/48.648/45.601 and 47.536/48.029/46.220 s. Each run alternated
order starting with the control. The Orz manifests matched except for
the command and pair count. The five blocks had the same signature
`78224113320efb56` and all five are included in the Orz estimates.
The typed version saved a median 2.629 s per Orz batch.

The paired estimates compare each candidate with the control in
the same block. With three or five pairs the observed range is also
the paired 95% bootstrap interval (10,000 resamples of whole pairs
with seed 131700). These small samples give limited confidence.

| Work | Candidate | Median time saved | Range and 95% interval | Throughput gain |
| --- | --- | ---: | --- | ---: |
| Predictions | Python | 6.83% | 4.29 to 6.97% | 7.33% |
| Predictions | Typed | 66.35% | 65.98 to 66.38% | 197.18% |
| Decisions | Python | 4.54% | 4.20 to 5.04% | 4.75% |
| Decisions | Typed | 36.64% | 35.95 to 36.71% | 57.82% |
| Copy | Python | 3.57% | 1.67 to 3.63% | 3.71% |
| Copy | Typed | 22.35% | 20.57 to 22.49% | 28.78% |
| Quick | Python | 1.64% | 0.81 to 1.93% | 1.67% |
| Quick | Typed | 6.48% | 5.65 to 8.53% | 6.93% |
| Mixed Yehat | Python | 3.50% | −0.43 to +3.67% | 3.62% |
| Mixed Yehat | Typed | 0.76% | −1.52 to +4.19% | 0.77% |
| Empty Yehat | Python | 0.30% | 0.18 to 2.81% | 0.30% |
| Empty Yehat | Typed | 0.94% | −1.19 to +3.60% | 0.95% |
| Mixed Orz | Python | 2.26% | −1.04 to +4.85% | 2.31% |
| Mixed Orz | Typed | 5.37% | 2.77 to 10.81% | 5.68% |

Rates use arm medians. Each trainee decision produced one sample.
Startup includes warmup. Tail measures the spread between final
worker finishes. Peak memory is the maximum over all runs for that arm.

| Panel | Arm | Median s | Frames/s | Samples/s | Fights/s | Startup s | Tail s | Peak parent / largest worker MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Quick | Control | 8.336 | 921 | 861 | 3.84 | 0.800 | 0 | 641.1 / 133.8 |
| Quick | Python | 8.207 | 936 | 874 | 3.90 | 0.792 | 0 | 641.7 / 133.3 |
| Quick | Typed | 7.741 | 992 | 927 | 4.13 | 0.779 | 0 | 641.1 / 133.6 |
| Mixed Yehat | Control | 41.239 | 8,730 | 8,456 | 7.27 | 5.281 | 1.835 | 1098.8 / 453.0 |
| Mixed Yehat | Python | 39.930 | 9,016 | 8,733 | 7.51 | 5.286 | 1.717 | 1098.6 / 457.3 |
| Mixed Yehat | Typed | 40.367 | 8,918 | 8,639 | 7.43 | 5.391 | 1.709 | 1098.3 / 453.4 |
| Empty Yehat | Control | 33.992 | 10,591 | 9,896 | 8.83 | 4.690 | 1.392 | 1082.8 / 440.4 |
| Empty Yehat | Python | 33.889 | 10,623 | 9,926 | 8.85 | 4.771 | 1.404 | 1082.9 / 434.4 |
| Empty Yehat | Typed | 33.733 | 10,672 | 9,972 | 8.89 | 4.788 | 1.416 | 1082.3 / 436.5 |
| Mixed Orz | Control | 48.949 | 7,355 | 7,011 | 6.13 | 6.397 | 3.371 | 1092.4 / 451.4 |
| Mixed Orz | Python | 48.322 | 7,450 | 7,102 | 6.21 | 6.304 | 3.365 | 1092.1 / 453.8 |
| Mixed Orz | Typed | 46.220 | 7,789 | 7,425 | 6.49 | 6.057 | 2.131 | 1092.2 / 450.2 |

## Decision

The strongest evidence for the typed implementation is in games
where the opponent has to predict many homing paths. The pilot learning
to fly Orz can deploy marines, which the Coded opponent projects again
for each proposed move. Summing worker job seconds by opponent family
in each Orz run, typed saved a paired median 9.89% on Coded, 1.37%
on Original and −0.54% on neural. These sums include parallel work.
Only dispatch time measures the elapsed cost of the batch.

The pilot learning to fly Yehat fires straight shots and uses a
shield. Its opponents have little work in these two
functions. The Python specialization delegates straight paths to the
existing function. Its apparent Mixed Yehat saving included faster
neural and Original jobs too, neither of which uses this prediction
loop. That makes the 3.50% result a poor basis for adoption.

For a comparison across ships, sum the total times for each matching
block from the first three runs of each panel. The two Mixed batches
together saved 1.95% in Python and 3.26% typed. Including Empty as a
third full batch gave the following seconds.

| Block | Control | Python | Typed |
| --- | ---: | ---: | ---: |
| 1 | 127.176 | 122.856 | 119.176 |
| 2 | 122.079 | 121.054 | 121.401 |
| 3 | 123.680 | 121.861 | 120.422 |

Python saved a median 1.47% (0.84–3.40%), typed 2.63% (0.56–6.29%).
These are descriptive sums of separately timed panels, with equal
numbers of fights in each. They exclude the extra Orz confirmations,
the short Quick runs and the deliberately demanding four-copy sample.
There is no Slylandro, learner or fleet estimate here.

Keep the control. Neither candidate cleared its respective 2% or 5%
planning guide across these full batches. The Python case would
duplicate the turn logic for a gain near the control variation.
The typed case would add a compiler, binary compatibility checks and
a second implementation to maintain. Retain it under `work/ppo` for
future comparisons if another experiment independently justifies
that toolchain. Normal source runs need no rollback. No production,
dependency or packaging changes. PPO version 4 and the game key remain
unchanged.

## Replay and tests

The ordered batch digests were `b1264d8b88f61009` for Quick including
the traces, `12ceb702d1719304` for Mixed Yehat (348,727 samples),
`8e1317574180e095` for Empty Yehat (336,397) and `ac3bdf1e2480cdbf`
for Mixed Orz (343,171). Verified all 10,188 ordered timed fight
records, plus the three trained replays following each Quick run.
All 801 warmed workers
matched their parent's chosen modules and requested one library thread.

All 236 verification records matched across modes. Each 47-case pass
had digest `ee83a3643d4ae2e8`, including warm and reversed jobs,
different hash seeds (17 and 83), one or four workers and both teacher
and student copy generation. The abandoned serial fight also matched
after retry.

The [prediction tests](../tests/test_training_performance_threats.py)
cover steering cadence, opposing turns, speed schedules, straight
path lifetime, gravity thresholds, overlap, tangency, short segments,
interception ties and replay resets. Both private modes also checked
2,000 seeded random paths and contacts directly against the unmodified
source functions. The [build tests](../tests/test_training_performance_geometry.py)
reject stale flight, observation and ship parameters.

Passed 699 targeted tests on each installation and 701 with each
private candidate. No skips. The deployment cache test emitted a
resource warning on all four runs. It now explicitly closes its
in-memory SQLite connection. The ten tests in `test_fleet_defense`
passed again in all four configurations with resource warnings enabled
and no warnings. All 217 files under the pilot and game data roots
retained their names, sizes and modification times.

## Conditions and reproduction

Windows x64, Core i9-12900K with 16 physical cores and 24 logical
processors, 64 GiB RAM. CPython 3.15.3, pygame-ce 2.5.8, NumPy 2.5.5
and Torch 2.15.0+cu132 in the parent. Compact CPU workers requested
below-normal priority and high QoS. Float64 simulation, float32 policy,
float16 storage, 64 headings, 24 ticks/s, five asteroids, harm 4,
20% high-speed starts, 682 inputs (schema 15), 24 actions (schema 1).
Fixture digest `0f7d29c6744181db`, seed base 131700 and trained export
`313448c722ddeeba`. Game keys were `549571831a086b11` for the control,
`60d059a300a934df` for specialized Python and `2802078a2928e4bf` for
typed.

The standalone build took 2.333 s with Cython 3.3.2 and x64 MSVC
14.29 using `/O2 /GL /DNDEBUG /MD /fp:strict`. The binary was 62,976
bytes (`fefb74b4f125dae7`). Sources were `6a177fdd55e10684` for the
kernel, `1714869071de6b03` for specialized Python and
`dc49902701ff05ee` for the fixed runner. Build and fixed runs recorded
diff `070dce10c327d890` before staging new files. Quick, Mixed Yehat and Empty
used `e00b55525869fe22`. After adding the Mixed ship selector,
Orz and verification used `f04ed1c0605d9d66`. Private manifests
also preserve full source hashes and snapshots of the runner and kernels.

| Private run | Manifest SHA-256 prefix |
| --- | --- |
| `p18-python-quick` | `0f99526597b0b143` |
| `p18-threats` | `5121c731ab63c065` |
| `p18-fixed` | `a3c8ae189d29baaa` |
| `p18-quick` | `b74e64dbc46b8975` |
| `p18-mixed` | `cde4dc63f0b728d7` |
| `p18-empty` | `8240c8de4a660ed6` |
| `p18-orz` | `f2d3f1efdd9242ef` |
| `p18-orz-confirm` | `ffc9ac76140a913d` |
| `p18-verify-python` | `07180704c7a293e5` |
| `p18-verify-homing` | `a30de8d32f851e60` |
| `p18-verify-threats` | `e06267ba3a0cb9c5` |

Use fresh IDs from the repository root. See the [phase 15 commands](TRAINING_PERFORMANCE_MASKS.md#reproduction-and-sources)
for the private profile and frozen fixtures.

```powershell
$base = 'work\measurements\ppo\performance'
$py = '.\.venv\Scripts\python.exe'
$f = "$base\e0-quick\fixtures"
$build = "$base\p18-threats"
$profileRun = "$base\p15-serial"
& $py -B -m work.ppo.training_performance --panel quick --backend python --workers 1 --repeats 2 --run-id p18-python-quick --fixtures $f
& $py -B -m work.ppo.performance_native --kernel threats --run-id p18-threats
& $py -B -m work.ppo.performance_threats --run-id p18-fixed --build $build
if ($LASTEXITCODE) {throw "Fixed comparison failed"}
& $py -B -m work.ppo.performance_compare --run-id p18-quick --threats $build --fixtures $f --panel quick --workers 1 --profile $profileRun
if ($LASTEXITCODE) {throw "Quick failed"}
& $py -B -m work.ppo.performance_compare --run-id p18-mixed --threats $build --fixtures $f --panel mixed --workers 24
if ($LASTEXITCODE) {throw "Mixed failed"}
& $py -B -m work.ppo.performance_compare --run-id p18-empty --threats $build --fixtures $f --panel empty --workers 24
if ($LASTEXITCODE) {throw "Empty failed"}
& $py -B -m work.ppo.performance_compare --run-id p18-orz --threats $build --fixtures $f --panel mixed --ship Orz --workers 24
if ($LASTEXITCODE) {throw "Mixed Orz failed"}
& $py -B -m work.ppo.training_performance --verify --backend python --panel quick --workers 4 --run-id p18-verify-python --fixtures $f
if ($LASTEXITCODE) {throw "Control replay failed"}
& $py -B -m work.ppo.training_performance --verify --homing --panel quick --workers 4 --run-id p18-verify-homing --fixtures $f
if ($LASTEXITCODE) {throw "Homing replay failed"}
& $py -B -m work.ppo.training_performance --verify --backend native --threats $build --panel quick --workers 4 --run-id p18-verify-threats --fixtures $f
if ($LASTEXITCODE) {throw "Typed replay failed"}
& $py -B -m work.ppo.performance_compare --run-id p18-orz-confirm --pairs 2 --threats $build --fixtures $f --panel mixed --ship Orz --workers 24
```

For the targeted tests in private directories, use the same shell
variables and these source-only commands. The normal tests never
build or select a private extension.

```powershell
$env:PYTHONPATH = (Resolve-Path -LiteralPath tests).Path
$targeted = 'test_training_performance_threats test_training_performance_geometry test_training_performance_cython test_training_performance_reference test_training_performance test_baseline_arena test_baseline_strategy test_baseline_specials test_baseline_shields test_baseline_units test_fighter_interception test_shield_timing test_fleet_defense test_deployment test_deployment_pilot test_coded_pilots test_ppo_training test_ppo_league test_battle_ai test_visible_progress test_ship_mechanics test_perception_delay'.Split(' ')
foreach ($mode in "python","homing","threats","cpuai") {
    $exe = if ($mode -eq "cpuai") { ".\.venv-cpuai\Scripts\python.exe" } else { $py }
@'
import os, tempfile, unittest, uuid, sys
from work.ppo import performance_native as native
run = native.new_run("p18-tests-" + uuid.uuid4().hex)
os.environ.update(native.environment(run))
tempfile.tempdir = str(run)
mode = sys.argv.pop(1)
if mode == 'homing':
    native.threats_python()(run)
elif mode == 'threats':
    native.select(run, "native", native.OUTPUT / "p18-threats", native.THREATS)
print(mode, run.name, flush=True)
unittest.main(module=None)
'@ | & $exe -B - $mode @targeted
    if ($LASTEXITCODE) {throw "Failed on $exe $mode"}
}
```
