# Phase 19 — Original decisions and headless thrust

2026-12-14 · Started clean at `8e335fc7`. **Use the existing effects
setter in the headless arena.** This cut median paired dispatch time
by 5.31% on Mixed Yehat and 15.14% on Quick. Normal play keeps
its effects. All measured fights reproduced the control's training
samples, actions and rewards.

## Choosing the change

The [phase 15 profile](TRAINING_PERFORMANCE_MASKS.md) still describes
the Python control. All 12 jobs together took 45.083 profiled seconds.
Original used 0.237 s exclusively (0.53%). Its four geometry functions
below accounted for just 0.032 s (0.071%). Even a twofold improvement
in those functions would save about 0.035% of the profiled time.

The table also shows a separate profile of the five 1,200-tick fights
below, including three with Original opponents. This deliberately
overrepresents Original relative to the 15% expected in Mixed. Times
are exclusive seconds. The geometry file totals already include
the four functions listed beneath them.

| Original code | Earlier 12 | Focused control | Focused candidate | Focused calls per arm |
| --- | ---: | ---: | ---: | ---: |
| `cyborg.py` | 0.1682 | 0.1492 | 0.1488 | |
| `ships.py` | 0.0104 | 0.0145 | 0.0146 | |
| `__init__.py` | 0.0182 | 0.0146 | 0.0142 | |
| `geometry.py` | 0.0400 | 0.0443 | 0.0445 | |
| ↳ `bearing_after` | 0.0036 | 0.0027 | 0.0028 | 3,402 |
| ↳ `intercept` | 0.0084 | 0.0100 | 0.0102 | 26,414 |
| ↳ `contact` | 0.0063 | 0.0076 | 0.0074 | 19,673 |
| ↳ `can_hit` | 0.0135 | 0.0148 | 0.0149 | 3,363 |

Following the phase 19 provision for a small Original share, I chose
one change that reduces work for both viewers. The largest single
game function in the earlier profile was `build_observation_context`
at 1.944 exclusive seconds (4.31%), or 8.107 s including all callees
(17.98%). Halving the latter would save about 9% of profiled time.
D17 already shares each frame context between the pilots.

[BattleSimulation](../src/Battle/battle.py) binds the initial ships
while effects are enabled. The [arena](../src/training/baseline/arena.py)
then set the flag only on the simulation. This suppressed explosions
and disabled effects on future replacements, but the starting ships
and their Orz marines could still generate thrust markers. Each marker
lasts half a second. It has no collision role, observation slot or
reward event. The world still updated it, classified it twice per tick
and included it in the object count used to select the collision path.

Using `set_visual_effects_enabled(False)` sets all three flags together.
Acceleration and marine steering still run. Live battles retain their
usual defaults. The change applies to headless rollouts, copies and
checks.

## Matched gameplay

The [focused runner](../work/ppo/performance_original.py) uses the
same frozen Mixed jobs in separate processes. Each compact worker
replayed the fight once with diagnostics and once under cProfile.
The diagnostic recorded frame zero and every tick after it. For this
comparison only, the [trace](../work/ppo/performance_replay.py) counts
exact `ThrustMarker` instances separately before assigning object
numbers. Normal verification still records every object.

| Mixed index | Trainee vs opponent | Pilot | Marker appearances / peak | Samples | Contacts | Ledger entries | Gameplay digest |
| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| 154 | Yehat vs Orz | Original | 72,197 / 107 | 1,025 | 27 | 1,630 | `9e31c9d1ffdc79ff` |
| 163 | Yehat vs Pkunk | Original | 3,582 / 11 | 1,060 | 28 | 1,818 | `9e2b830bea564024` |
| 280 | Yehat vs Yehat | Original | 6,240 / 8 | 1,200 | 18 | 1,665 | `4305c018bedee236` |
| 60 | Yehat vs Earthling | Neural | 5,709 / 7 | 1,200 | 23 | 1,776 | `7625e3aa4b5f9111` |
| 337 | Orz vs Chmmr | Neural | 95,551 / 108 | 1,200 | 49 | 2,012 | `0bce56384061d451` |

A marker counts once per frame it appears. The candidate had zero in
every fight. All gameplay digests matched, including both players'
raw observations before standardization, proposed and guarded actions,
ordered contacts and events, recorded object fields and random states.
Active trainee frames matched the 5,685 samples. All five PPO records
also matched across the traced and profiled passes, including harm,
quiet cost, life boundaries and bootstrap inputs.

Each arm replayed its 3,600 frozen Original decisions with a fresh
side-two controller seeded from the real battle key. The two input
sequences, raw action indices, memory fields and private RNG states
matched exactly. Pkunk advanced the stream on 128 decisions. Original
always saw delay zero despite the opponent delay draws of 9, 2 and 6.
These three traces had no mid-fight reset. A separate test
resets Pkunk between draws and detects a changed action, memory or
random state. The Original and battle AI suites also check both sides.

| Five focused jobs | Control | Candidate |
| --- | ---: | ---: |
| Objects processed across 6,005 contexts | 265,705 | 82,426 |
| Context construction, self s | 0.930 | 0.366 |
| Context construction, including callees s | 3.922 | 1.443 |
| World frame snapshots, self s | 0.484 | 0.250 |
| World updates, self s | 0.236 | 0.100 |
| Original decisions, including callees s | 0.640 | 0.645 |
| All profiled functions, self s | 18.880 | 14.085 |

These are diagnostic times. The difference in the object count was
exactly the 183,279 marker appearances. Removing them also saved time
outside observation encoding. The two Orz fights accounted for most
of those appearances. This sample is unsuitable for estimating typical
batch speed.

## Paired fight timings

A fresh Python control ran Quick twice in 8.227 and 8.207 s.
The [comparison runner](../work/ppo/performance_compare.py) then
alternated control first and candidate first. Each arm used its own
interpreter and pool, checked the private module origin and SHA-256
in the parent and every warmed worker and regenerated the seeded jobs
and pilot hashes. Timers cover dispatch through the final ordered
return. All pairs are included. Intervals use 10,000 bootstrap draws
of whole pairs with seed 131700. With these small samples the 95%
interval spans the observed range.

| Panel | Paired seconds, control / candidate | Median time saved | 95% interval | Throughput gain |
| --- | --- | ---: | ---: | ---: |
| Quick | 8.106/6.963, 8.077/6.820, 8.045/6.827 | 15.14% | 14.09–15.55% | 17.84% |
| Mixed Yehat | 42.340/38.977, 39.853/38.957, 40.748/38.472, 40.279/38.512, 40.979/38.802 | **5.31%** | 2.25–7.94% | 5.61% |

Each Quick run had one worker, 32 fights, 7,680 frames and 7,175
trainable samples. Median times were 3.292/2.993 s on Yehat and
4.799/3.844 s on Orz. Every Quick run also replayed three trained
Yehat fights outside the timer. Mixed used 24 workers and 300
Yehat fights against all 25 hulls with four starting cells, seeds
131700–131702 and 1,200 ticks per fight. All 360,000 frames and
348,727 trainable samples matched. Every trainee decision produced
one sample.

Rates use the median elapsed time for each arm. Startup includes
warmup. Tail measures the spread of workers' last finishes. Memory
is the maximum for the parent and the largest individual worker.

| Run | Median s | Frames/s | Samples/s | Fights/s | Startup s | Tail s | Peak parent / worker MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quick control | 8.077 | 951 | 888 | 3.96 | 0.785 | 0 | 642.1 / 133.2 |
| Quick candidate | 6.827 | 1,125 | 1,051 | 4.69 | 0.766 | 0 | 641.2 / 133.1 |
| Mixed control | 40.748 | 8,835 | 8,558 | 7.36 | 5.292 | 1.944 | 1,098.0 / 456.9 |
| Mixed candidate | 38.802 | 9,278 | 8,987 | 7.73 | 5.102 | 1.709 | 1,098.9 / 459.3 |

For each opponent family, sum the worker time of its jobs within
each run before pairing. These times include both pilots, physics
and accounting. Mixed jobs overlap, so their sums exceed wall time.

| Panel | Opponent | Jobs | Median worker s, control / candidate | Median time saved | 95% interval |
| --- | --- | ---: | ---: | ---: | ---: |
| Quick | Original | 11 | 2.231 / 1.860 | 15.55% | 14.97–17.18% |
| Quick | Neural | 10 | 2.453 / 1.983 | 19.16% | 18.00–19.61% |
| Quick | Coded | 11 | 3.355 / 2.959 | 11.79% | 10.79–12.03% |
| Mixed | Original | 44 | 123.938 / 117.403 | 5.56% | 2.06–9.37% |
| Mixed | Neural | 151 | 529.406 / 502.318 | 5.22% | 2.80–7.97% |
| Mixed | Coded | 105 | 305.190 / 291.969 | 4.61% | 1.16–7.30% |

**Decision.** Keep the setter. The median paired saving was 2.177 s
per Mixed batch. It cleared the 2% guide, with gains in all five
pairs across both orders and all three opponent families. Peak memory
changed by less than 1%. [Earlier A/A variation](TRAINING_PERFORMANCE_REFERENCE.md#repeatability-and-timing-noise)
was large enough to explain some individual pairs. The five-pair
result, the repeatable Quick gain and the reduction in actual work
support adoption. No estimate here for a whole iteration, another
trainee's full batch or fleet training.

## Replay and source verification

All 3,192 timed fight records matched across arms. Quick, including
its raw traces, retained digest `b1264d8b88f61009`. The Mixed batch
digest was `12ceb702d1719304`. All 246 warmed comparison workers
matched the requested modules and reported single-thread settings.

The final Python game key changed from `549571831a086b11` to
`158103aebe401671`. PPO version 4 continues to isolate incompatible
scores, schedules, pools, resume state and cached checks. Existing
playable pilots are untouched. Use fresh training data for a new run.
For rollback restore the arena at `8e335fc7` and recheck the game
identity before using saved training state.

The standard 47-case digest changed from `ee83a3643d4ae2e8` to
`937cf270fa76de4d` because it includes cosmetic objects. The new
digest repeated on four workers cold, warm and reversed, with hash
seeds 17 and 83 and on one worker. A real abandoned fight matched on
retry. To compare with `p18-verify-python`, I removed only the old
thrust marker states and closed the corresponding gaps in first-seen
reference numbers within each trace. All 236 ordered records matched,
including copy, student, deployment and optional taken harm. The 30
traces contained 9,105 marker appearances in the control and zero
with the setter.

I repeated the 12-job worker profile with the adopted source and the
same trained copy as `p15-serial`. Every instrumented pass matched the
earlier fight records (combined digest `f2a2c0084505dd84`).

| Profile measure | Phase 15 | Phase 19 |
| --- | ---: | ---: |
| Objects processed across 14,411 contexts | 534,083 | 193,570 |
| Context construction, exclusive s | 1.944 | 0.842 |
| Context construction, including callees s | 8.107 | 3.344 |
| Median sampled peak bytes per context | 3,576 | 3,192 |
| World bookkeeping, exclusive s | 2.804 | 1.607 |
| Collision candidates and phases, exclusive s | 3.491 | 2.227 |
| Frames using the small mask path | 9,708 | 14,263 |
| Frames using the larger grid | 4,692 | 137 |

Fewer objects let the existing dispatcher use its small path on
99% of frames in this panel. The largest remaining individual game
functions were `_cached_geometry_value` (1.198 exclusive s) and
`logits_from_standardized` (0.945 s). Leave geometry for a separate
experiment and revisit network inference in phase 22.

The [arena test](../tests/test_baseline_arena.py) reproduced the stale
ship flag before the fix. It checks that both starting ships and a
launched marine move without leaving markers and the replacement
also has effects disabled. The [runner tests](../tests/test_training_performance.py)
check that normal traces keep markers and the focused comparison
preserves gameplay order. The [module tests](../tests/test_training_performance_cython.py)
cover private source paths and tampering.

Both private arms passed 503 targeted tests before adding the arena
regression. The final production source passed 504 targeted tests
on each pinned installation, including Original, battle AI, league,
entry, observation, event, collision, harm and the five-rate D18
combat check. Primary source discovery passed all 2,138 tests. No skips,
builds or packaged checks. All 217 protected pilot and game data
files retained their names, sizes and modification times.

## Conditions and reproduction

Windows x64, i9-12900K, 16 physical cores and 24 logical processors,
64 GiB installed. CPython 3.15.3, pygame-ce 2.5.8, NumPy 2.5.5 and
Torch 2.15.0+cu132 in the main parent. Compact CPU fight workers
requested below-normal priority, high QoS and one library thread.
Float64 simulation, float32 policy, float16 recording. The manifests
confirm 64 headings, 24 ticks/s, five asteroids, 20% high-speed starts,
harm 4, 682 inputs (schema 15) and 24 actions (schema 1). No compilation
or new dependencies.

Used the [phase 15 fixtures and trained copy](TRAINING_PERFORMANCE_MASKS.md#reproduction-and-sources)
with input digest `0f7d29c6744181db`, seed base 131700 and copy
`313448c722ddeeba`. The unmodified arena SHA-256 starts with
`07762a0b7952a5cb`, the replacement with `3d583af3c5753983`.
The private overrides had game keys `a3d50b0f4d91591d` and
`e183ff50f0cd442b`. Both versions were loaded under the ordinary
module name, with the actual loaded bytes added to the private game
identity. The final source uses the new file directly.

Each run has its own game and temporary directories under
`work/measurements/ppo/performance/`. The runners verify the frozen
inputs against fresh sampler draws in private repositories and pools
and retain module snapshots, manifests, worker records and per-job
digests. The table gives SHA-256 prefixes. The fixed run saved its
new runner separately (`a397b10e81edca6a`) before Git staging.

| Run | Manifest | Working diff |
| --- | --- | --- |
| `p19-python-quick` | `d27b9dc76d07dd95` | clean |
| `p19-fixed` | `e35fb90290bd3810` | `b683965ae13090e4` |
| `p19-quick` | `b40fd5fe3d99929d` | `ee898e25c8402f9e` |
| `p19-mixed` | `f290ce5a7c2ffbeb` | `b024b6bc759e6ede` |
| `p19-verify` | `eb3d5409dc0a5a05` | `c2c066bf18c13eee` |
| `p19-serial` | `b33b68b0ebd59153` | `c2c066bf18c13eee` |

Start in the repository root and use fresh run names. The original
commands used the source arena as A and a private one-line edit as B.
The following recovers the same two files from Git after adoption.
The underlying source identity will reflect the current checkout.
The standalone `p19-python-quick` command ran on the original checkout
before any edits.

```powershell
$base = 'work\measurements\ppo\performance'
$py = '.\.venv\Scripts\python.exe'
$f = "$base\e0-quick\fixtures"
$profileRun = "$base\p15-serial"
& $py -B -m work.ppo.training_performance --panel quick --backend python --workers 1 --repeats 2 --run-id p19-python-quick --fixtures $f
$a = "$base\p19-control\arena.py"
$b = 'src\training\baseline\arena.py'
& $py -B -c "import subprocess; from work.ppo.probe_environment import new_run; (new_run('p19-control')/'arena.py').write_bytes(subprocess.check_output(['git','show','8e335fc7:src/training/baseline/arena.py']))"
& $py -B -m work.ppo.performance_original --run-id p19-fixed --fixtures $f --arena $a $b
if ($LASTEXITCODE) {throw "Fixed replay failed"}
& $py -B -m work.ppo.performance_compare --run-id p19-quick --arena $a $b --fixtures $f --panel quick --workers 1 --profile $profileRun
if ($LASTEXITCODE) {throw "Quick failed"}
& $py -B -m work.ppo.performance_compare --run-id p19-mixed --arena $a $b --fixtures $f --panel mixed --workers 24 --pairs 5
if ($LASTEXITCODE) {throw "Mixed failed"}
& $py -B -m work.ppo.training_performance --verify --backend python --panel quick --workers 4 --run-id p19-verify --fixtures $f
if ($LASTEXITCODE) {throw "Verification failed"}
& $py -B -m work.ppo.performance_profile --run-id p19-serial --fixtures $f --copy-from $profileRun
```

Run the source checks with the same shell variables. For the initial
503-test comparisons, the loop used `'control','candidate'` with the
snapshots saved by the fixed runner, before the new arena test. It
intentionally fails on the old code. Use the final source for the
full suite.

```powershell
$env:PYTHONPATH = (Resolve-Path -LiteralPath tests).Path
$targeted = 'test_training_performance test_training_performance_cython test_training_performance_reference test_original test_battle_ai test_ppo_league test_baseline_arena test_training_gameplay test_training_observation test_perception_delay test_warp_visibility test_battle_entry test_orz_abilities test_ship_actions_characterization test_collision_pipeline test_asteroid_spawning test_ppo_training test_harm_reward test_event_reward_update'.Split(' ')
foreach ($mode in 'main','cpuai') {
    $exe = if ($mode -eq 'cpuai') { '.\.venv-cpuai\Scripts\python.exe' } else { $py }
@'
import os, tempfile, unittest, uuid, sys
from work.ppo import performance_compare as compare
run = compare.new_run('p19-tests-' + uuid.uuid4().hex)
os.environ.update(compare.environment(run))
tempfile.tempdir = str(run)
mode = sys.argv.pop(1)
if mode in ('control','candidate'):
    compare.arena_config(run, compare.OUTPUT / 'p19-fixed' / ('source-' + mode) / 'arena.py')(run)
print(mode, run.name, flush=True)
unittest.main(module=None)
'@ | & $exe -B - $mode @targeted
    if ($LASTEXITCODE) {throw "Tests failed on $mode"}
}
$env:PYTHONPATH = $null
$env:SDL_VIDEODRIVER = $env:SDL_AUDIODRIVER = 'dummy'
$env:PYGAME_HIDE_SUPPORT_PROMPT = '1'
$env:TEMP = $env:TMP = $env:TMPDIR = (New-Item -ItemType Directory -Path "$base\p19-suite").FullName
$env:STARAI_DATA_DIR = (New-Item -ItemType Directory -Path "$env:TEMP\data").FullName
& $py -B -m unittest discover -s tests
```
