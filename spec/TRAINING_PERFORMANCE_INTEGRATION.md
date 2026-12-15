# Phase 23 — Integrated Python training

2026-12-14 · Started clean at `d2cd168a`. Keep the exact observation
reads from phase 9 and the headless effects setter from phase 19.
The last accepted control (`326fe4f9`) and the selected version have
identical `src/` trees. Phases 20–22 left no production changes.
Keep PPO version 4 and game key `158103aebe401671`. No production
switch, binary, extra runtime or compiler won. The private experiments
remain under `work/ppo/` for reproduction.

## Decisions

| Route | Decision and evidence |
| --- | --- |
| [Pinned installations](TRAINING_PERFORMANCE_SETUP.md) and [replay](TRAINING_PERFORMANCE_PROGRESS.md#phase-6--make-learning-and-resume-repeatable) | Keep the two interpreters, seeded learner streams and game-bound states. Never transfer an active run between devices or games. |
| [Unmodified Cython](TRAINING_PERFORMANCE_CYTHON.md) | Reject. The combined build saved 1.84% on Mixed Yehat with an interval including a loss. |
| [Python reads](TRAINING_PERFORMANCE_PYTHON.md) | Keep. Exact finite scalars and vectors, 1.58% median saving on ten Yehat pairs with no dependency cost. |
| [Wrapped geometry](TRAINING_PERFORMANCE_GEOMETRY.md) | Reject. Even a one-ULP distance difference changed decisions near thresholds. |
| [Identity](TRAINING_PERFORMANCE_PROGRESS.md#phase-11--select-one-backend-safely-and-identify-the-game) | Keep the process and worker identity checks. Release and continuation depend on this protection. |
| [Typed slots](TRAINING_PERFORMANCE_SLOTS.md), [NumPy and Numba](TRAINING_PERFORMANCE_ARRAYS.md) | Reject. Typed slots lost 0.354 s per batch. NumPy lost on dense groups and Numba added startup and memory costs. |
| [Narrower arithmetic](TRAINING_PERFORMANCE_PRECISION.md) | Reject. Changed gravity and Original decisions. |
| [Masks](TRAINING_PERFORMANCE_MASKS.md) and [sweeps](TRAINING_PERFORMANCE_SWEEPS.md) | Keep Python. Mask saving of 2.39% missed the 5% toolchain guide. Sweeps lost 0.15%. |
| [World](TRAINING_PERFORMANCE_WORLD.md) | Inconclusive. Both alternatives' intervals included a loss. |
| [Coded predictions](TRAINING_PERFORMANCE_THREATS.md) | Reject. Python saved 1.47% and typed predictions saved 2.63% across three batches. |
| [Original and effects](TRAINING_PERFORMANCE_ORIGINAL.md) | Leave Original alone. Keep suppression of cosmetic thrust markers in the arena, saving 5.31% on Mixed Yehat with the observation change already enabled. |
| [Worker counts](TRAINING_PERFORMANCE_WORKERS.md) and [recording](TRAINING_PERFORMANCE_RECORDING.md) | Keep 24 workers here, one BLAS thread per worker, list and stack recording and ordered process returns. Buffer saving of 0.51% was uncertain. |
| [Teacher reuse](TRAINING_PERFORMANCE_LEARNER.md) | Reject. CPU saved 5.97% but the next pilots changed decisions across the entire follow-up panel. CUDA showed no iteration win. |

There is no expensive optional component in the selected path. The
phase 19 comparison removes the effects change alone. Restoring just
R's observation reader on today's simulator gave Quick pairs of
7.211/6.935, 7.044/6.940 and 7.054/6.943 s, old / selected. Keeping
the read change saved 1.57% (95% interval 1.47–3.83%) with effects
already suppressed. Each arm also reproduced three trained-copy jobs
outside the timer. The combined result below comes directly from R.

## Comparison conditions

Windows x64, i9-12900K with 16 physical cores and 24 logical processors,
64 GiB installed, RTX 3090 with 24 GiB, driver 610.88. CPython 3.15.3,
pygame-ce 2.5.8, NumPy 2.5.5 and Torch 2.15.0 CPU or cu132. The
16-thread learner runs in the parent. Workers use compact assets,
below-normal priority, high QoS and one BLAS thread. Python float64
simulation, float32 networks and float16 trajectory storage. Harm 4,
64 headings, 24 ticks/s, five asteroids, 20% high-speed training
starts, 682 inputs (schema 15) and 24 actions (schema 1).

The [comparison driver](../work/ppo/performance_integration.py) starts
an interpreter in each checkout. Each uses its own workers, temporary
directories, data root, pilots, schedule, pool, checks and save files.
Each regenerates the sampled opponents and delays and verifies the
frozen pilot bytes. The E0 fixture hash begins `0f7d29c6744181db`.
R is [phase 7](TRAINING_PERFORMANCE_REFERENCE.md) at `92864bba`,
game key `67e832e04c13d72b`. Its state version predates game-bound
pools. Both arms check their own checkpoint inventories. The ready
plans, starting weights, optimizers, scores and exploiter plans from
phases 7 and 20 match within each device. No state conversion.

### Replay and combat

The [combat diagnostic](../work/ppo/performance_combat.py) compares
the compact arena at 24 Hz with the regular simulation at 24, 48, 72,
96 and 120 Hz. Every ship flies once on each side per rate, starting
from matching active states with fixed controls across the arena seam.
Each tick compares ordered gameplay objects, hull sizes, random state
and both raw observations. Exclude only visual effects and thrust
markers. Sample the lethal tick before replacement and game aftermath
take different paths. All 125 comparisons matched over 10,065 ticks,
50 ending at first death and 75 at 120 ticks. Both installations
returned `e5d52985f0cfa05c`.

A separate regression puts an asteroid on a replacement during entry.
The compact and full runs agree through protection, activation and
resumed tracking with effects off and on. The audio, entry, visibility,
rebirth and asteroid suites cover the independent toggles and waits.

The private runner's automatic selection reported the absent geometry
build and chose Python. Two single-worker Quick repeats took 6.873 and
6.928 s with the phase 7 digest `b1264d8b88f61009`, including raw
inference traces. Forcing native with no build failed before dispatch
with `Forced native backend unavailable`. Ordinary play and training
always use Python. They do not perform this private probe.

| Panel | Fights | Ticks | Trainable samples | Verification digest |
| --- | ---: | ---: | ---: | --- |
| Quick | 32 | 7,680 | 7,175 | `937cf270fa76de4d` |
| Coverage | 675 | 810,000 | 750,729 | `86da491949641625` |
| Long | 32 | 153,600 | 141,660 | `7397ef74d7085f89` |

Each row repeated exactly with 24 fresh workers, the same workers
warm, reverse submission, a second interpreter hash seed (83 after 17)
and one worker with a real abandoned fight and retry. The verification
digest includes extra deployment, copy, student, taken-harm and trace
cases, 47, 684 and 47 total cases per pass respectively. All 25
Coverage and both Long batch digests matched the independent R runs.
Coverage used all 625 ordered pairs against Coded at seed 112345,
rotating cells, plus one Original and one neural pairing for every
hull on both sides. No change to the encoded observations, actions,
rewards, life ends, quiet cost or bootstrap at 4,800 ticks on Long.
The [phase 21 repeated Long runs](TRAINING_PERFORMANCE_RECORDING.md)
also checked allocation release. Longer-term worker cache growth remains
unmeasured.

The additional Mixed draw used the same pilot bytes with seed base
141700. All three batches matched R, including 313 Coded, 135 Original
and 452 neural opponents. Yehat, Orz and Slylandro recorded 348,287,
341,223 and 347,492 samples. The paired signature was `b8f01ec131e79dcb`.
The initial empty-pool run also matched (336,397 samples). These were
correctness runs alongside other work. In particular the overlapping
Empty pair took 60.27/64.81 s, so we repeated Empty in isolation.

The small learner replay ran a real four-fit copy, three critic
warmups, an interrupted check, restart on two workers after four and
another policy update from both reloaded Adam states. The interrupted
update left the last save intact. CPU `14763369197f018d` and CUDA
`10d866553dc0e3a4` each matched the phase 20 replay. The one-thread
CPU probe changed both networks and optimizers. Keep learner thread
settings fixed on resume. For the full-size copies in the phase 7
and 20 checkpoint generators, all nine recorded batches, all four
fits' seeds, sample counts, losses and pilot hashes and all three
warmup plans and updates matched within each device.

## Combined fight speed

Times below are seconds, R / selected. AB then BA in fresh processes,
repeated for five pairs with no omissions on Mixed and Learn. The
estimates use medians of paired ratios. Intervals resample whole pairs
10,000 times with seed 131700. With five observations the 95% intervals
span the observed range. These are small samples on one machine.

Mixed uses 24 workers, seeds 131700–131702 and all 25 opponents in
four starting conditions per seed. All 900 fights, 1,080,000 ticks
and 1,040,166 trainable decisions matched in every run. The total
is the sum of dispatch times within each run, excluding startup.

| Trainee | Five paired dispatch times | Time saved (95% interval) | Throughput gain |
| --- | --- | ---: | ---: |
| Yehat | 41.807/38.526, 41.524/38.771, 41.509/38.595, 41.741/39.869, 41.467/38.860 | 6.63% (4.48–7.85%) | 7.10% |
| Orz | 51.283/41.725, 51.305/41.585, 50.642/41.847, 51.402/41.605, 50.811/41.640 | 18.64% (17.37–19.06%) | 22.91% |
| Slylandro | 38.138/35.548, 37.307/35.549, 37.598/35.490, 37.680/35.839, 37.521/35.815 | 4.89% (4.55–6.79%) | 5.14% |
| Total | 131.228/115.798, 130.137/115.904, 129.749/115.932, 130.823/117.313, 129.798/116.314 | **10.65%** (10.33–11.76%) | 11.92% |

| Trainee | Samples | Median seconds | Frames/s | Decisions and samples/s | Fights/s | Finish spread |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Yehat | 348,727 | 41.524/38.771 | 8,670/9,285 | 8,398/8,995 | 7.23/7.74 | 1.92/1.72 |
| Orz | 343,171 | 51.283/41.640 | 7,020/8,646 | 6,692/8,241 | 5.85/7.20 | 3.65/2.67 |
| Slylandro | 348,268 | 37.598/35.549 | 9,575/10,127 | 9,263/9,797 | 7.98/8.44 | 1.62/1.50 |
| Total | 1,040,166 | 130.137/115.932 | 8,299/9,316 | 7,993/8,972 | 6.92/7.76 | — |

Startup before warmup took 0.94/1.17 s and 5.28/5.15 s including
warmup. Peak working sets reached 1,102/1,101 MiB for the parent and
486/489 MiB for the largest worker. Summed worker peaks reached
10,412/10,337 MiB. None of the ship medians regressed.

All three batch digests matched the original installation's E0 Mixed
run. The selected median was 15.13% below E0's single 136.597 s
observation. This unpaired comparison
includes dependency changes. The phase 19 selected Yehat median
was 38.802 s, within 0.1% of this run. Neither historical timing
enters the paired estimates.

The isolated Empty screen at 24 workers took 37.753/33.222,
35.602/33.183 and 35.466/32.793 s. Median paired saving 7.54%
(6.79–12.00%), throughput gain 8.15%. Each 360,000-tick batch
returned digest `8e1317574180e095`. Median rates were 10,112/10,849
frames, 9,449/10,138 decisions and samples and 8.43/9.04 fights per
second. Tail 1.55/1.31 s, warm startup 4.83/4.65 s and peak parent
1,082/1,079 MiB, largest worker 438/432 MiB.

## Whole iterations

Each Learn run restored the private post-warmup Yehat at iteration 3
and flew 300 jobs with 360,000 frames at seeds 100030–100032. All drew
91 Coded, 40 Original and 169 neural opponents. A real policy and critic
update and save are inside the iteration timer. CUDA was synchronized at
timing boundaries. Dispatch ends with ordered return of the last fight.

| Device | Paired iteration seconds | Time saved (95% interval) | Throughput gain |
| --- | --- | ---: | ---: |
| CPU | 81.611/79.830, 81.942/80.113, 81.661/80.003, 81.811/79.501, 81.528/80.192 | **2.18%** (1.64–2.82%) | 2.23% |
| CUDA | 37.942/35.654, 37.850/36.233, 38.211/36.533, 37.409/36.250, 37.529/36.404 | **4.27%** (3.00–6.03%) | 4.46% |

| Device | Median iteration | Dispatch | Paired dispatch saving (95% interval) | Update | Save |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 81.661/80.003 | 34.635/33.053 | 4.98% (3.78–5.30%) | 47.091/46.992 | 0.054/0.064 |
| CUDA | 37.850/36.250 | 34.739/33.113 | 4.68% (3.38–6.54%) | 3.037/3.076 | 0.057/0.064 |

Median dispatch rates count one trainable sample per trainee decision.
Tail is the median spread in final worker finishes. Memory is peak
working set in MiB, parent and largest individual worker. The summed
individual worker peaks reached 8,365 MiB. They need not coincide.
CUDA peaked at 926 MiB allocated on device in both arms.

| Device | Samples | Frames/s | Samples/s | Fights/s | Tail | Startup including warmup | Peak parent | Peak worker |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 352,034 | 10,394/10,891 | 10,164/10,650 | 8.66/9.08 | 1.30/1.23 | 4.62/4.55 | 1,812/1,811 | 458/471 |
| CUDA | 352,359 | 10,363/10,872 | 10,143/10,641 | 8.64/9.06 | 1.30/1.21 | 4.62/4.65 | 2,656/2,657 | 456/447 |

Within each device the ordered fights, losses, scores, weights and
optimizers reproduced the previous accepted control and R on every
run. CPU update digest `94e50750bd1e8564`, CUDA `dfcf2b19fd734ecc`.
The [phase 22 control](TRAINING_PERFORMANCE_LEARNER.md) took 80.379 s
and 36.498 s respectively. Those are historical observations, excluded
from the paired estimates.

### Separate costs and a planning estimate

The first pair also ran uncached and reopened disk checks, one real
critic-only exploiter iteration and a pause during another batch. The
uncached check flew 200 baseline and 200 pilot deployments. The cached
one flew just the 200 pilot deployments. Within each arm the evaluations
matched. Across games compare actual ordered deployment results because
the check identity includes the game. All matched, as did exploiter
digests `2a8a964243adef14` on CPU and `b0f5ef6a30d00f3b` on CUDA.
Copy times are the full phase 7 and 20 preparations less diagnostic
recording, including the copy check. These are separate single
observations, with no paired speed claim.

| Device | Copy | Cold check | Cached check | First exploiter | Pause request to return |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 355.86/364.16 | 23.23/21.41 | 11.27/10.63 | 59.36/57.47 | 0.124/0.125 |
| CUDA | 163.91/147.55 | 23.18/21.43 | 11.39/10.68 | 41.34/39.40 | 0.110/0.128 |

Of the CUDA pause difference, 14 ms was time until the next poll.
Rechecked by interrupting the Mixed Yehat batch five times per
checkout on 24 warm workers, each followed by a successful retry
of the first fight (`97fc6c958066f371`). Median request to return
was 111/110 ms, including polling. Median time after detection was
35/31 ms. No repeatable slowdown.

For a **single Yehat cost estimate**, use one copy, 200 main iterations,
a check every ten (one cold and 19 cached) and two 30-iteration exploiter
phases at iterations 30 and 180. Sum the copy, 200 median iterations,
the 20 checks and 60 first-exploiter timings, then divide by 3,600.
CPU gives 5.691/5.566 h, about **0.125 h saved**. CUDA gives
2.904/2.774 h, about **0.130 h saved**. This extrapolates one
post-warmup checkpoint to every main iteration, including warmup, and
one critic-only slice to later exploiters. It omits rotating panels,
evolving pools, separate startup, pauses, final evaluation, other ships
and release work. It is a subtotal for budgeting. No fleet was timed.

Both arms use the upgraded stack. Extra installation and compilation
time for the selected Python changes is zero. Break-even on these
iterations is therefore 0 / 0.0218 = 0 CPU seconds and 0 / 0.0427 = 0
CUDA seconds. The earlier environment upgrade and future packaged builds
are outside this comparison. Their break-even against E0 is unmeasured.

## Setup and rollback

Use the [pinned setup](TRAINING_PERFORMANCE_SETUP.md#active-environments).
No additional setup for either winning change. Set `STARAI_DATA_DIR`
to a fresh directory before launching a new training run. Keep that
directory and installation together for resume. To return to the
previous accepted source use a separate checkout of `326fe4f9`. For
the original deterministic control use `92864bba` with its own private
data and version 3 inputs. Check the actual game fingerprint before
reusing training data. Preserve the current installations and user
files. The environment rollback procedure is in the setup report.
No fleet restart, release selection or application build was performed.

## Reproduction

Use fresh IDs from the repository root. Reuse the
[E0 fixtures](TRAINING_PERFORMANCE_PROGRESS.md#reproduce-e0),
[phase 7 inputs](TRAINING_PERFORMANCE_REFERENCE.md#reproduce-r) and
[phase 20 inputs](TRAINING_PERFORMANCE_WORKERS.md#reproduction).
For a new installation regenerate both sets of inputs in their
respective checkouts, keeping the four trees per device separate under
the main performance directory. Use no OMP, MKL or OpenBLAS overrides.

```powershell
$base = 'work\measurements\ppo\performance'
$py = '.\.venv\Scripts\python.exe'
$cpu = '.\.venv-cpuai\Scripts\python.exe'
$f = "$base\e0-quick\fixtures"
$r = '.worktrees\p23-r'
git worktree add --detach $r 92864bba
if ($LASTEXITCODE) { throw 'Use a new reference directory' }
```

Git checked out LF endings on this machine. The original R tree
contained CRLF and mixed endings. Its fingerprint initially began
`7850b896`. For the **new detached checkout only**, the following
restores those line endings from matching local files or the recorded
Python hashes. The resulting R tree has an empty Git diff and exactly
the recorded game hash. Never bypass checkpoint validation if the
bytes still differ.

```powershell
@'
from pathlib import Path
import hashlib, json
r = Path('.worktrees/p23-r')
m = json.loads(Path('work/measurements/ppo/performance/p7-input-cuda/manifest.json').read_text())
for p in (r/'src').rglob('*'):
    if not p.is_file() or p.suffix not in ('.py', '.ini', '.json'):
        continue
    f = p.relative_to(r)
    raw, live = p.read_bytes(), f.read_bytes()
    data = live if raw == live.replace(b'\r\n', b'\n') else raw
    if f.suffix == '.py':
        h = m['source']['files'][f.as_posix()]
        if hashlib.sha256(data).hexdigest() != h:
            data = raw.replace(b'\n', b'\r\n')
        assert hashlib.sha256(data).hexdigest() == h, f
    if data != raw:
        p.write_bytes(data)
'@ | & $py -B -
if ($LASTEXITCODE) { throw 'Check reference file hashes' }
```

Run the source checks. The intentional missing-native failure can be
reproduced by replacing `auto` with `native` and changing the run ID.

```powershell
& $py -B -m work.ppo.training_performance --panel quick --backend auto --workers 1 --repeats 2 --run-id p23-auto-quick --fixtures $f
foreach ($panel in 'coverage','long','quick') {
    & $py -B -m work.ppo.training_performance --panel $panel --verify --backend python --workers 24 --run-id "p23-verify-$panel" --fixtures $f
    if ($LASTEXITCODE) { throw "Replay failed on $panel" }
}
foreach ($device in 'cuda','cpu') {
    $exe = if ($device -eq 'cpu') { $cpu } else { $py }
    & $exe -B -m work.ppo.performance_learning --device $device --workers 4 --pairs 1 --run-id "p23-restart-$device"
    if ($LASTEXITCODE) { throw "Restart failed on $device" }
    $id = if ($device -eq 'cpu') { 'p23-combat-cpu' } else { 'p23-combat' }
    & $exe -B -m work.ppo.performance_combat --run-id $id
    if ($LASTEXITCODE) { throw "Combat failed on $device" }
}
$compare = 'work.ppo.performance_integration'
& $py -B -m $compare --reference-root $r --panel held --pairs 1 --workers 12 --fixtures $f --run-id p23-held
& $py -B -m $compare --reference-root $r --panel empty --pairs 1 --workers 24 --fixtures $f --run-id p23-empty
```

For independent R replays run its original runner. Compare every ship's
digest with `batches` in the selected verification records.

```powershell
$exe = (Resolve-Path $py).Path
$data = (Resolve-Path $base).Path
Push-Location $r
try {
    foreach ($panel in 'coverage','long') {
        & $exe -B -c "import sys,os,tempfile;from pathlib import Path;from types import SimpleNamespace;from work.ppo import training_performance as runner; base=Path(sys.argv[1]);panel=sys.argv[2];run=base/('p23-reference-'+panel);os.environ.update(runner.environment(run));tempfile.tempdir=str(run);runner.benchmark(run,SimpleNamespace(panel=panel,fixtures=base/'e0-quick/fixtures',backend='python', workers=18, verify=False, repeats=1,ship=None))" $data $panel
        if ($LASTEXITCODE) { throw "Failed $panel" }
    }
} finally { Pop-Location }
```

Run timings separately on an idle machine. Each arm starts a new pool
and warms it before dispatch. Learn uses a fresh copy of the private
checkpoint after three warmups and replays a smaller update first.

```powershell
& $py -B -m $compare --reference-root $r --panel mixed --workers 24 --pairs 5 --fixtures $f --run-id p23-mixed
& $py -B -m $compare --reference-root $r --panel empty --workers 24 --pairs 3 --fixtures $f --run-id p23-empty-timed
foreach ($device in 'cuda','cpu') {
    $exe = if ($device -eq 'cpu') { $cpu } else { $py }
    & $exe -B -m $compare --reference-root $r --panel learn --device $device --workers 24 --pairs 5 --input "$base\p7-input-$device" "$base\p20-input-$device" --warmup "$base\p6-$device" "$base\p20-reference-$device" --run-id "p23-learn-$device"
    if ($LASTEXITCODE) { throw "Learn failed on $device" }
}
& $py -B -c "import subprocess; from work.ppo.probe_environment import new_run; (new_run('p23-control')/'observation.py').write_bytes(subprocess.check_output(['git','show','92864bba:src/training/observation.py']))"
& $py -B -m work.ppo.performance_compare --run-id p23-reads --observation "$base\p23-control\observation.py" src\training\observation.py --fixtures $f --panel quick --workers 1 --pairs 3 --profile "$base\p19-serial"
```

For the cancellation recheck run the following from the same shell.

```powershell
$probe = @'
import json, os, sys, tempfile, statistics
from pathlib import Path
from types import SimpleNamespace
from work.ppo import performance_learn as learn, training_performance as runner
base = Path(sys.argv[1])
run = base / ('p23-pause-' + sys.argv[2])
os.environ.update(runner.environment(run))
tempfile.tempdir = str(run)
runner.check_paths(run)
from work.ppo import performance_inputs as inputs, performance_records as records
from src.training.ppo import rollout, trainer
f, frozen, selection = inputs.prepare(run, base / 'e0-quick/fixtures')
args = SimpleNamespace(panel='mixed', backend='python', workers=24, repeats=5)
info = records.manifest(run, args, f, frozen, selection, ('Yehat',))
jobs = inputs.replay_jobs(run / 'pilots', info['jobs'])
runner.write_json(run / 'manifest.json', info)
(run / 'workers').mkdir()
expected = json.loads((base / 'e0-mixed/repeat-1/Yehat.json').read_text())[0]['digest']
rows = []
with runner.pool_for(run / 'workers', 24, jobs) as (pool, cold):
    runner.write_json(run / 'startup.json', cold)
    for i in range(5):
        row = learn.pause(pool, jobs)
        results = pool.fly(rollout.rollout, jobs[:1], lambda: False)
        row['retry'] = records.fight_record(jobs[0], results[0])['digest']
        assert row['retry'] == expected
        rows.append(row)
assert not trainer.game_changed()
(run / 'runs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
summary = 'Median request to return and time after detection ' + str([statistics.median(r['request_to_return']-r['poll_delay']*i for r in rows) for i in (0,1)])
(run / 'summary.md').write_text(summary)
print(summary)
'@
$exe=(Resolve-Path $py).Path
$data=(Resolve-Path $base).Path
Push-Location $r
try {
& $exe -B -c $probe $data reference
if ($LASTEXITCODE) {throw 'Reference failed'}
} finally { Pop-Location }
& $exe -B -c $probe $data selected
if ($LASTEXITCODE) {throw 'Selected failed'}
```

### Tests and private evidence

Both installations passed 251 targeted tests each and full source
discovery. The 217 files under the existing player and pilot roots
kept their names, sizes and modification times. No skips or packaging.
Run the targeted tests and full suite in a fresh shell using the same
`$base`, `$cpu` and `$py` values above. Leave the test directory off
the module path during discovery.

```powershell
$env:SDL_VIDEODRIVER=$env:SDL_AUDIODRIVER='dummy'
$env:PYGAME_HIDE_SUPPORT_PROMPT='1'
function Set-TrainingTestDirectory($name) {
$env:TEMP=$env:TMP=$env:TMPDIR=(New-Item -ItemType Directory -Path "$base\$name" -ErrorAction Stop).FullName
$env:STARAI_DATA_DIR=(New-Item -ItemType Directory -Path "$env:TEMP\data" -ErrorAction Stop).FullName
}
$env:PYTHONPATH=(Resolve-Path tests).Path
$targeted = 'test_training_performance test_training_performance_reference test_training_performance_geometry test_training_gameplay test_asteroid_spawning test_warp_visibility test_battle_entry test_baseline_arena test_ppo_training test_ppo_league test_slylandro'.Split(' ')
foreach ($mode in 'cuda','cpu') {
$exe=if($mode -eq 'cpu'){$cpu}else{$py}
Set-TrainingTestDirectory "p23-targeted-$mode"
& $exe -B -m unittest @targeted
if ($LASTEXITCODE) {throw "Tests failed on $mode"}
}
$env:PYTHONPATH=$null
foreach ($mode in 'cuda','cpu') {
$exe=if ($mode -eq 'cpu'){$cpu}else{$py}
Set-TrainingTestDirectory "p23-suite-$mode"
Write-Output "Full suite $mode"
& $exe -B -m unittest discover -s tests
if ($LASTEXITCODE) {throw "Tests failed on $mode"}
}
```

Manifest SHA-256 prefixes below identify the runs under
`work/measurements/ppo/performance/`. In paired runs see each arm's
manifest for its own revision, diff, exact command and file hashes.
R used an empty Git diff with the restored file bytes. The initial
R preflight exposed the line-ending difference. An early command
that replaced Git's process configuration failed before R dispatch.
Reran with the inherited configuration and a fresh output directory.

| Run after `p23-` | Manifest | Run after `p23-` | Manifest |
| --- | --- | --- | --- |
| auto-quick | `010472486ecfb6a0` | verify-quick | `f762dfbaaf1704a9` |
| verify-coverage | `1adddc8b222dc3cd` | reference-coverage | `1020dcf9e21181b6` |
| verify-long | `45a3a2439d3ea3c6` | reference-long | `62f4d712c58fd102` |
| combat | `164c241b7ea3e91c` | combat-cpu | `d70439450c7e5493` |
| restart-cpu | `5b633fa5defbc400` | restart-cuda | `d50eef0b49b05323` |
| held | `1769f1d506f13e07` | empty | `a76ac5f098c5d3c4` |
| mixed | `010e404f88c1d3fe` | empty-timed | `ef0ed30b560b36db` |
| learn-cpu | `81c2af83351a44f6` | learn-cuda | `28812abf0e45b50e` |
| pause-reference | `2833d355b70120aa` | pause-selected | `1b48875b5ca0d514` |
| reads | `7a16851d2d885244` | | |
