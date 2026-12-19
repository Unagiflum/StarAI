# Native C++ combat investigation progress

**2026-12-19 · Investigation complete · Training released**

Read the [phased plan](TRAINING_PERFORMANCE_CPP.md) and
[repository instructions](../AGENTS.md) before continuing. This is a
separate investigation following the [completed performance study](TRAINING_PERFORMANCE_PROGRESS.md).
Python remains the reference for combat and training.

## Next session

**The grouped benchmark and analysis are complete.** The user was
notified that training can resume. Read the
[measured results and decision](TRAINING_PERFORMANCE_CPP_RESULTS.md)
first. Phase 6 identifies the measured revision and the separate
untimed Coded fix. Phase 7 gives offline reproduction steps.

**Before any benchmarking, ask the user to pause training and wait for
explicit confirmation.** Group measurements, warmups and profiling into
one prepared window where practical. Notify the user immediately when
training can resume, including if the window ends early. Record the
notification here. Plan approval is separate from a training pause.
Never carry a previous window's confirmation into a new window.

On continuation, start with these read-only checks from the repository root.

```powershell
git status --short
git log -1 --oneline
git diff --stat ad3c7afc -- src work/ppo spec/PPO_TRAINING_SPEC.md
Get-Content -Encoding utf8 spec/TRAINING_PERFORMANCE_CPP.md
```

Reconcile intervening changes with the reference. Keep generated files inside
the ignored `work/measurements/ppo/performance/cpp-<run-id>/` tree.

## Phase status

| Phase | Deliverable | Status |
| --- | --- | --- |
| 0 | Architecture review, matchup, benchmark and correctness plan | Approved |
| 1 | Isolated fixtures, masks, Python traces and first-difference tool | Implemented, see record |
| 2 | Native fight replay with recorded actions | Implemented, see record |
| 3 | Observations, rewards and learner-compatible samples | Implemented, see record |
| 4 | Live neural, Coded and Original decisions and native workers | Implemented, see record |
| 5 | General and matchup-specific release builds and parity checks | Implemented, see record |
| 6 | Paired timing, profiling and PPO controls | Complete, window closed |
| 7 | Findings, projection and roster feasibility | Report published |

## Phase 0 record

- Inspected a clean checkout at `ad3c7afc`. Reviewed the previous
  performance log, experiments and integration results. Traced
  `ShipTraining.iterate` through the worker pool, arena, battle, both
  ships, observations, controllers, ledger, pressure and learner.
  The [plan](TRAINING_PERFORMANCE_CPP.md) links the sources and evidence.
- Proposed neural Yehat versus Earthling in all three opponent modes.
  The primary target is 5× warm multicore generation through ordered
  `Fight` delivery. A one-call-per-tick diagnostic will test the cost of
  repeated language crossings independently of the combat rewrite.
- Recheck D21 reflection and D10 damage settings when preparing fixtures.
  The original performance fixtures predate these changes. The 300-job
  matchup panel will use 12 Earthling jobs from each of 25 frozen plans.
  The one-matchup result cannot establish a fleet speedup.
- Found MSVC 14.29.30133 x64 Build Tools and the installed NumPy
  OpenBLAS DLL, `npyrandom.lib`, `npymath.lib` and random headers by
  file inspection. Compiler, ABI, linkage and exact numerical behavior
  remain untested. No new dependencies are planned.
- Only this handoff and the plan were added. No application code,
  tests, requirements, pilots, saved data or active specs changed.
  No simulation, compilation, training, benchmarks or packaging ran.
  Verified all 49 local links, including 15 heading anchors, and checked
  the historical projection arithmetic. No C++ speedup is known yet.

## Phase 1 · Python oracle

At `ad3c7afc`, two fresh invocations of
`.\.venv\Scripts\python.exe -B -m work.ppo.native_combat check-reference`
agreed on 241 snapshots for seed 131700, SS, neural, including the
ordered contacts, events and random states. Frame digest starts
`1c9042789c3045c5`, uninstrumented and traced fight `f7e8286bdccf0566`,
compact tables `9d49c6be4eda4ed8`. Injected a position error at tick 5
and confirmed the exact field. Fixed a mask export error caught by bit
counts. The private runner creates fresh cpp-prefixed directories.
Next verify native mask overlaps and replay from the same seeded opening.
Fitted confirmation inputs will be prepared with the final runner.

## Phase 2 · Seeded combat

Built the standalone combat library on top of `6f83a1e7`. Run
`.\.venv\Scripts\python.exe -B -m work.ppo.native_combat build`
then use the printed ID without its cpp- prefix in
`python -B -m work.ppo.native_combat replay ID general 131700 0 0`.
MSVC x64 C++17 /O2 /GL /fp:strict /LTCG. Verified 1,530 offset mask
pairs against pygame. Replayed 12 full fights, seeds 131700–131702,
cell index i mod 4 and mode i mod 3 across the ordered jobs. Zero
absolute difference in the checked world fields across 14,400 ticks,
including random cursor, event counts and replacements. Quiet clocks
and sample arrays are phase 3. Reference arrays in private cpp-dev01,
DLL `ad6fab3db55e216d` in cpp-a62ee86f626f. Fixed point defence at
tick 1133 of the first job where the previous tracking list still
contained an expired projectile. The implementation uses compact records
and ordered pointers with lifetime IDs, with an explicit 64-body limit.
The observed post-step peak was 24. No timing performed.

## Phase 3 · Recorded samples

Implemented both views, object selection, planet forecast, progress, readiness,
pressure, reward attribution and preallocated binary16 rows in `sample.hpp`.
The private adapter returns the existing Fight type. Both hulls have an
identity action guard. The 12 recorded development fights agreed on the
checked state including quiet clocks, rows, actions, rewards and ends
(no errors above 1e-10). With three 480-tick cases, a five-second quiet
limit and 1.4 taken factor, Fight hashes including bootstrap, weighted and
taken arrays matched. A CPU PPO update agreed exactly on statistics,
network and optimizer state for 1,370 trainable samples and five lives.
Reproduce with `check-update <build-id> general`. No timing. Next implement
live inference, Earthling scripts and the batch scheduler.

## Phase 4 · Live opponents and scheduling

On top of `52d42db6`, linked NumPy's native random distribution library
and resolved both ILP64 OpenBLAS entry points with one thread. The installed
NumPy import library references python315.lib at link time. No Python
calls are made during decisions or stepping. Both PCG64 states are owned
by the adapter for the duration of a batch. The Coded and Original ports
are restricted to Earthling facing Yehat. Reversed neural jobs exercise
runtime hull selection.

All eight scripted sequences matched on recorded views. Across the
12 live cases every compared logit, applied control and checked world
field matched. Additional seed 131720 matched Fight digests for Original
at 7,200 ticks and the other two at 1,200. Checked unmarked and greedy
pilots, two-worker completion, pre-cancelled discard and reordered retry,
and a short reversed neural fight. The checks compare the world fields
listed in `fixtures.STATE`, event counts and downstream credit. They do
not establish identity of every internal event payload, transient
collision or controller variable. Before timing, rerun `grid ID` for
both final builds, prepare fitted inputs and verify the runner. No
pause requested and no measurements taken.

## Phase 5 · Ready for the grouped window

Work continues from `56884df3`. No production files, packages, existing
pilots, saves or build scripts changed. All identifiers below name local
ignored directories under `work/measurements/ppo/performance/cpp-<id>`.
The simulation source still matches `ad3c7afc`.

| Local record | Contents |
| --- | --- |
| `9a0df734026e` | Release DLLs, packed tables, commands, MSVC logs, link maps, imports, disassembly and `checks/agreement.json` |
| `7b3b369a3fbe` | Frozen pilot arrays, both pools, all 50 full 300-job plans, extracted panels, source, asset and stack identities. Manifest SHA-256 begins `84e3957f6dc1aee2` |
| `3e150b53fb63` | Final `manifest.json` including runner, binaries, inputs and schedule. SHA-256 `e288aa96171422ffc4e0c557ef1a0076a85c4a395ba65b392235ed7754a7c33d` |
| `a876460bcf39`, `fd7b541aa650`, `1d9db33fb485` | Native invariant driver, delivery checks and final specialized learner case |

MSVC 14.29 x64, C++17, /O2 /GL /MD /DNDEBUG /fp:strict /LTCG.
The general DLL is 1,222,144 bytes (`ef2476dfabbf733f`), the pair DLL
1,225,728 bytes (`734675601dc97214`). The map contains one runtime
input and ship-feature routine in general and separate constant-hull
instances in pair. Pair rejects reversed jobs. The pair still shares the
collision, observation sorting, script and neural machinery. Inspect the
map and assembly before attributing any benefit to branch elimination.
The compiler reported automatic vectorization in snapshot loops only.
Matrix work uses the installed native BLAS. MSVC warns about mixing
a boolean thrust bit and integer flags in Original's mask expression.
The DLL import tables contain runtime and Windows libraries, with no
Python import. The Python adapter supplies the native BLAS addresses.

### Correctness before timing

- Both releases passed 1,530 mask checks each. Replayed the same 12
  development fights and one 7,200-tick Original fight, then ran them live.
  Each build covered 21,600 ticks and 20,325 sample rows in each mode.
  Delays covered 0 through 10. No unequal values or sign-of-zero changes
  in the compared world columns, observed features, logits or Fight
  arrays. All Fight hashes matched, including bootstrap eligibility.
  Checked four more general-build live fights with the new fitted pilots
  on seed 131750, distinct from confirmation. All four hashes matched.
- The standalone driver checks 2,048 MT words, wrapping, rounding,
  shield refresh and expiry, nuke acceleration, own-nuke grace,
  simultaneous deaths, ownership cleanup, opponent absence, reveal,
  empty recording and overflow. These are local invariants. The Python
  differential checks cover complete trajectories, not every rare
  transition independently. The native event representation retains
  credit and counts, not full Python ledger payloads or a rendering log.
- Verified both simulation arms and both minimal crossing paths against
  Python, plus full generation through native threads and the existing
  Python pool. Checked league updates, death on the horizon and the
  next tick, cancellation after the first completed job, discard and
  retry. Repeated the three-fight CPU learner comparison on the final
  pair build. All 1,370 trainable samples and both optimizer states agreed.
- Fitted one private mirrored copy per hull on Coded data, four cells
  at seed 131730. The fits used 4,565 and 4,450 rows respectively.
  These are matchup fixtures. Other hulls use deterministic private
  synthetic snapshots. Both pools use fixed empty initial scores. Each
  of 25 iterations from base 141700 draws the entire roster before
  selection. Populated has 115 Coded, 45 Original and 140 neural jobs.
  Empty has 224 Coded and 76 Original. The window uses 36 empty jobs
  as a secondary comparison. A private CPU ShipTraining session reproduced
  the first plan's 12 selected jobs. No held-out fights have been timed.
- At the end of phase 5 no timed code had run. Verified
  module loading, 79 fresh-process arms, five repetitions of the main
  comparisons, reference data paths and the required pause argument.
  Warmups, the held-out checks, real post-warmup iteration controls
  and profiling were reserved for phase 6.

### Reproduction without timing

Use the following PowerShell commands from the root. Build and prepare
create new IDs if the local artifacts are unavailable. Use the new IDs
in that case. Drop the printed `cpp-` prefix.

```powershell
$python = '.\.venv\Scripts\python.exe'
$module = 'work.ppo.native_combat'
$build = '9a0df734026e'
$panel = '7b3b369a3fbe'
# If needed, regenerate using these two commands
# & $python -B -m $module build
# & $python -B -m $module prepare
& $python -B -m $module edges $build
& $python -B -m $module grid $build
& $python -B -m $module check-update $build pair
& $python -B -m $module smoke $build $panel
& $python -B -m $module freeze $build $panel
```

### Historical window command for revision `1f666924`

Allow roughly **45–90 minutes** for one window, based on the earlier
Python study and the job counts. This is a planning allowance and may
change with the machine and learner. The following command captures
reference tapes, checks held-out delivery, measures release builds,
runs serial and multicore comparisons and the private CPU and available
CUDA iteration controls. The public CLI refuses to enter the window
without the flag. User confirmation is required separately.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.native_combat window 9a0df734026e 7b3b369a3fbe --training-paused
```

Record the printed run ID. Notify the user as soon as the window stops,
including early failure. Do the analysis afterwards. Keep initialization,
per-job setup, tape conversion, delivery and step-only crossing costs
distinct. The paired comparisons use fresh processes with alternating
order. Each arm warms on a short panel. The single-core mask selects the
lowest available logical processor, multicore uses the allowed mask
(24 logical processors at preparation). Actual process masks, priority,
QoS, peak working sets and worker coverage go in each arm log. The
runner stores per-job comparison digests outside the timers. Inspect
any changed jobs by rerunning `check.differential` on those inputs.
Treat nonidentical traces as evidence to examine before interpreting
a speed ratio. Report the three secondary repetitions separately.
Use the saved CPU and CUDA queue traces for the 12-job projection and
the protocol's whole-pair bootstrap. The iteration control includes
normal saving with checks disabled. Account separately for the cost
of periodic evaluation and building a full copy when interpreting PPO.

## Phase 6 · Window closed, training released

The user confirmed training was stopped and the app was closed. The
phase 5 window command ran once on a clean `1f666924` on 2026-12-19.
The frozen manifest was written at 14:21:47 UTC. The final CUDA record
was written at 15:00:28 UTC. The process exited successfully and the user
was immediately notified that training could resume. No pause is in
effect. Analysis and ordinary regression tests can continue.

- Saved all 79 arms, both device controls and per-job records in
  `cpp-a327ebac7c01`. SHA-256 prefixes are `97cfcfc098db635d` for
  `frozen.json` and `155ded9531fe2c6c` for `controls.npy`.
  No discarded or repeated trials. Affinity and below-normal priority
  matched. Windows did not return a readable throttling state.
- Populated, 300 jobs, 24 logical processors, five pairs. Python versus
  general was 4.532× for generation and 94.72× for recorded simulation.
  Specialization added 0.39% for generation. The primary 95% interval
  was 4.454–4.610×, below the 5× goal.
- There was one distinct mismatch, job 118 in all 13 applicable
  live native runs including the process adapter. Both builds had zero
  mismatches on 36 empty-pool jobs. Fixed controls reproduced all
  checked final states and all recorded sample hashes.
- First difference in the diagnostic rerun `cpp-7b4da945e035` was
  Coded Earthling's control at zero-based decision tick 1140 for seed
  141792, weak versus strong, delays 0 and 7. Earthling requested A2
  while the new Yehat was visible but untrackable. One stored feature
  differed. Check the trackable flag in the prototype and retain the
  timed revision for all performance claims.

### Post-window regression · No further timing

The Coded fix checks enemy trackability when selecting a hull for point
defence. Incoming projectiles remain independently eligible. The edge
driver now checks those cases. Untimed release builds in
`cpp-e51521d1b262` (general `ce9e017a4f5c7c11`, pair
`39dbe274c1041662`) passed the overlap checks. The edge driver passed
in `cpp-03d6ae64c58e`. Both builds matched all 300 populated and 36
empty Python Fight hashes, including the original failing job. Full
replay and live diagnostics for that case matched the checked world,
controls, observations, logits and arrays including signed zero.
See `cpp-7ee5ebd504aa/recheck.json`. This uses the saved reference
panel and does not independently validate a new seed range.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.native_combat edges e51521d1b262
.\.venv\Scripts\python.exe -B -m work.ppo.native_combat check-outputs e51521d1b262 7b3b369a3fbe a327ebac7c01
```

## Phase 7 · Analysis and decision

Published [the benchmark report](TRAINING_PERFORMANCE_CPP_RESULTS.md).
The [offline summarizer](../work/ppo/native_combat/results.py) regenerated
the 30 paired comparisons from all 79 completed arms in
`cpp-a327ebac7c01`. The resulting `cpp-5c65b8390d8c/analysis.json`
includes setup, disagreement counts, paired ratios and queue projections.
Regenerate without timing from the repository root.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.native_combat.results a327ebac7c01
```

The measured 4.53× primary result falls below the 5× target. Both
corrected binaries passed regression tests at `e13aca0e` without
retiming. The priority for a possible next study is batched inference,
then a second matchup with independent units. Keep the prototype
isolated. No production migration or further timing has been scheduled.

## Update after each phase

Record the revision and local edits, files changed, decisions and reasons,
exact commands, isolation paths, toolchain and flags, seeds, fixture and
manifest hashes, tests and first differences. For timed work include pause
and resume status, pair order, wall times, counts, uncertainty, memory
and startup costs. Link longer reports here. End each entry with remaining
risks and the next reproducible step.
