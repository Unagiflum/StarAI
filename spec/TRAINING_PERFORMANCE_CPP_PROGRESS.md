# Native C++ combat investigation progress

**2026-12-19 · Implementation approved · No benchmarks yet**

Read the [phased plan](TRAINING_PERFORMANCE_CPP.md) and
[repository instructions](../AGENTS.md) before continuing. This is a
separate investigation following the [completed performance study](TRAINING_PERFORMANCE_PROGRESS.md).
Python remains the reference for combat and training.

## Next session

**Implementation requested through benchmark readiness.** No training
pause has been requested or confirmed. Training can continue during
development and ordinary correctness checks.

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

Reconcile any intervening changes with the reference. See the latest phase record below for the next step. Keep generated files inside
the ignored `work/measurements/ppo/performance/cpp-<run-id>/` tree.

## Phase status

| Phase | Deliverable | Status |
| --- | --- | --- |
| 0 | Architecture review, matchup, benchmark and correctness plan | Approved |
| 1 | Isolated fixtures, masks, Python traces and first-difference tool | Implemented, see record |
| 2 | Native fight replay with recorded actions | Implemented, see record |
| 3 | Observations, rewards and learner-compatible samples | Implemented, see record |
| 4 | Live neural, Coded and Original decisions and native workers | Implemented, see record |
| 5 | General and matchup-specific release builds and parity checks | Pending |
| 6 | Paired timing, profiling and PPO controls | Pending separate pause confirmation |
| 7 | Findings, projection and roster feasibility | Pending |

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

## Update after each phase

Record the revision and local edits, files changed, decisions and reasons,
exact commands, isolation paths, toolchain and flags, seeds, fixture and
manifest hashes, tests and first differences. For timed work include pause
and resume status, pair order, wall times, counts, uncertainty, memory
and startup costs. Link longer reports here. End each entry with remaining
risks and the next reproducible step.
