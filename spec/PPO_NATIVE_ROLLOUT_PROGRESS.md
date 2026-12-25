# Native rollout integration progress

2026-12-25 · [Implementation specification](PPO_NATIVE_ROLLOUT_SPEC.md)

**[The new CUDA training comparison](#16-combined-cuda-training-comparison)
cut a private 300-fight update from 20.26 to 9.14 seconds (2.22×).**
The current packaged GPU build predates [High QoS](#14-windows-high-qos),
the reflected opponent scheduling change and batched advantages.

**[The production CUDA cache](#paired-production-turns) saved 8.5%
on two early ten-update turn pairs** with identical final pilots.
[Keep BF16 experimental](#bf16-training-quality). Gradient-only BF16
reduced learner time by 19.4% on the frozen workload, but Pkunk dealt
5.4% less damage in the planned panel and 5.9% less on fresh starts.

**The preceding production optimizations cut a full CUDA turn with a league panel
from 170.15 to 82.27 seconds (2.07×)** compared with the previous
native trainer. The same 3,480,623 samples led to identical learner
hashes, evaluations, league results and playable pilot. The
[full-turn comparison](#full-turn-results) includes estimates for
ordinary turns and a paired test of older pilots.

**The previous grouped C++ version generated fights 15.34× faster and completed a GPU PPO
iteration 6.05× faster than optimized Python** on the private populated
Yehat plan. See the [full coverage CUDA benchmark](#7-full-coverage-cuda-benchmark)
and [release checks](#current-release-checks). All 25 hulls support
ordinary PPO fights against neural, Coded and Original opponents.
The [earlier benchmark](#4-mixed-cuda-benchmark) used the five-hull version.

Work started at `5c62e43e` with the packaged application active.
Development used source files, private fixtures and isolated test roots.
Gameplay and saved pilots remain Python-owned. Request a fresh pause
and wait for confirmation before any future benchmark or warmup. Notify
the user immediately at the end of a window.

## 1. Standalone accelerator and compatibility

Promoted the general combat implementation to `native/ppo`. The experimental
benchmark remains independent. Removed the specialized variant, replay
entry points and private paths from the production API. One ctypes call
runs a complete fight with per-fight RNGs and caller-owned arrays. No
Python callbacks or intermediate serialization. The optional standalone
MSVC build succeeds locally. Source identity, installed library hashes,
schema, assets, native sources and binary are checked. Both AI specs can
carry this prebuilt pair. See [PACKAGING.md](../PACKAGING.md).

An isolated first check matched complete Python Fight hashes in three
180-frame Yehat–Earthling jobs covering neural, Coded and Original.
Packaging and timing have not run. Next connect the scheduler and expand
the matrix with intermediate comparisons.

## 2. Mixed dispatch

`FightPool.fly` routes only eligible RolloutJob instances to local threads.
Both executors share the existing submission limit and result ordering.
The thread pool is scoped to a batch. Policy snapshots are packed once per
path in that batch. The learner's OpenBLAS thread count is restored on
success, pause and failure. Both paths receive cancellation and are drained
before release. Unsupported networks, evaluation and copying stay in Python.

The 154 PPO source tests passed, including nine new dispatch, manifest and
parity checks. Existing worker fingerprint agreement, resume, pause and
history tests ran with a compatible optional DLL present. No performance
trials or application packaging.

## 3. Initial coverage and differential checks

The release build now generates per-hull and per-projectile settings,
gun positions, planet prediction horizons and collision masks. A single
runtime selection covers all 25 ordered pairs (including mirrors) among
Yehat, Earthling, Supox, Spathi and Druuge for neural pilots. The two
scripted Earthling controllers are enabled only for a training Yehat.
Every other scripted opponent, hull, custom start or unsupported policy
shape still uses the Python worker. Copying, evaluation and gameplay
continue using the reference implementation.

Corrections during expansion included the high-speed opening cap, Druuge
recoil and impact impulses accumulating until physics, guarded controls
with the original action retained for PPO, and turn-credit wait features.
The fixture matrix includes Supox strafing, Spathi homing shots and
Druuge furnace use. Native job failures abort the step. There is a checked
64-object capacity and diagnostics can capture state after every tick.

Untimed checks with private fixtures and isolated writable directories

- The four strength cells, 25 neural pairings and two scripted cases per
  cell gave 108 fights of 480 ticks. All 51,021 samples including 25 life
  ends matched byte for byte. Maximum absolute errors for the recorded
  state fields, raw observations and logits were zero. All applied actions
  matched. Coverage includes reflection, unmarked pilots, greedy opponents,
  weighted rewards, damage taken, pace on and off and final observations.
- A mixed two-worker test with seven native and two Python fights matched
  the reference ordering across cancellation and retry. The 2,073 samples
  produced identical CPU learner statistics, weights and optimizer state.
- Restoring the earlier private CPU checkpoint reproduced its entire
  300-job plan. The 40 eligible jobs (12 Earthling, eight each for
  Yehat, Spathi and Druuge, four Supox) delivered 47,278 samples over
  48,000 ticks with matching Fight hashes. This is 13.3% job coverage
  for this populated Yehat iteration. It varies by pilot, pool and draw.
  With no learned opponents, only Yehat versus Earthling is eligible.
- Both local Python environments load the standalone accelerator. The
  CPU-only environment passed the 11 native source tests with its default
  OpenBLAS initialization.

Reproduction from the repository root

```powershell
.\.venv\Scripts\python.exe -B -m native.ppo.build
.\.venv\Scripts\python.exe -B -m work.ppo.native_rollout_check matrix
.\.venv\Scripts\python.exe -B -m work.ppo.native_rollout_check mixed
.\.venv\Scripts\python.exe -B -m work.ppo.native_rollout_check plan --checkpoint a327ebac7c01
```

The last command needs the earlier ignored private control directory
on this machine. No check reads the player's pilots. These comparisons
do not establish equality for every seed or every future combat edit.
Regenerate the accelerator and repeat differential checks after changing
simulation behavior.

The new compact playback test initially left the suite at 24 video frames
per second. Four later sprite tests failed and one raised an error. The test
now isolates the asset cache and restores display settings in cleanup.
All 33 native and resource tests passed together after this change.
Forcing Python
through `STARAI_PPO_NATIVE=0` passed the ten library-independent tests
and skipped only the differential test. The final release DLL passed the
108-fight matrix again, repeated the 40 eligible checkpoint fights
exactly, and passed the mixed learner test under the CPU-only
environment. All 2,517 source tests passed in the
main environment. The two AI bundle input lists were checked at source
level. No packaged application has been built.

Implementation commits are `ba37b561` (scope), `2e623893` (standalone
engine), `7b99dfd3` (scheduling) and `2e77b0e1` (coverage and checks).
The local, ignored release DLL has SHA-256
`064ab88e20384330ef04667ccf16b99a8513845eddb85e6d24e01bb42c19c758`.

## 4. Mixed CUDA benchmark

**19 December 2026 · revision `20db86d4` · private run `cpp-3244fc846aeb`**

The user confirmed that training had stopped and the app had exited.
All five pairs completed. The user was notified immediately that training
could resume. Any future measurements require another confirmed pause.

The hybrid trainer saved **5.31 seconds per iteration** on this populated
Yehat plan. Elapsed time fell 10.2% and throughput rose 11.3%. Every
measured pair favored hybrid generation. The time saved per iteration
ranged from 4.63 to 6.24 seconds.

| Mean elapsed time | Python | Hybrid | Speedup | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| 40 eligible fights dispatched separately | 7.530 s | 1.689 s | 4.458× | 4.386–4.530× |
| All 300 fights through ordered delivery | 46.516 s | 41.160 s | 1.130× | 1.116–1.145× |
| CUDA learner update | 5.557 s | 5.595 s | 0.993× | 0.981–1.005× |
| Full iteration including save | 52.174 s | 46.861 s | 1.113× | 1.103–1.125× |

The 40-fight subset ran again after the full iteration. Its time is
excluded from the iteration and cannot be subtracted directly from
the mixed dispatch because tasks share workers. The full dispatch covers
job selection for native execution, packing, RNG initialization, combat,
inference, observations, rewards, sample generation, transfers, scheduling
and delivery. The complete iteration also covers policy export, opponent
selection, league scores, the optimizer update and checkpoint publication.
This run excludes copying, evaluation and startup. It measures the source
trainer with a CUDA learner. CPU-only training speed remains unmeasured
for this integration.

### Coverage and equality

- One private 300-fight plan, 1,200 ticks per fight, 360,000 total ticks,
  seeds 141730–141732, all four strength cells and all 25 opponents.
  The restored iteration index was 3, the first policy update after
  critic warmup. Each arm delivered 343,815 samples and 768 lives.
- Of 150 neural, 116 Coded and 34 Original opponents, 35 neural, four
  Coded and one Original ran in C++. The other 260 ran in Python.
  Of these, 240 faced hulls outside the five and 20 used unported
  scripted opponents within the five.
- All 300 ordered Fight hashes, league scores, update statistics and
  learner hashes agreed exactly in all 12 runs including warmups.
  This includes policy, teacher, critic and both optimizer states.
  The separate subsets matched their corresponding full-batch rows.
  The repeats measure timing variation on one workload. They do not
  increase the number of unique matchups or seeds.

### Paired observations

Each timing cell gives Python / hybrid in seconds, independent of run order.

| Pair | First | Eligible 40 | All 300 | Iteration |
| ---: | --- | ---: | ---: | ---: |
| 1 | Python | 7.485 / 1.724 | 45.893 / 41.094 | 51.563 / 46.681 |
| 2 | Hybrid | 7.599 / 1.730 | 47.682 / 41.361 | 53.427 / 47.191 |
| 3 | Python | 7.455 / 1.665 | 47.043 / 41.010 | 52.621 / 46.730 |
| 4 | Hybrid | 7.549 / 1.671 | 46.395 / 41.368 | 52.068 / 47.135 |
| 5 | Python | 7.563 / 1.656 | 45.567 / 40.967 | 51.194 / 46.568 |

The [runner](../work/ppo/native_rollout_benchmark.py) restored private
checkpoint `a327ebac7c01` into a fresh ignored directory before each arm
and verified the plan and learner inputs. The arms shared one warmed
24-worker pool on all 24 logical processors, single-threaded worker BLAS
and eight learner threads. Only the scheduler's accelerator was disabled
for Python. Checkpoint restoration, comparison hashes and one warmup pair
were excluded. No measured pairs were discarded. Ratios divide summed
Python seconds by summed hybrid seconds. Intervals use 10,000 whole-pair
bootstrap resamples with seed 131700 and describe this machine and plan.

The ignored directory `work/measurements/ppo/performance/cpp-3244fc846aeb`
contains `setup.json`, `trials.jsonl` and `summary.json`. The trial file
SHA-256 is `bb8b0c7105ed2d85b2c3137795123ccac7702e705caf9380f4e8ddc75b1bd7c9`.

The historical two-way command below used the phase 4 runner and DLL.
The current runner compares three configurations with full coverage.
Any rerun requires a fresh confirmed training pause.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.native_rollout_benchmark --checkpoint a327ebac7c01 --device cuda --pairs 5 --training-paused
```


## Recommendation after phase 4

Keep the optional accelerator. The eligible subset fell short of the
5× target in every pair, but the measured iteration saving is useful
for this learner. At that checkpoint a learner outside the five hulls used
Python for every fight. With equal iterations per hull, even a wholly
neural league covered at most 25 of 625 ordered hull pairs (4%). The observed 10.2% time saving should
not be projected across the roster.

If expanding, prioritize additional hulls whose weapons and flight
mechanics reuse this implementation, verify them against Python, and
repeat mixed trials across several learners. Defer a roster-wide rewrite,
shared gameplay engine and further specialization pending that evidence.
Packaged verification remains on the separate packaging schedule.


## 5. Roster expansion, 19 December 2026

User requested more coverage and correctness tests only. No benchmarks.
Run targeted tests during implementation and the full suite only at the
final checkpoint. The already packaged build is separate.

All 25 pairs of the first five hulls now use native combat against either
script family. The two built-in Earthling scripts against Yehat are still
fully native. Other scripts run their authoritative Python decision in a
process worker using an observation-only C++ interface. It yields at each
opponent decision and resets the controller on replacement. Native state,
observations, learner inference, guard rules, rewards and sample buffers
persist in C++. This is a partial step toward callback-free scripts.

100 targeted scripted checks across two strength cells, 48,000 ticks,
44,801 samples and 94 life ends passed state, observation, action, logit
and sample comparisons. The 11-job mixed cancellation, retry and learner
test passed (2,553 samples). All 11 focused integration tests passed.
Run `work.ppo.native_roster_check --new <ships> --trace` to check new hulls.


### Animated ordnance, crew recovery and shield energy

Added Thraddash, Mycon and Utwig (eight eligible hulls). The standalone
build now exports per-projectile masks, animation and motion flags, multi-gun
offsets and starting battery. The recorder mirrors the per-life crew credit
stack, the visible crew low point and permanent Utwig disarm. Expanded
the checked pool and opt-in trace to 160 objects. The targeted 234-case
two-cell trace pass found four remaining Mycon cases. Fixed same-type
interception and the arrival of a waiting opponent when the trainee dies.
All 90 Mycon cases then passed (43,200 frames, 41,634 samples). No timing.


### Shofixti and Kohr-Ah

Ten hulls. Added the pre-action blast guard and area contacts, release and
tracking of non-expiring saws, damage-dependent mask animation and gas
bursts. Enemy saw counts respect perception delay. Of 216 new trace
comparisons, 215 passed exactly and one had a signed-zero difference in
observations. Matched Python's parent velocity term even for a zero
coefficient. All 12 Shofixti vs Thraddash mode/cell checks then passed
byte for byte. The test tool checks equal infinities explicitly.


### Cloaking and mounted area weapons

Twelve hulls. Added auto-facing on uncloaking, tracking rules, random
shot variants and spread, and compact tongue masks generated for each age
and direction. All 132 short comparisons passed. A longer 264-case check
with a different seed exposed six Zoq-Fot-Pik differences. Adjusted
coasting predictions for variable-speed omitted attacks, planet blocking
and the solid contact list at the start of a lethal frame. The targeted
138-case repeat passed all 82,800 frames and 80,548 samples.


### Pkunk

Thirteen hulls. The adapter derives independent per-deployment rebirth
outcomes from the Python arena's keyed streams. ABI 4 passes these counts
to the DLL. Native combat now handles three-way fire, recharge, wrecks,
delayed rebirth, placement and the reduced harm value. Rebirth preserves
the active pilot and sample stream. Corrected turn blocking, asteroid
rotation and the dead pilot's final planet feature. The strong-cell
75-case trace check passed and all 75 weak-cell reruns passed after those
corrections (41,250 frames and 36,865 samples in the latter).


### Umgah

Fourteen hulls. Native area contacts now include the changing antimatter
mask, and explicit point defence considers area blockers. The 162-case
run passed except for signed zero in three Umgah–Thraddash sample
buffers. Applying even a zero physics impulse to stationary shots, as
Python does, fixed those. The 12-case four-cell repeat passed.


### Syreen

Fifteen hulls. Added shield-bypassing nonlethal crew loss, mask-based
ejection, delayed spawns, tracking, pickup and return credit. Included
the headless pulse in the object trace. Fixed pickup pressure on the same
tick as damage, point defence tracking age, and reverse movement on crew
contact. All 174 Syreen checks passed, covering 83,520 frames, 79,326
samples and 124 life ends.


### Arilou

Sixteen hulls. Added teleportation including queued button presses,
non-inertial movement and prediction, and a reusable finite laser ray.
Fixed a grazing asteroid hit after the longer pass by matching Python's
circular rejection before the mask samples. The affected 93 fights
then passed (44,640 frames, 42,098 samples).


### Androsynth and Mmrnmrhm

Eighteen hulls. Exported alternate form assets and stats. Added Blazer
movement and ramming, random bubble paths and animation, dual lasers,
Y-Wing missiles and turn credit transitions. Fixed projectile animation
after damage and the gravity component of laser velocity. All 408
targeted runs passed (163,200 frames, 157,984 samples, 151 ends).


### Vux

Nineteen hulls. Added close spawning, laser contact, homing limpets,
per-form movement penalties, cumulative harm and the RNG draws that
select attachment points on the compact alpha masks. The longer run
matched 221/222. Tightening the mask scan to Python's segment/box
interval fixed the remaining grazing hit. All 12 Spathi vs Vux mode
and strength cases passed the repeat.


### Slylandro

Twenty hulls. Added the spinning probe, direction reversal, lightning
arcs and asteroid harvesting. Fixed the segment endpoint after hitting a
limpet. All 234 targeted fights passed across both directions, both
strength extremes and all three controller modes (98,280 frames,
92,466 samples, 165 life ends).


### Melnorme

Twenty-one hulls. Added level masks and recovery for held shots, release
credit, confused turning and secondary suppression. Matched the ledger's
single removal record for a recharged shot. All 246 focused comparisons
passed (103,320 frames, 99,413 samples, 111 life ends).


### Chenjesu

Twenty-two hulls. Added held fire and end-of-frame fragmentation,
Dogi steering, shield-independent drains, turn delays and elastic impacts.
Matched Python's one resolved projectile contact per special object in a
collision phase. All 258 targeted comparisons passed (103,200 frames,
100,151 samples, 95 life ends).


### Kzer-Za

Twenty-three hulls. Added formation steering, transit around the planet,
laser readiness, return flight and launched crew losses. Corrected tied
observation slots, omitted lasers and continuous angles during launch.
All 270 focused cases passed (124,200 frames, 118,555 samples,
163 life ends).


### Orz

Twenty-four hulls. Added independent turret aim, combined actions,
marine steering and planet avoidance, boarding, recovery and bypass
damage. Corrected post-boarding timers, attribution after nonlethal hits,
point defence blockers and attacks during the gap before reentry.
All 282 focused cases passed (132,540 frames, 124,218 samples,
241 life ends).


### Chmmr

All 25 hulls now have native ordinary rollout code. Satellite deployment
uses a separate per-life random stream, with one satellite for a weak
start. Added laser interception, tractor forces, orbital prediction,
visible progress and settlement of satellite rewards on death. Matched
same-frame target selection, held-shot recovery between hits, initial
ramming state, laser lifetime and spark effects. Updated the mixed
dispatch tests to use challenge starts as a real Python fallback.

The 470-frame run matched 293/294. Excluding non-colliding effects from
asteroid spawn avoidance fixed the remaining Yehat case. The repeat
passed 12/12 through 620 frames over all four strength cells and all
three controller modes. The 11 targeted native integration tests passed.
The standalone DLL is rebuilt. Full roster verification is next.


### Roster verification

The 480-frame differential check passed 3,750 of 3,750 cases. It covered
all 625 ordered pairs including mirrors, each against neural, Coded and
Original opponents with strong/strong and weak/weak starts. Seeds were
131700 and 131703 respectively. All Fight hashes matched across
1,800,000 frames, 1,713,947 samples and 2,466 life ends. Maximum absolute
differences were 9.10e-13 or less in state and 3.34e-16 or less in raw
observations. Actions and logits matched exactly. The trace comparison
accepts identical infinite lifetimes and rejects unexpected nonfinite
differences. Unsupported jobs now fail the roster check.

A two-worker mixed batch accelerated 11 of 12 jobs. One challenge start
used Python. Cancellation, retry, delivery order and all 2,793 samples
matched the reference. The CPU learner produced identical statistics,
weights and optimizer state. All 2,517 source tests passed.

A separate forced-action fixture then exposed an exception when Earthling
fired ten point-defence beams against Kohr-Ah (seed 7960). The observation
keeps eight and queries the size of the remaining beams. Returning the
same zero size as Python fixed the exception. After rebuilding, the
eight-frame reproduction matched exactly, and all 11 native tests including
this regression passed in both the GPU and CPU environments. The full
suite and roster run preceded this last fix.

The GPU environment loaded the release library. The training spec's
bundle function selected both files in `.ppo-native`. The DLL SHA-256 is
`8cdb344ddec103957faa5e7047772c5f1ccbEb996e64152cbb580f902feb6f59`.
The application was left for the user to build. No performance tests ran.

Reproduce the roster and mixed checks with a compatible local DLL.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.native_roster_check --all --trace --cells 0 3 --frames 480 --workers 17
.\.venv\Scripts\python.exe -B -m work.ppo.native_rollout_check mixed
```

Future coverage can add mixed strength starts across the whole matrix,
more seeds and longer fights. At this checkpoint, scripts still used
Python except for the two Earthling controllers against a training
Yehat. Phase 6 supersedes this limitation. Request a fresh confirmed
pause before any new benchmark.


## 6. Remaining rollout improvements

The user requested untimed implementation while the packaged GPU trainer
runs. Use private fixtures and the source DLL only. Keep the deployed
app, current training process, players' pilots and user data untouched.
Use targeted checks between commits. Timing requires a new confirmed
pause. The phase 4 table still measures only the five-hull integration.

### Original controllers

Replaced the Earthling-only decision path with the full 25-ship Original
pilot. It consumes the undelayed observation, uses its own seeded random
stream, resets memory on replacement and shares the same prediction
rules across hulls. Mount offsets, speed curves and range settings are
generated from the reference. These fights now use the native thread pool.

All 11 targeted source tests passed. The Original-only traced comparison
passed all 625 ordered pairs at 240 ticks in cell 0 (150,000 frames,
145,472 samples, 135 life ends). Maximum state error was 9.10e-13 and
raw observation error was 1.12e-16 or less. Applied controls, logits
and Fight hashes matched exactly. This is one seed per matchup.
Reproduce with `work.ppo.native_roster_check --all --modes 2 --cells 0 --trace --frames 240 --workers 2`.


### Grouped trainee inference

A plain larger SGEMM changed float32 results on this machine. Instead
the AVX2/FMA kernel reuses each tile of 16 output weights across up to
three fights (six reflected rows) in a single worker. It preserves the
two-row Haswell OpenBLAS accumulation order for both hidden layers.
The policy head and opponent network still call BLAS as before.
A separate translation unit isolates the CPU requirements. The parent
checks NumPy CPU features, the active BLAS kernel and byte agreement
on a deterministic synthetic example before grouping. Other BLAS
kernels, unmarked pilots, small submissions and leftover jobs retain
the per-fight path. Groups never cross pilot or frame-count boundaries.
Cancellation checks, individual RNGs, progress counts and output order
are preserved. The DLL ABI is now 5.

The release build passed the compatibility check on this machine.
Compiler output confirmed SIMD fused multiply-adds with shared loads.
The initial test fixture needed symmetric normalization before enabling
reflection. All 13 focused native tests then passed, including exact
trajectory, state, applied control and logit checks with one to three
lanes, dispatch fallback and cancellation. The two-worker mixed retry
matched all 2,793 samples, learner statistics, weights and optimizer
state. These checks give no timing estimate.


### Coded controller and first 12 hulls

Generate the effective Python behaviour for each ordered pair, including
the hidden-opponent case. Use a fresh local plan with ordered control
claims, per-life memory and tap learning retained across replacements.
Added common intercept, band, recharge, gravity, threat and projectile
predictions. The controller only reads its delayed observation. The DLL
and dispatch use the same list of supported Coded opponents.

All 300 traced fights for Earthling, Spathi, Yehat, Utwig, KzerZa,
Arilou, Chmmr, Pkunk, Slylandro, Syreen, Druuge and ZoqFotPik passed.
Each flew against all 25 trainees for 240 frames in cell 0. Of 72,000
frames, 69,434 produced samples and 78 ended lives. Maximum state and
observation errors were under 1.14e-13 and 2.78e-17 respectively.
Applied controls, logits and fight hashes matched. The roster checker
now accepts `--opponents` and rejects accidentally testing Python scripts
against themselves on this path.


### Coded tactics for ten more ships

Added Chenjesu, KohrAh, Mycon, Androsynth, Mmrnmrhm, Shofixti,
Melnorme, Orz, Supox and Ilwrath. This covers launch and release rules,
firing while transformed, gravity assists, turret selection and slides.
The focused Coded (mode 1) comparisons against all 25 trainees in cell
0 passed 250/250 at 270 frames (67,500 frames, 65,559 samples, 57 life
ends). The maximum raw difference was below 2.78e-17. State, controls,
logits and fight hashes matched. Twenty-two Coded opponents use the
native decision path.


### Remaining Coded opponents

Added Thraddash, Vux and Umgah. All 25 Coded and all 25 Original
opponents now decide natively in ordinary supported PPO fights. The
Python decision adapter remains available for controller comparisons.
Use `--controller` to run the Python and C++ strategies on separate
instances of the same native world, isolating decision differences.

All 13 focused native integration tests passed. Traced comparisons with
full Python combat against the last three opponents passed 150/150
across all trainees in cells 0 and 3 at 480 frames (72,000 frames,
70,197 samples, 50 life ends). Maximum state and observation errors
were below 9.10e-13 and 2.78e-17. Controls, logits and Fight hashes
matched. The Coded comparisons across the three commits cover every
ordered pair at least once.


### Sharing both policies

Group by matching opponent paths inside each eligible trainee batch.
Pairs and triples can share reads for both sets of hidden layers.
Greedy and sampled enemies keep separate draws and can share a group.
Store each additional transposed snapshot once, only for opponents
reused within a group. This costs about 2.33 MiB per additional network
while the batch runs. Align the 16-wide tiles to 64 bytes. Opponents
without reflection and unmatched opponents still run individually.
The DLL rejects accidental mixed-weight groups. ABI is now 6.

The full weak-start controller comparison passed all 1,250 cases
(625 ordered pairs per script, 480 ticks in cell 3). All recorded
states, actions, observations, logits and Fight hashes agreed exactly
using the same native combat with either set of scripts. This covered
600,000 frames, 545,869 samples and 1,556 life endings. Full Python
combat comparisons are recorded separately above.

Both local environments passed all 15 targeted native tests, including
exact logits on both sides against individual generation with distinct
snapshots and mixed greedy and stochastic opponents. The expanded
two-worker mixed retry delivered 13 native fights and one Python
challenge in the original order. The 3,273 samples, learner statistics,
weights and optimizer state matched the Python run exactly. The
private plan checker now also exercises both kinds of group.


### Current release checks

The private Yehat plan exposed signed-zero differences on zero-mean
observation columns. In traced Arilou, Chenjesu and Chmmr cases, all
fields were numerically equal, but the sign of the zero for an object's
contact damage differed. Negating the floating-point value matches
Python. A zero-centered pilot facing Chmmr satellites now checks raw
bytes, including the final bootstrap row. The roster diagnostic reports
the first differing bit pattern even when the two values compare equal.

Kept unbounded contact predictions in floating point to avoid overflow
on nearly stationary, non-expiring objects. Coded only initializes the
projectile tracks it needs and skips evasion forecasts with no possible
objects. Compilation diagnoses missing cases for newly generated tactics.
After those changes, another 48 controller comparisons passed on cells
1 and 2, with 12 selected pairs, two scripts and alternate seeds
(28,800 frames, 26,621 samples and 65 life endings). The recorded
states, observations, actions, logits and Fight hashes agreed exactly.

Across the separate full Python comparisons in phase 6, 1,325 fights
covered each of the 625 ordered matchups at least once for each script.
There were 361,500 frames and 350,662 training samples. The largest
absolute deviations were below 9.10e-13 in combat state and 1.12e-16
in raw observations. Actions, logits and training data agreed. The
additional 1,250 same-world checks isolate controller decisions.
These fixtures cover specific seeds and conditions. They cannot prove
equality for every possible fight.

### Replay of a full private training plan

The two correctness runs restored private CPU checkpoint
`a327ebac7c01` and verified the original plan before flying. The Python
reference ran with the accelerator disabled. The native check used the
24-worker scheduler settings of the original experiment, executing each
group serially. All **300 of 300** jobs used the accelerator. The
scheduler formed 90 triples, three pairs and 24 individual jobs.
276 fights shared trainee weights. Seven of those also shared opponent
weights. Many of this fixture's opponents are unmarked pilots.

Each of 150 neural, 116 Coded and 34 Original opponents produced the
same Fight hash as Python, including signed zeros. These 360,000 ticks
yielded 343,815 samples and 468 life ends. The identical per-index
records of index, sample count, life ends and Fight hash have SHA-256
`63ba45623aa97f7d207c04d313a9455513a20e1a83943555a962b91e6b837dd3`.
Ignored private directories `cpp-66a52c241a1c` and `cpp-add54227f7bc`
hold the Python and native records respectively. The plan checker can
also run both paths in one process using the command below.

Before correcting signed zero, the test with a one-worker schedule
reported 72 changed hashes. A separate repeat of the original 31 groups
containing those jobs matched all 93 reference hashes after the fix.
The final mixed cancellation and retry test also matched all 3,273
samples and learner state, using the DLL in the checkout.

Both environments passed all 15 targeted tests with the corrected DLL.
With `STARAI_PPO_NATIVE=0`, 12 passed and three native comparisons
skipped. The source-level packaging check accepted the DLL and manifest
in `.ppo-native`. The release DLL SHA-256 is
`e5242c729bf7d5e4441e5756bf61da1917c476d89dc7e4f54edc6882bd6ddb56`.
No application build, packaged smoke test, full suite, timing or
profiling ran during phase 6. The running packaged trainer is unchanged.

From a clean checkout build the optional DLL first. The plan command
requires the private CPU control directory.

```powershell
.\.venv\Scripts\python.exe -B -m native.ppo.build
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_ppo_native.py
.\.venv\Scripts\python.exe -B -m work.ppo.native_roster_check --all --modes 1 2 --controller --cells 3 --frames 480 --workers 2
.\.venv\Scripts\python.exe -B -m work.ppo.native_rollout_check mixed
.\.venv\Scripts\python.exe -B -m work.ppo.native_rollout_check plan --checkpoint a327ebac7c01
```

### Measurement plan after phase 6

Keep one general DLL. The prior specialization gain was below 1% on
the fully generated workload. The earlier profile made policy inference
the priority. Grouping reduces repeated matrix reads but adds setup
cost, memory for the packed networks and potential load imbalance.
The test below measures the combined effect on a populated league.
Copying, evaluation, custom starts, incompatible networks and gameplay
retain their existing paths. The learner and its update are unchanged.

## 7. Full coverage CUDA benchmark

**24 December 2026 · trainer `4924e147` · private run `cpp-69cfd4b94afd`**

The user confirmed training was stopped and approved five paired trials.
The user was notified immediately after the runner exited. No packaged
application, player pilots or live training data were used.

**Grouped inference saved 43.75 seconds per iteration** on this plan.
Fight delivery went from 6.41 to 98.39 fights per second. Both native
configurations exceeded the 5× fight-generation target in all five rounds.
Grouping added a further 2.92× improvement in generation and 1.68× in
iteration throughput over running each native fight independently.

| Mean seconds | Python | C++ individual | C++ grouped |
| --- | ---: | ---: | ---: |
| Generate and deliver 300 fights | 46.777 | 8.905 | 3.049 |
| CUDA learner update | 5.560 | 5.590 | 5.523 |
| Full PPO iteration including save | 52.420 | 14.599 | 8.671 |

| Throughput gain with paired 95% interval | Fight generation | Full iteration |
| --- | ---: | ---: |
| Individual C++ over Python | 5.253× (5.153–5.337) | 3.591× (3.540–3.642) |
| Grouped C++ over Python | 15.341× (14.672–15.947) | 6.045× (5.934–6.155) |
| Grouped over individual C++ | 2.920× (2.791–3.083) | 1.684× (1.655–1.721) |

### Inputs and controls

The [runner](../work/ppo/native_rollout_benchmark.py) restored private
CUDA checkpoint `a327ebac7c01` before each iteration and verified its
plan. It matched the phase 4 input plan and ordered fight hashes.
Iteration 3 followed critic warmup. The 300 jobs cover 25 opponents,
four strength cells and seeds 141730–141732 with 1,200 ticks per job.
There were 150 neural, 116 Coded and 34 Original opponents.

- All configurations used the same 24-worker pool, single-threaded
  worker BLAS and an RTX 3090 learner with eight CPU threads. Python
  disabled the pool accelerator. Individual C++ disabled sharing in
  the benchmark process. Grouped C++ used the normal production scheduler.
- Both native paths ran all 300 jobs inside the release DLL from phase 6.
  Individual C++ includes the new native scripts. It differs from the
  previous packaged version. The grouped path ran 90 triples, three pairs
  and 24 singles. Of 276 fights sharing trainee inference, seven also
  shared opponent inference. The scheduler packed two networks.
- All 18 runs, including three warmups, agreed exactly on the ordered
  Fight hashes, 343,815 samples, 468 life endings, league scores, update
  statistics, policy, teacher, critic and both optimizer states.
  Matching hashes include the observation and reward buffers.
- Generation includes dispatch, packing, simulation, AI decisions,
  sample creation, transfer and ordered delivery. Each iteration also
  includes policy export, selection, scoring, learning and saving.
  Restoration, hashes, startup, copying and evaluation are excluded.
  CUDA synchronization bounds each timer. No separate eligible-subset
  pass is needed when the entire batch qualifies.

### Paired results

Each time cell lists Python / individual / grouped seconds. The order
column gives the actual sequence. The warmup ran Python, individual,
then grouped. No measured trials were discarded.

| Round | Order | Generate 300 fights | Full iteration |
| ---: | --- | ---: | ---: |
| 1 | Individual, Python, grouped | 47.387 / 8.788 / 3.116 | 52.998 / 14.401 / 8.730 |
| 2 | Python, grouped, individual | 47.113 / 9.280 / 2.882 | 52.757 / 14.963 / 8.527 |
| 3 | Grouped, individual, Python | 46.112 / 8.825 / 3.256 | 51.718 / 14.594 / 8.840 |
| 4 | Individual, grouped, Python | 45.813 / 8.710 / 2.981 | 51.509 / 14.456 / 8.646 |
| 5 | Grouped, Python, individual | 47.459 / 8.921 / 3.010 | 53.119 / 14.579 / 8.614 |

Ratios divide summed times. The intervals use 10,000 bootstrap samples
of whole rounds, seed 131700. They describe run variation on this
one machine and plan. They do not estimate variation across pilots or
the throughput of an entire training schedule.

**Recommendation.** Keep grouped inference on compatible machines.
The learner now takes 63.7% of grouped iteration time. Further work
should include learner costs and measure a script-heavy start, other
trainees and different opponent pools before projecting across a
roster. CPU-only training and packaged performance remain unmeasured.

### Reproduction

The private output directory under `work/measurements/ppo/performance`
contains `setup.json`, `trials.jsonl` and `summary.json`. The trial file
SHA-256 is `7fe62574b1c6cab9e06d154701f223867df9a47b0c9552e318bf3b86db18bcf2`.
Use the private checkpoint and a compatible release DLL. Only rerun
after a fresh confirmed pause and tell the user when training can resume.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.native_rollout_benchmark --checkpoint a327ebac7c01 --device cuda --pairs 5 --training-paused
```


## 8. Full-turn optimization

2026-12-24 · Started from `f9dcee32`. The user requested the full-turn
benchmark first and optimizations after it. Phase 7 of the integration
spec extends scope to evaluation, copying and the learner.

### Full-turn control

Use the same restored CUDA plan as section 7. The default turn length is
ten iterations. Start immediately after critic warmup, run through ten
updates with ordinary saves and the end-of-turn check, and call
`end_turn(last=True)` to include a league panel. A panel is normally
periodic or due at the end of a run. This measures a panel-bearing turn.
Other turns can be shorter. A new copy
is a separate startup workload. Checkpoint restoration, pool startup
and saving diagnostic data are outside the turn timer.

The runner saves each stage, case counts, final learner hashes, update
statistics, opponent scores and the panel. After timing it preserves
copies of the private evaluation fixtures and the expected fields in
the same ignored directory. The replay tool checks each field including
harm, kills, deployment length, pressure, progress and survival.

Verified the private checkpoint inventory and plan against the previous
benchmark, checked the release DLL, round-tripped three short Python
checks and tested accounting with a synthetic turn and a fake clock.
These checks ran without timing. Before running the following command
obtain a fresh confirmation that training is paused.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.native_turn_benchmark --checkpoint a327ebac7c01 --training-paused
```

### Measured control, 24 December 2026

Private run `cpp-0f5ca512e398` at `812aec93`, with a confirmed pause.
Timing finished and the user was notified. One restored Yehat turn
on the same machine with 24 workers, CUDA and the ABI 6 release DLL.
Ten consecutive updates (4 through 13) produced 3,480,623 samples.

| Stage | Count | Seconds |
| --- | ---: | ---: |
| Training fights | 3,000 | 35.843 |
| Learner | 10 | 56.433 |
| Save | 11 | 0.927 |
| Cold Coded reference | 200 | 11.593 |
| Pilot checks | 400 | 30.042 |
| League panel | 208 | 34.969 |
| Remaining work | | 0.347 |
| **Total** | | **170.154** |

The 808 evaluation jobs account for 617,888 frames and 45.0% of
this turn. There were two pilot checks and a cold reference. A turn
with a cached reference, one check or no panel will save less from
accelerating evaluation. The learner accounts for 33.2% and training
fights 21.1%. The isolated iteration benchmark in section 7 remains
the repeated comparison for that smaller workload.

The private `turn.json` SHA-256 is
`c951ff8497bf0d31d04adde7e37eca3ac64c82edeea812021ce3c2b73ed6b573`.
The private `checks.json` SHA-256 is
`5d213b63eb60a740c2f5c7b8706de463c75f930130ebf5c4be3ade94789851de`.


### Native evaluation

ABI 7 supports evaluations without allocating PPO rows. It uses standard
openings, evaluation delays, independent controller memory and greedy
or sampled decisions. The C++ recorder tracks harm in ledger order,
pressure, progress, kills, caps and permanent replacement. Finished
lanes leave grouped inference without consuming another draw. Dispatch
checks the job type and callable before admitting a native task.

- All 808 rows of the measured turn reproduced every Python field in
  order, including 617,888 frames. The second check gained
  0.015382718283704473 mean damage over the first. The paired comparison
  and selected pilot are unchanged. Replay with
  `python -B -m work.ppo.native_turn_check --run 0f5ca512e398 --workers 3`.
- A separate weak-start deployment for every ordered pair exposed two
  Orz pressure differences. The Python howitzer stops colliding one
  tick before expiry. Matched that horizon, added an Orz regression
  and repeated all 625 comparisons. All 312,859 frames agreed on all
  reported fields. Replayed the measured turn again with zero differences.
- Also checked 50 neural panel fights, 52,934 frames, with no differences.
  All 17 tests in `test_ppo_native.py` passed. No further timing.


### Native copying

ABI 8 adds the copy recorder, without changing the data format. Raw
observations round from double to float16 directly. The expert sees
every decision and labels it before the control guards. Student
stretches draw from the same seeded stream, carry over replacements
and use greedy decisions. The copy runs with training openings and
without Pkunk rebirth. Jobs with a custom arena or unsupported policy
stay on Python. No changes to the supervised fit.

- The new untimed checker `work.ppo.native_auxiliary_check` exercises
  isolated fixtures. Verification commands use `python -B -m` with
  the module name followed by these arguments.
  - `baseline --all --cells 3` and `panel --cells 0 3` for the
    deployment cases above.
  - `expert` covered 50 starts and 55,988 labels.
  - `student --offset 11` covered 50 starts with a half share and
    54,803 labels. These students use the same unreflected network
    mode as interim supervised copies.
- All 110,791 raw rows and labels matched Python byte for byte across
  all trainee ships. The 19 native tests also passed, including 80%
  and 100% student shares and cancellation checks. No timing.
- Copying is a separate startup cost outside the ten-update benchmark.


### Learner update

Shared one pair of input orientations across the critic, policy and
frozen teacher per minibatch. Reused policy ratios and advantage gathers.
The learner transfers detached KL scalars and the last teacher distance
once per active epoch. NumPy still reduces Python floats in minibatch
order. After the penalty reaches zero (main iteration index 94), only
the last minibatch of each active epoch runs the teacher for the
reported distance. Earlier updates still recompute it directly on
every minibatch. No precision, optimizer, sampling or checkpoint changes.
Adjusted the private teacher experiment for the new loop and diagnostics.

Compared with `13e61894` on CPU and CUDA. For each device, all 18
small synthetic cases matched every statistic and every policy,
critic, teacher and optimizer hash. Used 45 and 88 row fights, an empty
fight, minibatches of 48, three epochs and iterations 0, 3, 4, 93, 94
and 95, forcing early stop at 4 and 95. Covered ordinary networks,
enforced reflection and a nonzero auxiliary symmetry penalty.
Both installations passed 23 focused learner, reflection and diagnostic
tests. The zero-penalty test checks the last reported distance and
optimizer step counts through early stop. No timing.


### Grouping unreflected pilots

ABI 9 adds an AVX2 matrix-vector kernel for two or three fights using
the same unreflected pilot. It reuses the original row-major weights
and mirrors the local Haswell BLAS partial sums, horizontal reduction
and two-element remainder. A separate compatibility test compares
both hidden layer widths against the bound BLAS. It runs only on
machines that already pass the reflected kernel check. Incompatible
pilots still use the individual BLAS path. The final wave can use the
reflected tiles without waiting for another fight.

The original 300-fight plan now groups 76 triples and 24 pairs, with
24 independent jobs. Of those sharing the trainee, 136 also share
opponent reads, up from seven. Only two transposed matrices are needed.
All 300 per-index records matched the frozen Python controls from
`cpp-66a52c241a1c`, including 343,815 samples and 468 life endings.
All 808 evaluation rows matched again. The two-worker mixed cancellation
and retry check matched Python for 3,273 samples and a CPU update.
All 21 focused native tests passed on both installations, including
two- and three-fight logits in each network combination. With the
accelerator disabled 15 passed and six DLL cases skipped.
The source bundle check accepted the ABI 9 release DLL with SHA-256
`5ad549f4184f553f0db34db69830c271a217e04aac56714826e36c905bfacaf6`.
These were untimed correctness checks.


### Verification and next measurement

In the GPU Python environment, another 164 targeted PPO tests passed.
This selection covered training, resumption, league checks, stage 6,
transfers, both reflection modes and the teacher comparison. Together
with the 21 native cases, 185 targeted tests passed. The standalone
DLL is rebuilt. No application packaging, broad suite, gameplay,
installed pilots or user data were involved.

The turn comparison rejects changes to plan, input inventory, worker
count, event order and sizes, all reported learner statistics and state
hashes, opponent scores, evaluation jobs and results, and league panel.
Tested the comparison on the control itself. Verified paired scheduling
with synthetic jobs and a fake clock. For future repeats get a fresh
confirmed pause before the first command and notify the user immediately
after timing ends. The second command only reads saved data.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.native_turn_benchmark --checkpoint a327ebac7c01 --training-paused --compare-vector
.\.venv\Scripts\python.exe -B -m work.ppo.native_turn_check --run CANDIDATE_ID --against 0f5ca512e398
```

The extra comparison restores the original 300-fight plan after the
turn and alternates vector grouping off and on. Both arms use the same
release DLL, reflected inference, scheduler tail, worker pool and jobs.
Exclude the first warm pair and include all four subsequent pairs.
Fight hashing, restoration and setup are outside the generation timer.
The full turn comparison is one before/after observation per version.


### Full-turn results

24 December 2026. Private candidate `cpp-bdd2420b403a` at `837a93af`
versus control `cpp-0f5ca512e398` at `812aec93`. Both measurement
windows were confirmed separately. The user was notified after each
window that training could resume. No application packaging performed.
The same RTX 3090, 24 workers, eight learner threads and private Yehat
checkpoint were used throughout. Release ABI 9 succeeded ABI 6.

| Stage | Before (s) | After (s) | Speedup |
| --- | ---: | ---: | ---: |
| Generate 3,000 training fights | 35.843 | 22.961 | 1.56× |
| Learn, 10 updates | 56.433 | 54.396 | 1.04× |
| Save, 11 writes | 0.927 | 0.916 | 1.01× |
| Cold reference, 200 deployments | 11.593 | 0.319 | 36.31× |
| Check two pilots, 400 deployments | 30.042 | 0.908 | 33.09× |
| League panel, 208 deployments | 34.969 | 2.430 | 14.39× |
| Remaining work | 0.347 | 0.341 | 1.02× |
| **Total** | **170.154** | **82.271** | **2.07×** |

**51.65% less elapsed time** on this turn. Evaluation and the panel
together fell from 76.604 to 3.657 seconds (20.95×), accounting for
83.0% of the saving. Fight generation rose from 83.7 to 130.7 fights/s.
All ten generation and learning intervals fell compared with their
same-index controls. The learner now takes 66.1% of the measured turn.
Peak tensor memory allocated on CUDA rose from 1,446 to 1,532 MiB.

**Estimates for other turns.** Subtracting the cold reference, the
first pilot recheck and the panel leaves 109.56 versus 79.09 seconds
(1.39×). Adding one third of the measured panel cost for the default
30-iteration cadence gives 121.22 versus 79.90 seconds per ten updates
(1.52×). These estimates retain the same save and setup costs. The
training fights and learner alone improved 1.19×. This is a single
before/after turn on one ship with a small synthetic opponent pool.
Larger pools, more reflected opponents, different fight lengths and
other ships can change the result. Copy startup, the late zero-penalty
optimization, CPU-only throughput and packaged performance were outside
this measurement. The next place to investigate is learner computation
under the existing exact arithmetic requirements.

**Correctness.** The stored comparison found identical checkpoint
inventories, initial plans, ordered event counts, 3,480,623 samples,
all ten update statistics, opponent scores, final policy, critic,
teacher and both optimizer hashes, all 808 evaluation inputs and
results and the panel summary. The two published private playable pilot
files were byte identical. Additional untimed 480-frame-cap checks
covered 50 neural pilots against Coded (16,413 frames) and 50 against
Original (17,626 frames), all matching exactly.

| Private candidate file | SHA-256 |
| --- | --- |
| `turn.json` | `20a8b9cce462828789d2b516c88b8b7e45691e9e76f65698c7bd473ef18dde12` |
| `checks.json` | `5d213b63eb60a740c2f5c7b8706de463c75f930130ebf5c4be3ade94789851de` |
| `restore/models/Yehat-01.pth` | `4939225886c3d91023d0390fb078d5719174f6bdb9d1c0945b4d938c0e31f7fe` |
| `vector.json` | `b4b1cf9cf93cae899a7a3bb356584cdaf9bb3f4c41e2c070ea7fb93ff4d0fb27` |

### Paired vector comparison

The four measured pairs all favored sharing unreflected weights.
Mean generation fell from 2.802 to 2.292 seconds per 300 fights
(1.222×, 18.2% less time). This ratio isolates vector grouping with
the rest of ABI 9 held constant. All ten runs including warmups matched
the 300 ordered reference fight hashes from `cpp-66a52c241a1c`.
Keep the kernel on machines passing both arithmetic checks.

| Pair | First | Off (s) | On (s) | Speedup |
| --- | --- | ---: | ---: | ---: |
| Warmup | Off | 2.687 | 2.249 | excluded |
| 1 | On | 2.584 | 2.380 | 1.086× |
| 2 | Off | 2.694 | 2.148 | 1.254× |
| 3 | On | 2.991 | 2.329 | 1.284× |
| 4 | Off | 2.940 | 2.312 | 1.272× |


## 9. GPU learner experiments

24 December 2026. Private source experiments against `53d15114` on the
same ABI 9 release, RTX 3090 and Yehat checkpoint as the last turn.
The user confirmed a fresh pause and received the all-clear after
the last GPU run. At this point the application used the direct float32 learner.

**Decision.** Advance only the revised CUDA teacher cache to further
validation. It saved 13.4% on one repeated learner update and 6.4% on a
whole early turn, with exact replay. CUDA Graphs gave no clear gain.
Both lower-precision modes exceeded the numerical limits and changed
pilot decisions. A speed estimate alone cannot settle their effect on
learning quality.

**Criteria set before timing.** Require exact state and statistics for
CUDA Graphs and the cache. Treat TF32 and BF16 as numerical experiments
under [D20](TRAINING_PERFORMANCE_SPEC.md#numerical-agreement). Apply
the [phase 22 limits](TRAINING_PERFORMANCE_SPEC.md#phase-22-test-the-learner-and-inference-alternatives)
to both the teacher and the starting policy on identical inputs.
Require finite values, log probability and critic value errors at most
`1e-5 + 1e-5 × |reference|`, absolute probability error at most
`1e-5` and absolute mean probability change per action below `1e-7`.
Check decision margins, KL stopping, within-mode replay and post-update
decisions separately.


### Private harness and verification

The [driver](../work/ppo/gpu_investigation.py) reuses the private
checkpoint and full-turn tools. It freezes numeric training arrays with
per-fight hashes and checks a synchronized profile against the normal
update. [Variants](../work/ppo/gpu_variants.py) run in the experiment
process only. The graph and teacher methods are generated from the
installed source under the private output root. This lets the comparison
use the production shuffles, losses and stop rule. Review the source
anchors again if the learner changes.

The [numerical audit](../work/ppo/gpu_audit.py) replays each mode in a
fresh process, checking the direct network outputs and clipped gradients
at every Adam step. It also recomputes all cached teacher rows at the
actual minibatch shape and position. The [deployment check](../work/ppo/gpu_deployments.py)
flies the saved private policies against Coded and reconstructs the
first different controls using the same Gumbel draws on active frames.

All 31 targeted CPU tests passed under both AI Python installations.
Eight [new tests](../tests/test_training_gpu_experiments.py) cover
sample round trips, paired analysis, numerical limits, draw ordering,
batch shape, the generated graph body with eager CPU steps, warmup,
early stopping and zero penalty. The live CUDA comparison exercises
capture and replay separately. The application does not import these
tools. Dependencies, packaging, installed models and user saves are
unchanged.


### Where the GPU update spends time

Restored `cpp-a327ebac7c01` at zero-based iteration 3, the first policy
update after critic warmup. Used the reflected pilot, 300 fights capped
at 1,200 frames, 24 workers, eight learner threads, Torch 2.15.0+cu132,
deterministic operations and cuBLAS workspace `:4096:8`. All 343,815
float16 observations were trainable. The normal and instrumented
updates agreed on all reported statistics and five state hashes.

| Synchronized stage | Seconds |
| --- | ---: |
| Policy training | 2.295 |
| Critic training | 1.676 |
| Frozen teacher | 0.654 |
| Initial policy and value predictions | 0.187 |
| Shuffle, index and reflect minibatches | 0.148 |
| Generalized advantage estimation | 0.121 |
| Assemble arrays | 0.084 |
| Explicit host to device and return copies | 0.036 |
| Epoch KL, normalization, statistics and setup | 0.038 |

These instrumented intervals include synchronization overhead. Use the
separate trials below for elapsed time. The learner moved 478,006,340
bytes to the GPU and 1,376,420 back in explicit transfers. There is
little time to recover there. The policy, critic and teacher together
account for about 89% of the profile.

### Paired learner updates

Restored the same game identity, checkpoint, frozen samples, optimizer
state, step and shuffle seeds before each run. Timed the complete
update with CUDA synchronization at both ends, including allocations
and graph capture. Excluded restoration, validation and saving.
Each mode had one excluded warmup. In round 1 the order was BF16,
TF32, cache, graph, control. In round 3 the control went first, then
BF16, TF32, cache and graph. Rounds 2 and 4 reversed the preceding
order. Speedup is the ratio of means. The descriptive 95% interval
uses nearest percentiles of all 256 resamples of four whole rounds
with replacement. It measures repeat variation on this one input.

| Mode | Round 1 (s) | 2 | 3 | 4 | Mean (s) | Speedup | Paired interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct float32 | 5.3673 | 5.3606 | 5.2868 | 5.3411 | 5.3390 | 1.000× | — |
| CUDA Graphs | 5.3252 | 5.4188 | 5.3184 | 5.3655 | 5.3570 | 0.997× | 0.991–1.004× |
| Full-size teacher cache | 4.5960 | 4.6889 | 4.5689 | 4.6397 | 4.6234 | **1.155×** | 1.147–1.164× |
| TF32 enabled | 3.5141 | 3.5454 | 3.5225 | 3.5449 | 3.5317 | 1.512× | 1.504–1.522× |
| BF16 autocast | 2.4376 | 2.4286 | 2.4341 | 2.4286 | 2.4322 | 2.195× | 2.179–2.205× |

- **Graph.** Captured the forward pass, backward pass and clipping of
  both independent networks on full batches. Left both Adam steps eager.
  Three full batches initialized the work and eight short batches ran
  eagerly. Each update made 325 graph replays. This design gained too
  little to warrant the extra buffer and optimizer handling.
- **Cache.** The teacher is a fixed copy of the starting pilot. Its
  penalty is still computed on every active minibatch. The
  [earlier cache](TRAINING_PERFORMANCE_LEARNER.md#d20-reassessment-of-teacher-reuse)
  reused results across matrix shapes and produced different policies.
  This version records first-epoch log probabilities by original row
  for full batches of 8,192. It computes every short batch directly.
  For the 7,943 rows in the first short batch it also computes one
  padded full batch so they can appear in later full batches. This
  reduces 336 teacher forwards to 50 and costs 31.48 MiB of cache for
  one update. Peak allocated GPU memory stayed near 1,535 MiB.
- **Reduced precision.** TF32 enabled Torch's `high` float32 matmul
  setting. BF16 used autocast inside the network and returned float32
  before reflection averaging and losses. Optimizer state remained
  float32. BF16 peaked at 1,322 MiB. Extrapolating the isolated ratios
  to the previous 54.396 learner seconds out of 82.271 seconds gives
  1.29× for TF32 and 1.56× for BF16 if everything else stays fixed.
  Neither full-turn projection was timed. Different actions, fight
  lengths and stopping decisions could change both.

### Measured turn with the revised teacher cache

Ran ten consecutive updates, numbered 4–13, with ordinary saves and
the panel. Compared the result to the ABI 9 control from the previous
pause. This is one full turn per configuration in separate windows.
Only the learner trials above have repeated paired timings.

| Stage | Control (s) | Cache (s) |
| --- | ---: | ---: |
| Generate 3,000 fights | 22.961 | 23.422 |
| Learn, 10 updates | 54.396 | 48.312 |
| Save, 11 writes | 0.916 | 0.914 |
| Cold reference, two pilot checks and panel | 3.657 | 4.005 |
| Other | 0.341 | 0.343 |
| **Whole turn** | **82.271** | **76.995** |

All ten learner intervals decreased. The learner saved 6.084 seconds
and the whole turn saved **5.276 seconds, 6.41% less time or 1.069×
throughput**. Both runs produced the same plan, ordered event counts,
3,480,623 samples, ten update statistics, final policy, teacher, critic
and Adam hashes, opponent scores, 808 evaluation inputs and results,
panel summary and byte-identical playable pilot.

This gain applies when the teacher penalty is positive. Critic-only
warmup has no teacher work. With the default half-life the penalty
becomes zero at iteration index 94. Production already skips all but
the last teacher call of each active epoch then. The cache provides
no expected gain in that phase. Early KL stops also reduce reuse.
Do not project 6.41% across the life of a pilot.


### Numerical results and held-out decisions

All five modes reproduced their own update statistics and state hashes
over warmup, four measured rounds and the fresh-process audit. All ran
eight epochs of 42 minibatches, with 336 steps per optimizer. Final
approximate KL was 0.004071 for control, graph and cache, 0.004216
for TF32 and 0.004075 for BF16. No mode hit the 0.02 stop.

**Exact comparisons.** The cache and graph each matched every bit of
the gradients entering Adam after clipping on all 672 steps, and the
complete control statistics and state hashes. In the cache audit every
one of the 66,012,480 teacher log probabilities matched direct execution
in the actual minibatch. The fresh-process audit of reduced precision
found differences at all 672 steps for both modes, including the critic.

**Direct arithmetic.** Compared the first 8,192 shuffled rows at
identical starting weights. The policy and teacher were identical at
this point, so each log and probability row below applies to both.
Outputs were finite float32, with differences summarized in float64
as candidate minus control. The log and probability comparisons cover
196,608 action values each. The critic comparison covers 8,192 values.

| Mode and field | Max absolute | P99 absolute | RMS | Signed mean | Over limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF32 log probability | 3.97e-3 | 1.41e-3 | 3.59e-4 | −3.86e-5 | 131,646 |
| TF32 probability | 5.34e-4 | 5.91e-5 | 1.26e-5 | +5.98e-12 | 17,598 |
| TF32 critic | 4.08e-4 | 1.96e-4 | 5.87e-5 | +2.32e-5 | 6,696 |
| BF16 log probability | 8.04e-2 | 3.21e-2 | 9.96e-3 | −1.28e-3 | 194,481 |
| BF16 probability | 1.58e-2 | 3.59e-3 | 7.41e-4 | −9.45e-11 | 38,222 |
| BF16 critic | 4.50e-3 | 2.28e-3 | 6.46e-4 | −2.89e-5 | 8,002 |

The largest absolute mean probability shifts per action were 2.14e-5
and 3.05e-4. TF32 changed two top choices with a maximum reference
log probability margin of 0.000245. BF16 changed 46 with a maximum
margin of 0.0358. Neither passes the predeclared limits.

**After the first update.** Flew the three exported pilots with the
same native float32 inference, Coded opponent, standard evaluation
starts, all 25 opponents, four strength cells, seeds 141700 and 141701
and 1,200-frame cap. Each mode flew 200 greedy and 200 sampled
deployments. Repeated the 1,200 deployments and checked the exact
action masks at the first change. Both runs wrote identical records.
The first tick is zero-based. Median tick and largest reference choice
margin use only deployments with changed controls. Sampled margins
include the common Gumbel draw. A changed evaluation means at least
one recorded field differed, which can include duration.

| Candidate | Changed controls / 200 | Changed evaluation | Median first tick | Max margin | Mean dealt | Mean taken |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy control | — | — | — | — | 0 | 0.89233 |
| Greedy TF32 | 56 | 37 | 58 | 0.1206 | 0 | 0.90805 |
| Greedy BF16 | 61 | 40 | 58 | 0.1206 | 0 | 0.89360 |
| Sampled control | — | — | — | — | 0.02447 | 0.93252 |
| Sampled TF32 | 151 | 133 | 88 | 0.2710 | 0.02386 | 0.94997 |
| Sampled BF16 | 149 | 132 | 85 | 0.1851 | 0.02609 | 0.92215 |

The largest sampled TF32 flip was action 0 to 1 against Thraddash
(SS, 141701, tick 48). BF16's largest was 3 to 1 against Androsynth
(WW, 141701, tick 145). Several post-update changes were well beyond
near ties. On sampled deployments the paired mean change in harm dealt
was −0.00061 for TF32 and +0.00162 for BF16, with descriptive standard
errors of 0.00076 and 0.00469. Both differences reversed sign between
seeds. This very early artificial pilot dealt no greedy damage. The
panels demonstrate changed behavior and give weak evidence about
playing strength. They cannot establish long-run training quality.

### Reproduction and next steps

Private inputs and detailed outputs remain in ignored
`work/measurements/ppo/performance/cpp-<id>` directories. The commands
below used the GPU Python environment. The first three require a fresh
confirmed pause and generate new IDs. Substitute those IDs downstream.
Group the GPU audit with the pause, then immediately notify the user.
The last two commands are an offline comparison and an untimed CPU
correctness check. No application build is required.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.gpu_investigation --checkpoint a327ebac7c01 --training-paused
.\.venv\Scripts\python.exe -B -m work.ppo.gpu_investigation --checkpoint a327ebac7c01 --training-paused --source ac17e36d3e95 --rounds 4
.\.venv\Scripts\python.exe -B -m work.ppo.gpu_investigation --checkpoint a327ebac7c01 --training-paused --cache-turn
.\.venv\Scripts\python.exe -B -m work.ppo.gpu_audit --source ac17e36d3e95 --trials 91d94dd284bc
.\.venv\Scripts\python.exe -B -m work.ppo.native_turn_check --run afaddd741858 --against bdd2420b403a
.\.venv\Scripts\python.exe -B -m work.ppo.gpu_deployments --trials 91d94dd284bc --workers 3
```

| Run and output | SHA-256 |
| --- | --- |
| `ac17e36d3e95/hashes.json` | `c06c3e8518bc5111bc6de8cfee5a38cf426071ca29f7037652a103c3d4ce44a6` |
| `91d94dd284bc/trials.jsonl` | `ad13d10b14a90d7ce128c4cf6b210e957c39e290774c3e508e843baedd0a0f69` |
| `7c22df4cf99c/audit.json` | `c4be0574295e96993eae0bd5a3eccf401a85e86a94c028bea94c8f5afaf0d7bd` |
| `afaddd741858/turn.json` | `19c6e1762981c8dd85a2fa60fc04bd68dd6e770ac5c1222a79f87200480b7112` |
| `afaddd741858/restore/models/Yehat-01.pth` | `4939225886c3d91023d0390fb078d5719174f6bdb9d1c0945b4d938c0e31f7fe` |
| `be205f8372d1` and `fdb8a20aefd9`, `deployments.json` | `70e6366472dc895a6a54f1cc7c6cb4db9d8e208b0fc93f4af6f747c11c1ac443` |

After timing, the harness gained an offline paired summary, safer
handling of temporary arrays and a stricter check of the two applied
action masks. The measured input was float16, so converting the
padding to float32 already made a copy. The saved graph and cache
methods match the final generated methods apart from making that copy
explicit. The private fight hashes and trial records were rechecked
offline.

**Next candidate.** Validate the revised cache for CUDA when the
penalty is positive. Test both reflection modes, different pilots
and batch tails, larger plans, early stopping, restarts and the
intended GPU and Torch combinations. Check same-size row shuffles
against direct teacher calls before enabling reuse on a device.
Retain the direct path for CPU and unverified configurations.
Measure several complete paired turns before a production decision.
Keep TF32 and BF16 private unless a separate training-quality study
is requested.


## 10. CUDA teacher reuse

24 December 2026. Implemented the recommended cache in
[PPOLearner](../src/training/ppo/learner.py). Only deterministic CUDA
training at the existing highest float32 precision without autocast
can use it. Keep CPU, critic warmup, zero penalty, single epochs and
plans without a full trainable minibatch on the direct path.

The current update owns the buffer. Once the chosen action scores
are gathered and entropy is computed, reuse the old log probability
storage. Before the first optimizer step compute the frozen teacher
in full-size windows, overlapping the final window to keep its shape
fixed. Check the actual first shuffled full minibatch bit for bit
against a direct call. On disagreement discard the buffer and evaluate
directly throughout. Recompute short batches at their true size every
epoch. The prototype's padded pass and first-epoch writes are no longer
needed. The shuffle check adds one teacher call per eligible update.
No seeds, state keys, runtime settings, resume checks or training
objectives changed. Existing private probes retain a direct control.

**Verification.** All 61 targeted tests passed on each installation.
Covered the legacy and enforced reflection paths, row-dependent and
shape-dependent teachers, short tails, skipped samples, bootstrap,
early KL stop, main and exploiter penalty cutoffs, changed inputs,
restart, native selection and fight parity. Rebuilt the standalone
ABI 9 accelerator to match the new source identity and verified both
bundle inputs. No application build or packaging tests.

The [untimed CUDA check](../work/ppo/teacher_validation.py) ran six
updates on two private pilots, one per reflection mode. Each passed
the shuffle guard. Every one of 22,020,096 teacher log probabilities
matched direct evaluation, as did all update statistics and state
hashes. Covered tails of 0, 1 and 8,191, including restoration between
updates. Results in `cpp-cde9dc5a96a7/shuffles.json`. Verify a real
turn and paired timings in the next confirmed measurement window.


## 11. BF16 follow-up and production cache checks

The user requested further investigation of BF16. Keep reduced precision
isolated from production. Use the saved private 300-fight workload to
compare the new cache against direct computation, network autocast,
hidden-layer BF16 gradients on both networks, the same on the critic
alone, and a higher-accuracy three-product variant. The
[gradient implementation](../work/ppo/bf16_math.py) keeps the forward
pass, output heads, bias reductions, gradient accumulation outputs,
optimizer and all storage for the pilot in float32. It rounds operands
of the hidden layers' backward matrix products to BF16. The split mode
adds both cross terms with BF16 representations of the rounding
residuals. Autocast is the earlier numerical experiment with the
production cache enabled.

**Criteria recorded before the trials.** Require the archived direct
result and exact production cache result. Repeat each numerical mode
from the same state, including a fresh-process audit. Keep the section
9 arithmetic limits for predictions. For gradient-only modes require
identical first-minibatch predictions, teacher, old log probabilities,
advantages and ratios. Report absolute gradient errors and check
relative L2 error below 0.5% for each network's clipped first gradient.
This is an experimental screening limit. Check all results for
nonfinite values, investigate changed KL stopping and keep at least
a 2% learner saving as the initial performance guide.

**Quality screen.** Use the four private D21 supervised copies with
enforced reflection, two training seed streams and fresh greedy and
sampled panels. Primary outcome is paired mean harm dealt against
Coded under greedy play. Use a provisional 2% relative reduction in
the overall mean as a material loss and look for any hull losing over
5%. Report a descriptive 95% interval resampling whole ships and
paired training streams, plus net harm and early empty losses. A short
screen can reject a candidate or justify longer tests. It cannot clear
a new default or predict eventual strength. Keep the production
objective, scoring and version 4 compatibility unchanged.

[Timing and replay](../work/ppo/bf16_study.py) and
[quality study](../work/ppo/bf16_quality.py) use new private output
roots. The [five new tests](../tests/test_bf16_study.py) passed with
12 related tests on each installation. A small untimed CUDA matrix
check confirmed identical forward values for the gradient-only modes.
Request and wait for a new training pause before the grouped runs.


### Preflight

The audit also applies each updated network in float32 to the exact
first minibatch. This separates the initial arithmetic difference from
the effect on exported decisions after all optimizer steps. The five
focused tests passed again. Another 50 targeted CPU tests passed for
advantages, version 4 restoration, saved pilots, league scheduling,
stage 6 and transfers. Timing is pending a fresh confirmed pause.


### Untimed four-pilot arithmetic check

The [short probe](../work/ppo/bf16_probe.py) uses the private D21
copies for Yehat, VUX, Pkunk and Chmmr. For each, collect 25 fights
with seed 151830, one per opponent, rotating the four strength cells,
and a 480-frame cap. Hold these inputs and the initial critic fixed
between modes. Exercise the first policy step without prior critic
warmup, then complete two epochs, four optimizer steps per network.
This is a numerical check only. No timing or performance warmup.

Both fresh processes produced identical reports across 42,114 samples,
including the full-batch cache, short tails, all six modes and all five
state hashes per mode. The cache and direct learner agreed exactly.
For the gradient-only experiments, all starting predictions, advantages
and ratios matched float32. Autocast's maximum starting absolute log
probability errors ranged from 0.0795 to 0.104 across these ships.

| Mode | First policy gradient relative L2 | First critic gradient relative L2 | Largest absolute probability change after four steps | Top choices changed / 32,768 |
| --- | ---: | ---: | ---: | ---: |
| Autocast | 3.06–5.18% | 0.342–0.856% | 0.0449 | 39 |
| Both networks' gradients | 0.212–0.234% | 0.0539–0.109% | 0.000441 | 0 |
| Critic gradients only | 0 | 0.0539–0.109% | 0 | 0 |
| Split gradients | 0.000505–0.000539% | 0.000192–0.000270% | 0.00000304 | 0 |

The last two columns compare the updated policies evaluated in float32
on the same first 8,192 rows per ship. Critic-only gradients cannot
affect the current policy because advantages are fixed before learning
begins. The next update will see the changed critic. The largest
autocast flip crossed a reference log margin of 0.179 on Yehat.
These results cannot establish performance or sustained playing strength.

Both `cpp-9427a93b1c55/probe.json` and `cpp-8f6a99cdf0b8/probe.json`
have SHA-256 `8f2476889763722124ac6ba2383875dd91c1ff21f3517b832713824901e818a1`.


### Grouped run and harness checks

24 December 2026. The user confirmed the grouped run. StarAI and Python
training processes were absent before timing. All GPU work and fresh
fight panels ran in the same pause, about 17 minutes. The user was
notified immediately when training could resume. The source learner
was `133865d1`, with the private experiments through `ca822513` and
the following local harness fixes. No production code, dependencies,
packaging or user data changed in this run.

- The direct-mode mock recorded GPU tensor arguments, keeping about
  448 MiB per call until garbage collection. The six-round screen
  showed a peak of 4,213 MiB as a result. Retained those timings and
  repeated all six modes with a plain function, one warmup each and
  two more paired rounds. Recorded allocations before and after each
  update. The separate full-turn comparison used a plain function
  throughout.
- The first quality run (`574c2e7b6d10`) stopped during critic warmup.
  Adam has no policy state until it takes a step. The recorder now
  reports zero for that case. Restarted the entire study in a new
  directory before collecting results.
- Added a [second greedy panel](../work/ppo/bf16_confirm.py) after a
  Pkunk result crossed the per-ship review threshold. It uses the same
  saved pilots and eight fresh evaluation seeds. Its results are
  separate from the planned four-seed panel.

All 29 targeted tests passed in both AI Python environments, including
new regression tests for observation retention and warmup accounting.
Offline checks verified all deployment keys and counts, finite results,
matching greedy and sampled pilot weights and aggregate scores against
the individual records. Both training seeds used the same ordered test
starts in each mode.


### Paired production turns

Restored the private Yehat checkpoint `a327ebac7c01` separately for
each ten-update turn. Same RTX 3090, Torch 2.15.0+cu132, eight learner
threads, 24 workers and ABI 9 release as section 9. Each turn includes
3,000 fights, 3,480,623 samples, 11 saves, the cold reference, two
pilot checks and a league panel. Initialization and worker startup
are outside the timer. The only switch was teacher reuse.

| Pair and order | Direct run | Cache run | Direct (s) | Cache (s) | Speedup |
| --- | --- | --- | ---: | ---: | ---: |
| 1, direct first | `4b8301ad6c18` | `cca2f0581f7d` | 85.023 | 77.444 | 1.098× |
| 2, cache first | `6a73052b6f5b` | `206a02edfc7f` | 84.410 | 77.566 | 1.088× |
| Mean | | | **84.716** | **77.505** | **1.093×** |

**7.21 seconds saved, 8.51% less elapsed time, 9.30% more throughput.**
Learning fell from 56.180 to 48.591 seconds (13.51% less). All 20
same-index learner comparisons favored the cache. Peak CUDA allocation
was 1,532 MiB for both. Generation averaged 23.306 versus 23.511 seconds.
Kept the second cache turn's 1.794 seconds of saving time, compared
with 0.898–0.912 in the other three. With only two whole-turn pairs,
the observed ratio range is more informative than a precision claim.
This is a positive-penalty turn. Expect little benefit during warmup
or after the teacher penalty expires.

The four runs matched on input inventories, plans, all event counts,
update statistics, final learner and optimizer hashes, opponent scores,
all 808 evaluation inputs and results, the panel and the published
pilot bytes. Their `checks.json` and playable pilot SHA-256 digests
also match the earlier production comparison in section 8.

### Frozen learner comparison

Replayed the 343,815 ordered samples from `ac17e36d3e95` at identical
initial state and shuffle seeds. All modes except direct use the
production cache. The synchronized update timer includes allocations
and excludes state restoration and diagnostics. Exclude one warmup per
mode, rotate the order and reverse alternate rounds. Report speedup as
mean cached float32 time divided by the mode mean. The descriptive 95%
interval uses nearest percentiles over all 46,656 resamples of six
whole rounds. The two-round repeat below uses the memory fix.

| Mode | Mean s | Median paired ratio | Speedup | 95% interval | Repeat s | Repeat peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cached float32 | 4.631 | 1.000 | 1.000× | — | 4.754 | 1,525 |
| Direct float32 | 5.344 | 0.867 | 0.867× | 0.864–0.869 | 5.473 | 1,525 |
| BF16 autocast | 2.274 | 2.052 | 2.037× | 2.007–2.059 | 2.251 | 1,312 |
| BF16 gradients, both networks | 3.735 | 1.242 | 1.240× | 1.232–1.247 | 3.707 | 1,525 |
| BF16 gradients, critic only | 4.095 | 1.131 | 1.131× | 1.128–1.134 | 4.136 | 1,525 |
| Split gradients | 5.992 | 0.770 | 0.773× | 0.767–0.780 | 5.973 | 1,525 |

All six output signatures matched their own fresh-process audits and
memory repeats. Each repeat began with about 24 MiB allocated. Compared
with direct, the cache reduced elapsed learner time 13.3% in the main
screen and 13.1% in the repeat. Against the cache, gradient-only BF16
saved 19.4% on both networks and 11.6% on the critic alone. The split
mode cost 29.4% extra, so excluded it from longer training.

**Conditional projections.** Scaling only the 48.591 learner seconds
of the 77.505 second cached turn by the six-round ratios gives 68.1 s
(1.14×) for both networks' gradients, 71.9 s (1.08×) for the critic
alone and 52.8 s (1.47×) for autocast. These are estimates. No BF16
full turn was timed. A changed policy can change flight length and
the number of optimizer steps.

### Numerical audit after a full update

The production cache matched every archived float32 statistic and
state hash. It served 328 full minibatches. Recomputing the teacher
on all 336 minibatches found zero differences in 66,012,480 log
probabilities. Each mode completed 336 policy and 336 critic steps.
Final KL was 0.004071 for both float32 modes and critic-only BF16,
0.004075 for autocast, 0.004054 for both networks' BF16 gradients
and 0.004115 for split gradients. All stayed below 0.02.

The gradient-only modes reproduced the first batch's predictions,
teacher, old log probabilities, advantages and ratios exactly.
Autocast changed log probabilities by up to 0.08043 and critic values
by 0.00450 at the start, exceeding the limits in section 9. First
clipped gradient errors are candidate minus cached float32. Policy
and critic have 624,664 and 612,865 entries respectively.

| Mode and gradient | Relative L2 | Max absolute | P99 absolute | RMS | Signed mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Autocast policy | 2.272% | 2.01e-4 | 1.60e-5 | 4.14e-6 | +2.86e-8 |
| Autocast critic | 0.495% | 1.61e-4 | 8.55e-6 | 2.32e-6 | +1.14e-8 |
| Both networks, policy | 0.154% | 6.54e-6 | 1.09e-6 | 2.80e-7 | −1.01e-9 |
| Both or critic only, critic | 0.072% | 1.60e-5 | 1.52e-6 | 3.39e-7 | −5.57e-9 |
| Critic only, policy | 0 | 0 | 0 | 0 | 0 |
| Split policy | 0.000294% | 1.71e-8 | 1.98e-9 | 5.35e-10 | +7.42e-13 |
| Split critic | 0.000240% | 4.84e-8 | 5.01e-9 | 1.12e-9 | +2.21e-11 |

Re-evaluated the updated pilots in float32 on the same first 8,192
observations. Top choices changed on 44 rows for autocast, 32 for both
networks' BF16 gradients, zero for the critic alone and 52 for split
gradients. Largest flipped reference log margins were 0.098, 0.236,
zero and 0.237 respectively. Only changing the critic leaves this
update's policy identical because its advantages are already fixed.
Later updates see the changed value estimates. Even the split method's
very small initial error did not ensure the same trained decisions.


### BF16 training quality

**Keep cached float32 in production.** No tested BF16 mode combined a
clear speed gain with consistent results across ships. The most promising
speed and accuracy compromise, BF16 gradients on both networks, exceeded
the 5% loss threshold on Pkunk on both greedy panels. Its improvement
on Yehat drove the initial fleet average. The critic-only mode also had
a material VUX loss on the fresh panel. Autocast exceeded the numerical
limits before optimization. Keep these experiments isolated.

**Training design.** Start each ship from its private D21 paired copy
with reflection enforced. Use the main pilot seed recipe with bases
100000 and 101000. Share three float32 critic warmups and identical
policy flights, then collect each distinct policy's own samples for
ten updates. Per update, use the first seed, all 25 opponents, all
four strength cells, the ordinary empty-pool Coded and Original draw,
100 fights and a 480-frame cap. All modes share the production teacher
cache. Each completed 80 policy updates and 3,680 policy optimizer
steps. No KL stop changed. A mid-run restore and repeat for the first
Yehat stream matched the uninterrupted update statistics and state
hashes in all four modes.

| Mode | Policy training samples | Mean KL | Highest KL |
| --- | ---: | ---: | ---: |
| Cached float32 | 3,399,656 | 0.00633 | 0.00994 |
| Autocast | 3,404,064 | 0.00633 | 0.00856 |
| BF16 gradients, both networks | 3,401,203 | 0.00634 | 0.00991 |
| BF16 gradients, critic only | 3,399,872 | 0.00640 | 0.00862 |

**Planned evaluation.** Each of the 32 resulting pilots flew 400
greedy and 400 sampled single deployments against Coded at the
1,200-frame cap. The same starts used seeds 151700–151703. Primary
outcome is mean greedy harm dealt. Each ship and training stream has
equal weight. The descriptive 95% intervals are for absolute differences
in mean harm dealt, from 10,000 hierarchical bootstrap draws of ships
and paired streams within ship, seed 131700. They describe variation
in this small set. Repeated flights of one pilot do not provide more
independent trained pilots.

| Greedy mode | Mean dealt | Relative change | Paired change [95% interval] | Better streams / 8 | Mean net | Early empty loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cached float32 | 0.87472 | — | — | — | −0.01451 | 24.81% |
| Autocast | 0.89302 | +2.09% | +0.01830 [−0.01475, +0.05941] | 4 | +0.00754 | 25.56% |
| Both networks | 0.88616 | +1.31% | +0.01144 [−0.03733, +0.08579] | 2 | +0.00529 | 25.78% |
| Critic only | 0.89027 | +1.78% | +0.01555 [−0.01535, +0.07453] | 3 | +0.01128 | 25.22% |

The sampled panel gave mean harm dealt of 1.00743 for float32,
1.00498 for autocast (−0.24%), 1.01476 for both networks (+0.73%)
and 1.00028 for critic only (−0.71%). Sampled net harm was 0.13661,
0.12425, 0.12846 and 0.12028 respectively. The sampled harm dealt
intervals all included zero change. None of the initial mean changes
alone establishes a training improvement.

**Fresh evaluation.** After seeing Pkunk's decline, held the same
32 trained pilots fixed and tested all four ships on 800 new greedy
starts per pilot, seeds 152700–152707. No additional training.
The table gives float32 means and each mode's relative change on
each panel. Percentages for low-scoring VUX amplify small absolute
differences. For example, its fresh critic-only mean was 0.11685,
a decline of 0.01402.

| Ship | Greedy panel | Float32 | Autocast | Both networks | Critic only |
| --- | --- | ---: | ---: | ---: | ---: |
| Yehat | Planned | 0.88789 | +6.42% | +13.65% | +8.94% |
| Yehat | Fresh | 0.94855 | +2.59% | +7.78% | +3.86% |
| VUX | Planned | 0.12983 | −2.33% | −2.65% | +1.92% |
| VUX | Fresh | 0.13087 | −9.39% | −7.31% | −10.71% |
| Pkunk | Planned | 0.80862 | −2.65% | −5.40% | −1.94% |
| Pkunk | Fresh | 0.80514 | −1.72% | −5.85% | −4.12% |
| Chmmr | Planned | 1.67255 | +2.43% | −1.70% | −0.24% |
| Chmmr | Fresh | 1.65383 | +1.80% | −1.44% | −1.58% |

| Fresh greedy mode | Mean dealt | Relative change | Paired change [95% interval] | Mean net | Early empty loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cached float32 | 0.88460 | — | — | +0.01070 | 25.56% |
| Autocast | 0.89166 | +0.80% | +0.00707 [−0.02114, +0.04184] | +0.01480 | 25.50% |
| Both networks | 0.88291 | −0.19% | −0.00169 [−0.04507, +0.05598] | +0.00552 | 25.63% |
| Critic only | 0.87542 | −1.04% | −0.00918 [−0.03699, +0.04256] | +0.00121 | 25.98% |

Both Pkunk training streams lost greedy harm dealt with BF16 gradients
on both panels. All three fresh intervals include losses beyond the
2% overall guide. This study cannot distinguish a lasting effect of
precision from variation across training runs. It covers two streams,
four ships and short training fights without neural opponents. A
future trial would need more independent training seeds, ordinary
300-fight updates, a populated pool and longer learning to test time
to matched skill. Additional starts on these same pilots would leave
the training sample size unchanged.

### Repeating the grouped comparison

Private data are under `work/measurements/ppo/performance/cpp-<id>`.
Obtain a fresh confirmed pause for a new window. Run from the checkout
with the GPU interpreter, `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and
`MKL_NUM_THREADS` set to 1. Substitute new output IDs for replay and
confirmation. Release the pause immediately after the last run.

```powershell
.\.venv\Scripts\python.exe -B -u -m work.ppo.bf16_study --training-paused --rounds 6
.\.venv\Scripts\python.exe -B -u -m work.ppo.bf16_study --training-paused --replay 3e9134ad8432
foreach ($mode in 'direct','control','control','direct') {
    .\.venv\Scripts\python.exe -B -u -m work.ppo.bf16_study --training-paused --turn $mode
}
.\.venv\Scripts\python.exe -B -u -m work.ppo.bf16_quality --training-paused
.\.venv\Scripts\python.exe -B -u -m work.ppo.bf16_study --training-paused --rounds 2
.\.venv\Scripts\python.exe -B -u -m work.ppo.bf16_confirm --training-paused --study ca4756f8d85f
```

| Private result | SHA-256 |
| --- | --- |
| `3e9134ad8432/trials.jsonl` | `b75f70a88faad625befbddea5c59408518009e0f7bfd6778d12007d64cc2d09b` |
| `6f489e434975/audit.json` | `6baf4da8736ccdf1cba40c8c2d9bb0d3c53e654fec912c9248794d83edecaaad` |
| `fd3d38fbebb6/trials.jsonl` | `6f1b43594e8e5d27e41cf7dd9785c012b03310a69234df6d5646f6524f715404` |
| `ca4756f8d85f/summary.json` | `a925a6fc663d36e3a5e3800646bc97db60a974a30dd42edc19c2951c373e6f29` |
| `8bab512eb8cf/summary.json` | `a3f1389ef074a8004978faf94a2fa09b079b0ecdbc69c91ebec8a97077f0d039` |

## 12. Windows accelerator access

On 24 December the GPU package lacked both accelerator files. Starting
training from source under the player's Windows account then failed with
`PermissionError` while hashing the DLL. Moving files out of the compiler's
private temporary directory preserved permissions limited to the owner,
administrators and SYSTEM. Checks run as the compiler account had passed.
The bundler omits a pair it cannot read.

The standalone builder now copies each file atomically through the output
directory, DLL first and manifest last. Both inherit the checkout's normal
permissions. The trainer can start on Python if collecting metadata or
hashing any optional input fails. Required library errors still propagate.
The existing identity checks still guard workers and active batches.

Rebuilt the standalone pair. Under the player's account, the bundle
selector accepted both files, a fresh trainer and spawned worker agreed on
the accelerated simulation, and a synthetic Supox fight delivered 96
samples with Python dispatch blocked. All 27 targeted tests passed,
including publication, denied reads, worker identity and fight parity.
The running source trainer subsequently loaded the DLL and CUDA and
completed an iteration. No benchmark or application build ran. Verify
the packaged files and actual DLL loading at the next packaging check.

## 13. Required C++ acceleration in AI releases

The next GPU build also lacked the DLL and manifest. The earlier training
screen and timing edits had changed the Python source digest, and the
bundler silently omitted the outdated pair. The running build was doing
its simulation in Python. The full source check remains in place.

Both AI commands now probe under the selected interpreter, rebuild the
standalone pair when needed and require native parity even with
`-SkipTests`. The compiler search covers both Windows Program Files
directories. Bundling fails if the pair is missing or stale. The plain
release remains separate. The AI smoke test compares a deterministic
96-frame fight in a Python worker and the C++ dispatcher, checks native
execution and records hashes of the executable, DLL and manifest.
Publication and archive retries check those files against that record
in the distribution directory and in the completed ZIP.

The training screen shows the learner device and distinguishes C++
readiness from the share of completed fights run fully in C++. The log
includes the ABI, DLL identifier or fallback reason and separate counts
for fully native fights, C++ physics with Python decisions and Python
fights. Missing or incompatible accelerators still allow Python training
without a compiler on the player's machine.

The full suite exposed a dependency on the old minibatch loop in the
private CUDA Graphs comparison. The comparison now inserts replay after
the progress callback. Its CPU test checks all 15 steps including nine
replays, with the same final learner state as the control.

The probe rejected the stale pair. After a standalone rebuild, both
CPU and CUDA Python environments passed all seven parity checks. A
source-level trial confirmed one native fight with identical Python
results. A forced fallback trial logged the reason and counted one
Python fight. All 2,567 source tests passed with the accelerator enabled
and CUDA hidden. The running distribution was left untouched. Application
builds, packaged fights and ZIP verification await the packaging run.

## 14. Windows High QoS

25 December 2026. The running GPU build reported 31,800 of 31,800
completed fights fully native. Simulation time varied even within that
build. The benchmark requests High QoS and the Python workers do too,
but native fights run on threads in the trainer, which previously
requested only below-normal priority.

Scheduled training and command-line training and evaluation now use
the existing High QoS context for the lifetime of the fight pool.
It restores Windows management on exit, including pause and failure.
Each native worker also requests High QoS once at thread startup.
Requests are best effort. Below-normal priority, affinity, worker counts,
the game process and training state are unchanged.

Rebuilt the standalone source accelerator. All 37 targeted checks
passed in each Python environment with CUDA hidden, including native
parity, denied thread QoS and pause and resume. An isolated Windows
check of both CLI paths confirmed successful process and thread requests,
below-normal priority and cleanup with training and evaluation stubbed.
The running distribution was untouched.

The user then confirmed training had stopped and the application had
exited. During that pause, `work.ppo.native_qos_benchmark` ran 300
Yehat fights against all 25 hulls, four strength cells and seeds
141730–141732. Each fight runs 4,800 frames (200 seconds). The private
fixture uses 175 distinct reflected network snapshots across the league,
flat initial scores, and the normal opponent draws. It selected 150
neural fights (106 distinct opponents), 116 Coded and 34 Original.
All 300 used native execution. Timing includes policy loading, packing,
scheduling and ordered collection, excluding startup, fixture creation,
hashing and learning. The trainer stayed below normal priority with all
24 logical processors available and one BLAS thread per worker.

Run `cpp-f5054f7f59af` held the earlier scheduler fixed. The control
left execution speed to Windows. The other side requested High QoS in
the trainer process and its calling thread. All 24 worker requests
succeeded on every enabled run. After one warmup per arm the four
alternating pairs took the following times in seconds.

| Pair | Windows managed | High QoS |
| --- | ---: | ---: |
| 1 | 54.21 | 27.23 |
| 2 | 66.68 | 27.61 |
| 3 | 66.82 | 28.64 |
| 4 | 64.54 | 28.20 |
| Mean | 63.06 | 27.92 |

That is 2.26× throughput, 55.7% less elapsed time. The median paired
ratio was 2.31× (range 1.99–2.41×, paired 95% interval 2.08–2.38×).
Process CPU seconds per wall second rose from 6.69 to 19.36, so under
contention the tradeoff includes more CPU use. Windows management is
sensitive to system load and foreground activity. A run already using
the cores effectively can see a much smaller gain.

## 15. Reflected opponents and float32 advantages

The earlier native scheduler put unrelated neural opponents into
groups sharing the trainee's matrix. Only matching opponents could use
the second packed matrix. With many different opponents in a rollout,
the extra matrix reads overwhelmed the benefit of grouping.

On verified CPUs, an otherwise unpaired reflected opponent now flies
independently against the reflected trainee. The worker packs just
that opponent's weights for the call (about 2.33 MiB), unless the batch
already holds them. Repeated opponents still share packed weights.
The last wave remains independently schedulable. Evaluation, copying,
non-reflected policies and unsupported CPUs keep their existing paths.
The training log counts fights in completed groups and how many share
both policies. Cancelled dispatches contribute nothing.

A 600-frame screen (`cpp-0711fa00342e`, three pairs) averaged 3.78 s
before and 2.39 s with singleton opponents and all weights prepacked.
Trying longer jobs first took 2.56 s. Ten workers took 2.21 s in that
screen, insufficient evidence to change the user's worker count.
The retained approach keeps the configured concurrency and avoids
holding 107 tiled copies at once.

### Simulation at 200 seconds per fight

Run `cpp-6fdaa0780dfa` used the same private plan as section 14 with
High QoS throughout. One excluded warmup pair preceded four alternating
pairs. The earlier schedule shared the trainee in 276 fights and both
networks in 69. The new schedule shared the trainee in 208 and both
in 69. Both kept 32 tiled networks for reuse. The process peak across
the comparison was 2.71 GiB.

| Pair | Earlier schedule (s) | New schedule (s) |
| --- | ---: | ---: |
| 1 | 28.57 | 14.33 |
| 2 | 28.47 | 14.71 |
| 3 | 29.36 | 15.39 |
| 4 | 29.04 | 13.40 |
| Mean | 28.86 | 14.46 |

Throughput doubled, with 49.9% less elapsed time and process CPU time
down from 545 to 296 seconds per batch. The median paired ratio was
1.96× (range 1.91–2.17×, paired 95% interval 1.92–2.10×).
All 20 runs across both experiments, including warmups, produced the
same 300 ordered fight hashes covering every field, 1,440,000 frames
and 1,390,703 samples. The final schedule delivered 20.75 fights,
99,608 frames and 96,198 samples per second. The two experiments have
separate controls. Use the direct iteration comparison below for their
combined effect. Intervals here and below use every possible resample
of whole measured pairs. The small samples limit extrapolation.

### Learner

Generalized advantage estimation now batches independent fights in
NumPy. Each backward step keeps the original float32 operation order,
life boundaries, final bootstrap and sample order. Use the scalar loop
for small batches, more than twofold padding, nonstandard precision
or offline loss reweighting. No checkpoint, optimizer or precision
changes. A randomized byte comparison covers weighted rewards,
unequal lengths, zero-length fights, life endings and missing bootstraps.

## 16. Combined CUDA training comparison

25 December 2026. Run `cpp-463c7017bd7f` used the RTX 3090,
Torch 2.15.0+cu132, eight learner threads, 24 logical processors and
the private reflected Yehat league above. Three 50-second critic
iterations established a private checkpoint. Each trial restored and
verified the same checkpoint and plan before timing the next real
`ShipTraining.iterate` with CUDA synchronization and save. Opponent
scores from warmup now influence the draws. The control used Windows
management, the earlier scheduler and the scalar advantage loop.
The other arm enabled all three changes together. These comparisons
exclude restoration, process startup, evaluation and league panels.

### Five pairs at 50 seconds per fight

| Pair | Previous (s) | Optimized (s) |
| --- | ---: | ---: |
| 1 | 16.87 | 9.01 |
| 2 | 20.61 | 8.87 |
| 3 | 20.70 | 8.98 |
| 4 | 22.32 | 9.26 |
| 5 | 20.77 | 9.57 |
| Mean | 20.26 | 9.14 |

The full update took 54.9% less time, **2.22× throughput** (paired
95% interval 2.04–2.36×, median 2.30×, range 1.87–2.41×).
The first warmup pair was excluded. All 12 runs agreed on 348,830
samples, update statistics, teacher, policy, critic, both Adam states,
opponent scores, next seeds and opponents, and published weights key.
Peak CUDA allocations reached 1.48 GiB in each arm. The process peak
was 2.62 GiB. Full iteration throughput rose from 17,221 to 38,171
samples per second.

| Mean time in seconds | Previous | Optimized |
| --- | ---: | ---: |
| Dispatch through ordered delivery | 15.081 | 4.129 |
| Learner update | 5.026 | 4.903 |
| Advantage calculation within learner | 0.220 | 0.007 |
| Save and publication | 0.100 | 0.076 |

Simulation accounts for most of the savings. Advantage calculation
is much faster in isolation, with a small effect on the full update.
Time outside these calls includes selecting opponents and updating
their scores. The advantage row is included in learner time.

### One pair at 200 seconds per fight

Run `cpp-1f17a9adc79d` used the same post-warmup inputs as the 50-second
test. Only the frame limit differed in the saved plans. Both arms
produced 1,390,787 samples and passed the same output checks. This was
the first policy update after restoration, previous settings first,
with no discarded pair at this length.

| Seconds | Previous | Optimized |
| --- | ---: | ---: |
| Full iteration | 88.03 | 33.43 |
| Dispatch through ordered delivery | 68.14 | 14.42 |
| Learner update | 19.67 | 18.85 |
| Advantage calculation within learner | 0.804 | 0.026 |
| Save and publication | 0.105 | 0.076 |

This pair saved 54.60 seconds (62.0%, 2.63× throughput). The process
high-water mark reached 5.29 GiB, with 2.91 GiB of peak CUDA allocations.
The previous settings ran slower here than many iterations in the user's
application. Do not apply the 2.63× ratio to those logs. Benefits depend
on Windows scheduling and the proportion of distinct reflected opponents.
No live checkpoints or packaged files were used for these timings.

The learner now took 56% of the long update. A further 10% reduction
in learner time would save about 1.9 seconds, roughly 6% more iteration
throughput with other costs fixed. Prefer exact float32 improvements.
The earlier BF16 experiments changed behavior, and starting the next
batch before the update finishes would use stale policy weights.

### Reproduction

During a confirmed pause, use the standalone source accelerator and the
CUDA Python environment. The first two commands measure dispatch only.
The last two use CUDA for the complete iteration. Generated checkpoints,
plans and per-run measurements stay under the ignored private work tree.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.native_qos_benchmark --training-paused
.\.venv\Scripts\python.exe -B -m work.ppo.native_batch_benchmark --training-paused --frames 4800 --pairs 4
.\.venv\Scripts\python.exe -B -m work.ppo.native_iteration_benchmark --training-paused --frames 1200 --pairs 5
.\.venv\Scripts\python.exe -B -m work.ppo.native_iteration_benchmark --training-paused --frames 4800 --pairs 0
```

### Verification

The user received the all-clear when measurements ended. The standalone
ABI 9 accelerator passed the source probe in both Python environments.
All 51 targeted CPU tests and all 2,572 source tests in the CUDA
environment passed with CUDA hidden. Coverage includes denied QoS,
cancelled batches, pause and resume, singleton and grouped opponent
parity, evaluation, copying, and both advantage paths. No application
build or packaged smoke test ran. The existing build remains unchanged.
