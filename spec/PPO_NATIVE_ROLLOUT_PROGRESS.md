# Native rollout integration progress

2026-12-19 · [Implementation specification](PPO_NATIVE_ROLLOUT_SPEC.md)

Starting at `5c62e43e` with a clean tree. The packaged application was
active. Development uses source files, private fixtures and isolated test
roots. No packaging or performance tests are authorized by the earlier
window. Ask for a new training pause and wait for confirmation before any
benchmark or warmup. Notify the user immediately at the end of a window.

The first milestone is an optional general backend, mixed scheduling
and an initial set of hulls. Defer a larger port until mixed results
have been reviewed. Gameplay and saved pilots remain Python-owned.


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
per second. Four later sprite tests failed and one raised an error. The test now isolates
the asset cache and restores display settings in cleanup. All 33 native
and resource tests passed together after this change. Forcing Python
through `STARAI_PPO_NATIVE=0` passed the ten library-independent tests
and skipped only the differential test. The final release DLL passed the 108-fight matrix again, repeated the
40 eligible checkpoint fights exactly, and passed the mixed learner test
under the CPU-only environment. All 2,517 source tests passed in the
main environment. The two AI bundle input lists were checked at source
level. No packaged application has been built.

Implementation commits are `ba37b561` (scope), `2e623893` (standalone
engine), `7b99dfd3` (scheduling) and `2e77b0e1` (coverage and checks).
The local, ignored release DLL has SHA-256
`064ab88e20384330ef04667ccf16b99a8513845eddb85e6d24e01bb42c19c758`.

## 4. Paired benchmark prepared, awaiting a new pause

No performance measurement, profiler or warmup has run for this integration.
The packaged trainer was active. Ask the user to pause training and confirm
before using the command below. The previous confirmation has expired.
When the run finishes or stops, immediately notify the user that training
can resume. No application build is involved.

```powershell
.\.venv\Scripts\python.exe -B -m work.ppo.native_rollout_benchmark --checkpoint a327ebac7c01 --device cuda --pairs 5 --training-paused
```

This reuses a private post-critic checkpoint from the earlier experiment,
restored into a fresh ignored directory for each arm. Require the same
Yehat policy, scores, snapshots, RNGs, 300 opponents and seeds before
each iteration. Use one process pool across arms with the configured
logical CPU count, single-threaded worker BLAS and eight learner threads.
Switch only the scheduler's accelerator off for the Python control.
Exclude one warmup pair, alternate the remaining pairs, compare all
ordered Fight hashes, league scores, update statistics and learner hashes.
Report separately the eligible 40-job subset, all 300 jobs through ordered
delivery, learning, and the complete CUDA iteration including save. The
subset is a separate dispatch after each iteration. Restoration, equality
checks and hashing are outside the timed intervals. The paired interval
uses 10,000 bootstrap resamples. Retain the raw trials under the printed
private output directory. The 4.53× experimental ratio does not estimate
the speedup of a mixed iteration.

The earlier CUDA control took about 54 seconds per iteration. Plan for
roughly 12–15 minutes including the warmup pair, subset checks and setup.
Revisit further roster coverage after these measurements. Keep gameplay,
more controller ports and packaging verification separate.
