# Phase 9 — Test a Python-only optimization

2026-12-14 · Started clean at `f9719fea`. Used the phase 7 main
environment, fixture digest `0f7d29c6744181db` and game and assets
`67e832e04c13d72b`. All paired timings cover CPU fight dispatch and
ordered return. The case for this experiment came from the
[serial profile](TRAINING_PERFORMANCE_REFERENCE.md#where-one-worker-spends-time).

## Observation reads

D17 already shares the viewer-independent ship block and per-object
attributes in the frame context. The two viewers can still have different
object counts. Kept that lifetime, the visibility filter, timing, history,
slot keys and observation schema unchanged. No new cache.

Tested a private copy of `src/training/observation.py` (SHA-256 prefix
`6c7f33bcf8a0d94a`) against R (`62b39f4d0aba922d`). Both were loaded
under the ordinary name, checking paths and hashes in every process.

- Check exact list and tuple types before the abstract sequence check.
  Still require at least two elements and only read the first two.
- Return pairs of finite built-in floats directly. Convert other pairs
  component by component as before. Use the scalar's original finite
  float or convert a built-in integer once. Keep boolean, subclass,
  missing, nonfinite and invalid-value handling, including the caller's
  default. No narrowing.
- Added tests of signed zero, nonfinite values, booleans, large integers,
  overflow, numeric subclasses, general sequences, malformed inputs and
  mutation after a read.

`performance_numbers.py` captured the first three Quick Yehat flights
against Coded, Original and neural. All three still matched the untraced
results. Saved 86,414 scalar reads, 33,760 vectors and 16,900 position
checks with attributes frozen at read time. In fresh processes, replayed
the same values on simple objects once for verification and warmup,
then ten times for timing. Trace digest `7131741777ebde8f`, identical
output digest `469356499cd3c35c`. R/candidate seconds were
0.3710/0.2064, 0.3675/0.2160 and 0.3625/0.2086. Median local time
fell 42.47% (41.22–44.37%). At the 7.36% profile share for numeric
conversion alone this suggests about 3.1% less fight time, subject to
the costs of attribute access, the extra position check and profiling.

## Paired fights

Alternated AB/BA in fresh processes with a warmup per arm. Reported
intervals resample 10,000 sets of whole pairs with seed 131700. Small
samples, with all pairs retained. The independent initial R Quick runs
took 8.446 and 8.323 s. All six paired Quick runs matched R
(`b1264d8b88f61009`, 7,680 frames, 7,175 samples) including raw traces.
The separate three trained-copy flights per arm matched phase 7 as well.

| Panel | Ordered seconds R/candidate | Median time saved | 95% interval | Median throughput gain |
| --- | --- | ---: | --- | ---: |
| Quick, 1 worker | 8.506/8.082, 8.338/8.092, 8.491/8.118 | 4.39% | 2.95 to 4.98% | 4.59% |
| Mixed Yehat, 24 workers, 1–5 | 40.543/39.087, 40.097/39.360, 40.292/40.045, 40.824/40.547, 40.705/40.128 | 1.42% | 0.61 to 3.59% | 1.44% |
| Mixed Yehat, 24 workers, 6–10 | 40.821/40.401, 40.646/39.785, 41.215/40.051, 40.580/40.209, 40.513/39.803 | 1.75% | 0.91 to 2.82% | 1.78% |
| Mixed, all ten pairs | 0.643 s median paired saving | **1.58%** | **0.85 to 2.33%** | **1.61%** |

The first five pairs were close to control noise. Ran the full ten,
swapping the command arguments in the second group to continue the
alternation. The `p9-reverse` directories therefore label the optimized
encoder `python` and R `candidate`. Matched by module SHA-256 for the
table. Both groups have the same comparison signature
`d66435ea170168ea`. All 20 batches reproduced the phase 7 ordered digest
`12ceb702d1719304` over 300 fights, 360,000 frames and 348,727 trainee
decisions and samples. Verified the individual job hashes, worker origins
and single-thread settings in both groups. No cached timings.

| Panel | Median seconds R → candidate | Frames/s | Decisions and samples/s | Fights/s | Cold with warmup (s) | Finish spread (s) | Peak parent / worker (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Quick | 8.491 → 8.092 | 905 → 949 | 845 → 887 | 3.77 → 3.95 | 0.614 → 0.598 | 0 → 0 | 644.8 / 130.4 → 644.4 / 130.3 |
| Mixed | 40.613 → 40.048 | 8,864 → 8,989 | 8,587 → 8,708 | 7.39 → 7.49 | 4.958 → 4.880 | 1.839 → 1.733 | 1,100.8 / 452.8 → 1,101.1 / 451.8 |

Rates use each arm's median time. Paired ratios use individual times.
Quick ship medians were 3.386 → 3.307 s for Yehat and 5.014 → 4.785 s
for Orz.

**Decision — keep the Python change.** The 1.58% Mixed saving is below
the 2% planning guide. Make an exception for this small local change.
It saved time in ten of ten full batches across both orders (range
0.61–3.59%) and all three Quick pairs. At 0.643 s per batch, 1,000
similar batches would save about 11 minutes of dispatch time. It adds
one short predicate and direct checks, with no new dependency, state,
buffer or configuration. Peak memory stayed within 1%. The gain is
smaller than the swing in a single A/A run. Do not extrapolate to
other ships, complete iterations or fleet training.

## Before and after profile

Replayed the same [12 serial fights](TRAINING_PERFORMANCE_REFERENCE.md#where-one-worker-spends-time)
against R (`p7-serial`) and the candidate (`p9-profile`). Every pass
matched the reference, digest `f2a2c0084505dd84`. This includes
Yehat, Orz, Slylandro and the trained Yehat copy against all three
controller families. cProfile self time in seconds follows.

| Function | R calls | Candidate calls | R self | Candidate self |
| --- | ---: | ---: | ---: | ---: |
| `_number` | 2,318,953 | 2,318,953 | 1.385 | 0.836 |
| `_vector` | 1,277,607 | 1,277,607 | 1.013 | 0.943 |
| `_finite_float` | 2,591,624 | 45,402 | 1.173 | 0.026 |
| `_has_position` | 641,743 | 641,743 | 0.290 | 0.225 |
| `_is_vector` | — | 1,919,350 | — | 0.498 |
| These helpers | | | 3.862 | 2.528 |
| Entire observation file | | | 12.940 | 11.469 |
| All functions | | | 48.543 | 44.501 |

The helpers' exclusive share fell from 7.96% to 5.68%. Observation
still takes 25.77%. `build_observation_context` remains the largest
single site in that file at 1.913 s. Plain serial passes took 13.42
and 12.75 s. Neither the historical single pass nor the profile ratios
measure a paired speedup.

In separate tracemalloc passes, median whole-fight peak / live blocks
at return were 4.322 MiB / 9,011 for R and 4.322 MiB / 8,993.5 for the
candidate. The 70 sampled encodes and 72 sampled context constructions
had the same medians in both runs, 9,736 bytes / 103 live blocks and
3,576 bytes / 23 live blocks respectively. This counts live Python
allocations, excluding already freed intermediates.

## Reproduction and private evidence

Use fresh names in `work/measurements/ppo/performance/` on the phase 9
checkout. The original A was the working tree at `f9719fea` and B was
a private copy. The following commands recover the same encoder bytes
after the change landed. The checkout fingerprint will then describe
the optimized tree in both arms. Each private manifest records the
actual module hashes separately. Do not reuse the phase 8 binaries
after changing source.

```powershell
$base = 'work\measurements\ppo\performance'
$f = "$base\e0-quick\fixtures"
$source = New-Item -ItemType Directory -Path "$base\p9-control"
$a = Join-Path $source.FullName 'observation.py'
$b = 'src\training\observation.py'
.\.venv\Scripts\python.exe -B -c "import pathlib,subprocess,sys; pathlib.Path(sys.argv[1]).write_bytes(subprocess.check_output(['git','show','f9719fea:src/training/observation.py']))" $a
.\.venv\Scripts\python.exe -B -m work.ppo.performance_numbers --run-id p9-trace --fixtures $f --observation $a $b
.\.venv\Scripts\python.exe -B -m work.ppo.performance_compare --run-id p9-quick --observation $a $b --fixtures $f --panel quick --workers 1 --profile "$base\p7-serial"
.\.venv\Scripts\python.exe -B -m work.ppo.performance_compare --run-id p9-mixed --observation $a $b --fixtures $f --panel mixed --workers 24 --pairs 5
.\.venv\Scripts\python.exe -B -m work.ppo.performance_profile --run-id p9-profile --observation $b --fixtures $f --input "$base\p7-input-cuda"
.\.venv\Scripts\python.exe -B -m work.ppo.performance_compare --run-id p9-reverse --observation $b $a --fixtures $f --panel mixed --workers 24 --pairs 5
.\.venv\Scripts\python.exe -B -m work.ppo.training_performance --verify --fixtures $f --panel quick --workers 4 --run-id p9-verify
```

To reproduce the paired statistics from the two fresh groups, start at
the repository root. The saved `timing.json` always uses argument order.
Invert the second group's pairs before computing the ten-pair interval.

```powershell
@'
from pathlib import Path
import json
from work.ppo.performance_learning import paired_times
root = Path("work/measurements/ppo/performance")
def pairs(run):
    return json.loads((root / run / "timing.json").read_text())["candidate"]["pairs"]
print(paired_times(pairs("p9-mixed") + [[a,b] for b,a in pairs("p9-reverse")]))
'@ | .\.venv\Scripts\python.exe -B -
```

The source replay matched phase 5's 47-case digest `ee83a3643d4ae2e8`
for fresh, warm and reverse runs with four workers, hash seeds 17 and
83, and a single worker with an actual pause and retry. This covers
copy and deployment paths as well as trace and trajectory digests.
The game and assets fingerprint is now
`d8b3a7d842b38c1b78da2ba5e812b50b2bdd7bc18cd244e89a0300bd4e9778c5`.
The existing source fingerprint check will invalidate older cached checks.

| Run | Manifest SHA-256 |
| --- | --- |
| `p9-python-quick` | `318b66b32696d300ae67b844d211861488cab01479732fc99899c8eaf6bf2ebf` |
| `p9-trace` | `ef8aeb2322538b6feb5a908f1b0b312e6db82cc36c74187eff7bb624ddd7298a` |
| `p9-quick` | `5c21776a3bbe156be4a8556811071ac607c2e098bce6a7e693029447ecc99c5c` |
| `p9-mixed` | `698185ada6518236ce6a3de015d8c9ddb4f62a478369f1649b6daa711167911f` |
| `p9-profile` | `b6f3bc9ce0c08343dda8316c3b95b5e2c545c5322cb5742de82b19680baf1fb5` |
| `p9-reverse` | `41f0098e80a1b54cb6fb1a7e16d0912bfefcd9a1780616c632204113e780ad81` |
| `p9-verify` | `cfe3cc350c45733efb507e3dc6ff6fe9489324655dba5b3dc9eed0060ee268ae` |
