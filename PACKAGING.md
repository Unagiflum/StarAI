# Packaging StarAI for Windows

StarAI is built as a PyInstaller one-folder application. Build it on Windows;
PyInstaller does not cross-compile applications for other operating systems.

## Initial setup

Use fresh environments with 64-bit CPython 3.15.3 and the GIL. Both use
pygame-ce 2.5.8, NumPy 2.5.5 and PyInstaller 6.22.3. Install only
pygame-ce because pygame shares its import name. Preserve existing
environments for rollback before recreating either path. See the
[project-local Python and offline setup](spec/TRAINING_PERFORMANCE_SETUP.md#active-environments).

From the repository root, set up the main interpreter for `runGPU.cmd`,
`runalltests.cmd`, the plain build and GPU training. The main requirements
select Torch 2.15.0+cu132 from the PyTorch CUDA 13.2 index. The plain
spec excludes Torch and NumPy.

```powershell
.\.python-3.15.3\python.exe -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: pip==26.3.1
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-build.txt
.\.venv\Scripts\python.exe -m pip check
```

For CPU AI use Torch 2.15.0+cpu from the PyTorch CPU index.

```powershell
.\.python-3.15.3\python.exe -m venv .venv-cpuai
.\.venv-cpuai\Scripts\python.exe -m pip install --only-binary=:all: pip==26.3.1
.\.venv-cpuai\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-cpuai.txt -r requirements-build-tools.txt
.\.venv-cpuai\Scripts\python.exe -m pip check
```

The standalone extension probes also use `requirements-native.txt`.
Those tools are optional for the game and the current builds.

## Build

```powershell
.\build.cmd
```

The script runs the test suite, removes stale PyInstaller intermediates, builds
the application, and runs a headless packaged smoke test that loads every asset
and dynamic ship/ability module. It creates `dist\StarAI\StarAI.exe` and the
shareable `dist\StarAI-windows-x64.zip`. Use `-SkipTests` only when tests have
already run in the same revision:

```powershell
.\build.cmd -SkipTests
```

## AI builds and the Default pilots

`build.cmd` makes the plain build, which has no PyTorch: its computer players
fly the coded AI only. Trained pilots need one of the AI builds:

- `buildcpu.cmd` makes `StarAI_CPUAI` with CPU PyTorch from `.venv-cpuai`.
  This is the one to distribute for play: pilots fly as well on the CPU, and
  only training is slower.
- `buildgpu.cmd` makes `StarAI_Train` with CUDA PyTorch from `.venv`.

Both choose the game's Default pilots before packaging them (spec D12),
making `pilots\release` afresh from this machine's User-Trained pilots. A
ship's Default pilot is the one User-Trained flies if its training check
clearly beat the baseline (the difference less its margin of error is above
zero); any other ship has no Default pilot and flies the Coded pilot. The
build prints the choice, and `pilots\release\manifest.json` records it: each
Default pilot's iteration, check and SHA-256, and why each other ship flies
Coded. `pilots\release` is git-ignored: the pilots come from this machine,
not from the commit. Pause training first, or a pilot saved mid-copy is
copied again. The packaged smoke test loads every Default pilot.

The two AI builds embed a digest of the source, assets and simulation
settings recorded at selection. If they change before analysis, repeat
selection on the same installation. A check made in a bundle counts
toward release from source only when the embedded digest, manifest and
running simulation agree. Missing proof keeps the check local to that
executable. Training saves, opponent pools and baseline caches always
use the local identity. See [PPO D20](spec/PPO_TRAINING_SPEC.md#d20-reproducible-training-performance).

The same step runs on its own, without a build (it replaces `pilots\release`
too):

```powershell
.\.venv\Scripts\python.exe -m src.training.release_pilots
```

## Notes

`build.cmd` launches the underlying PowerShell script with a process-scoped
execution-policy bypass. It does not change the machine or user policy.

Distribute `dist\StarAI-windows-x64.zip`. The executable depends on the adjacent
`_internal` directory and will not work if only `StarAI.exe` is copied.

Every build bundles `LICENSE`, `NOTICE.md` and `LICENSES\` in `_internal`. The
code is GPL-2.0-or-later and the UQM content is CC BY-NC-SA 2.5 (see
`NOTICE.md`), so the game can't be sold while it includes that content.

Player settings and fleets are stored outside the installation at
`%LOCALAPPDATA%\StarAI`. A new build therefore does not overwrite player data.
Set `STARAI_DATA_DIR` to use a different location, which is also useful for
isolated smoke tests.

Full builds and packaged smoke tests run on a separate packaging schedule. Do
not use them for routine source-level iteration, and do not invoke packaging
from the normal test suite. Run `build.cmd` only when explicitly performing
scheduled packaging verification.
