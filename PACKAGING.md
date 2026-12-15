# Packaging StarAI for Windows

Build StarAI on Windows as a PyInstaller one-folder application.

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

## Simulation and source training

All three distributions use the Python simulation selected in
[phase 23](spec/TRAINING_PERFORMANCE_INTEGRATION.md). None of the
experimental extensions qualified for release. The optimized
observation reads and suppression of cosmetic effects
in headless fights are part of the Python code. They have no runtime
toggle. Neither building nor playing requires Cython, a compiler or
`requirements-native.txt`. Those requirements serve only the private
experiments in `work/ppo`. Keep their outputs outside `src`. The build
stops if a Windows extension there shadows a Python module.

For a new source training run, open PowerShell in the repository root.
This example gives one Yehat run its own data directory and restores the
previous setting when the process exits. Save the printed path for resume.

```powershell
$previous = $env:STARAI_DATA_DIR
try {
    $env:STARAI_DATA_DIR = Join-Path $env:LOCALAPPDATA ("StarAI-training-" + [guid]::NewGuid())
    Write-Output $env:STARAI_DATA_DIR
    .\.venv\Scripts\python.exe -m src.training.ppo train Yehat --iterations 200
} finally {
    $env:STARAI_DATA_DIR = $previous
}
```

The main interpreter uses CUDA when available. To train on CPU only,
use `.\.venv-cpuai\Scripts\python.exe` in the command above. Choose the
interpreter before starting. To continue, use the same directory, source,
device, Torch build and thread settings. Use fresh data for incompatible
runs. Fight workers use NumPy on CPU in both installations. To disable
a private accelerator in the performance runner, omit its build argument
and use `--backend python`. Normal source and packaged runs already use
that path. See the [rollback instructions](spec/TRAINING_PERFORMANCE_INTEGRATION.md#setup-and-rollback)
for testing the earlier implementation.

## Build the Windows distributions

Run the desired command from the repository root. Pause training and
run the two AI builds one at a time. Each replaces `pilots\release`
using the User-Trained pilots in the active data directory. Check
`STARAI_DATA_DIR` before building if you use a separate training directory.

| PowerShell command | Interpreter and features | Shareable archive |
| --- | --- | --- |
| `.\build.cmd` | `.venv`, plain game without NumPy or Torch | `dist\StarAI-windows-x64.zip` |
| `.\buildcpu.cmd` | `.venv-cpuai`, CPU AI and training | `dist\StarAI_CPUAI-windows-x64.zip` |
| `.\buildgpu.cmd` | `.venv`, CUDA AI and training | `dist\StarAI_Train-windows-x64.zip` |

Each command runs the source tests, cleans PyInstaller intermediates,
builds the application and runs a headless packaged smoke test before
creating its archive. The script warns and continues on a source test
failure. Check the results before distribution. Use `-SkipTests` only
after testing the same revision and interpreter.

```powershell
.\build.cmd -SkipTests
```

The smoke test checks the requested flavor. For AI it imports the
packaged Torch wheel and requires the packaged evaluation identity to
match the source that selected the pilots. A mismatch stops publication
even if there are zero Default pilots to load. Check the packaged assets,
manifest and numerical libraries before rebuilding. Explorer's
`desktop.ini` folder settings are excluded from both sides of the
comparison. Other changes to game files still invalidate the check.

### Retry a failed ZIP step

If the executable passed its smoke test and only the ZIP step failed,
keep the completed folder in `dist`. Close any program using the output
ZIP and rerun the **same command** with `-ArchiveOnly`. For the plain game
use the following command.

```powershell
.\build.cmd -ArchiveOnly
```

The same switch works with `.\buildcpu.cmd` and `.\buildgpu.cmd`. It
archives the existing folder exactly as it stands, skipping tests, pilot
selection, PyInstaller and the smoke test. Use a normal build to pick
up source or pilot changes.

The ZIP writer shares input files with other readers and retries blocked
opens or replacements for up to about 16 seconds. It replaces the final
ZIP only after the new one closes successfully. If it fails, any previous
ZIP is still from the earlier build.

## AI builds and the Default pilots

The plain build packages no pilots. For either AI build, the script
checks that the selected interpreter has the matching CPU or CUDA
PyTorch wheel before choosing Default pilots. The check uses the
installed wheel's CUDA support and requires no GPU on the build machine.

Under [PPO D12](spec/PPO_TRAINING_SPEC.md#d12-default-pilots-ship-with-the-game-the-player-picks-who-flies),
the User-Trained pilot qualifies as Default only if its current check
beat the baseline by more than the margin of error. Other ships fly
the Coded pilot when Default is selected. The
build prints the choice. The Git-ignored `pilots\release\manifest.json`
records each Default pilot's iteration, check and SHA-256, and why each
other ship flies Coded. The packaged smoke test loads every Default pilot.

The two AI builds embed a digest of the source, assets and simulation
settings recorded at selection. If they change before analysis, repeat
selection on the same installation. A check made in a bundle counts
toward release from source only when the embedded digest, manifest and
running simulation agree. Missing proof keeps the check local to that
executable. Training saves, opponent pools and baseline caches always
use the local identity. See [PPO D20](spec/PPO_TRAINING_SPEC.md#d20-reproducible-training-performance).

### Train for a later release

Keep the training executable and its entire folder outside the `dist`
tree that future builds replace. Start a fresh run with a new data
directory. Reuse that path each time you resume and when you later run
`.\buildcpu.cmd` or `.\buildgpu.cmd` to choose the Default pilots. These
commands use the environment of the shell that launches them.

```powershell
$env:STARAI_DATA_DIR = Join-Path $env:LOCALAPPDATA 'StarAI-PPO-20261214'
& 'D:\path\to\StarAI_Train\StarAI_Train.exe'
```

Keep the same source bytes, assets and simulation environment through
the release build. Pause training before building. A later executable
can use the qualifying pilots for play even though the original training
state can only resume on its matching build. Keep the original ZIP and
data directory if you want to return to an earlier run.

### Select pilots without building

This command runs the selection step alone and also replaces
`pilots\release`.

```powershell
.\.venv\Scripts\python.exe -m src.training.release_pilots
```

## Verify finished Windows distributions

For scheduled packaging verification, keep each ZIP beside its original
folder in `dist`. Run these commands from the matching checkout. Each
command checks the archive against the folder, inspects the embedded
imports and starts the executable with `--smoke-test`. The AI checks
also compare a small packaged training run, including a pause and a
restart, with uninterrupted training from source. The CUDA check needs
a working CUDA device.

```powershell
$id = [guid]::NewGuid()
.\.venv\Scripts\python.exe -B -m work.ppo.performance_package --device plain --run-id "plain-$id"
.\.venv-cpuai\Scripts\python.exe -B -m work.ppo.performance_package --device cpu --run-id "cpu-$id"
.\.venv\Scripts\python.exe -B -m work.ppo.performance_package --device cuda --run-id "cuda-$id"
```

For builds in another folder add `--dist <path-to-dist>` to each command.
The checks use private data, pilots, schedules and results under
`work\measurements\ppo\performance\<run-id>`. They leave the builds
and `pilots\release` in place.

## Notes

`build.cmd` launches the underlying PowerShell script with a process-scoped
execution-policy bypass. It does not change the machine or user policy.

Distribute the complete ZIP for the chosen flavor. Each executable
depends on the adjacent `_internal` directory.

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
