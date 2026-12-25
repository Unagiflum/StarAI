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

All three distributions use the Python gameplay simulation selected in
[phase 23](spec/TRAINING_PERFORMANCE_INTEGRATION.md). The optimized
observation reads and suppression of cosmetic effects
in headless fights are part of the Python code. They have no runtime
toggle. Playing and the plain game build require no C++ compiler. None
of the builds require Cython or `requirements-native.txt`. Those requirements serve only the private
experiments in `work/ppo`. Keep their outputs outside `src`. The build
stops if a Windows extension there shadows a Python module.

Both AI releases require the [C++ fight accelerator](spec/PPO_NATIVE_ROLLOUT_SPEC.md).
Install the Visual Studio x64 C++ build tools on the build machine. Each
AI build checks the DLL and manifest in `.ppo-native` under the selected
interpreter and rebuilds them when missing or incompatible. The checks
cover all Python sources under `src`, native sources, game assets, the
binary interface and numerical libraries. The plain game excludes the pair.
For source training alone, prepare the pair manually using
`.\.venv\Scripts\python.exe -B -m native.ppo.build` after source changes.

Distributed trainers use the bundled files without compiling. If the
accelerator is unavailable, training continues on Python with a warning
and the reason in the log. Set `STARAI_PPO_NATIVE=0` before launching to
force Python at runtime. Restart after changing the accelerator or this
setting. Train AI shows the learner device and simulation coverage across
completed fight batches since Start. Hybrid counts fully native fights
in its percentage and reports C++ physics with Python decisions separately.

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
interpreter before starting. To continue, use the same data directory,
device, Torch build and thread settings. Editing the source or rebuilding
does not require a new run. Fight workers use NumPy on CPU in both installations. To disable
a private accelerator in the performance runner, omit its build argument
and use `--backend python`. See the [rollback instructions](spec/TRAINING_PERFORMANCE_INTEGRATION.md#setup-and-rollback)
for testing the earlier implementation.

## Build the Windows distributions

Run the desired command from the repository root. Pause training, exit
the app you are rebuilding and run the two AI builds one at a time.
Each replaces `pilots\release`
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
failure in the general suite. AI builds separately require the C++ parity
suite to pass, even with `-SkipTests`. Only tests of grouping kernels
unsupported by the builder's CPU or BLAS may skip. An unavailable or
incompatible accelerator after rebuilding stops the build. Check the
results before distribution. Use `-SkipTests` only
after testing the same revision and interpreter.

```powershell
.\build.cmd -SkipTests
```

The smoke test checks the requested flavor. The plain build must exclude
Torch and NumPy. Each AI build must load the expected CPU or CUDA Torch
wheel and every bundled Default pilot. Each AI executable runs a private
training fight through the Python worker and C++ dispatcher. The test
requires confirmed native execution and matching results for every field.
Before publishing an AI ZIP, the archive writer reads back the executable,
DLL and manifest and checks them against the hashes from that smoke test.

### Campaign assets

In PowerShell, `./buildcpu` and `./buildgpu` automatically pick up the
[local UQM HD BETA installation](spec/OPTIONAL_CAMPAIGN_SPEC.md#local-hd-installation)
at `work/hd_assets/uqm-hd/Content/`. Both builds keep the same relative
paths under `_internal`. With the supplied installation, each includes
about 664 MiB of campaign data, including both HD scales, speech, music
and the later story sequences. Players need no separate HD installation.
The plain build stays lightweight.

The installation is Git-ignored. If `content/uqm.rmp` is missing, the AI
build warns and continues without campaign assets. Check the build output
for missing packs as well. After restoring files, rerun the normal build
to include them. See the [campaign credits and notices](NOTICE.md#campaign-content)
before sharing a build.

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
selection, PyInstaller and the smoke test. AI archive retries still require
the matching verification record in `build\smoke-data\<BuildName>-native.json`.
Use a normal build if the record is missing, the verified files changed,
or you need to pick up source or pilot changes.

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
the User-Trained pilot qualifies as Default if the game can load it
and its recorded check under the current harm rules beat the baseline
by more than the margin of error. Other ships fly
the Coded pilot when Default is selected. The
build prints the choice. The Git-ignored `pilots\release\manifest.json`
records each Default pilot's iteration, check and SHA-256, and why each
other ship flies Coded. The packaged smoke test loads every Default pilot.

Both AI builds accept qualifying pilots trained from source or in
either AI distribution, including earlier releases. Changes to the UI,
gameplay, assets or build do not cancel a recorded score. After gameplay
changes that score may no longer predict how well the pilot plays.

### Train for a later release

Train normally in the app. The default data directory is
`%LOCALAPPDATA%\StarAI`, outside `dist`. If you set `STARAI_DATA_DIR`,
use the same path for training and both AI build commands.

After a rebuild, reopen the same AI flavor and continue training in
the app. Version 4 saves, paused schedules and opponent pools work
across builds with compatible learner settings. A changed build may
repeat the baseline fights to refresh its cache. This does not reset
pilot progress. See [PPO D20](spec/PPO_TRAINING_SPEC.md#d20-reproducible-training-performance).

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
