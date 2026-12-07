# Packaging StarAI for Windows

StarAI is built as a PyInstaller one-folder application. Build it on Windows;
PyInstaller does not cross-compile applications for other operating systems.

## Initial setup

From the repository root, using the project's virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
```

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

Before packaging, both release this machine's trained pilots as the game's
Default pilots (spec D12): `python -m src.training.release_pilots` copies each
ship's own pilot that a training check has chosen into `pilots\release`, keeps
the earlier Default pilot for the other ships, and writes
`pilots\release\manifest.json` recording where each came from, how far it
trained and its SHA-256. The build stops if a pilot can't be released. Pause
training first, or a pilot saved mid-copy is copied again.

`pilots\release` is git-ignored: the pilots come from this machine, not from
the commit. To package the pilots already there without refreshing them, pass
`-KeepPilots`:

```powershell
.\buildcpu.cmd -KeepPilots
```

The packaged smoke test loads every Default pilot.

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
