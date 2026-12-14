# Training environment setup

On 2026-12-14 both backends passed on the newest stable
[Windows CPython](https://www.python.org/downloads/windows/) with the GIL.
The first choice worked on both, so no older Python minor or split was needed.
The original environments supplied [E0](TRAINING_PERFORMANCE_PROGRESS.md#reproduce-e0).
See [active environments](#active-environments) for the upgrade procedure.

| Interpreter | CPython x64 | Torch | NumPy | Imported pygame-ce | Built and linked SDL | pip | PyInstaller metadata |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original `.venv` | 3.12.2 | 2.5.1+cu121 | 2.0.2 | 2.5.2 | 2.30.8 | 24.3.1 | 6.21.0 |
| Original `.venv-cpuai` | 3.13.7 | 2.7.0+cpu | 2.5.1 | 2.5.2 | 2.30.8 | 26.1.2 | 6.21.0 |
| Active `.venv-cpuai` | 3.15.3 | 2.15.0+cpu | 2.5.5 | 2.5.8 | 2.32.10 | 26.3.1 | 6.22.3 |
| Active `.venv` | 3.15.3 | 2.15.0+cu132 | 2.5.5 | 2.5.8 | 2.32.10 | 26.3.1 | 6.22.3 |

- The original main environment also lists pygame 2.6.1. Both originals report
  `IS_CE`. Preserve the entire original directory because a freeze alone
  cannot reproduce the overlapping files. The old main requirements
  pinned cu128 and NumPy 2.5.1, which differed from E0.
- Use the [official Torch wheels](https://download.pytorch.org/whl/torch/)
  for `cp315-cp315-win_amd64`. CUDA 13.2 is the
  [Torch 2.15 default](https://pytorch.org/blog/pytorch-2-15-release-blog/)
  and fits the driver's reported CUDA 13.3. The alternative cu134 wheel
  would rely on [minor version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)
  and was not tested. No driver or toolkit installation was needed.
- The runtime files pin pygame-ce, NumPy and the backend-specific
  Torch wheel. Both builds use `requirements-build-tools.txt` for
  PyInstaller. Bootstrap pip separately. Install
  [Cython 3.3.2, setuptools 84.2.1 and wheel 0.48.0](../requirements-native.txt)
  only for native development. No profiler or JIT is required.
- This host has an i9-12900K (16 cores, 24 logical CPUs, AVX2 and FMA3),
  63.8 GiB usable RAM and an RTX 3090 (24 GiB, compute 8.6, driver 610.88).
  The CUDA candidate lists sm_75, 80, 86, 90, 100 and 120. The original
  lists sm_50, 60, 61, 70, 75, 80, 86 and 90. Both exercised sm_86.
  The CPU builds have no CUDA runtime. Torch selected 16 threads in all four.
- Visual Studio Build Tools 2019 16.11.34 provides MSVC 14.29.30133.
  The normal shell has no `cl` on PATH. Setuptools found the x64 target
  compiler and Windows SDK 10.0.19041.0 automatically. Both candidates
  compiled a C++ extension with `/O2 /GL /MD` and linked with `/LTCG`.
  A separate isolated interpreter imported the local binary and returned
  2.25 for `square(1.5)`. The compiler commands are in `compile.log`.

## Active environments

Phases 3 and 4 installed the CPU and CUDA candidates in that order.
Both depend on `.python-3.15.3` in the project root. Keep it in place.
It comes from the same verified Windows x64 archive as the probes below.
Use a fresh PowerShell session in the project root. To prepare the base
once, with the phase 1 download available, run

```powershell
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath .).Path
$perf = Join-Path $root 'work\measurements\ppo\performance'
$deps = Join-Path $perf 'deps01'
$base = Join-Path $root '.python-3.15.3'
$zip = "$deps/python-3.15.3-amd64.zip"
if ((Get-FileHash $zip).Hash -ne 'dbc2e800084e725942726e67cc8d9e65574b3c8287f3f09bb89429a8ac284307') { throw 'Wrong CPython archive' }
if (Test-Path -LiteralPath $base) { throw 'Base already present' }
.\.venv\Scripts\python.exe -I -B -m zipfile -e $zip $base
if ($LASTEXITCODE) { throw 'Extraction failed' }
& "$base/python.exe" -I -B -VV
```

Before switching, resolve the absolute project and environment paths,
exclude links and check `Get-Process` for Python, StarAI and other users
of the directory. Wait for those processes to exit. Compare the installed
`pip freeze --all` with the original inventory. Rename the old environment
on the same volume to an unused ignored sibling. The recorded backups
are `.venv-cpuai.rollback-794a62c7` and `.venv.rollback-794a62c7`.
The suffix identifies the E0 checkout.
Create the replacement directly at the vacated path so its launchers
embed the correct location.

The recorded installs used local wheels. For each entry in
`deps01/<tag>/resolve.json`, match the cached file under `deps01/cache` by
`download_info.archive_info.hashes.sha256`. Copy it to
`e1-install-<tag>/wheels` using the decoded wheel filename from the URL and
verify the hash again. The 21 matching wheels include pip. Alternatively
use the [online commands](../PACKAGING.md#initial-setup) and install
`requirements-native.txt` separately for the extension check.

For an offline repeat keep the wheel and constraint paths, choose fresh
report and probe directories, and run the following after preparing
`$root`, `$perf`, `$deps` and `$base` as above. Choose one backend per run.

```powershell
$tag = 'cpu' # or 'cu132'
switch ($tag) {
    'cpu' {
        $device = 'cpu'
        $name = '.venv-cpuai'
        $runtime = 'requirements-cpuai.txt'
    }
    'cu132' {
        $device = 'cuda'
        $name = '.venv'
        $runtime = 'requirements.txt'
    }
    default { throw 'Unknown backend' }
}
$dir = Join-Path $root $name
if (Test-Path -LiteralPath $dir) { throw 'Preserve the old environment first' }
$out = (New-Item -ItemType Directory -Path "$perf/repeat-install-$tag").FullName
$env:TEMP = $env:TMP = $env:TMPDIR = (New-Item -ItemType Directory -Path "$out/tmp").FullName
$env:PIP_CONFIG_FILE = 'nul'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
& "$base/python.exe" -I -m venv $dir
if ($LASTEXITCODE) { throw 'venv failed' }
$exe = "$dir/Scripts/python.exe"
$flags = @('--no-index','--find-links',"$perf/e1-install-$tag/wheels",'--only-binary=:all:','-c',"$deps/$tag/constraints.txt")
& $exe -m pip install @flags --report "$out/bootstrap.json" pip==26.3.1
if ($LASTEXITCODE) { throw 'Bootstrap failed' }
& $exe -m pip install @flags --report "$out/install.json" -r $runtime -r requirements-build-tools.txt -r requirements-native.txt
if ($LASTEXITCODE) { throw 'Install failed' }
& $exe -B -m work.ppo.probe_environment --device $device --native --ppo --run-id "repeat-$device-probe"
if ($LASTEXITCODE) { throw 'Probe failed' }
```

Check the executable, prefix, base prefix and package versions in the
probe manifest against the target and constraints. The probe checks
imports, `pip check`, device arithmetic and a standalone native extension.
`--ppo` runs a private 128-sample policy and critic update on the requested
device and compares the reloaded game and training checkpoints, including
both optimizers. On failure, move the candidate to a unique ignored
`.failed-<id>` sibling and restore the rollback directory to the original
name. Revert only the corresponding upgrade changes and rerun the original
probe without `--native` or `--ppo` using a fresh ID.

### Recheck the parent memory increase

Quick's parent process imports Torch before starting the NumPy workers.
To measure import overhead alone, use the same new source in four fresh
processes per backend. The original interpreters were also checked for
the expected module paths at their rollback locations. Use `-B` to keep
the preserved environments free of new bytecode. From the project root,
choose a fresh prefix and run

```powershell
$prefix = 'repeat-memory'
$env:SDL_VIDEODRIVER = $env:SDL_AUDIODRIVER = 'dummy'
$env:PYGAME_HIDE_SUPPORT_PROMPT = '1'
$probe = @'
import sys
from pathlib import Path
from work.ppo.performance_records import peak_bytes
from work.ppo.training_performance import check_paths
import numpy, pygame
from src.training import torch_backend
from src.training.ppo import trainer
check_paths(Path(sys.argv[1]))
print(sys.executable, sys.prefix, "before Torch", round(peak_bytes()/1024**2), "MiB")
torch = torch_backend.require_torch()
assert Path(torch.__file__).is_relative_to(Path(sys.prefix))
print(torch.__version__, torch.__file__, "after Torch", round(peak_bytes()/1024**2), "MiB")
'@
foreach ($name in '.venv-cpuai','.venv') {
    $old = "$name.rollback-794a62c7"
    $index = 0
    foreach ($folder in $old,$name,$name,$old) {
        $index++
        $run = (New-Item -ItemType Directory -Path "work/measurements/ppo/performance/$prefix-$name-$index" -ErrorAction Stop).FullName
        $env:TEMP = $env:TMP = $env:TMPDIR = $run
        $env:STARAI_DATA_DIR = (New-Item -ItemType Directory -Path "$run/data").FullName
        $probe | & ".\$folder\Scripts\python.exe" -B - $run
        if ($LASTEXITCODE) { throw 'Memory probe failed' }
    }
}
```

## Reproduce in disposable directories

Use a fresh PowerShell process at the repository root and close it after
the checks to discard the process settings. Use a new short ID each time.
The recorded run used `deps01` for setup and `deps01b` for final probes.
The [probe](../work/ppo/probe_environment.py) saves `-VV`, `pyvenv.cfg`,
`pip list`, `pip check`, `pip freeze --all`, module paths, versions, ABI,
thread and BLAS settings, CPU features and CUDA details. It checks an
exact float32 NumPy round trip, matrix product and gradient on the requested
device. Each invocation reserves its own directory and isolates data and SDL.

```powershell
$ErrorActionPreference = 'Stop'
$id = 'deps01-repeat'
$out = (New-Item -ItemType Directory -Path "work/measurements/ppo/performance/$id").FullName
$env:TEMP = $env:TMP = (New-Item -ItemType Directory -Path "$out/tmp").FullName
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PIP_CONFIG_FILE = 'nul'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
$env:PIP_CACHE_DIR = "$out/cache"
$env:PIP_INDEX_URL = 'https://pypi.org/simple'
$env:PIP_EXTRA_INDEX_URL = ''

py -0p | Set-Content -Encoding utf8 "$out/launcher.txt"
Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors
Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv
& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -find 'VC\Tools\MSVC\**\bin\Hostx64\x64\cl.exe'

.\.venv\Scripts\python.exe -B -m work.ppo.probe_environment --device cuda --run-id "$id-old-cuda"
if ($LASTEXITCODE) { throw 'Check the original CUDA inventory' }
.\.venv-cpuai\Scripts\python.exe -B -m work.ppo.probe_environment --device cpu --run-id "$id-old-cpu"
if ($LASTEXITCODE) { throw 'Check the original CPU inventory' }
```

Use the full x64 distribution from the
[Python 3.15.3 release manifest](https://www.python.org/ftp/python/3.15.3/windows-3.15.3.json).
The following extracts it locally without registering an interpreter.
The hashes below match the release manifest and Torch index. All other
wheels come from PyPI. Each backend gets its own
[pip dry run and install report](https://pip.pypa.io/en/stable/cli/pip_install/).
The recorded `deps01/{cpu,cu132}/constraints.txt` files can also be passed
with `-c` to the corresponding dry run to repeat those transitive pins.

```powershell
$zip = "$out/python-3.15.3-amd64.zip"
curl.exe -fsSL https://www.python.org/ftp/python/3.15.3/python-3.15.3-amd64.zip -o $zip
if ($LASTEXITCODE -or (Get-FileHash $zip).Hash -ne 'dbc2e800084e725942726e67cc8d9e65574b3c8287f3f09bb89429a8ac284307') {
    throw 'CPython download failed verification'
}
.\.venv\Scripts\python.exe -I -m zipfile -e $zip "$out/py315"
if ($LASTEXITCODE) { throw 'CPython extraction failed' }

$hashes = @{
    cpu = '5c21ee962b6f67821dac0bc882f5ee1539a4edeabe736284d2ff1d652e595ed1'
    cu132 = 'b2742d796bff9fd69e3153955852af56d1c6b0ff75d24a47f710ac1dbc4a5b47'
}
$packages = @('pip==26.3.1','numpy==2.5.5','pygame-ce==2.5.8','pyinstaller==6.22.3','-r','requirements-native.txt')
foreach ($tag in 'cpu','cu132') {
    $dir = "$out/$tag"
    & "$out/py315/python.exe" -I -m venv $dir
    if ($LASTEXITCODE) { throw "venv failed for $tag" }
    $exe = "$dir/Scripts/python.exe"
    $url = "https://download-r2.pytorch.org/whl/$tag/torch-2.15.0%2B$tag-cp315-cp315-win_amd64.whl#sha256=$($hashes[$tag])"
    $resolve = @('--only-binary=:all:','--dry-run','--ignore-installed','--report')
    & $exe -m pip install @resolve "$dir/bootstrap.json" pip==26.3.1
    if ($LASTEXITCODE) { throw "pip resolution failed for $tag" }
    & $exe -m pip install --only-binary=:all: pip==26.3.1
    if ($LASTEXITCODE) { throw "pip bootstrap failed for $tag" }
    & $exe -m pip install @resolve "$dir/resolve.json" @packages $url
    if ($LASTEXITCODE) { throw "Resolution failed for $tag" }
    $report = Get-Content -Raw "$dir/resolve.json" | ConvertFrom-Json
    $report.install | ForEach-Object { "$($_.metadata.name)==$($_.metadata.version)" } |
        Set-Content -Encoding ascii "$dir/constraints.txt"
    & $exe -m pip install --only-binary=:all: --report "$dir/install.json" -c "$dir/constraints.txt" @packages $url
    if ($LASTEXITCODE) { throw "Install failed for $tag" }
    $device = if ($tag -eq 'cpu') { 'cpu' } else { 'cuda' }
    & $exe -B -m work.ppo.probe_environment --device $device --native --run-id "$id-$device"
    if ($LASTEXITCODE) { throw "Probe failed for $tag" }
}
```

Run the source checks separately. These tests never invoke the compiler.

```powershell
$env:SDL_VIDEODRIVER = $env:SDL_AUDIODRIVER = 'dummy'
$env:PYGAME_HIDE_SUPPORT_PROMPT = '1'
$env:PYTHONPATH = (Resolve-Path -LiteralPath tests).Path
foreach ($tag in '.venv','.venv-cpuai','cpu','cu132') {
    $venv = if ($tag.StartsWith('.')) { $tag } else { "$out/$tag" }
    $env:TEMP = $env:TMP = (New-Item -ItemType Directory -Path "$out/unit-$tag").FullName
    $env:STARAI_DATA_DIR = (New-Item -ItemType Directory -Path "$out/unit-$tag/data").FullName
    & "$venv/Scripts/python.exe" -m unittest test_probe_environment test_cpuai_build test_checkpoint test_pilot_network test_ppo_training
    if ($LASTEXITCODE) { throw "Source checks failed for $tag" }
}
```

## Disk space

Measured file sizes were 0.73 GiB for the CPU candidate, 3.17 GiB for CUDA,
0.12 GiB for the extracted interpreter and 2.13 GiB for the shared pip cache.
Allow about 12 GiB of free space for repeating setup including temporary
wheel copies. The workspace had about 2 TiB free. The CPU and CUDA
rollback directories use another 1.35 and 6.37 GiB respectively.
Keep both original base interpreters, inventories and reports. Never
uninstall either overlapping Pygame distribution in place. See
[active environments](#active-environments) for the rollback steps.
