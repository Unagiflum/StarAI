[CmdletBinding()]
param(
    [switch]$SkipTests,
    [switch]$ArchiveOnly,
    [string]$BuildName = "StarAI",
    [string]$PythonPath
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if ($PythonPath) {
    $ResolvedPython = Resolve-Path -LiteralPath $PythonPath -ErrorAction SilentlyContinue
    if (-not $ResolvedPython) {
        throw "PythonPath was not found: $PythonPath"
    }
    $Python = $ResolvedPython.Path
} elseif (Test-Path $VenvPython) {
    $Python = $VenvPython
} else {
    $PythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if (-not $PythonCommand) {
        throw "Python was not found. Create .venv or put Python on PATH."
    }
    $Python = $PythonCommand.Source
}

function Write-DistributionArchive {
    & $Python -B (Join-Path $ProjectRoot "archive_distribution.py") $BuildName
    if ($LASTEXITCODE -ne 0) {
        throw "Could not archive $BuildName. Resolve the error above and retry the same build command with -ArchiveOnly."
    }
}

$PreviousNative = $env:STARAI_PPO_NATIVE
Push-Location $ProjectRoot
try {
    if ($ArchiveOnly) {
        Write-DistributionArchive
        return
    }

    # Private benchmark extensions can shadow their Python namesakes on import.
    # Check before tests, Default pilot selection or analysis can load one.
    $Shadow = Get-ChildItem -LiteralPath (Join-Path $ProjectRoot "src") -File -Recurse -Filter "*.pyd" |
        Where-Object { Test-Path -LiteralPath (Join-Path $_.DirectoryName ($_.Name.Split('.')[0] + ".py")) } |
        Select-Object -First 1
    if ($Shadow) {
        throw "An extension shadows a Python source module. Move it out of src before building: $($Shadow.FullName)"
    }
    Write-Host "Building $BuildName using $Python"

    & $Python -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('PyInstaller') else 1)"
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller is not installed. Run: $Python -m pip install -r requirements-build-tools.txt"
    }

    if (-not $SkipTests) {
        & $Python -m unittest discover -s tests
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "Tests failed; continuing with the build."
        }
    }

    # The AI builds package the Default pilots in pilots\release (spec D12),
    # chosen afresh from this machine's User-Trained pilots: each ship's
    # pilot that clearly beat the baseline, and the Coded pilot for the
    # others. The lightweight build has no PyTorch to fly them.
    if ($BuildName -ne "StarAI") {
        # Check the installed wheel even on a build machine without a GPU.
        $ExpectedTorch = if ($BuildName -eq "StarAI_CPUAI") { "CPU" } else { "CUDA" }
        $TorchBuild = & $Python -c "import torch; print('CUDA' if torch.version.cuda else 'CPU')"
        if ($LASTEXITCODE -ne 0 -or $TorchBuild -ne $ExpectedTorch) {
            throw "$BuildName requires a $ExpectedTorch PyTorch wheel. Check the installation at $Python."
        }
        # Runtime fallback is allowed on players' machines. Every AI release
        # must prove the native path works, even with -SkipTests.
        $env:STARAI_PPO_NATIVE = "1"
        & $Python -B -m native.ppo.release --probe
        if ($LASTEXITCODE -ne 0) {
            Write-Host "Rebuilding the required C++ PPO accelerator for $BuildName"
            & $Python -B -m native.ppo.build
            if ($LASTEXITCODE -ne 0) {
                throw "Could not build the required C++ PPO accelerator for $BuildName."
            }
        }
        & $Python -B -m native.ppo.release
        if ($LASTEXITCODE -ne 0) {
            throw "C++ PPO compatibility or parity check failed for $BuildName."
        }
        & $Python -m src.training.release_pilots
        if ($LASTEXITCODE -ne 0) {
            throw "Choosing the Default pilots failed."
        }
    }

    & $Python -m PyInstaller --noconfirm --clean "$BuildName.spec"
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed."
    }

    $Executable = Join-Path $ProjectRoot "dist\$BuildName\$BuildName.exe"
    $SmokeData = Join-Path $ProjectRoot "build\smoke-data"
    $PreviousVideoDriver = $env:SDL_VIDEODRIVER
    $PreviousAudioDriver = $env:SDL_AUDIODRIVER
    $PreviousDataDirectory = $env:STARAI_DATA_DIR
    try {
        $env:SDL_VIDEODRIVER = "dummy"
        $env:SDL_AUDIODRIVER = "dummy"
        $env:STARAI_DATA_DIR = $SmokeData
        $SmokeProcess = Start-Process `
            -FilePath $Executable `
            -ArgumentList "--smoke-test", "--release=$BuildName" `
            -WindowStyle Hidden `
            -Wait `
            -PassThru
        if ($SmokeProcess.ExitCode -ne 0) {
            $SmokeLog = Join-Path $SmokeData "smoke-test-error.log"
            if (Test-Path $SmokeLog) {
                Get-Content $SmokeLog | Write-Error
            }
            throw "Packaged application smoke test failed."
        }
        if ($BuildName -ne "StarAI") {
            Write-Host "Packaged C++ training fight matched the Python reference."
        }
    } finally {
        $env:SDL_VIDEODRIVER = $PreviousVideoDriver
        $env:SDL_AUDIODRIVER = $PreviousAudioDriver
        $env:STARAI_DATA_DIR = $PreviousDataDirectory
    }

    Write-DistributionArchive
    Write-Host "Build complete: $Executable"
} finally {
    $env:STARAI_PPO_NATIVE = $PreviousNative
    Pop-Location
}
