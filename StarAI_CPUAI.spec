from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

from build_campaign_assets import campaign_datas
from src.training.ppo.native_manifest import bundle


project_root = Path(SPECPATH)
# .ttf and .txt carry the bundled monospaced font and its licence.
asset_extensions = {".json", ".mp3", ".ogg", ".png", ".ttf", ".txt", ".wav"}
datas = [
    (str(path), str(path.parent.relative_to(project_root)))
    for path in (project_root / "src").rglob("*")
    if path.is_file() and path.suffix.lower() in asset_extensions
]
# Every copy given out carries its licences: NOTICE.md says which covers what.
datas += [
    (str(project_root / "LICENSE"), "."),
    (str(project_root / "NOTICE.md"), "."),
    (str(project_root / "LICENSES"), "LICENSES"),
]
datas += campaign_datas(project_root)
datas += bundle(project_root)
# The Default pilots (spec D12) and their manifest, which build.ps1 chooses
# into pilots/release (src.training.release_pilots) before packaging.
datas += [
    (str(path), "pilots/release")
    for path in sorted((project_root / "pilots" / "release").glob("*"))
    if path.is_file() and path.suffix.lower() in {".json", ".pth"}
]

# Ship and ability implementations are selected from JSON and imported with
# importlib at runtime, so static analysis cannot discover them reliably.
hiddenimports = collect_submodules("src.Objects.Ships") + [
    "src.training.ppo.service",
    "src.training.ppo.trainer",
]

a = Analysis(
    [str(project_root / "src" / "main.py")],
    pathex=[str(project_root)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # CPU AI builds bundle the installed PyTorch wheel from the active build
    # environment, but do not need the companion media packages.
    # Keep private simulation experiments and their tooling out of releases.
    excludes=["torchvision", "torchaudio", "work.ppo", "Cython", "pyximport", "numba"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="StarAI_CPUAI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=[str(project_root / "StarAI.ico")],
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="StarAI_CPUAI",
)
