"""Select UQM HD BETA resources for the CPU and GPU PyInstaller specs."""

from pathlib import Path
from zipfile import ZipFile


_INSTALL = Path("work/hd_assets/uqm-hd/Content")
# These are the packs mounted by src.campaign.content. The 3DO video map
# points to absent movies and would replace the PC slide sequences.
_PACKS = ("3domusic", "3dovoice", "hires2x", "hires4x")
_LOOSE_EXTENSIONS = {
    ".ani", ".ct", ".gif", ".jpg", ".lpf", ".mod", ".nfo", ".ogg",
    ".png", ".rmp", ".snd", ".ts", ".txt", ".wav", ".xlt",
}


def _pack_files(archive):
    folder = archive.with_suffix("")
    loose = [
        path for path in sorted(folder.rglob("*"))
        if path.suffix.lower() in _LOOSE_EXTENSIONS and path.is_file()
    ]
    if not archive.is_file():
        if not loose:
            print(f"WARNING: No campaign resources found for {archive}")
        yield from loose
        return

    yield archive
    if loose:
        # The installation also contains thousands of identical loose files.
        # Preserve loose-file precedence for additions and changed versions.
        with ZipFile(archive) as pack:
            members = set(pack.namelist())
            for path in loose:
                name = path.relative_to(archive.parent).as_posix()
                if name not in members or path.read_bytes() != pack.read(name):
                    yield path


def campaign_datas(project_root):
    """Mirror the loader's project-relative paths under the bundle root."""
    install = project_root / _INSTALL
    content = install / "content"
    index = content / "uqm.rmp"
    if not index.is_file():
        print(f"WARNING: Building without campaign assets. Missing {index}")
        return []

    files = [index, *_pack_files(content / "base.uqm")]
    for pack in _PACKS:
        files.extend(_pack_files(content / "addons" / f"{pack}.zip"))
    for name in ("AUTHORS", "COPYING", "license.txt", "content/version"):
        if (install / name).is_file():
            files.append(install / name)
    return [(str(path), str(path.parent.relative_to(project_root))) for path in files]
