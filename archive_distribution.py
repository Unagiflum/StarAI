"""Archive one completed Windows distribution, keeping its top-level folder."""

import argparse
from pathlib import Path
import shutil
import sys
import tempfile
import time
import zipfile


def retry_locked(path, operation):
    """Windows can report a sharing violation as plain EACCES on open."""
    for delay in (0.25, 0.5, 1, 2, 4, 8):
        try:
            return operation()
        except PermissionError:
            print(f"Cannot access {path}. Retrying in {delay} s.", file=sys.stderr)
            time.sleep(delay)
    return operation()


def add_tree(archive, path, root):
    name = path.relative_to(root).as_posix()
    if path.is_symlink() or path.is_junction():
        raise ValueError(f"Unexpected link in Windows distribution: {path}")
    if path.is_dir():
        archive.write(path, name)
        for child in sorted(path.iterdir()):
            add_tree(archive, child, root)
        return

    # Ordinary binary reads allow other readers. Retry only before creating
    # the entry so a failed copy can never leave a duplicate or partial member.
    with retry_locked(path, lambda: path.open("rb")) as source:
        info = zipfile.ZipInfo.from_file(path, name, strict_timestamps=False)
        info.compress_type = zipfile.ZIP_DEFLATED
        with archive.open(info, "w") as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)


def archive_distribution(directory):
    for required in (directory / f"{directory.name}.exe", directory / "_internal/base_library.zip"):
        if not required.is_file():
            raise FileNotFoundError(f"Missing distribution file {required}. Run the full build first.")

    destination = directory.with_name(f"{directory.name}-windows-x64.zip")
    # Stage on the destination volume. Publish only after the central directory
    # has been written and all handles to the temporary file are closed.
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".archive-") as staging:
        pending = Path(staging) / destination.name
        with zipfile.ZipFile(pending, "x", allowZip64=True, strict_timestamps=False) as archive:
            add_tree(archive, directory, directory.parent)
        retry_locked(destination, lambda: pending.replace(destination))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("StarAI", "StarAI_CPUAI", "StarAI_Train"))
    args = parser.parse_args()
    try:
        path = archive_distribution(Path(__file__).resolve().parent / "dist" / args.name)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Archive failed: {error}\n")
    print(f"Shareable archive: {path}")


if __name__ == "__main__":
    main()
