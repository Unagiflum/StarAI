"""Read the HD BETA resource tree without mounting it in StarAI's asset cache."""

from contextlib import ExitStack, contextmanager
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError

from src import const


CONTENT_ROOT = const.PROJECT_ROOT / "work/hd_assets/uqm-hd/Content/content"


class ContentError(Exception):
    """A missing or incompatible campaign resource."""


class Content:
    def __init__(self, root, stack):
        self.root = Path(root)
        self.stack = stack
        self.archives = {}
        self.resources = {}
        if not (self.root / "uqm.rmp").is_file():
            raise ContentError("UQM HD BETA content is missing. Expected work/hd_assets/uqm-hd/Content/content/uqm.rmp")
        self.scale = 4 if self.has_pack("hires4x") else 2
        if not self.has_pack(f"hires{self.scale}x"):
            raise ContentError("UQM HD needs hires4x.zip or hires2x.zip in content/addons.")
        self.overlay("uqm.rmp")
        # Only the named maps apply. 3dovideo would shadow the PC slides.
        for pack in ("3domusic", "3dovoice", f"hires{self.scale}x"):
            if self.has_pack(pack):
                self.overlay(f"addons/{pack}/{pack}.rmp")

    def has_pack(self, name):
        folder = self.root / "addons"
        return (folder / f"{name}.zip").is_file() or (folder / name / f"{name}.rmp").is_file()

    def read(self, path):
        parts = PurePosixPath(path).parts
        if (
            not parts or parts[0] not in ("base", "addons", "uqm.rmp")
            or ".." in parts or ":" in path or "\\" in path
        ):
            raise ContentError("Invalid UQM HD resource path.")
        loose = self.root / path
        try:
            if loose.is_file():
                return loose.read_bytes()
            if parts[0] == "base":
                archive, member = "base.uqm", path
            elif parts[0] == "addons" and len(parts) >= 3:
                archive, member = f"addons/{parts[1]}.zip", path.removeprefix("addons/")
            else:
                raise FileNotFoundError(path)
            if archive not in self.archives:
                self.archives[archive] = self.stack.enter_context(ZipFile(self.root / archive))
            return self.archives[archive].read(member)
        except (KeyError, OSError, BadZipFile, RuntimeError, EOFError, ZlibError) as exc:
            raise ContentError(f"Missing or unreadable UQM HD file {path}") from exc

    def text(self, path):
        try:
            return self.read(path).decode("utf-8-sig")
        except UnicodeError as exc:
            raise ContentError(f"Invalid UQM HD text in {path}") from exc

    def overlay(self, path):
        for line in self.text(path).splitlines():
            line = line.partition("#")[0].strip()
            if line:
                key, _, value = line.partition("=")
                kind, _, paths = value.strip().partition(":")
                if not key.strip() or not paths:
                    raise ContentError(f"Invalid resource map {path}")
                self.resources[key.strip()] = (kind, paths)

    def lookup(self, name, kind):
        resource = self.resources.get(name)
        if not resource or resource[0] != kind:
            raise ContentError(f"Missing or incompatible UQM HD mapping for {name}")
        return resource[1]


@contextmanager
def open_content(root=None):
    with ExitStack() as stack:
        yield Content(CONTENT_ROOT if root is None else root, stack)
