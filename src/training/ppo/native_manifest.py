"""Compatibility checks shared by the standalone compiler, bundler and trainer."""
import hashlib
import json
from pathlib import Path

ABI = 3
DIRECTORY = ".ppo-native"
DLL = "starai_ppo.dll"
MANIFEST = "starai_ppo.json"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sources(root):
    return {f"native/{p.name}": p for p in (root / "native" / "ppo").iterdir()
            if p.suffix in (".cpp", ".hpp", ".py")}


def files(root, frozen):
    directory = root / DIRECTORY
    paths = {name: directory / name for name in (DLL, MANIFEST)}
    if not all(p.is_file() and p.resolve() == p for p in paths.values()):
        return {}
    if not frozen:
        paths.update(sources(root))
    return paths


def dependencies(hashes):
    return {k: v for k, v in hashes.items()
            if k == DLL or k.startswith(("numpy.", "pygame.", "native/")) or "openblas" in k.lower()}


def compatible(manifest, code, assets, hashes, settings, frozen):
    expected = manifest.get("dependencies")
    if not isinstance(expected, dict):
        return False
    if frozen:
        # The bundler checks the Python and C++ sources before freezing.
        expected = {k: v for k, v in expected.items() if not k.startswith("native/")}
    return (manifest.get("abi") == ABI and manifest.get("assets") == assets
            and (frozen or manifest.get("code") == code)
            and manifest.get("python") == settings["abi"]
            and manifest.get("numpy") == settings["numpy"]
            and expected == dependencies(hashes))


def bundle(root: Path):
    """Ship the validated pair as data so the DLL stays byte-for-byte intact."""
    try:
        inputs = files(root.resolve(), frozen=False)
        if not inputs:
            return []
        manifest = json.loads(inputs[MANIFEST].read_text(encoding="utf-8"))
        code = {p.relative_to(root / "src").as_posix(): sha256(p)
                for p in (root / "src").rglob("*.py") if "__pycache__" not in p.parts}
        encoded = json.dumps([code, []], sort_keys=True, separators=(",", ":")).encode()
        if manifest["abi"] != ABI or hashlib.sha256(encoded).hexdigest() != manifest["code"]:
            return []
        for key, path in inputs.items():
            if key != MANIFEST and sha256(path) != manifest["dependencies"][key]:
                return []
        return [(str(inputs[key]), DIRECTORY) for key in (DLL, MANIFEST)]
    except (OSError, KeyError, ValueError, TypeError):
        return []
