"""Compatibility checks shared by the standalone compiler, bundler and trainer."""
import hashlib
import json
from pathlib import Path

ABI = 9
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


def incompatibility(manifest, code, assets, hashes, settings, frozen):
    """Return the first mismatch for both build diagnostics and runtime fallback."""
    if not isinstance(manifest, dict):
        return "invalid accelerator manifest"
    expected = manifest.get("dependencies")
    if not isinstance(expected, dict):
        return "missing accelerator dependency hashes"
    if frozen:
        # The bundler checks the Python and C++ sources before freezing.
        expected = {k: v for k, v in expected.items() if not k.startswith("native/")}
    for key, value in (("abi", ABI), ("assets", assets), ("python", settings["abi"]), ("numpy", settings["numpy"])):
        if manifest.get(key) != value:
            return f"accelerator {key} mismatch"
    if not frozen and manifest.get("code") != code:
        return "Python sources changed since the accelerator was built"
    actual = dependencies(hashes)
    for key in sorted(expected.keys() | actual.keys()):
        if expected.get(key) != actual.get(key) or key not in actual:
            return f"accelerator dependency mismatch ({key})"
    return None


def compatible(manifest, code, assets, hashes, settings, frozen):
    return incompatibility(manifest, code, assets, hashes, settings, frozen) is None


def bundle(root: Path):
    """AI distributions must ship the verified pair, even on direct spec builds."""
    try:
        inputs = files(root.resolve(), frozen=False)
        if not inputs:
            raise ValueError("missing or inaccessible DLL or manifest")
        manifest = json.loads(inputs[MANIFEST].read_text(encoding="utf-8"))
        code = {p.relative_to(root / "src").as_posix(): sha256(p)
                for p in (root / "src").rglob("*.py") if "__pycache__" not in p.parts}
        encoded = json.dumps([code, []], sort_keys=True, separators=(",", ":")).encode()
        if manifest["abi"] != ABI or hashlib.sha256(encoded).hexdigest() != manifest["code"]:
            raise ValueError("accelerator ABI or Python sources changed")
        for key, path in inputs.items():
            if key != MANIFEST and sha256(path) != manifest["dependencies"][key]:
                raise ValueError(f"{key} changed")
        return [(str(inputs[key]), DIRECTORY) for key in (DLL, MANIFEST)]
    except (OSError, KeyError, ValueError, TypeError) as error:
        raise RuntimeError(f"Cannot package the required PPO accelerator: {error}") from error
