"""Inspect one training interpreter. Run explicitly, never from the test suite."""

import argparse
from contextlib import closing
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "work/measurements/ppo/performance"


def new_run(run_id):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", run_id):
        raise ValueError("Use a single run name containing letters, digits, - or _")
    path = OUTPUT / run_id
    if path.resolve() != path:
        raise ValueError("Probe output cannot follow a link outside the run directory")
    path.mkdir(parents=True)
    return path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native_probe(run):
    """Let setuptools find MSVC, then import the new binary in a fresh process."""
    (run / "tiny.pyx").write_text(
        "# distutils: language = c++\n"
        "cpdef double square(double x):\n    return x * x\n", encoding="ascii"
    )
    compile_code = (
        "from setuptools import setup; from Cython.Build import cythonize; "
        "setup(name='tiny', ext_modules=cythonize('tiny.pyx', language_level=3))"
    )
    start = time.perf_counter()
    with (run / "compile.log").open("wb") as log:
        subprocess.run(
            [sys.executable, "-I", "-c", compile_code, "build_ext", "--inplace"],
            cwd=run, stdout=log, stderr=subprocess.STDOUT, check=True,
        )
    elapsed = time.perf_counter() - start
    check = (
        "import sys, os; sys.path.insert(0, os.getcwd()); import tiny; "
        "print(tiny.__file__); print(tiny.square(1.5))"
    )
    filename, result = subprocess.check_output(
        [sys.executable, "-I", "-c", check], cwd=run, text=True
    ).splitlines()
    binary = Path(filename).resolve()
    if binary != run / ("tiny" + sysconfig.get_config_var("EXT_SUFFIX")) or result != "2.25":
        raise RuntimeError(f"Unexpected extension or result: {filename}, {result}")
    return {"binary": binary.name, "sha256": digest(binary), "compile_seconds": elapsed}


def inspect_runtime(device, native):
    import numpy as np
    import pygame
    from src.training import torch_backend

    torch = torch_backend.require_torch()
    packages = {dist.name.lower(): dist.version for dist in metadata.distributions()}
    modules = {
        module.__name__: {"version": module.__version__, "path": module.__file__}
        for module in (np, pygame, torch)
    }
    is_ce = bool(getattr(pygame, "IS_CE", False))
    if native and (not is_ce or "pygame" in packages):
        raise RuntimeError("Candidate must import pygame-ce with no overlapping pygame")
    prefix = Path(sys.prefix).resolve()
    for name, module in modules.items():
        package = "pygame-ce" if name == "pygame" and is_ce else name
        if not Path(module["path"]).resolve().is_relative_to(prefix):
            raise RuntimeError(f"Import outside {prefix}: {module}")
        if packages.get(package) != module["version"]:
            raise RuntimeError(f"Import disagrees with {package} distribution: {module}")
    if sysconfig.get_platform() != "win-amd64" or sysconfig.get_config_var("Py_GIL_DISABLED"):
        raise RuntimeError("Expected a Windows x64 GIL-enabled interpreter")

    cuda = torch.cuda.is_available()
    if (device == "cuda") != cuda or (device == "cuda") != bool(torch.version.cuda):
        raise RuntimeError(f"Requested {device}, CUDA runtime {torch.version.cuda}, available {cuda}")
    x = torch.from_numpy(np.array([[1, 2], [3, 4]], dtype=np.float32)).to(device)
    x.requires_grad_()
    y = x @ x
    y.sum().backward()
    if cuda:
        torch.cuda.synchronize()
    if y.device.type != device:
        raise RuntimeError(f"Expected {device}, got {y.device}")
    np.testing.assert_array_equal(y.detach().cpu().numpy(), [[7, 10], [15, 22]])
    np.testing.assert_array_equal(x.grad.cpu().numpy(), [[7, 11], [9, 13]])

    return {
        "packages": packages, "modules": modules,
        "sdl_linked": pygame.get_sdl_version(), "sdl_built": pygame.get_sdl_version(False),
        "pygame_ce": is_ce,
        "cpu_features": np._core._multiarray_umath.__cpu_features__,
        "numpy_config": np.show_config(mode="dicts"),
        "torch_config": torch.__config__.show(), "torch_threads": torch.get_num_threads(),
        "device": str(y.device), "dtype": str(y.dtype), "cuda": torch.version.cuda,
        "architectures": torch.cuda.get_arch_list(),
        "gpu": torch.cuda.get_device_name() if cuda else None,
        "capability": torch.cuda.get_device_capability() if cuda else None,
        "gpu_bytes": torch.cuda.get_device_properties(y.device).total_memory if cuda else None,
    }


def ppo_probe(run, device):
    """Exercise an actual update and both production checkpoint loaders on synthetic data."""
    import numpy as np
    from src.training import contracts, torch_backend
    from src.training.model_loader import load_inference_model
    from src.training.model_registry import PilotRepository
    from src.training.ppo import league, learner, rollout, trainer
    from work.ppo.performance_inputs import fixture_pilot
    from work.ppo.training_performance import check_paths

    check_paths(run)
    torch = torch_backend.require_torch()
    seed = 131700
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ship, count = "Yehat", 128
    fight = rollout.Fight(
        observations=rng.standard_normal((count, contracts.OBSERVATION_INPUT_SIZE)).astype(np.float16),
        actions=rng.integers(contracts.ACTION_OUTPUT_SIZE, size=count, dtype=np.int64),
        rewards=rng.standard_normal(count).astype(np.float32),
        ends=(np.arange(count) == count - 1).astype(np.float32),
    )
    repository = PilotRepository(run / "default", run / "user")
    pool = league.OpponentPool(run / "pool")

    def training():
        return closing(trainer.ShipTraining(ship, repository=repository, pool=pool, device=device))

    with training() as original:
        original.state.update(stage=trainer.STAGE_PPO, copy=trainer.pilot_arrays(fixture_pilot(ship)),
                              iteration=learner.WARMUP_ITERATIONS)
        original._ensure_learner()
        model = original.learner
        networks = (model.policy, model.critic)
        before = [next(net.parameters()).detach().clone() for net in networks]
        if any(t.device.type != device for t in before):
            raise RuntimeError(f"Expected PPO networks on {device}")
        stats = model.update([fight], original.iteration)
        if device == "cuda":
            torch.cuda.synchronize()
        for net, initial in zip(networks, before):
            updated = next(net.parameters())
            if torch.equal(initial, updated) or not torch.isfinite(updated).all():
                raise RuntimeError("Expected finite, changed policy and critic weights")
        original.state["iteration"] += 1
        original._save(model.pilot(), note="environment probe")

    choice = torch_backend.DEVICE_GPU if device == "cuda" else torch_backend.DEVICE_CPU
    loaded = load_inference_model(repository.user_pilot(ship), device_choice=choice)
    torch.testing.assert_close(loaded.model.state_dict(), model.policy.state_dict(), rtol=0, atol=0)
    with training() as resumed:
        resumed._ensure_learner()
        torch.testing.assert_close(resumed.learner.state_dict(), model.state_dict(), rtol=0, atol=0)
    return {"seed": seed, "samples": stats.samples, "device": str(before[0].device),
            "policy_updated": stats.policy_updated, "checkpoint_match": True}


def inventory(run, device, native, ppo):
    if ppo:
        from src.training.ppo import learner

        learner.configure_training(device)
    for name, args in (
        ("python", ["-VV"]),
        ("list", ["-m", "pip", "list"]),
        ("check", ["-m", "pip", "check"]),
        ("freeze", ["-m", "pip", "freeze", "--all"]),
    ):
        with (run / f"{name}.txt").open("wb") as log:
            subprocess.run([sys.executable, *args], stdout=log, stderr=subprocess.STDOUT, check=True)
    shutil.copyfile(Path(sys.prefix) / "pyvenv.cfg", run / "pyvenv.cfg")
    manifest = {
        # On Windows orig_argv[0] can be the base interpreter behind the venv launcher.
        "command": [sys.executable, *sys.orig_argv[1:]],
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "diff_sha256": hashlib.sha256(
            subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=ROOT)
        ).hexdigest(),
        "runner_sha256": digest(Path(__file__)),
        "native_pins_sha256": digest(ROOT / "requirements-native.txt"),
        "os": platform.platform(), "arch": platform.machine(),
        "python": sys.version, "extension_suffix": sysconfig.get_config_var("EXT_SUFFIX"),
        "executable": sys.executable, "prefix": sys.prefix, "base_prefix": sys.base_prefix,
        "disk_free_bytes": shutil.disk_usage(run).free,
        "thread_env": {key: os.environ.get(key) for key in
                       ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        **inspect_runtime(device, native),
    }
    if ppo:
        manifest["ppo"] = ppo_probe(run, device)
    if native:
        manifest["extension"] = native_probe(run)
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(run, manifest["device"], manifest["modules"], manifest["sdl_linked"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--native", action="store_true",
                        help="Require pygame-ce alone and compile a standalone extension")
    parser.add_argument("--ppo", action="store_true",
                        help="Update and reload a private pilot, critic and optimizers")
    args = parser.parse_args()
    run = new_run(args.run_id)
    data = run / "data"
    data.mkdir()
    with patch.dict(os.environ, STARAI_DATA_DIR=str(data), TMP=str(run), TEMP=str(run), TMPDIR=str(run),
                    SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy",
                    PYGAME_HIDE_SUPPORT_PROMPT="1", PIP_DISABLE_PIP_VERSION_CHECK="1",
                    PYTHONDONTWRITEBYTECODE="1"), patch.object(tempfile, "tempdir", str(run)):
        inventory(run, args.device, args.native, args.ppo)


if __name__ == "__main__":
    main()
