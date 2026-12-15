"""Machine, source and result records for the private fight benchmarks."""

import ctypes
from dataclasses import fields
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig

from work.ppo.probe_environment import ROOT, digest


def peak_bytes():
    if sys.platform != "win32":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return working_set().peak


def working_set():
    """Windows peak and current working sets, in bytes."""
    class Counters(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                    ("peak", ctypes.c_size_t), ("current", ctypes.c_size_t), ("rest", ctypes.c_size_t * 6)]

    stats = Counters()
    if not ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(-1), ctypes.byref(stats), ctypes.sizeof(stats)):
        raise ctypes.WinError()
    return stats


def hardware():
    info = dict(os=platform.platform(), cpu=platform.processor(), logical=os.cpu_count())
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            info["cpu"] = winreg.QueryValueEx(key, "ProcessorNameString")[0]

        class Processor(ctypes.Structure):
            _fields_ = [("mask", ctypes.c_size_t), ("relation", ctypes.c_uint32),
                        ("details", ctypes.c_uint64 * 2)]

        kernel = ctypes.windll.kernel32
        size = ctypes.c_uint32()
        kernel.GetLogicalProcessorInformation(None, ctypes.byref(size))
        processors = (Processor * (size.value // ctypes.sizeof(Processor)))()
        if not kernel.GetLogicalProcessorInformation(processors, ctypes.byref(size)):
            raise ctypes.WinError()
        info["core_masks"] = [p.mask for p in processors if p.relation == 0]
        # MEMORYSTATUSEX starts with length/load followed by seven 64-bit sizes.
        memory = (ctypes.c_uint64 * 8)(64)
        if not kernel.GlobalMemoryStatusEx(ctypes.byref(memory)):
            raise ctypes.WinError()
        info["ram_bytes"] = memory[1]
    if shutil.which("nvidia-smi"):
        info["gpu"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"], text=True
        ).strip()
    return info


def sources(run):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    diff = git("diff", "--binary", "HEAD")
    (run / "changes.diff").write_bytes(diff)
    files = sorted(Path(__file__).parent.glob("performance_*.py"))
    for pattern in ("*.pyx", "*.pxi", "*.py"):
        files.extend(sorted(Path(__file__).with_name("_native").glob(pattern)))
    files.extend(Path(__file__).with_name(name + ".py") for name in ("training_performance", "probe_environment"))
    files.extend((ROOT / "src").rglob("*.py"))
    hashes = {}
    for path in files:
        name = path.relative_to(ROOT).as_posix()
        hashes[name] = digest(path)
        if name.startswith("work/"):
            target = run / "source" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    return dict(revision=git("rev-parse", "HEAD").decode().strip(), diff_sha256=hashlib.sha256(diff).hexdigest(),
                files=hashes)


def base_manifest(run):
    import numpy as np
    import pygame
    from src import const
    from src.training import contracts, harm, pilot_network, torch_backend
    from src.training.baseline import arena
    from src.training.ppo import trainer

    torch = torch_backend.require_torch()
    return dict(
        command=[sys.executable, *sys.orig_argv[1:]], source=sources(run), hardware=hardware(),
        python=sys.version, abi=sysconfig.get_config_var("EXT_SUFFIX"), compiler=platform.python_compiler(),
        packages={d.name: d.version for d in metadata.distributions()},
        modules={m.__name__: [m.__version__, m.__file__] for m in (pygame, np, torch)},
        sdl=pygame.get_sdl_version(), numpy=np.show_config(mode="dicts"),
        torch_threads=torch.get_num_threads(), cuda_runtime=torch.version.cuda,
        game_and_assets=trainer.game_fingerprint(), assets_sha256=trainer.identity.loaded().assets,
        simulation=trainer.identity.loaded().simulation,
        settings=dict(architecture=pilot_network.pilot_architecture_metadata(),
                      headings=const.SHIP_DIRECTIONS, fps=const.FPS, asteroids=const.DEFAULT_GAMEPLAY["asteroid_count"],
                      observation=contracts.OBSERVATION_SCHEMA_VERSION, action=contracts.ACTION_SCHEMA_VERSION,
                      harm=harm.HARM_VERSION, fast_start=arena.HIGH_SPEED_START_CHANCE,
                      qos="below normal priority and high QoS requested by arena._worker_init",
                      assets="compact", default_workers=arena.DEFAULT_WORKERS),
    )


def manifest(run, args, fixtures, frozen, selection, ships):
    from src.training.ppo import trainer
    from work.ppo.performance_inputs import identity, panel_for

    return dict(
        **base_manifest(run),
        device="cpu", backend=args.backend, extension=None,
        requested_backend=getattr(args, "requested_backend", args.backend),
        fallback_reason=getattr(args, "fallback_reason", None),
        precision={"cython-geometry": "float64 wrapped geometry",
                   "cython-hypot": "float64 C hypot with Python wrapped_delta",
                   "cython-masks": "float64 swept bounds, uint64 cell masks",
                   "cython-sweeps": "float64 swept overlap samples",
                   "cython-world": "typed world bookkeeping, Python arithmetic",
                   "cython-threats": "float64 Coded threat paths and first contact",
                   "cython-slots": "float64 observation slots"}.get(args.backend, "Python")
                  + ", float32 policy, float16 samples",
        evaluations={ship: trainer.evaluation_fingerprint(ship) for ship in ships},
        fixtures=str(fixtures), inputs_sha256=identity(frozen), pilots=frozen["pilots"],
        selection_seconds=selection, panel=args.panel, ships=ships, workers=args.workers, repeats=args.repeats,
        workload={k: v for k, v in frozen.items() if k not in ("panels", "pilots")},
        jobs=panel_for(frozen, args.panel, ships),
    )


def array_digest(values, expected, *, details=False):
    """Keep the E0 wire format, optionally identifying each field independently."""
    h = hashlib.sha256()
    parts = {}
    for name, value in values.items():
        prefix = b""
        if value is None:
            data = b"absent"
        elif name == "quiet_cost":
            data = value.hex().encode()
        else:
            shape, dtype = expected[name]
            if value.shape != shape or value.dtype != dtype:
                raise ValueError(f"Invalid {name} shape or dtype")
            prefix = json.dumps([value.shape, value.dtype.str]).encode()
            data = value.tobytes(order="C")
        h.update(name.encode() + b"\0")
        h.update(prefix)
        h.update(data)
        if details:
            field_hash = hashlib.sha256(prefix)
            field_hash.update(data)
            parts[name] = field_hash.hexdigest() if value is not None else None
    return dict(fields=parts, digest=h.hexdigest()) if details else dict(digest=h.hexdigest())


def copy_record(observations, labels):
    import numpy as np
    from src.training import contracts

    n = len(labels)
    expected = dict(observations=((n, contracts.OBSERVATION_INPUT_SIZE if n else 0), np.float16),
                    labels=((n,), np.int64))
    return dict(samples=n, **array_digest(dict(observations=observations, labels=labels), expected, details=True))


def fight_record(job, fight, *, details=False):
    """Validate the learner-facing shapes and hash named arrays before discarding them."""
    import numpy as np
    from src.training import contracts

    n = len(fight)
    width = contracts.OBSERVATION_INPUT_SIZE
    expected = dict(observations=((n, width), np.float16), actions=((n,), np.int64),
                    rewards=((n,), np.float32), ends=((n,), np.float32),
                    final_observation=((width,), np.float16), taken=((n,), np.float32))
    if (fight.taken is not None) != job.record_taken or n > job.frames:
        raise ValueError("Unexpected trajectory length or taken harm")
    if (fight.final_observation is not None) != bool(n and not fight.ends[-1]):
        raise ValueError("Missing or unexpected bootstrap observation")
    values = {f.name: getattr(fight, f.name) for f in fields(fight)}
    return dict(samples=n, frames=job.frames, **array_digest(values, expected, details=details))
