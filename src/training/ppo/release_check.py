"""Exercise packaged training dispatch with a private deterministic pilot."""
from dataclasses import fields
from pathlib import Path
import sys
import tempfile

import numpy as np

from src import const
from src.persistence import atomic_write_json
from src.training.baseline import arena
from src.training.contracts import ACTION_OUTPUT_SIZE, OBSERVATION_INPUT_SIZE
from src.training.pilot_network import PILOT_HIDDEN_WIDTH, PilotWeights
from src.training.ppo import identity, native_manifest, rollout, trainer


def _pilot():
    rng = np.random.default_rng(127)
    sizes = (OBSERVATION_INPUT_SIZE, PILOT_HIDDEN_WIDTH, PILOT_HIDDEN_WIDTH, ACTION_OUTPUT_SIZE)
    layers = tuple(
        (rng.normal(0, 0.03, (outputs, inputs)).astype(np.float32), np.zeros(outputs, np.float32))
        for inputs, outputs in zip(sizes, sizes[1:])
    )
    return PilotWeights(np.zeros(sizes[0], np.float32), np.ones(sizes[0], np.float32), layers,
                        enforce_symmetry=True)


def check_fight(pool, job):
    """Use the Python worker as the reference and require real C++ dispatch."""
    if pool.accelerator is None:
        raise RuntimeError(f"Packaged C++ accelerator unavailable: {identity.loaded().fallback}")
    reference, = pool.map(rollout.rollout, [job])
    actual, = pool.fly(rollout.rollout, [job], lambda: False)
    if pool.coverage != {"native": 1, "scripted": 0, "python": 0} or not len(actual):
        raise RuntimeError(f"Packaged PPO fight did not run in C++: {pool.coverage}")
    for field in fields(reference):
        a, b = getattr(reference, field.name), getattr(actual, field.name)
        if isinstance(a, np.ndarray):
            equal = (isinstance(b, np.ndarray) and a.shape == b.shape
                     and a.dtype == b.dtype and a.tobytes() == b.tobytes())
        else:
            equal = a == b
        if not equal:
            raise RuntimeError(f"Packaged PPO fight disagrees with Python on {field.name}")


def check_release(release):
    with tempfile.TemporaryDirectory() as directory, trainer.open_pool(1) as pool:
        path = Path(directory) / "pilot.npz"
        _pilot().save(path)
        job = rollout.RolloutJob(arena.ArenaMatch("Yehat", "Earthling", 1), str(path), frames=96,
                                 record_taken=True)
        check_fight(pool, job)
    # Archive retries must verify the tested executable and accelerator,
    # independently of subsequent source changes.
    dependencies = identity.loaded().simulation["dependencies"]
    hashes = {f"{release}.exe": native_manifest.sha256(Path(sys.executable))}
    for name in (native_manifest.DLL, native_manifest.MANIFEST):
        hashes[f"_internal/{native_manifest.DIRECTORY}/{name}"] = dependencies[name]
    atomic_write_json(const.USER_DATA_ROOT / f"{release}-native.json", hashes)
