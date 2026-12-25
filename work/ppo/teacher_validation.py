"""Untimed CUDA checks of full and short minibatches, shuffles and restart."""
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

from .native_combat import start


def check(root):
    import numpy as np
    from src.training.ppo import learner, rollout
    from .performance_inputs import fixture_pilot
    from .performance_learning import learner_hashes
    from .performance_update import observe_lines
    from .native_combat.window import write

    device, settings = learner.configure_training("cuda")
    log = []
    for ship, paired in (("Vux", False), ("Yehat", True)):
        pilot = fixture_pilot(ship)
        if paired:
            pilot = replace(pilot, mean=np.zeros_like(pilot.mean), scale=np.ones_like(pilot.scale),
                            enforce_symmetry=True)

        def model():
            return learner.PPOLearner(pilot, seed=172, device=device)

        direct, cached = model(), model()
        rng = np.random.default_rng(144702)
        for step, tail in enumerate((0, 1, learner.MINIBATCH - 1), start=3):
            n = 2 * learner.MINIBATCH + tail
            rows = rng.standard_normal((n, pilot.input_size), dtype=np.float32).astype(np.float16)
            fights = [rollout.Fight(rows, rng.integers(24, size=n, dtype=np.int64),
                                    rng.standard_normal(n, dtype=np.float32), np.zeros(n, np.float32),
                                    final_observation=rows[0])]
            with patch.object(direct, "_can_cache_teacher", return_value=False):
                expected = direct.update(fights, step)
            seen = []

            def shadow(name, frame):
                local = frame.f_locals
                torch = cached.torch
                if local["cache"] is None:
                    raise AssertionError("The shuffle guard declined reuse")
                with torch.no_grad():
                    actual = local["teacher_log"]
                    original = local["teacher"](local["batch"]).log_softmax(1)
                    if not torch.equal(actual.view(torch.int32), original.view(torch.int32)):
                        raise AssertionError((ship, step, local["epoch"]))
                    seen.append(len(actual))

            with observe_lines(learner.PPOLearner.update, {"distance =": "teacher"}, shadow):
                result = cached.update(fights, step)
            hashes = learner_hashes(cached.state_dict())
            if (seen != ([learner.MINIBATCH] * 2 + ([tail] if tail else [])) * learner.EPOCHS
                    or result != expected or hashes != learner_hashes(direct.state_dict())):
                raise AssertionError((ship, step))
            log.append(dict(ship=ship, paired=paired, step=step, batches=seen, hashes=hashes))
            if step == 3:
                resumed = model()
                resumed.load_state_dict(deepcopy(cached.state_dict()))
                cached = resumed
    write(root / "shuffles.json", dict(runtime=settings, updates=log))
    print(len(log), "updates matched,", sum(sum(row["batches"]) for row in log) * 24,
          "teacher values exact", flush=True)


if __name__ == "__main__":
    root = start()
    print(root.name, flush=True)
    check(root)
