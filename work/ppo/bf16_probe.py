"""Untimed differential test of the first PPO minibatch on each private D21 copy."""
from copy import deepcopy
from unittest.mock import patch

from .bf16_math import MODES
from .bf16_quality import SHIPS, copy_for, roster
from .bf16_study import audit
from .native_combat import start


def check(root):
    from src.training.ppo import identity, learner, native, rollout
    from .native_combat.window import write

    device, runtime = learner.configure_training("cuda")
    result = {}
    for ship in SHIPS:
        copy = copy_for(ship)
        path = root / f"{ship}.npz"
        copy.save(path)
        # One reserved training seed. Sweep the opponents and rotate cells.
        groups = {}
        for match, opponent in roster(ship, 151800, 3):
            groups.setdefault(match.opponent, []).append((match, opponent))
        fights = [group[i % len(group)] for i, group in enumerate(groups.values())]
        jobs = [rollout.RolloutJob(match, str(path), opponent=op, frames=480) for match, op in fights]
        batch = native.Batch(identity.rollout_library(), jobs)
        if not batch.dll or len(batch.indices) != 25:
            raise AssertionError("Expected the full native roster")
        with batch.running(2) as executor:
            data = list(executor.map(batch.fight, jobs))
        # Compare all modes from identical weights, without a preceding
        # warmup. These checks measure numerical errors, not trained skill.
        model = learner.PPOLearner(copy, device=device, seed=712)
        state = deepcopy(model.state_dict())
        baseline = {}
        report = {}
        with patch.object(learner, "EPOCHS", 2):
            for arm in MODES:
                model.load_state_dict(deepcopy(state))
                report[arm] = audit(model, data, 3, arm, baseline)
        if report["direct"]["signature"] != report["control"]["signature"]:
            raise AssertionError("Cache mismatch")
        result[ship] = report
        write(root / "probe.json", dict(runtime=runtime, results=result))
        print(ship, report["control"]["signature"]["stats"]["samples"],
              {k: v["deployed"]["policy"]["changed_top"] for k, v in report.items()}, flush=True)
    identity.require_current()


if __name__ == "__main__":
    root = start()
    print(root.name, flush=True)
    check(root)
