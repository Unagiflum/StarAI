"""Train and check PPO pilots from the command line.

    python -m src.training.ppo train Yehat [--slot 1] [--iterations 200] [--minutes 30]
    python -m src.training.ppo evaluate Yehat [--slot 1] [--final]
    python -m src.training.ppo install-prototype Yehat policy_0200.npz [--slot 1] [--replace]

Training continues from where the slot's pilot left off. Fights run in
worker processes below normal priority.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from src.training.baseline import arena
from src.training.contracts import OBSERVATION_INPUT_SIZE
from src.training.ppo import trainer
from src.training.windows_qos import request_current_process_below_normal_priority


def _log(text: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m src.training.ppo")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Copy the baseline, then improve the pilot.")
    train.add_argument("ship")
    train.add_argument("--slot", type=int, default=1)
    train.add_argument("--iterations", type=int, default=trainer.DEFAULT_TARGET_ITERATIONS)
    train.add_argument("--minutes", type=float, help="Stop after the step running at this time.")
    train.add_argument("--workers", type=int, default=arena.DEFAULT_WORKERS)
    train.add_argument("--replace", action="store_true", help="Move a non-pilot model in the slot to models_backup.")
    check = commands.add_parser("evaluate", help="Compare the slot's pilot with its baseline.")
    check.add_argument("ship")
    check.add_argument("--slot", type=int, default=1)
    check.add_argument("--final", action="store_true", help="Use the final-test seeds.")
    check.add_argument("--workers", type=int, default=arena.DEFAULT_WORKERS)
    install = commands.add_parser("install-prototype", help="Put a prototype pilot in a slot.")
    install.add_argument("ship")
    install.add_argument("path", type=Path)
    install.add_argument("--slot", type=int, default=1)
    install.add_argument("--replace", action="store_true")
    arguments = parser.parse_args(argv)

    if arguments.command == "install-prototype":
        path = trainer.install_pilot(
            arguments.ship,
            trainer.prototype_pilot(arguments.path),
            arguments.slot,
            note=f"prototype {arguments.path.name}",
            replace_existing=arguments.replace,
            log=_log,
        )
        _log(f"Installed {path}")
        return 0

    request_current_process_below_normal_priority()
    training = trainer.ShipTraining(
        arguments.ship,
        arguments.slot,
        log=_log,
        replace_existing=getattr(arguments, "replace", False),
    )
    try:
        with trainer.open_pool(arguments.workers) as pool:
            if arguments.command == "evaluate":
                from src.training.model_loader import load_inference_model
                from src.training.pilot_network import PilotWeights

                loaded = load_inference_model(
                    training.repository.slot_for(arguments.ship, arguments.slot),
                    device_choice="cpu",
                )
                # A pilot of an older schema comes wrapped to read its first
                # inputs; it flies here with zero weights on the newer ones.
                network = getattr(loaded.model, "inner", loaded.model)
                pilot = PilotWeights.from_network(network).with_input_size(OBSERVATION_INPUT_SIZE)
                path = training._pilot_file(pilot, "evaluate")
                seeds = trainer.FINAL_SEEDS if arguments.final else trainer.EVALUATION_SEEDS
                result = training.evaluate_pilot(pool, path, seeds)
                training._report(result, "final test" if arguments.final else "evaluation")
                for opponent, (difference, half) in result["by_opponent"].items():
                    _log(f"  {opponent:<11} {difference:+.2f} ±{half:.2f}")
                return 0
            deadline = None if arguments.minutes is None else time.time() + 60 * arguments.minutes
            training.run(
                pool,
                target_iterations=arguments.iterations,
                should_stop=lambda: deadline is not None and time.time() >= deadline,
            )
    finally:
        training.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
