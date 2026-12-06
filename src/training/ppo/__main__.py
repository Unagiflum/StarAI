"""Train and check PPO pilots from the command line.

    python -m src.training.ppo train Yehat [--iterations 200] [--minutes 30] [--from-baseline]
    python -m src.training.ppo evaluate Yehat [--default] [--final]
    python -m src.training.ppo install-prototype Yehat policy_0200.npz [--replace]

Training continues from where the user's pilot left off; a ship without one
starts from its Default pilot, or with --from-baseline from a copy of its
baseline. Fights run in worker processes below normal priority.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from src.training.baseline import arena
from src.training.ppo import trainer
from src.training.ppo.schedule import DEFAULT_TURN_ITERATIONS
from src.training.windows_qos import request_current_process_below_normal_priority


def _log(text: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m src.training.ppo")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Start from the Default pilot or the baseline, then improve it.")
    train.add_argument("ship")
    train.add_argument("--iterations", type=int, default=trainer.DEFAULT_TARGET_ITERATIONS)
    train.add_argument("--minutes", type=float, help="Stop after the step running at this time.")
    train.add_argument("--workers", type=int, default=arena.DEFAULT_WORKERS)
    train.add_argument("--replace", action="store_true", help="Move a pilot without training state to models_backup.")
    train.add_argument(
        "--from-baseline", action="store_true", help="Start a new pilot from the baseline, not the Default pilot."
    )
    check = commands.add_parser("evaluate", help="Compare the pilot User-Trained flies with its baseline.")
    check.add_argument("ship")
    check.add_argument("--default", action="store_true", help="Check the Default pilot instead.")
    check.add_argument("--final", action="store_true", help="Use the final-test seeds.")
    check.add_argument("--workers", type=int, default=arena.DEFAULT_WORKERS)
    install = commands.add_parser("install-prototype", help="Make a prototype pilot the user's pilot.")
    install.add_argument("ship")
    install.add_argument("path", type=Path)
    install.add_argument("--replace", action="store_true")
    arguments = parser.parse_args(argv)

    if arguments.command == "install-prototype":
        path = trainer.install_pilot(
            arguments.ship,
            trainer.prototype_pilot(arguments.path),
            note=f"prototype {arguments.path.name}",
            replace_existing=arguments.replace,
            log=_log,
        )
        _log(f"Installed {path}")
        return 0

    request_current_process_below_normal_priority()
    if arguments.command == "evaluate":
        # A check needs no training state: any pilot the game can fly can be
        # checked, the Default pilot too.
        with trainer.open_pool(arguments.workers) as pool:
            trainer.check_pilot(
                arguments.ship, pool, default=arguments.default, final=arguments.final, log=_log
            )
        return 0
    training = trainer.ShipTraining(
        arguments.ship,
        log=_log,
        replace_existing=arguments.replace,
        from_baseline=arguments.from_baseline,
    )
    try:
        with trainer.open_pool(arguments.workers) as pool:
            deadline = None if arguments.minutes is None else time.time() + 60 * arguments.minutes
            training.run(
                pool,
                target_iterations=arguments.iterations,
                should_stop=lambda: deadline is not None and time.time() >= deadline,
                # Checked as often as the training screen's default turn.
                check_every=DEFAULT_TURN_ITERATIONS,
            )
    finally:
        training.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
