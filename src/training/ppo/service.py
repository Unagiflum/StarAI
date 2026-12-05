"""The training process behind the training screen (spec D7).

The screen starts ``run_schedule`` in its own process. It trains the
schedule's ships one at a time, each for a turn, using every CPU thread for
fights and the GPU for learning. Setting ``stop`` pauses it: the step in
progress finishes (under a minute), everything is saved, the worker
processes close, and the process ends. Starting again continues where it
stopped.

Every log line also goes to ``pilot_training.log`` beside the schedule,
and the time spent training adds up in the schedule (``elapsed_seconds``).

Messages to the screen are dictionaries with a ``kind``:

- ``log``: ``text``, a line for the log.
- ``turn``: ``ship`` and ``role`` (main or exploiter): a turn started.
- ``status``: ``ship``, ``text`` and, where there are steps, ``done`` of
  ``total``: what the training is doing now.
- ``progress``: ``ship``, ``stage``, ``iteration``.
- ``finished``: every scheduled ship reached its target.
- ``stopped``: the process is about to end (``error`` set if it failed).
"""

from __future__ import annotations

import multiprocessing
from pathlib import Path
import time
import traceback
from typing import Any


def _post(messages, **message) -> None:
    if messages is not None:
        try:
            messages.put(message)
        except Exception:
            pass


def run_schedule(
    schedule_file: str,
    bundled_dir: str,
    user_dir: str,
    messages=None,
    stop=None,
    workers: int | None = None,
) -> None:
    """Train the schedule until it is finished or ``stop`` is set."""

    from src.training.ppo.schedule import add_elapsed, log_path

    schedule_file = Path(schedule_file)
    log_file = log_path(schedule_file)
    began = [time.time()]

    def log(text: str) -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M")
        _append_log(log_file, [f"{stamp} {line}" for line in str(text).splitlines() or [""]])
        _post(messages, kind="log", text=f"{time.strftime('%H:%M')} {text}")

    def record_time() -> None:
        """Add the time since the last call to the schedule's total."""

        now = time.time()
        add_elapsed(schedule_file, now - began[0])
        began[0] = now

    error = None
    try:
        _run(schedule_file, Path(bundled_dir), Path(user_dir), messages, stop, workers, log, record_time)
    except Exception:
        error = traceback.format_exc()
        log(f"Training stopped by an error:\n{error}")
    finally:
        try:
            record_time()
        finally:
            _post(messages, kind="stopped", error=error)


def _append_log(path: Path, lines) -> None:
    try:
        with open(path, "a", encoding="utf-8") as handle:
            handle.writelines(line + "\n" for line in lines)
    except OSError:
        pass


def _status(messages, ship):
    """A trainer's ``status`` callback: it posts ``status`` messages."""

    def status(text, done=None, total=None):
        _post(messages, kind="status", ship=ship, text=text, done=done, total=total)

    return status


def _run(schedule_file, bundled_dir, user_dir, messages, stop, workers, log, record_time) -> None:
    from src.training.model_registry import TrainingModelRepository
    from src.training.ppo import trainer
    from src.training.ppo.league import OpponentPool
    from src.training.ppo.schedule import exploiters_ready, load_schedule, save_schedule
    from src.training.windows_qos import request_current_process_below_normal_priority

    request_current_process_below_normal_priority()
    repository = TrainingModelRepository(bundled_dir, user_dir)
    opponent_pool = OpponentPool.beside(user_dir)

    def stopping() -> bool:
        return stop is not None and stop.is_set()

    def iterations(schedule) -> dict[str, int]:
        from src.training.ppo.schedule import read_progress

        return {ship: read_progress(ship, user_dir).iteration for ship in schedule.ships}

    def in_pool(ship: str) -> bool:
        return opponent_pool.newest(ship, trainer.ROLE_MAIN) is not None

    with trainer.open_pool(workers) as pool:
        while not stopping():
            schedule = load_schedule(schedule_file)
            if not schedule.ships:
                log("No ships are scheduled.")
                return
            done = iterations(schedule)
            # Exploiters hunt the main pilots: they wait until those have
            # trained a while.
            ready = exploiters_ready(schedule, done, in_pool)
            exploiter_ship, schedule = schedule.next_exploiter_ship(ready)
            if exploiter_ship is not None:
                schedule = _exploiter_turn(
                    exploiter_ship, schedule, repository, opponent_pool, pool, log, messages, stopping
                )
                save_schedule(schedule, schedule_file)
                record_time()
                continue
            ship, after = schedule.next_ship(
                {ship: count >= schedule.target_iterations for ship, count in done.items()}, ready
            )
            if ship is None:
                log("Every scheduled ship has reached its target.")
                _post(messages, kind="finished")
                return
            save_schedule(after, schedule_file)
            _post(messages, kind="turn", ship=ship, role=trainer.ROLE_MAIN)
            training = trainer.ShipTraining(
                ship,
                1,
                repository=repository,
                log=log,
                replace_existing=True,
                pool=opponent_pool,
                status=_status(messages, ship),
            )
            turn_end = time.time() + 60.0 * schedule.turn_minutes
            try:
                log(f"{ship}'s turn: {training.stage}, iteration {training.iteration}")
                training.run(
                    pool,
                    target_iterations=schedule.target_iterations,
                    should_stop=lambda: stopping() or time.time() >= turn_end,
                    should_pause=stopping,
                )
                _post(
                    messages,
                    kind="progress",
                    ship=ship,
                    stage=training.stage,
                    iteration=training.iteration,
                )
                if not stopping():
                    training.end_turn(pool)
                    _post(messages, kind="progress", ship=ship, stage=training.stage,
                          iteration=training.iteration)
            finally:
                training.close()
                record_time()


def _exploiter_turn(ship, schedule, repository, opponent_pool, pool, log, messages, stopping):
    from src.training.ppo import trainer

    _post(messages, kind="turn", ship=ship, role=trainer.ROLE_EXPLOITER)
    try:
        training = trainer.ShipTraining(
            ship, 1, repository=repository, log=log, pool=opponent_pool, role=trainer.ROLE_EXPLOITER,
            status=_status(messages, ship),
        )
    except RuntimeError as error:
        # The ship hasn't been copied yet: its exploiter waits.
        log(f"{ship} exploiter skipped: {error}")
        return schedule.exploiter_finished()
    turn_end = time.time() + 60.0 * schedule.turn_minutes
    try:
        log(f"{ship} exploiter's turn: iteration {training.iteration} of {trainer.EXPLOITER_ITERATIONS}")
        training.run(pool, should_stop=lambda: stopping() or time.time() >= turn_end)
        if training.done():
            return schedule.exploiter_finished()
        return schedule if stopping() else schedule.exploiter_paused()
    finally:
        training.close()


class TrainingProcess:
    """The screen's handle on the training process."""

    def __init__(self, schedule_file: Path, bundled_dir: Path, user_dir: Path, workers: int | None = None):
        context = multiprocessing.get_context("spawn")
        self.messages = context.Queue()
        self.stop_event = context.Event()
        self.process = context.Process(
            target=run_schedule,
            args=(str(schedule_file), str(bundled_dir), str(user_dir), self.messages, self.stop_event, workers),
            name="StarAI pilot training",
        )
        self.process.start()

    @property
    def running(self) -> bool:
        return self.process.is_alive()

    @property
    def pausing(self) -> bool:
        return self.stop_event.is_set() and self.process.is_alive()

    def pause(self) -> None:
        self.stop_event.set()

    def poll(self) -> list[dict[str, Any]]:
        found = []
        while True:
            try:
                found.append(self.messages.get_nowait())
            except Exception:
                return found

    def join(self, timeout: float | None = None) -> None:
        self.process.join(timeout)
