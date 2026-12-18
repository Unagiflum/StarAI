"""The training process behind the training screen (spec D7).

The screen starts a run (``Schedule.start_run``) and then ``run_schedule``
in its own process. It trains the run one step at a time (a ship's turn, or
an exploiter in an exploiter phase), using every CPU thread for fights and
the GPU for learning. Setting ``stop`` pauses it: within a tenth of a second
the fights under way are given up and the rest never start, and the unsaved
step is dropped (``trainer.Paused``, ``trainer.FightPool``); the worker
processes close and the process ends. A pause during learning waits for it
(a few seconds at most). Starting again continues from the last save,
flying the dropped step again.

Every log line also goes to ``pilot_training.log`` beside the schedule, and
each step's time adds up in the schedule: the ship's, or the exploiters'. A
dropped step's time is not counted: the run's times are of work kept.

The screen can change the run's length while this trains it, so every read,
change and save of the schedule here holds it (``schedule_lock``), and a
ship's turn reads the schedule again when it ends to know whether it was the
ship's last.

Messages to the screen are dictionaries with a ``kind``:

- ``log``: ``text``, a line for the log.
- ``turn``: ``ship``, ``role`` (main or exploiter) and ``seconds``, the
  run's time for that row before this turn: a turn started.
- ``status``: ``ship``, ``text`` and, where there are steps, ``done`` of
  ``total``: what the training is doing now.
- ``progress``: ``ship``, ``stage``, ``iteration``.
- ``trained``: ``ship``, ``iteration``: a main pilot's update is made. It
  comes before the iteration is saved, which for a turn's last waits for
  its check.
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
    default_dir: str,
    user_dir: str,
    messages=None,
    stop=None,
    workers: int | None = None,
) -> None:
    """Train the schedule's run until it is finished or ``stop`` is set."""

    schedule_file = Path(schedule_file)

    def log(text: str) -> None:
        write_log(schedule_file, text)
        _post(messages, kind="log", text=f"{time.strftime('%H:%M')} {text}")

    error = None
    try:
        _run(schedule_file, Path(default_dir), Path(user_dir), messages, stop, workers, log)
    except Exception:
        error = traceback.format_exc()
        log(f"Training stopped by an error:\n{error}")
    finally:
        _post(messages, kind="stopped", error=error)


def write_log(schedule_file, text: str) -> None:
    """Add ``text`` to the training log beside ``schedule_file``, dated."""

    from src.training.ppo.schedule import log_path

    stamp = time.strftime("%Y-%m-%d %H:%M")
    _append_log(log_path(schedule_file), [f"{stamp} {line}" for line in str(text).splitlines() or [""]])


def _append_log(path: Path, lines) -> None:
    try:
        with open(path, "a", encoding="utf-8") as handle:
            handle.writelines(line + "\n" for line in lines)
    except OSError:
        pass


def _status(messages, ship):
    """A trainer's ``status`` callback: it posts ``status`` messages. An
    exploiter's iteration gives its ``fights`` too, ``(flown, all)``."""

    def status(text, done=None, total=None, fights=None):
        _post(messages, kind="status", ship=ship, text=text, done=done, total=total, fights=fights)

    return status


def run_summary(schedule, iterations) -> str:
    """The log's line for a finished run: each ship's iterations and time,
    the exploiters' and the total."""

    from src.training.ppo.schedule import format_clock

    parts = []
    total = 0.0
    for ship in schedule.ships:
        seconds = float(schedule.seconds.get(ship, 0.0))
        total += seconds
        gained = int(iterations.get(ship, 0)) - int(schedule.starts.get(ship, 0))
        parts.append(f"{ship} +{gained} in {format_clock(seconds)}")
    total += schedule.exploiter_seconds
    parts.append(f"exploiters {format_clock(schedule.exploiter_seconds)}")
    return f"Run finished: {', '.join(parts)}; total {format_clock(total)}"


def useful_seconds(began: float, training, whose: str, log) -> float:
    """A turn cut short (by a pause, or an error): its time up to the
    training's last save, which is the work kept. The rest went on a step
    that was dropped, so the run doesn't count it."""

    from src.training.ppo.schedule import format_clock

    now = time.time()
    saved = getattr(training, "saved_at", None)
    kept = max(0.0, min(now, saved) - began) if saved is not None else 0.0
    dropped = now - began - kept
    if dropped >= 1.0:
        log(f"Dropped {whose} unfinished step ({format_clock(dropped)} not counted)")
    return kept


def _run(schedule_file, default_dir, user_dir, messages, stop, workers, log) -> None:
    from src.training.model_registry import PilotRepository
    from src.training.ppo import learner, pilot_files, trainer
    from src.training.ppo.league import OpponentPool
    from src.training.ppo.schedule import EXPLOITER, load_schedule, read_progress, save_schedule, schedule_lock
    from src.training.windows_qos import request_current_process_below_normal_priority

    request_current_process_below_normal_priority()
    repository = PilotRepository(default_dir, user_dir)
    opponent_pool = OpponentPool.beside(user_dir)

    def stopping() -> bool:
        return stop is not None and stop.is_set()

    # Validate all scheduled learners before advancing any turn or moving a
    # user pilot. A later ship may be the one with an incompatible save.
    with schedule_lock(schedule_file):
        schedule = load_schedule(schedule_file)
        if not schedule.ships:
            log("No ships are scheduled.")
            return
        pilot_files.check_training_files(schedule, user_dir)
    validated_ships = schedule.ships
    _, runtime = learner.configure_training()
    trainer.check_resume(schedule.ships, repository, opponent_pool, runtime)
    with trainer.open_pool(workers) as pool:
        while not stopping():
            with schedule_lock(schedule_file):
                schedule = load_schedule(schedule_file)
                if schedule.ships != validated_ships:
                    raise RuntimeError("The scheduled ships changed during training")
                pilot_files.check_schedule(schedule)
                progress = {ship: read_progress(ship, user_dir, include_history=False) for ship in schedule.ships}
                done = {ship: item.iteration for ship, item in progress.items()}
                if not schedule.in_run:
                    schedule = schedule.start_run(done)
                step, schedule = schedule.next_step(done)
                save_schedule(schedule, schedule_file)
            if step is None:
                log("Every scheduled ship has reached its target.")
                log(run_summary(schedule, done))
                _post(messages, kind="finished")
                return
            # Align turns to the visible count, even if the history was
            # cleared partway through a turn. Only the learner uses lifetime counts.
            offset = progress[step.ship].history_start
            if step.kind == EXPLOITER:
                _exploiter_turn(step.ship, schedule_file, repository, opponent_pool, pool, log, messages, stopping, offset)
            else:
                _ship_turn(step, schedule_file, repository, opponent_pool, pool, log, messages, stopping, offset)


def _ship_turn(step, schedule_file, repository, opponent_pool, pool, log, messages, stopping, offset=0) -> None:
    """A ship's turn to ``step.end``, ending with its panel when one is due
    (every ``panel_interval`` iterations, and always on its last turn of the
    run, as the run stands when the turn ends); a pause leaves it to finish
    next time."""

    from src.training.ppo import trainer
    from src.training.ppo.schedule import load_schedule, panel_interval, update_schedule

    ship = step.ship
    schedule = load_schedule(schedule_file)
    pace = schedule.pace_for(ship)
    rewards = schedule.damage_for(ship)
    _post(messages, kind="turn", ship=ship, role=trainer.ROLE_MAIN, seconds=schedule.seconds.get(ship, 0.0))
    began = time.time()
    ended = False
    training = None
    try:
        training = trainer.ShipTraining(
            ship,
            repository=repository,
            log=log,
            replace_existing=True,
            pool=opponent_pool,
            status=_status(messages, ship),
            on_update=lambda iteration: _post(messages, kind="trained", ship=ship, iteration=iteration - offset),
            pace=pace,
            damage_rewards=rewards,
            fight_frames=schedule.fight_frames,
        )
        log(
            f"{ship}'s turn: {training.stage}, iteration {training.iteration - offset} to {step.end}"
            f" ({schedule.fight_seconds} s fights, {pace.describe()}, {rewards.describe()})"
        )
        try:
            training.run(pool, target_iterations=offset + step.end, should_stop=stopping, should_abort=stopping)
            _post(messages, kind="progress", ship=ship, stage=training.stage, iteration=training.iteration - offset)
            if not stopping():
                # The run's length may have changed during the turn; an
                # endless run has no last turn.
                target = load_schedule(schedule_file).target(ship)
                last = target is not None and step.end >= target
                training.end_turn(pool, last=last, every=panel_interval(schedule.turn_iterations))
                _post(messages, kind="progress", ship=ship, stage=training.stage, iteration=training.iteration - offset)
                ended = True
        except trainer.Paused:
            pass
    finally:
        if training is not None:
            training.close()
        seconds = time.time() - began if ended else useful_seconds(began, training, f"{ship}'s", log)

        def counted(schedule):
            schedule = schedule.add_seconds(ship, seconds)
            return schedule.turn_done() if ended else schedule

        update_schedule(counted, schedule_file)


def _exploiter_turn(ship, schedule_file, repository, opponent_pool, pool, log, messages, stopping, offset=0) -> None:
    """Train the ship's exploiter to completion, resuming after a pause."""

    from src.training.ppo import trainer
    from src.training.ppo.schedule import load_schedule, update_schedule

    schedule = load_schedule(schedule_file)
    pace = schedule.pace_for(ship)
    rewards = schedule.damage_for(ship)
    _post(messages, kind="turn", ship=ship, role=trainer.ROLE_EXPLOITER, seconds=schedule.exploiter_seconds)
    began = time.time()
    try:
        training = trainer.ShipTraining(
            ship, repository=repository, log=log, pool=opponent_pool, role=trainer.ROLE_EXPLOITER,
            exploiter_run=(offset + schedule.starts[ship], schedule.phases),
            exploiter_settings=schedule.exploiter_settings,
            status=_status(messages, ship), pace=pace, damage_rewards=rewards, fight_frames=schedule.fight_frames,
        )
    except trainer.MissingCopyError as error:
        # The ship has no copy to start from: its exploiter is skipped.
        log(f"{ship} exploiter skipped: {error}")
        update_schedule(lambda schedule: schedule.exploiter_done(), schedule_file)
        return
    first = training.iteration
    target = schedule.exploiter_settings.iterations
    finished = False
    try:
        step = f"checking at iteration {first}" if first >= target else f"iteration {first} to {target}"
        log(f"{ship} exploiter: {step} ({pace.describe()}, {rewards.describe()})")
        try:
            training.run(
                pool, target_iterations=target, should_stop=stopping, should_abort=stopping
            )
            finished = training.done()
        except trainer.Paused:
            pass
    finally:
        training.close()
        if finished:
            seconds = time.time() - began
        else:
            seconds = useful_seconds(began, training, f"the {ship} exploiter's", log)
        reached = training.iteration

        def counted(schedule):
            schedule = schedule.add_exploiter_seconds(seconds, reached - first)
            return schedule.exploiter_done() if finished else schedule.exploiter_paused(reached)

        update_schedule(counted, schedule_file)


class TrainingProcess:
    """The screen's handle on the training process."""

    def __init__(self, schedule_file: Path, default_dir: Path, user_dir: Path, workers: int | None = None):
        context = multiprocessing.get_context("spawn")
        self.messages = context.Queue()
        self.stop_event = context.Event()
        self.process = context.Process(
            target=run_schedule,
            args=(str(schedule_file), str(default_dir), str(user_dir), self.messages, self.stop_event, workers),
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
