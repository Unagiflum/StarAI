"""The training process behind the training screen (spec D7).

The screen starts a run (``Schedule.start_run``) and then ``run_schedule``
in its own process. It trains the run one step at a time (a ship's turn, or
an exploiter in an exploiter phase), using every CPU thread for fights and
the GPU for learning. Setting ``stop`` pauses it: within a tenth of a second
the fights under way are given up and the rest never start, and the unsaved
step is dropped (``trainer.Paused``, ``trainer.FightPool``); the worker
processes close and the process ends. A pause during learning waits for
the update to finish. Starting again continues from the last save,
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
- ``backend``: learner device and the reason for Python fallback, if any.
- ``coverage``: completed C++, scripted and Python fights since starting.
- ``turn``: ``ship``, ``role`` (main or exploiter) and ``seconds``, the
  run's time for that row before this turn: a turn started.
- ``status``: phase, completed iterations and progress within the phase.
  Phase changes also carry the updated rolling times.
- ``progress``: ``ship``, ``stage``, ``iteration``.
- ``trained``: ``ship``, ``iteration``: a pilot's update is made. It
  comes before the iteration is saved, which for a turn's last waits for
  its check.
- ``finished``: every scheduled ship reached its target.
- ``stopped``: the process is about to end (``error`` set if it failed).
"""

from __future__ import annotations

import multiprocessing
from dataclasses import replace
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


class _TurnProgress:
    """Measure wall time between phase boundaries, including setup and
    saves. Publish new samples immediately and commit once with the turn."""

    def __init__(self, schedule, messages, ship, role, began):
        self.schedule = schedule
        self.messages = messages
        self.ship = ship
        self.role = role
        self.started = began
        self.phase = None
        self.iteration = 0

    def trained(self, iteration):
        self.iteration = iteration
        _post(self.messages, kind="trained", ship=self.ship, iteration=iteration)

    def _record(self, end):
        if self.phase:
            self.schedule = self.schedule.with_timing(self.ship, self.role, self.phase, end - self.started)

    def status(self, text, done=None, total=None):
        changed = self.phase != text
        if changed:
            if self.phase:
                now = time.time()
                self._record(now)
                self.started = now
            self.phase = text
        _post(self.messages, kind="status", ship=self.ship, text=text, done=done, total=total,
              iteration=self.iteration, started=self.started, timings=self.schedule.timings if changed else None)

    def commit(self, schedule, end):
        # On pause, end is the last save, before the interrupted phase.
        self._record(end)
        return replace(schedule, timings=self.schedule.timings)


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


def report_backend(pool, device, log, messages=None):
    """Use the trainer process's actual device and loading decision."""
    from src.training.ppo import identity, native_manifest

    game = identity.loaded()
    reason = None
    if pool.accelerator is None:
        reason = game.fallback or "accelerator unavailable"
        simulation = f"WARNING: Python fallback ({reason}), expected C++ PPO ABI {native_manifest.ABI}"
    else:
        version = game.simulation["dependencies"].get(native_manifest.DLL, "")[:12]
        simulation = f"C++ PPO ABI {native_manifest.ABI}, DLL {version}"
    log(f"Simulation: {simulation}. Learning: {device.upper()}")
    _post(messages, kind="backend", device=device.upper(), fallback=reason)

    def coverage(native, scripted, python):
        _post(messages, kind="coverage", native=native, scripted=scripted, python=python)

    pool.on_coverage = coverage


def log_coverage(pool, log):
    counts = pool.coverage
    total = sum(counts.values())
    if total:
        log(f"Simulation so far: {counts['native']}/{total} native ({counts['native'] / total:.1%}), "
            f"{counts['scripted']} C++ with Python decisions, {counts['python']} Python, "
            f"{pool.grouped_fights} grouped ({pool.grouped_opponents} on both sides)")


def _run(schedule_file, default_dir, user_dir, messages, stop, workers, log) -> None:
    from src.training.model_registry import PilotRepository
    from src.training.ppo import learner, pilot_files, trainer
    from src.training.ppo.league import OpponentPool
    from src.training.ppo.schedule import EXPLOITER, load_schedule, read_progress, save_schedule, schedule_lock
    from src.training.windows_qos import request_current_process_below_normal_priority, training_high_qos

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
    device, runtime = learner.configure_training()
    trainer.check_resume(schedule.ships, repository, opponent_pool, runtime)
    # Native fights run in this process, outside the Python workers' QoS setup.
    with training_high_qos(), trainer.open_pool(workers) as pool:
        report_backend(pool, device, log, messages)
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
            log_coverage(pool, log)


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
    progress = _TurnProgress(schedule, messages, ship, trainer.ROLE_MAIN, began)
    ended = False
    training = None
    try:
        training = trainer.ShipTraining(
            ship,
            repository=repository,
            log=log,
            replace_existing=True,
            pool=opponent_pool,
            status=progress.status,
            on_update=lambda iteration: progress.trained(iteration - offset),
            pace=pace,
            damage_rewards=rewards,
            fight_frames=schedule.fight_frames,
        )
        progress.iteration = training.iteration - offset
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
            schedule = progress.commit(schedule, began + seconds)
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
    progress = _TurnProgress(schedule, messages, ship, trainer.ROLE_EXPLOITER, began)
    try:
        training = trainer.ShipTraining(
            ship, repository=repository, log=log, pool=opponent_pool, role=trainer.ROLE_EXPLOITER,
            exploiter_run=(offset + schedule.starts[ship], schedule.phases),
            exploiter_settings=schedule.exploiter_settings,
            status=progress.status, on_update=progress.trained, pace=pace, damage_rewards=rewards,
            fight_frames=schedule.fight_frames,
        )
    except trainer.MissingCopyError as error:
        # The ship has no copy to start from: its exploiter is skipped.
        log(f"{ship} exploiter skipped: {error}")
        update_schedule(lambda schedule: schedule.exploiter_done(), schedule_file)
        return
    first = training.iteration
    progress.iteration = first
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
            schedule = progress.commit(schedule, began + seconds)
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
