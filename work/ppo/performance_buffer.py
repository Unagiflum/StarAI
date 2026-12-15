"""Private phase 21 candidate. Import only after isolating the game directory."""

from functools import partial
from unittest.mock import patch

import numpy as np

from src.training.ppo import rollout as game


class RecordingPilot(game.RecordingPilot):
    """Reserve the large matrix only. Keep the existing reward arithmetic."""

    def __init__(self, *args, frames=game.arena.DEFAULT_FRAMES, **kwargs):
        super().__init__(*args, **kwargs)
        self.observations = np.empty((max(1, int(frames)), self.pilot.input_size), np.float16)

    def decide(self, observation):
        standardized = self.pilot.standardize(observation)
        action = self.act(standardized)
        if self.in_play:
            self.observations[len(self.actions)] = standardized
            self.actions.append(action)
            self.rewards.append(0.0)
            if self.taken is not None:
                self.taken.append(0.0)
            self.ends.append(0)
        return action

    def fight(self):
        return game.Fight(
            observations=self.observations[:len(self.actions)],
            actions=np.asarray(self.actions, np.int64),
            rewards=np.asarray(self.rewards, np.float32),
            ends=np.asarray(self.ends, np.float32),
            quiet_cost=float(self.quiet_cost),
            final_observation=self.final_observation(),
            taken=None if self.taken is None else np.asarray(self.taken, np.float32),
        )


class CopyRecorder(game.CopyRecorder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.observations = np.empty((game.arena.DEFAULT_FRAMES, game.OBSERVATION_INPUT_SIZE), np.float16)

    def decide(self, observation):
        label = self.expert.decide(observation)
        self.observations[len(self.labels)] = observation
        self.labels.append(int(label))
        if self.student is None:
            return label
        if self.left <= 0:
            self.flying_student = bool(self.rng.random() < self.share)
            self.left = game.STUDENT_STRETCH_FRAMES
        self.left -= 1
        if not self.flying_student:
            return label
        return self.student.choose_action(observation)

    def result(self):
        count = len(self.labels)
        rows = self.observations[:count] if count else self.observations[:0, :0]
        return rows, np.asarray(self.labels, np.int64)


_fly = game.rollout


def rollout(job):
    # Supply the horizon once per fight without changing the production factory.
    pilot = partial(game.RecordingPilot, frames=job.frames)
    with patch.object(game, "RecordingPilot", pilot):
        return _fly(job)


def copy_rollout(job):
    match = game.with_training_delays(job.match)
    recorder = game.CopyRecorder(match.ship, game.load_pilot(job.student_path), job.share, match.seed)
    game.arena.run_match(match, controllers={1: recorder}, on_step=game.deployment.PressureWatch(1).on_step)
    return recorder.result()
