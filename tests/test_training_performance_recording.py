"""Small, source-only checks of the sample and transport contract."""

from dataclasses import replace
import gc
from multiprocessing.reduction import ForkingPickler
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from src.training.baseline import arena
from src.training.ppo import learner, rollout
from test_pilot_network import random_pilot
from work.ppo import performance_buffer as buffer
from work.ppo import performance_recording as recording
from work.ppo import performance_records as records


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.pilot = random_pilot()
        self.job = rollout.RolloutJob(arena.ArenaMatch("Yehat", "Chmmr", 131700), "pilot", frames=8)
        self.rows = np.random.default_rng(29).normal(size=(5, self.pilot.input_size)).astype(np.float32)
        self.enterContext(patch.object(rollout, "load_pilot", side_effect=lambda path: self.pilot if path else None))

    def buffered(self):
        self.enterContext(patch.multiple(rollout, RecordingPilot=buffer.RecordingPilot,
                                         CopyRecorder=buffer.CopyRecorder))

    def test_no_decisions_preserves_distinct_empty_shapes_and_optional_taken(self):
        with patch.object(arena, "run_match", return_value=None):
            for mode in (rollout, buffer):
                if mode is buffer:
                    self.buffered()
                for taken in (False, True):
                    job = replace(self.job, record_taken=taken)
                    fight = mode.rollout(job)
                    self.assertEqual(records.fight_record(job, fight)["samples"], 0)
                    self.assertIsNone(fight.final_observation)
                    self.assertIs(fight.taken is not None, taken)
                rows, labels = mode.copy_rollout(rollout.CopyJob(self.job.match))
                self.assertEqual(records.copy_record(rows, labels)["samples"], 0)
                self.assertEqual(rows.shape, (0, 0))

    def fly(self, mode, job, *, terminal=False, abort=False):
        def run(match, *, controllers, on_step, **kwargs):
            pilot = controllers[1]
            sim = SimpleNamespace(player1=SimpleNamespace(currently_alive=True))
            watch = pilot.watch
            watch.observe = lambda simulation: True
            watch.snapshot = lambda simulation: setattr(watch, "before", SimpleNamespace(self_ship=sim.player1))
            on_step(sim)
            for i, row in enumerate(self.rows[:-1]):
                pilot.decide(row)
                if abort and i == 1:
                    raise arena.FightAbandoned()
                watch.effects = [SimpleNamespace(component=rollout.DEALT[0], amount=0.25),
                                 SimpleNamespace(component=rollout.TAKEN[0], amount=i / 16)]
                if i in (0, 2) or terminal and i == 3:
                    sim.player1 = SimpleNamespace(currently_alive=True)
                    pilot.reset()
                on_step(sim)

        with (patch.object(arena, "run_match", run),
              patch.object(rollout, "observe", return_value=self.rows[-1])):
            return mode.rollout(job)

    def test_several_lives_keep_reward_order_and_only_bootstrap_an_unfinished_life(self):
        job = replace(self.job, record_taken=True)
        reference = self.fly(rollout, job)
        self.buffered()
        fight = self.fly(buffer, job)
        self.assertEqual(records.fight_record(job, fight), records.fight_record(job, reference))
        np.testing.assert_array_equal(fight.ends, [1, 0, 1, 0])
        np.testing.assert_array_equal(fight.taken, np.arange(4) / 16)
        np.testing.assert_array_equal(fight.rewards, 0.25 - np.arange(4) / 16)
        np.testing.assert_array_equal(fight.final_observation, self.pilot.standardize(self.rows[-1]).astype(np.float16))
        np.testing.assert_array_equal(learner.trainable_samples([fight]), np.arange(4))
        terminal = self.fly(buffer, job, terminal=True)
        self.assertIsNone(terminal.final_observation)
        np.testing.assert_array_equal(terminal.ends, [1, 0, 1, 1])
        np.testing.assert_array_equal(learner.trainable_samples([terminal]), np.arange(4))

    def test_pause_drops_partial_fight_and_retry_sends_only_valid_rows(self):
        reference = self.fly(rollout, self.job)
        self.buffered()
        with self.assertRaises(arena.FightAbandoned):
            self.fly(buffer, self.job, abort=True)
        retry = self.fly(buffer, replace(self.job, frames=4800))
        wire = ForkingPickler.dumps(retry)
        self.assertEqual(len(wire), len(ForkingPickler.dumps(reference)))
        restored = ForkingPickler.loads(wire)
        self.assertEqual(records.fight_record(self.job, restored), records.fight_record(self.job, reference))
        self.assertFalse(np.shares_memory(retry.observations, restored.observations))

    def test_retained_views_do_not_alias_and_released_fights_free_the_reservation(self):
        self.buffered()
        first = self.fly(buffer, self.job)
        second = self.fly(buffer, self.job)
        self.assertFalse(np.shares_memory(first.observations, second.observations))
        allocation = weakref.ref(first.observations.base)
        self.assertEqual(allocation().shape, (self.job.frames, self.pilot.input_size))
        del first
        gc.collect()
        self.assertIsNone(allocation())

    def test_lifetime_probe_detects_owners_held_after_the_view_is_dropped(self):
        self.buffered()
        fight = self.fly(buffer, self.job)
        owner = fight.observations.base
        recording.track(fight)
        del fight
        with self.assertRaisesRegex(RuntimeError, "retained"):
            recording.memory()
        del owner
        recording.track(self.fly(buffer, self.job))
        self.assertEqual(recording.memory()["released"], 1)

    def test_copy_does_not_expose_a_failed_row_or_retain_unused_rows_on_the_wire(self):
        self.buffered()
        recorder = buffer.CopyRecorder("Yehat", None, 0.0, 17)
        recorder.expert.decide = lambda row: 7
        recorder.decide(self.rows[0])
        with self.assertRaises(ValueError):
            recorder.decide(self.rows[1, :-1])
        recorder.decide(self.rows[2])
        rows, labels = recorder.result()
        np.testing.assert_array_equal(labels, [7, 7])
        np.testing.assert_array_equal(rows, self.rows[[0, 2]].astype(np.float16))
        self.assertEqual(len(ForkingPickler.dumps(rows)), len(ForkingPickler.dumps(rows.copy())))

    def test_transport_separates_worker_gaps_from_overlapping_deliveries(self):
        fight = self.fly(rollout, self.job)
        # Input order need not be finish order. Worker 1 runs [0, 2] then [3, 4].
        stats = [dict(pid=1, end=4, seconds=1), dict(pid=2, end=4.5, seconds=4),
                 dict(pid=1, end=2, seconds=2)]
        metrics = recording.transport([fight] * 3, stats)
        self.assertEqual(metrics["max_gap_sum"], 1)
        self.assertEqual(metrics["mean_gap_sum"], 0.5)
        self.assertEqual(metrics["assembled_bytes"], 3 * (fight.observations.nbytes + fight.actions.nbytes))
        self.assertEqual(metrics["pickle_bytes"], [len(ForkingPickler.dumps(fight))] * 3)
