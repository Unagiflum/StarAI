"""Schema 15 is a replayable history of the viewer's own samples."""

import unittest
from unittest import mock

import numpy as np

from src.Battle.battle_ai import BaselineBattleController, TrainedModelController
from src.training.baseline import arena
from src.training.baseline.observation_view import ObservationView
from src.training.contracts import OBSERVATION_FIELD_NAMES, VISIBLE_PROGRESS_INDEX
from src.training.observation import encode_observation
from src.training.ppo import rollout
from src.training.visible_progress import GAP_FRAMES, WINDOW_FRAMES, RECENT_CAP, VisibleProgress


class VisibleProgressTests(unittest.TestCase):
    def battle(self, opponent="Mycon", delay=5):
        match = arena.ArenaMatch("Earthling", opponent, 8, ship_perception_delay=delay)
        return arena.new_arena_battle(match)[0]

    def test_only_time_changes_and_reads_of_one_frame_are_free(self):
        sim = self.battle()
        sample = encode_observation(sim.player1, sim.player2)
        clock = VisibleProgress()
        before = sample.copy()
        for frame in range(GAP_FRAMES + 10):
            sample[VISIBLE_PROGRESS_INDEX:] = clock.update(sample, frame)
            self.assertEqual(tuple(sample[-2:]), clock.update(sample, frame))
            self.assertEqual(ObservationView(sample).visible_progress_gap, min(frame, GAP_FRAMES))
        self.assertEqual(before[:VISIBLE_PROGRESS_INDEX], sample[:VISIBLE_PROGRESS_INDEX])
        self.assertEqual(sample[-2:], [1, 0])
        self.assertEqual(clock.update(sample, 0), (0, 0))
        self.assertEqual(ObservationView(sample[:680]).visible_progress_gap, 0)

    def test_crew_repairs_limpets_pauses_and_recent_expiry(self):
        sim = self.battle()
        enemy = sim.player2
        clock = VisibleProgress()

        def read():
            values = encode_observation(sim.player1, enemy)
            return clock.update(values, None)

        read()
        read()
        enemy.current_hp -= 2
        self.assertEqual(read(), (0, 1 / RECENT_CAP))
        enemy.current_hp += 1
        read()
        enemy.current_hp -= 1
        self.assertEqual(read(), (2 / GAP_FRAMES, 1 / RECENT_CAP))
        enemy.trackable = False
        enemy.current_hp -= 2
        self.assertEqual(read(), (2 / GAP_FRAMES, 1 / RECENT_CAP))
        enemy.trackable = True
        self.assertEqual(read(), (0, 2 / RECENT_CAP))
        enemy.limpets_attached += 1
        self.assertEqual(read(), (0, 3 / RECENT_CAP))
        enemy.entry_frames_left = 5
        enemy.current_hp = 1
        self.assertEqual(read(), (0, 3 / RECENT_CAP))
        enemy.entry_frames_left = 0
        self.assertEqual(read(), (0, 3 / RECENT_CAP))
        for _ in range(WINDOW_FRAMES - 1):
            read()
        self.assertEqual(clock.inputs[1], 1 / RECENT_CAP)
        self.assertEqual(read()[1], 0)

    def test_no_disarm_credit_while_energy_is_pending_or_shield_up(self):
        sim = self.battle("Utwig")
        v = encode_observation(sim.player1, sim.player2)
        clock = VisibleProgress()
        clock.update(v, 0)
        v[OBSERVATION_FIELD_NAMES.index("enemy.current_battery")] = 0
        v[OBSERVATION_FIELD_NAMES.index("context.enemy_pending_shield_energy")] = .02
        self.assertEqual(clock.update(v, 1)[1], 0)
        v[OBSERVATION_FIELD_NAMES.index("context.enemy_pending_shield_energy")] = 0
        v[OBSERVATION_FIELD_NAMES.index("enemy.damage_shield_active")] = 1
        self.assertEqual(clock.update(v, 2)[1], 0)
        v[OBSERVATION_FIELD_NAMES.index("enemy.damage_shield_active")] = 0
        self.assertEqual(clock.update(v, 3)[1], 1 / RECENT_CAP)
        self.assertEqual(clock.update(v, 4)[1], 1 / RECENT_CAP)

    def test_a_vanished_hull_counts_once_on_return_and_never_during_the_pause(self):
        sim = self.battle()
        clock = VisibleProgress()
        present = encode_observation(sim.player1, sim.player2)
        missing = encode_observation(sim.player1, None)
        clock.update(missing, 0)
        self.assertEqual(clock.update(present, 1), (0, 0))
        clock.update(present, 2)
        for frame in range(3, 75):
            self.assertEqual(clock.update(missing, frame), (1 / GAP_FRAMES, 0))
        self.assertEqual(clock.update(present, 75), (0, 1 / RECENT_CAP))
        self.assertEqual(clock.update(present, 76), (1 / GAP_FRAMES, 1 / RECENT_CAP))

    def test_satellite_damage_only_after_perception_and_prefix_replay(self):
        sim = self.battle("Chmmr", delay=3)
        satellite = next(o for o in sim.world.objects if o.name == "ChmmrSatellite")
        replay = VisibleProgress()
        for frame in range(7):
            if frame in (1, 4):
                satellite.current_hp -= 1
            if frame == 6:
                satellite.current_hp = 0
            v = rollout.observe(sim)
            self.assertEqual(ObservationView(v).recent_progress, int(frame >= 4) + int(frame >= 6))
            np.testing.assert_allclose(replay.update(v[:680], frame), v[-2:])
            sim.step(actions={})

    def test_live_controllers_and_rollout_observe_both_sides_at_the_same_time(self):
        for player in (1, 2):
            for controller in (BaselineBattleController(player), TrainedModelController(player, None)):
                sim = self.battle()
                other = sim.player2 if player == 1 else sim.player1
                with mock.patch("src.training.checkpoint.best_action_index", return_value=0) as neural, \
                        mock.patch("src.training.baseline.controller.BaselineController.decide", return_value=0) as coded:
                    for frame in range(5):
                        if frame == 3:
                            other.current_hp -= 1
                        controller.actions_for_frame(sim)
                        observation = (neural if neural.called else coded).call_args.args[-1]
                        np.testing.assert_allclose(observation, rollout.observe(sim, player), atol=1e-6)
                        self.assertEqual(ObservationView(observation).visible_progress_gap, frame % 3)
                        sim.step(actions={})

    def test_copy_and_opponent_match_replay_and_reset_on_replacement(self):
        match = arena.ArenaMatch("Earthling", "Mycon", 9)
        teachers = {p: rollout.CopyRecorder(s, None, 0, 1)
                    for p, s in [(1, match.ship), (2, match.opponent)]}
        arena.run_match(match, frames=10, controllers=teachers)
        for teacher in teachers.values():
            self.assertEqual(len(teacher.observations), 10)
            for i, values in enumerate(teacher.observations):
                self.assertEqual(ObservationView(values).visible_progress_gap, i)
        sim = self.battle()
        rollout.observe(sim)
        sim.step(actions={})
        self.assertGreater(rollout.observe(sim)[-2], 0)
        sim.player1.current_hp = 0
        sim.step(actions={})
        self.assertEqual(rollout.observe(sim)[-2], 0)
