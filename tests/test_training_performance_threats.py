"""Exercise the active Coded prediction functions without building an extension."""

import math
from pathlib import Path
import random
import runpy
import sys
import unittest
from unittest.mock import patch

from src import const
from src.training.baseline import engine, threats
from src.training.baseline.flight import turn_step_degrees
from src.training.baseline.ship_specs import PLANET_RADIUS, WeaponSpec
from work.ppo import performance_native as native
from work.ppo import performance_threats as experiment


def move(frames, lateral=0.0):
    zeros = [0.0] * (frames + 1)
    return threats.FlownPath(zeros, [i * lateral for i in range(frames + 1)], zeros, zeros, zeros)


def track(x=-100.0, vx=10.0, **kwargs):
    return threats.ThreatTrack(None, x, 0.0, vx, 0.0, 1.0, 1.0, kwargs.pop("life", math.inf), **kwargs)


class ThreatTests(unittest.TestCase):
    def test_straight_reuse_is_clipped_by_lifetime_and_prediction_horizon(self):
        shot = track(life=2.9)
        fixed = threats.threat_path(shot, move(4), planet=None)
        self.assertEqual(fixed, ([-100., -90., -80.], [0.] * 3))
        other = threats.threat_path(shot, move(3, 90.), planet=None)
        for a, b in zip(fixed, other):
            self.assertIs(a, b)
        shorter = threats.threat_path(shot, move(1), planet=None)
        self.assertEqual(shorter[0], [-100., -90.])
        self.assertEqual(fixed[0], [-100., -90., -80.])

    def test_first_turn_waits_for_error_then_respects_period_on_each_move(self):
        shot = track(turn_period=3)
        right = threats.threat_path(shot, move(5, 90.), planet=None)
        left = threats.threat_path(shot, move(5, -90.), planet=None)
        self.assertIsNone(shot.fixed_path)
        self.assertEqual(right[0], left[0])
        self.assertEqual(right[1], [-y for y in left[1]])
        step = math.radians(turn_step_degrees())
        expected = [0., 0.]
        for angle in (step, step, step, 2 * step):
            expected.append(expected[-1] + 10. * math.sin(angle))
        self.assertEqual(right[1], expected)

    def test_opposite_steering_tie_and_curved_speed_schedule(self):
        shot = track(x=100., turn_period=const.DIRECTIONS_MULTIPLIER, speeds=(2., 3.), life=2.)
        xs, ys = threats.threat_path(shot, move(5), planet=None)
        fine = math.radians(const.TURN_ANGLE)
        self.assertEqual(xs, [100., 100. + 2 * math.cos(fine), xs[1] + 3 * math.cos(2 * fine)])
        self.assertEqual(ys, [0., -2 * math.sin(fine), ys[1] - 3 * math.sin(2 * fine)])

    def test_gravity_includes_both_edges_and_stationary_homing_never_turns(self):
        for distance, inside in ((math.nextafter(PLANET_RADIUS, 0.), False), (PLANET_RADIUS, True),
                                 (const.GRAVITY_RANGE, True), (math.nextafter(const.GRAVITY_RANGE, math.inf), False)):
            shot = track(x=distance, vx=0., inertial=True, turn_period=1)
            xs, ys = threats.threat_path(shot, move(1), planet=(0., 0.))
            pull = const.GRAVITY_MULTIPLIER * threats.PLANET_GRAVITY
            self.assertEqual(xs[1], distance - pull if inside else distance)
            self.assertEqual(ys, [0., 0.])

    def test_swept_tangency_initial_overlap_and_short_segments(self):
        contact = threats.first_contact
        self.assertEqual(contact([1.], [0.], move(0), 1.), (0, 1.))
        self.assertEqual(contact([-10., 10., 0.], [1., 1., 0.], move(2), 1.), (1, 1.))
        self.assertEqual(contact([-10., 10.], [1., 1.], move(1), math.nextafter(1., 0.)), (None, 1.))
        self.assertEqual(contact([1e-6, 0.], [0., 0.], move(1), 0.), (None, 1e-6))
        self.assertEqual(contact([1.1e-6, 0.], [0., 0.], move(1), 0.), (1, 0.))

    def test_standoff_and_strict_interception_tie_preserve_order_and_damage(self):
        shots = [track(x=30., vx=-10., standoff=20.), track(x=20., vx=-10.)]
        shots[1].weight = 2.5
        beam = WeaponSpec("test", "laser", 60., 0., 0., False, (0.,), damage=1.)
        tie = threats.judge_move(shots, move(3), 0., planet=None, shot=(1, beam, 0., 1))
        self.assertEqual(tie, threats.MoveOutcome(3.5, math.inf, None, [0, 1]))
        early = threats.judge_move(shots, move(3), 0., planet=None, shot=(0, beam, 0., 1))
        self.assertEqual(early, threats.MoveOutcome(1., math.inf, 1, [0]))

    def test_replay_preserves_both_pilots_and_resets_in_order(self):
        from src.training.baseline.controller import BaselineController

        events = [(0, (1,)), (1, (2,)), (0, (3,)), (0, None), (1, (4,)), (0, (5,))]

        def decide(pilot, observation):
            sides = pilot.memory.sides
            sides["evade"] = sides.get("evade", 0) + observation[0]
            return observation[0]

        trace = []
        with patch.object(BaselineController, "decide", decide):
            experiment.decisions(["Orz", "Chenjesu"], events, trace)
        self.assertEqual(trace, [(1, 1, None), (2, 2, None), (3, 4, None), (4, 6, None), (5, 5, None)])

    def test_fixture_must_match_control_before_reading_observations(self):
        with patch.object(experiment.pickle, "loads") as load:
            with self.assertRaisesRegex(ValueError, "Changed move fixture"):
                experiment.fixed((Path(__file__), "different"))
            load.assert_not_called()


if native.THREATS.name in sys.modules:
    class SelectedThreatTests(unittest.TestCase):
        def test_judge_and_fingerprint_use_the_selected_prediction_functions(self):
            from src.training.ppo import identity

            module = sys.modules[native.THREATS.name]
            for name in native.THREATS.bindings:
                self.assertIs(engine.judge_move.__globals__[name], getattr(module, name))
            self.assertEqual(identity._overrides()[native.THREATS.name], Path(module.__file__))

        def test_randomized_paths_and_contacts_against_unbound_python(self):
            reference = runpy.run_path(str(native.THREATS.reference_path))
            rng = random.Random(131700)
            frames = engine.EVADE_HORIZON_FRAMES
            for i in range(2000):
                path = move(frames)
                path.xs = [rng.uniform(-500., 500.) for _ in path.xs]
                path.ys = [rng.uniform(-500., 500.) for _ in path.ys]
                shot = track(x=rng.uniform(-500., 500.), vx=rng.uniform(-25., 25.),
                             life=rng.uniform(0., frames + 10), turn_period=i % 5, inertial=bool(i % 2))
                shot.y, shot.vy = rng.uniform(-500., 500.), rng.uniform(-25., 25.)
                if i % 3 == 0:
                    shot.speeds = tuple(rng.uniform(0., 25.) for _ in range(frames))
                planet = (rng.uniform(-500., 500.), rng.uniform(-500., 500.)) if i % 4 else None
                expected = reference["threat_path"](shot, path, planet=planet)
                shot.fixed_path = None
                actual = threats.threat_path(shot, path, planet=planet)
                self.assertEqual(actual, expected, i)
                reach = rng.uniform(0., 150.)
                self.assertEqual(threats.first_contact(*actual, path, reach),
                                 reference["first_contact"](*expected, path, reach), i)
