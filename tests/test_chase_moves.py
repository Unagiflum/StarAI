"""Intercept courses (``Band.intercept``) and dodging the opponent's
unseen shots while closing in (``ShipBehaviour.dodge_unseen``)."""

from dataclasses import replace
import math
import unittest

import src.const as const
from src.training.baseline import deployment_screen as screen
from src.training.baseline.engine import _intercept_frames
from tests.test_baseline_strategy import _rule_context, _seen


def _moving(bearing, distance, velocity_forward, velocity_right):
    return replace(_seen(bearing, distance), velocity_forward=velocity_forward, velocity_right=velocity_right)


class InterceptTests(unittest.TestCase):
    def test_intercept_time_solves_the_meeting(self):
        # Still target 100 away at speed 10: 10 frames.
        self.assertAlmostEqual(_intercept_frames(100.0, 0.0, 0.0, 0.0, 10.0), 10.0)
        # Head-on at 5: closing at 15.
        self.assertAlmostEqual(_intercept_frames(150.0, 0.0, -5.0, 0.0, 10.0), 10.0)
        # Fleeing as fast: never.
        self.assertIsNone(_intercept_frames(100.0, 0.0, 10.0, 0.0, 10.0))

    def test_a_still_target_is_met_on_its_bearing(self):
        context = _rule_context("Spathi", enemy=_seen(30.0, 2000.0))
        self.assertAlmostEqual(context.intercept_heading(), 30.0, places=6)

    def test_a_crossing_target_is_led(self):
        context = _rule_context("Spathi", enemy=_moving(0.0, 2000.0, 0.0, 20.0))
        heading = context.intercept_heading()
        self.assertGreater(heading, 5.0)
        self.assertLess(heading, 90.0)

    def test_a_target_fleeing_as_fast_is_met_through_the_wrap(self):
        top = _rule_context("Spathi").spec.max_thrust
        context = _rule_context("Spathi", enemy=_moving(0.0, 2000.0, top, 0.0))
        # Directly ahead it never closes; its image behind, across the wrap,
        # comes head on.
        self.assertAlmostEqual(abs(context.intercept_heading()), 180.0, places=6)


class UnseenShotTests(unittest.TestCase):
    def context(self, *, nose=180.0, distance=500.0, closing=10.0):
        context = _rule_context("Spathi", enemy=_seen(0.0, distance, closing=closing), enemy_name="Yehat")
        context.view.enemy_block.heading = nose
        context.view.perception_delay = const.PERCEPTION_DELAY_FRAMES
        return context

    def test_shots_along_a_nose_pointed_at_me_come_at_me(self):
        shots = self.context().unseen_shots()
        delay = const.PERCEPTION_DELAY_FRAMES
        self.assertEqual(len(shots), 2 if delay else 1)
        for shot in shots:
            self.assertGreater(shot.closing_speed, 0.0)
            _, miss = shot.closest_approach()
            self.assertLess(miss, 1.0)
            self.assertLess(shot.crew_effect, 0.0)
            self.assertTrue(math.isinf(shot.hit_points))
        # The older one is further along the line.
        if delay:
            self.assertLess(shots[1].distance, shots[0].distance)

    def test_shots_along_a_nose_turned_away_pass_wide(self):
        for shot in self.context(nose=90.0).unseen_shots():
            _, miss = shot.closest_approach()
            self.assertGreater(miss, 200.0)

    def test_only_while_closing_within_its_reach(self):
        self.assertEqual(self.context(closing=-5.0).unseen_shots(), [])
        self.assertEqual(self.context(distance=5000.0).unseen_shots(), [])

    def test_rule_1_dodges_them_only_when_asked(self):
        # At 600 the fresh 5.625-degree tap leaves too little time to
        # dodge. Give the ship enough runway to actually clear the shot.
        plain = self.context(distance=700.0)
        self.assertFalse(plain.evade_threats())
        dodging = self.context(distance=700.0)
        dodging.behaviour = replace(dodging.behaviour, dodge_unseen=True)
        self.assertTrue(dodging.evade_threats())
        too_late = self.context(distance=600.0)
        too_late.behaviour = dodging.behaviour
        self.assertFalse(too_late.evade_threats())


class ScreenCandidateTests(unittest.TestCase):
    def test_every_band_is_offered_an_intercept_and_every_ship_unseen_dodging(self):
        group = screen.candidates("Spathi", "Mycon")
        self.assertTrue(group["intercept"][0].band.intercept)
        self.assertEqual(group["intercept"][1], {"band": replace(group["intercept"][0].band)})
        self.assertTrue(group["dodge_unseen"][0].dodge_unseen)


if __name__ == "__main__":
    unittest.main()
