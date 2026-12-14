"""Unobstructed gun rays, collision endpoints and visual trimming."""

import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import src.const as const
from src.Battle.collision_geometry import laser_hit_info
from src.toroidal import wrapped_delta
from src.training.baseline.ship_specs import weapon_spec
from tests.test_baseline_strategy import _duel


class BeamReachTests(unittest.TestCase):
    def test_wrapped_rays_and_drawn_tips(self):
        for name, reach in (("Arilou", 436), ("Vux", 648), ("Mmrnmrhm", 580), ("Chmmr", 674)):
            ship = _duel(name, "Supox").player1
            ship.position = ship.previous_position = [2000, 20]
            for rotation in (0, 45):
                with self.subTest(name=name, rotation=rotation):
                    ship.rotation = rotation
                    ship.heading = ship.previous_heading = round(rotation / const.TURN_ANGLE)
                    angle = math.radians(rotation + (90 if name == "Arilou" else 0))
                    ship.opponent.position = ship.opponent.previous_position = [
                        2000 + math.sin(angle) * 700, (20 - math.cos(angle) * 700) % const.ARENA_SIZE
                    ]
                    beams = ship.plan_action1().spawned_objects
                    self.assertEqual(len(beams), 2 if name == "Mmrnmrhm" else 1)
                    for index, beam in enumerate(beams):
                        self.assertEqual(beam.start_position, beam.configured_gun_position(index))
                        dx, dy = wrapped_delta(ship.position, beam.end_position)
                        self.assertAlmostEqual(math.hypot(dx, dy), reach)
                        self.assertGreater(dx * math.sin(angle) - dy * math.cos(angle), reach - 0.01)
                        self.assertEqual(weapon_spec(name, 1).range, reach)
                        # Tiny circle either side of the tip along the actual ray.
                        vx, vy = wrapped_delta(beam.start_position, beam.end_position)
                        length = math.hypot(vx, vy)
                        for margin in (-4, 4):
                            target = SimpleNamespace(size=(2, 2), position=[
                                (2000 + dx + margin * vx / length) % const.ARENA_SIZE,
                                (20 + dy + margin * vy / length) % const.ARENA_SIZE,
                            ])
                            self.assertEqual(laser_hit_info(beam, target) is not None, margin < 0)
                        with patch.object(beam, "draw_aa_laser") as draw:
                            beam.draw(None, 0.5, [-1200, 780], 1.0)
                        tip = draw.call_args.args[3]
                        self.assertAlmostEqual(tip[0] - const.SCREEN_LEFT, 400 + dx / 2, delta=1)
                        self.assertAlmostEqual(tip[1], 400 + dy / 2, delta=1)
                    if len(beams) == 2:
                        self.assertEqual(beams[0].end_position, beams[1].end_position)
        self.assertEqual(weapon_spec("Earthling", 2).range, 400)

    def test_planet_stops_laser_before_target(self):
        sim = _duel("Vux", "Supox")
        ship, target = sim.player1, sim.player2
        ship.position = [4000, 4300]
        target.position = [4000, 3700]
        beam, = ship.plan_action1().spawned_objects
        sim.world.add(beam)
        hp = target.current_hp
        sim.step(actions={})
        self.assertEqual(target.current_hp, hp)
        self.assertTrue(beam.intercepted)
        self.assertGreater(beam.end_position[1], 4000)
