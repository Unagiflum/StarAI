"""Coded shield decisions from the same observations used in battle."""

import unittest

from src.Objects.Ships.registry import get_ability_class
from src.training.baseline import BaselineController
from src.training.contracts import action_for_index
from src.training.observation import encode_observation
from tests.test_baseline_strategy import _simulation


class CodedShieldTests(unittest.TestCase):
    def fight(self, defender, opponent, variant=None):
        sim = _simulation(defender, opponent)
        self.ship, self.enemy = sim.player1, sim.player2
        self.ship.position = [3000.0, 3000.0]
        self.enemy.position = [5000.0, 3000.0]
        self.world = sim.world
        self.world.objects[:] = [self.ship, self.enemy]
        self.ship.perception_delay_frames = 0
        self.pilot = BaselineController(defender, variant)

    def add(self, name):
        obj = get_ability_class(name)(self.enemy)
        obj.position = self.ship.position.copy()
        obj.previous_position = obj.position.copy()
        self.world.add(obj)
        return obj

    def shields(self):
        values = encode_observation(self.ship, self.enemy, game_objects=self.world)
        return action_for_index(self.pilot.decide(values)).a2

    def test_ineffective_secondaries_and_simultaneous_primary(self):
        for defender in ("Utwig", "Yehat"):
            for opponent in ("Chenjesu", "Melnorme", "Vux", "Syreen", "Slylandro",
                             "Arilou", "Chmmr", "Umgah", "Utwig", "Yehat"):
                with self.subTest(defender=defender, opponent=opponent):
                    self.fight(defender, opponent)
                    self.add(opponent + "A2")
                    self.assertFalse(self.shields())
            for variant in (None, "earlier"):
                with self.subTest(defender=defender, variant=variant):
                    self.fight(defender, "Chenjesu", variant)
                    self.add("ChenjesuA2")
                    self.assertFalse(self.shields())
                    self.add("ChenjesuA1")
                    self.assertTrue(self.shields())

    def test_marine_must_still_be_able_to_board(self):
        for defender in ("Utwig", "Yehat"):
            with self.subTest(defender=defender):
                self.fight(defender, "Orz")
                marine = self.add("OrzA3")
                for mode in (marine.BOARDED, marine.RETURNING):
                    marine.mode = mode
                    self.assertFalse(self.shields())
                # An already boarded marine must not hide a second arrival.
                marine.mode = marine.BOARDED
                outbound = self.add("OrzA3")
                outbound.mode = outbound.OUTBOUND
                self.ship.perception_delay_frames = 5
                self.assertFalse(self.shields())
                self.world.frame_id += 5
                self.assertTrue(self.shields())

    def test_shieldable_crew_loss_even_alongside_bypassing_damage(self):
        for defender in ("Utwig", "Yehat"):
            for opponent in ("Syreen", "Orz"):
                with self.subTest(defender=defender, opponent=opponent):
                    self.fight(defender, opponent)
                    self.assertFalse(self.shields())
                    self.ship.take_damage(1, shieldable=False)
                    self.assertFalse(self.shields())
                    self.ship.take_damage(1)
                    self.ship.take_damage(1, shieldable=False)
                    self.assertTrue(self.shields())
                    self.assertFalse(self.shields())

    def test_fighter_must_be_close_to_firing_on_its_attack_run(self):
        for defender in ("Utwig", "Yehat"):
            with self.subTest(defender=defender):
                self.fight(defender, "KzerZa")
                fighter = self.add("KzerZaA2")
                fighter.mode = fighter.ATTACKING
                fighter.position = fighter._destination(self.ship)
                fighter.weapon_timer = 30
                self.assertFalse(self.shields())
                fighter.weapon_timer = 0
                self.assertTrue(self.shields())
                fighter.mode = fighter.RETURNING
                self.assertFalse(self.shields())
                fighter.mode = fighter.ATTACKING
                fighter.position = self.enemy.position.copy()
                self.assertFalse(self.shields())

    def test_satellite_must_be_in_laser_range_and_ready_to_fire(self):
        for defender in ("Utwig", "Yehat"):
            with self.subTest(defender=defender):
                self.fight(defender, "Chmmr")
                satellite = self.add("ChmmrSatellite")
                satellite.laser_timer = 30
                self.assertFalse(self.shields())
                satellite.laser_timer = 0
                satellite.position[0] += satellite.laser_range - 1
                self.assertTrue(self.shields())
                satellite.position[0] += 2
                self.assertFalse(self.shields())
