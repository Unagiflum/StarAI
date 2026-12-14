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

    def test_last_battery_absorbs_a_blast_and_earthling_saves_its_charge(self):
        for name in ("Utwig", "Earthling"):
            sim = _simulation(name, "KzerZa")
            self.ship, self.enemy, self.world = sim.player1, sim.player2, sim.world
            self.world.objects[:] = [self.ship, self.enemy]
            for i, ship in enumerate((self.ship, self.enemy)):
                ship.position = [3000.0, 3000.0 + 2000 * i]
                ship.previous_position = ship.position.copy()
                ship.planet = None
                ship.velocity = [0.0, 0.0]
                ship.perception_delay_frames = 0
            self.ship.current_energy = 1 if name == "Utwig" else self.ship.max_energy
            pilot = BaselineController(name)
            shot = self.add("KzerZaA1")
            shot.velocity = [0.0, -80.0]
            shot.rotation = 0
            shot.position = [3000.0, 3280.0]
            shot.previous_position = shot.position.copy()
            sim._update_tracking_lists()
            for frame in range(5):
                values = encode_observation(self.ship, self.enemy, game_objects=self.world)
                action = action_for_index(pilot.decide(values))
                if frame < 4:
                    self.assertEqual(action.a2, name == "Utwig")
                sim.step(actions={1: action})
            if name == "Utwig":
                self.assertEqual(self.ship.current_hp, self.ship.max_hp)
                self.assertEqual(self.ship.current_energy, 6)
            else:
                self.assertEqual(self.ship.current_hp, self.ship.max_hp - 6)
                self.assertEqual(self.ship.current_energy, self.ship.max_energy)

    def test_earthling_fires_for_useful_partial_damage_and_mixed_targets(self):
        self.fight("Earthling", "Mycon")
        self.add("MyconA1")
        self.assertTrue(self.shields())
        self.fight("Earthling", "KzerZa")
        self.add("KzerZaA1")
        self.assertFalse(self.shields())
        self.add("KzerZaA2").mode = "returning"
        self.assertTrue(self.shields())

    def test_earthling_cannot_target_boarded_or_immune_objects(self):
        for enemy, ability in (("Orz", "OrzA3"), ("Melnorme", "MelnormeA2")):
            self.fight("Earthling", enemy)
            obj = self.add(ability)
            if enemy == "Orz":
                obj.mode = obj.BOARDED
                obj.can_collide = False
            self.ship.enemy_objects = [obj]
            self.ship.friendly_objects = self.ship.asteroids = []
            self.assertFalse(self.shields())
            self.assertFalse(self.ship.plan_action2().valid)

    def test_arilou_ignores_boarded_marines_and_harmless_returning_fighters(self):
        for enemy, ability, mode in (("Orz", "OrzA3", "boarded"), ("KzerZa", "KzerZaA2", "returning")):
            self.fight("Arilou", enemy)
            self.add(ability).mode = mode
            self.assertFalse(self.shields())
        self.fight("Arilou", "Orz")
        self.add("OrzA3").mode = "outbound"
        self.assertTrue(self.shields())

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

    def test_shields_require_an_imminent_fighter_shot_on_attack_or_return(self):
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
                fighter.position = [2900.0, 3000.0]
                self.assertTrue(self.shields())
                fighter.position = [3170.0, 3000.0]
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
