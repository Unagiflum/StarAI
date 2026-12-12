"""Marines and fighters heading home, as observations show them to pilots."""

import math
import unittest

import src.const as const
from src.Objects.Ships.registry import get_ability_class
from src.training.baseline.observation_view import ObservationView
from src.training.baseline.threats import threat_tracks
from src.training.contracts import HEADING_HOME_INDEX, OBSERVATION_FIELD_NAMES
from src.training.observation import encode_observation
from tests.test_baseline_strategy import _simulation


class UnitsHeadingHomeTests(unittest.TestCase):
    def fight(self, me, them):
        sim = _simulation(me, them)
        self.ship, self.enemy = sim.player1, sim.player2
        self.ship.position = [3000.0, 3000.0]
        self.enemy.position = [5000.0, 3000.0]
        self.world = sim.world
        self.world.objects[:] = [self.ship, self.enemy]
        self.ship.perception_delay_frames = 0

    def add(self, owner, name, mode, position=(2800.0, 3000.0), velocity=(8.0, 0.0)):
        obj = get_ability_class(name)(owner)
        obj.position = list(position)
        obj.previous_position = list(position)
        obj.velocity = list(velocity)
        obj.mode = mode
        self.world.add(obj)
        return obj

    def view(self):
        return ObservationView(encode_observation(self.ship, self.enemy, game_objects=self.world))

    def test_the_inputs_follow_the_enemy_unit_attack_delays(self):
        for group, count in (("enemy_non_a1", 8), ("friendly_non_a1", 5)):
            start = HEADING_HOME_INDEX[group]
            self.assertEqual(
                OBSERVATION_FIELD_NAMES[start:start + count],
                tuple(f"context.{group}_{i}_heading_home" for i in range(count)),
            )
        self.assertEqual(HEADING_HOME_INDEX["friendly_non_a1"] + 5, len(OBSERVATION_FIELD_NAMES))

    def test_own_and_enemy_units_heading_home_are_marked(self):
        cases = (
            ("Orz", "OrzA3", "returning", True),
            ("Orz", "OrzA3", "outbound", False),
            ("KzerZa", "KzerZaA2", "returning", True),
            ("KzerZa", "KzerZaA2", "attacking", False),
        )
        for ship, ability, mode, home in cases:
            with self.subTest(side="enemy", ability=ability, mode=mode):
                self.fight("Spathi", ship)
                self.add(self.enemy, ability, mode)
                (unit,) = self.view().objects("enemy_non_a1")
                self.assertEqual(unit.heading_home, home)
            with self.subTest(side="own", ability=ability, mode=mode):
                self.fight(ship, "Spathi")
                self.add(self.ship, ability, mode, position=(4000.0, 3000.0), velocity=(-8.0, 0.0))
                (unit,) = self.view().objects("friendly_non_a1")
                self.assertEqual(unit.heading_home, home)

    def test_a_fighter_whose_ship_is_dead_is_not_heading_home(self):
        self.fight("Spathi", "KzerZa")
        fighter = self.add(self.enemy, "KzerZaA2", "returning")
        self.enemy.currently_alive = False
        self.enemy.current_hp = 0
        view = ObservationView(encode_observation(self.ship, None, game_objects=self.world))
        self.assertFalse(any(unit.heading_home for unit in view.objects("enemy_non_a1")))
        self.assertFalse(fighter.can_recover_with_parent())

    def test_dodging_ignores_units_heading_home(self):
        for ship, ability, active in (("Orz", "OrzA3", "outbound"), ("KzerZa", "KzerZaA2", "attacking")):
            with self.subTest(ability=ability):
                self.fight("Spathi", ship)
                self.add(self.enemy, ability, active)
                self.add(self.enemy, ability, "returning", position=(2700.0, 3000.0))
                units = self.view().objects("enemy_non_a1")
                self.assertEqual(len(units), 2)
                tracks = threat_tracks(units, (0.0, 0.0), enemy_name=ship, enemy_form="")
                self.assertEqual([track.source.heading_home for track in tracks], [False])

    def test_a_launching_fighter_attacks_once_its_launch_ends(self):
        self.fight("Spathi", "KzerZa")
        fighter = self.add(self.enemy, "KzerZaA2", "launching")
        fighter.launch_timer = 4
        fighter.weapon_timer = 10
        fighter.position = fighter._destination(self.ship)
        self.assertEqual(fighter.frames_until_laser(self.ship), 14)
        (unit,) = self.view().objects("enemy_non_a1")
        self.assertAlmostEqual(unit.unit_attack_seconds, 14 / const.FPS)
        fighter.mode = fighter.RETURNING
        self.assertEqual(fighter.frames_until_laser(self.ship), math.inf)
        (unit,) = self.view().objects("enemy_non_a1")
        self.assertEqual(unit.unit_attack_seconds, math.inf)

    def test_an_observation_without_the_unit_inputs_says_nothing_of_them(self):
        self.fight("Spathi", "Orz")
        self.add(self.enemy, "OrzA3", "returning")
        values = encode_observation(self.ship, self.enemy, game_objects=self.world)
        (unit,) = ObservationView(values[:633]).objects("enemy_non_a1")
        self.assertTrue(math.isnan(unit.unit_attack_seconds))
        self.assertFalse(unit.heading_home)


if __name__ == "__main__":
    unittest.main()
