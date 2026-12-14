"""Marines and fighters heading home, as observations show them to pilots."""

import math
import unittest

import src.const as const
from src.Objects.Ships.registry import get_ability_class
from src.training.baseline.observation_view import ObservationView
from src.training.baseline.threats import threat_tracks
from src.training.contracts import HEADING_HOME_INDEX, OBSERVATION_FIELD_NAMES, READINESS_INDEX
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
        self.assertEqual(HEADING_HOME_INDEX["friendly_non_a1"] + 5, READINESS_INDEX)

    def test_counts_and_attack_outside_the_slots_respect_perception(self):
        self.fight("Orz", "KzerZa")
        self.ship.perception_delay_frames = 3
        for _ in range(8):
            self.add(self.enemy, "KzerZaA2", "returning")
        for _ in range(6):
            self.add(self.ship, "OrzA3", "returning")
        self.world.frame_id += 3
        fighter = self.add(self.enemy, "KzerZaA2", "attacking", position=(3500.0, 3000.0))
        fighter.weapon_timer = 3

        def fields():
            values = encode_observation(self.ship, self.enemy, game_objects=self.world)
            return dict(zip(OBSERVATION_FIELD_NAMES, values))

        hidden = fields()
        self.assertEqual(hidden["context.self_returning_units"], 6 / 8)
        self.assertEqual(hidden["context.enemy_returning_units"], 1)
        self.assertEqual(hidden["context.enemy_active_units"], 0)
        self.assertEqual(hidden["context.omitted_attack_delay"], 0)
        self.world.frame_id += 3
        seen = fields()
        self.assertEqual(seen["context.enemy_active_units"], 1 / 8)
        self.assertAlmostEqual(seen["context.omitted_attack_delay"],
                               (1 + fighter.frames_until_laser(self.ship)) / const.FPS)
        self.assertGreater(seen["context.omitted_attack_delay"], 0)
        fighter.mode = fighter.RETURNING
        fighter.position = [2500.0, 3000.0]
        self.assertAlmostEqual(fields()["context.omitted_attack_delay"], 12 / const.FPS)
        fighter.position = [3500.0, 3000.0]
        self.assertEqual(fields()["context.omitted_attack_delay"], 0)

    def test_omitted_shot_uses_remaining_speed_curve_and_last_live_sweep(self):
        for name, velocity, age, travel, ticks in (
            ("Earthling", -40, 1, 44 + 48 + 52, 3),
            ("ZoqFotPik", -96, 3, 88 * 3 + 80 * 3, 6),
        ):
            with self.subTest(name=name):
                self.fight("Spathi", name)
                ability = name + "A1"
                for _ in range(8):
                    self.add(self.enemy, ability, "active", position=(3100, 3000))
                shot = self.add(self.enemy, ability, "active", velocity=(velocity, 0))
                shot.expiration_timer -= age
                reach = (max(self.ship.size) + max(shot.size)) / 2
                shot.position = [3000 + travel + reach, 3000]
                index = OBSERVATION_FIELD_NAMES.index("context.omitted_attack_delay")
                self.assertAlmostEqual(self.view().values[index], (ticks + 1) / const.FPS)
                shot.expiration_timer = 1
                shot.position = [3000 + reach + 30, 3000]
                self.assertEqual(self.view().values[index], 0)

    def test_held_charge_is_only_visible_after_delay_and_until_release(self):
        self.fight("Utwig", "Melnorme")
        self.ship.perception_delay_frames = 2
        shot = self.add(self.enemy, "MelnormeA1", "charging")
        index = OBSERVATION_FIELD_NAMES.index("context.enemy_held_charge")
        self.assertEqual(self.view().values[index], 0)
        self.world.frame_id += 2
        start = self.view().values[index]
        self.assertGreater(start, 0)
        shot.level_timer = shot.gun_level_timer - 1
        self.assertGreater(self.view().values[index], start)
        shot.release()
        self.assertEqual(self.view().values[index], 0)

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

    def test_dodging_counts_confusion_and_excludes_boarded_marines(self):
        for ship, ability, mode, danger in (
            ("Melnorme", "MelnormeA2", "active", True), ("Orz", "OrzA3", "boarded", False)
        ):
            self.fight("Spathi", ship)
            self.add(self.enemy, ability, mode)
            objects = self.view().objects("enemy_non_a1")
            tracks = threat_tracks(objects, (0.0, 0.0), enemy_name=ship, enemy_form="")
            self.assertEqual(bool(tracks), danger)

    def test_dodging_ignores_harmless_units_heading_home(self):
        for ship, ability, active in (("Orz", "OrzA3", "outbound"), ("KzerZa", "KzerZaA2", "attacking")):
            with self.subTest(ability=ability):
                self.fight("Spathi", ship)
                self.add(self.enemy, ability, active)
                self.add(self.enemy, ability, "returning", position=(3300.0, 3000.0))
                units = self.view().objects("enemy_non_a1")
                self.assertEqual(len(units), 2)
                tracks = threat_tracks(units, (0.0, 0.0), enemy_name=ship, enemy_form="")
                self.assertEqual([track.source.heading_home for track in tracks], [False])

    def test_dodging_tracks_a_return_shot_without_predicting_pursuit(self):
        self.fight("Spathi", "KzerZa")
        fighter = self.add(self.enemy, "KzerZaA2", "returning", position=(2700.0, 3000.0))
        fighter.weapon_timer = 7
        units = self.view().objects("enemy_non_a1")
        (track,) = threat_tracks(units, (0.0, 0.0), enemy_name="KzerZa", enemy_form="")
        self.assertTrue(track.source.heading_home)
        self.assertAlmostEqual(track.source.unit_attack_seconds, 7 / const.FPS)
        self.assertEqual(track.turn_period, 0)

    def test_return_shot_requires_a_ready_tick_before_expiry_or_recovery(self):
        self.fight("Spathi", "KzerZa")
        fighter = self.add(self.enemy, "KzerZaA2", "returning", position=(2700.0, 3000.0))
        fighter.weapon_timer = 0
        self.assertEqual(fighter.frames_until_laser(self.ship), 4)
        fighter.expiration_timer = 3
        self.assertEqual(fighter.frames_until_laser(self.ship), math.inf)
        fighter.expiration_timer = 124
        self.enemy.position = [2800.0, 3000.0]
        self.assertEqual(fighter.frames_until_laser(self.ship), math.inf)
        self.enemy.position = [3050.0, 3000.0]
        fighter.weapon_timer = 12
        self.assertEqual(fighter.frames_until_laser(self.ship), math.inf)
        fighter.weapon_timer = 0
        self.enemy.position = [2700.0, 5000.0]
        self.assertEqual(fighter.frames_until_laser(self.ship), math.inf)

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
        fighter.position = [3100.0, 3000.0]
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
