import math
import os
import unittest
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

pygame.init()
pygame.display.set_mode((1, 1))

import src.const as const
from src.Battle import collision_responses, collisions
from src.Battle.battle_aftermath import hide_dead_ship
from src.Objects.Ships.Chenjesu.A1.ChenjesuA1 import ChenjesuA1Shard
from src.Objects.Ships.Chenjesu.A2.ChenjesuA2 import ChenjesuA2
from src.Objects.Ships.catalog import ABILITY_DEFINITIONS, SHIP_DEFINITIONS
from src.Objects.Ships.registry import (
    create_ability,
    create_ship,
    get_ability_class,
    get_ship_class,
)
from src.audio import NullAudioService, RecordingAudioService


class ChenjesuTests(unittest.TestCase):
    def make_ship(self, player=1, audio=None):
        ship = create_ship(
            "Chenjesu",
            player,
            audio_service=audio or NullAudioService(),
        )
        ship.position = [1000.0, 1000.0]
        ship.previous_position = ship.position.copy()
        ship.velocity = [0.0, 0.0]
        ship.rotation = 0.0
        ship.heading = 0
        return ship

    def test_catalog_and_registry_expose_broodhome(self):
        self.assertEqual(SHIP_DEFINITIONS["Chenjesu"].ship_type, "Broodhome")
        self.assertEqual(ABILITY_DEFINITIONS["ChenjesuA1"].fragment_count, 8)
        self.assertEqual(ABILITY_DEFINITIONS["ChenjesuA2"].mass, 4)
        self.assertEqual(ABILITY_DEFINITIONS["ChenjesuA2"].avoid_angle, 33.75)
        self.assertEqual(ABILITY_DEFINITIONS["ChenjesuA2"].collision_wait, 6)
        self.assertEqual(ABILITY_DEFINITIONS["ChenjesuA2"].ship_collision_wait, 3)
        self.assertEqual(ABILITY_DEFINITIONS["ChenjesuA2"].ship_turn_wait, 1)
        self.assertEqual(get_ship_class("Chenjesu").__name__, "Chenjesu")
        self.assertEqual(get_ability_class("ChenjesuA2").__name__, "ChenjesuA2")

    def test_primary_lives_while_held_and_does_not_repeat(self):
        ship = self.make_ship()
        projectile = ship.perform_action1()
        energy_after_launch = ship.current_energy

        for _ in range(ABILITY_DEFINITIONS["ChenjesuA1"].life_time + 1):
            self.assertTrue(projectile.update())

        self.assertFalse(ship.plan_action1().valid)
        self.assertEqual(ship.current_energy, energy_after_launch)

    def test_primary_release_spawns_evenly_distributed_shards_without_end_animation(self):
        ship = self.make_ship()
        projectile = ship.perform_action1()
        start_position = projectile.position.copy()
        ship.perform_action1_release()

        self.assertTrue(projectile.currently_alive)
        self.assertEqual(projectile.drain_spawned_objects(), [])

        projectile.update()
        game_objects = [projectile]
        collisions.handle_collisions(game_objects)
        shards = game_objects

        self.assertFalse(projectile.currently_alive)
        self.assertNotEqual(projectile.position, start_position)
        self.assertEqual(len(shards), 8)
        self.assertTrue(all(isinstance(shard, ChenjesuA1Shard) for shard in shards))
        self.assertTrue(all(not shard.death_animation for shard in shards))
        directions = [
            round(math.degrees(math.atan2(s.velocity[0], -s.velocity[1])) % 360)
            for s in shards
        ]
        self.assertEqual(directions, list(range(0, 360, 45)))

        for _ in range(9):
            self.assertTrue(shards[0].update())
        self.assertFalse(shards[0].update())

    def test_destroyed_primary_does_not_refire_until_weapon_is_released(self):
        ship = self.make_ship()
        projectile = ship.perform_action1()
        projectile.current_hp = 0
        projectile.currently_alive = False
        projectile.on_destroyed()

        self.assertFalse(ship.plan_action1().valid)

        ship.perform_action1_release()
        ship.action1_timer = 0
        self.assertTrue(ship.plan_action1().valid)

    def test_friendly_crystals_ignore_each_other_but_hit_a2(self):
        ship = self.make_ship()
        first = ship.perform_action1()
        first.fragment()
        shard = first.drain_spawned_objects()[0]
        second = type(first)(ship)
        cloud = ChenjesuA2(ship)

        self.assertFalse(shard.should_collide_with_projectile_like(second))
        self.assertFalse(second.should_collide_with_projectile_like(shard))
        self.assertTrue(shard.should_collide_with_projectile_like(cloud))

    def test_a2_obeys_team_count_limit(self):
        ship = self.make_ship()
        ship.current_energy = ship.max_energy
        definition = ABILITY_DEFINITIONS["ChenjesuA2"]
        ship.friendly_objects = [ChenjesuA2(ship) for _ in range(definition.max_count)]

        self.assertFalse(ship.plan_action2().valid)

        ship.friendly_objects[-1].currently_alive = False
        self.assertTrue(ship.plan_action2().valid)

    def test_a2_launch_does_not_recoil_parent(self):
        ship = self.make_ship()
        ship.rotation = 90.0

        plan = ship.plan_action2()
        self.assertEqual(ship.accumulated_impulses, [0.0, 0.0])

        result = ship.commit_action(plan)
        self.assertTrue(result.valid)
        self.assertEqual(ship.accumulated_impulses, [0.0, 0.0])

        ship.update()
        self.assertEqual(ship.velocity, [0.0, 0.0])

    def test_a2_pursues_target_at_speed_and_jitters_when_target_is_unavailable(self):
        ship = self.make_ship()
        target = self.make_ship(player=2)
        target.position = [1400.0, 500.0]
        ship.opponent = target
        cloud = ChenjesuA2(ship)
        cloud.position = [1000.0, 1000.0]
        cloud.rng = SimpleNamespace(uniform=lambda start, end: 31.0)

        initial_velocity = cloud.velocity.copy()
        cloud.update()
        self.assertEqual(cloud.velocity, initial_velocity)
        self.assertEqual(cloud.rotation, 180.0)

        cloud.update()
        self.assertAlmostEqual(math.hypot(*cloud.velocity), cloud.speed)
        self.assertEqual(cloud.rotation % const.TURN_ANGLE, 0.0)
        # The target bears 38.7 degrees, which rounds to the nearest of the 64
        # directions: 7 steps of 5.625.
        self.assertEqual(cloud.rotation, 39.375)

        # Jitter picks a random angle (31 degrees here) and rounds it to
        # the nearest direction.
        target.trackable = False
        cloud.update()
        self.assertAlmostEqual(math.hypot(*cloud.velocity), cloud.jitter)
        self.assertEqual(cloud.rotation, 33.75)

        target.trackable = True
        target.current_hp = 0
        cloud.update()
        self.assertAlmostEqual(math.hypot(*cloud.velocity), cloud.jitter)
        self.assertEqual(cloud.rotation, 33.75)

    def test_a2_leaves_enemy_front_arc_perpendicularly(self):
        ship = self.make_ship()
        target = self.make_ship(player=2)
        target.position = [1000.0, 1000.0]
        target.rotation = 0.0
        ship.opponent = target
        cloud = ChenjesuA2(ship)
        # Thirty degrees is inside the widened forward arc.
        cloud.position = [
            target.position[0] + math.sin(math.radians(30)) * 500,
            target.position[1] - math.cos(math.radians(30)) * 500,
        ]
        cloud.rng = SimpleNamespace(uniform=lambda start, end: 0.0)

        base_velocity = cloud._target_velocity(target)
        move_angle = math.degrees(
            math.atan2(base_velocity[0], -base_velocity[1])
        ) % 360

        self.assertAlmostEqual(math.hypot(*base_velocity), cloud.speed)
        self.assertAlmostEqual(move_angle, 118.125)
        self.assertEqual(move_angle % const.TURN_ANGLE, 0.0)
        target.rotation = 350.0  # 40 degrees off the bow, so close directly.
        self.assertAlmostEqual(cloud._target_move_angle(target), 208.125)

    def test_a2_equal_avoidance_choice_uses_persistent_instance_direction(self):
        ship = self.make_ship()
        target = self.make_ship(player=2)
        target.position = [1000.0, 1000.0]
        target.rotation = 0.0
        cloud = ChenjesuA2(ship)
        cloud.position = [1000.0, 500.0]

        cloud.steering_tie_direction = 1
        self.assertEqual(cloud._target_move_angle(target), 90.0)
        cloud.steering_tie_direction = -1
        self.assertEqual(cloud._target_move_angle(target), 270.0)

    def test_a2_keeps_bounce_velocity_for_six_steering_frames(self):
        ship = self.make_ship()
        target = self.make_ship(player=2)
        target.position = [1000.0, 0.0]
        ship.opponent = target
        cloud = ChenjesuA2(ship)
        cloud.position = [1000.0, 1000.0]
        cloud.launch_frames_remaining = 0
        cloud.velocity = [7.0, 0.0]
        cloud.collision_wait_timer = cloud.collision_wait

        for expected_timer in range(5, -1, -1):
            cloud.update()
            self.assertEqual(cloud.velocity, [7.0, 0.0])
            self.assertEqual(cloud.collision_wait_timer, expected_timer)

        cloud.update()
        self.assertNotEqual(cloud.velocity, [7.0, 0.0])

    def test_a2_drains_enemy_energy_and_bounces_without_ship_damage(self):
        ship = self.make_ship()
        target = self.make_ship(player=2)
        target.current_energy = 15
        cloud = ChenjesuA2(ship)
        cloud.position = [100.0, 100.0]
        cloud.previous_position = cloud.position.copy()
        cloud.velocity = [10.0, 0.0]
        target.position = [110.0, 100.0]
        target.previous_position = target.position.copy()
        target.velocity = [0.0, 0.0]
        starting_hp = target.current_hp

        cloud.handle_ship_contact(target)

        self.assertEqual(target.current_energy, 5)
        self.assertEqual(target.current_hp, starting_hp)
        self.assertLess(cloud.velocity[0], 10.0)
        self.assertGreater(target.velocity[0], 0.0)
        self.assertEqual(cloud.collision_wait_timer, 6)
        self.assertEqual(target.thrust_timer, const.cooldown_frames(3))
        self.assertEqual(target.turn_timer, const.cooldown_frames(1))

    def test_a2_contact_preserves_longer_control_delays(self):
        cloud = ChenjesuA2(self.make_ship())
        target = self.make_ship(player=2)
        target.thrust_timer, target.turn_timer = 8, 5
        cloud._delay_ship_controls(target)
        self.assertEqual((target.thrust_timer, target.turn_timer), (8, 5))

    def test_a2_takes_projectile_damage_and_kills_projectile(self):
        ship = self.make_ship()
        cloud = ChenjesuA2(ship)
        projectile = ship.perform_action1()
        projectile.current_damage = 2

        self.assertTrue(cloud.handle_projectile_contact(projectile))
        self.assertEqual(cloud.current_hp, 1)
        self.assertFalse(projectile.currently_alive)

    def test_real_a2_destroys_each_fragile_special_object_without_damage(self):
        ship = self.make_ship()
        for ship_name, ability_name in (
            ("KzerZa", "KzerZaA2"),
            ("Vux", "VuxA2"),
            ("Syreen", "SyreenCrew"),
        ):
            with self.subTest(target=ability_name):
                enemy = create_ship(ship_name, 2)
                enemy.initialize_in_battle([900, 900], 0)
                ship.opponent = enemy
                enemy.opponent = ship
                cloud = create_ability("ChenjesuA2", ship)
                target = create_ability(ability_name, enemy)
                cloud.position = [700.0, 500.0]
                target.position = cloud.position.copy()
                cloud.previous_position = cloud.position.copy()
                target.previous_position = target.position.copy()
                game_objects = [cloud, target]

                with mock.patch.object(
                    collision_responses.BattleEffect, "play_boom"
                ):
                    collisions.handle_collisions(game_objects)

                self.assertTrue(cloud.currently_alive)
                self.assertEqual(cloud.current_hp, 3)
                self.assertFalse(target.currently_alive)
                self.assertNotIn(target, game_objects)

    def test_real_a2_bounces_from_same_type_regardless_of_team(self):
        for other_player in (1, 2):
            with self.subTest(other_player=other_player):
                first_parent = self.make_ship(player=1)
                second_parent = self.make_ship(player=other_player)
                first = ChenjesuA2(first_parent)
                second = ChenjesuA2(second_parent)
                first.position = [700.0, 500.0]
                second.position = [710.0, 500.0]
                first.previous_position = first.position.copy()
                second.previous_position = second.position.copy()
                first.velocity = [1.0, 0.0]
                second.velocity = [-1.0, 0.0]

                collisions.handle_collisions([first, second])

                self.assertTrue(first.currently_alive)
                self.assertTrue(second.currently_alive)
                self.assertLess(first.velocity[0], 0.0)
                self.assertGreater(second.velocity[0], 0.0)
                self.assertEqual(first.collision_wait_timer, 6)
                self.assertEqual(second.collision_wait_timer, 6)

    def test_a2_ignores_only_the_two_specified_area_effects(self):
        cloud = ChenjesuA2(self.make_ship())
        sources = {
            name: SimpleNamespace(
                name=name,
                special_object_collision_capabilities=(
                    cloud.special_object_collision_capabilities
                ),
            )
            for name in ("SyreenA2", "SlylandroA2", "OtherArea")
        }

        self.assertFalse(
            collision_responses.special_object_is_area_target(
                sources["SyreenA2"], cloud
            )
        )
        self.assertFalse(
            collision_responses.special_object_is_area_target(
                sources["SlylandroA2"], cloud
            )
        )
        self.assertTrue(
            collision_responses.special_object_is_area_target(
                sources["OtherArea"], cloud
            )
        )

    def test_parent_cleanup_removes_a2_silently_after_death_sequence(self):
        audio = RecordingAudioService()
        ship = self.make_ship(audio=audio)
        cloud = ChenjesuA2(ship)
        audio.operations.clear()
        ship.current_hp = 0

        self.assertTrue(cloud.update())
        self.assertTrue(cloud.currently_alive)

        game_objects = [ship, cloud]
        hide_dead_ship(ship, game_objects)

        self.assertFalse(cloud.currently_alive)
        self.assertNotIn(cloud, game_objects)
        self.assertEqual(audio.operations, [])


if __name__ == "__main__":
    unittest.main()
