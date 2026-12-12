import os
import random
import unittest
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

pygame.init()
pygame.display.set_mode((1, 1))

import src.const as const
from src.audio import RecordingAudioService
from src.Battle import collision_responses, collisions
from src.Battle.battle import BattleSimulation
from src.Battle.battle_aftermath import hide_dead_ship
from src.Objects.Ships.ability import Ability
from src.Objects.Ships.catalog import ABILITY_DEFINITIONS, SHIP_DEFINITIONS
from src.Objects.Ships.registry import create_ability, create_ship
from src.resources import AssetManager
from src.training.contracts import OBSERVATION_FIELD_NAMES
from src.training.event_ledger import BattleEventLedger
from src.training.observation import encode_observation


class MelnormeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sound_enabled = Ability.sound_enabled
        Ability.sound_enabled = False
        cls.resources = AssetManager()

    @classmethod
    def tearDownClass(cls):
        Ability.sound_enabled = cls.sound_enabled

    def make_ship(self, player=1):
        ship = create_ship("Melnorme", player, resources=self.resources)
        ship.initialize_in_battle([500, 500], 0)
        return ship

    def test_catalog_and_a2_launch_geometry(self):
        ship = SHIP_DEFINITIONS["Melnorme"]
        a1 = ABILITY_DEFINITIONS["MelnormeA1"]
        a2 = ABILITY_DEFINITIONS["MelnormeA2"]

        self.assertEqual((ship.cost, ship.max_hp, ship.max_energy), (18, 20, 42))
        self.assertEqual(
            (a1.gun_levels, a1.gun_level_mult, a1.gun_level_timer),
            (4, 2, 72),
        )
        self.assertEqual(a2.gun_locations, a1.gun_locations)
        self.assertEqual(a2.gun_directions, a1.gun_directions)

    def test_a1_charges_while_mounted_then_releases(self):
        ship = self.make_ship()
        projectile = ship.perform_action1()

        self.assertIs(projectile, ship.held_a1)
        self.assertTrue(projectile.held)
        self.assertEqual(ship.current_energy, 37)
        start_offset = [
            projectile.position[0] - ship.position[0],
            projectile.position[1] - ship.position[1],
        ]

        for _ in range(72 * 3):
            self.assertTrue(projectile.update())

        self.assertEqual(projectile.level, 3)
        self.assertEqual(projectile.current_damage, 16)
        self.assertEqual(projectile.current_hp, 16)
        self.assertEqual(
            [
                projectile.position[0] - ship.position[0],
                projectile.position[1] - ship.position[1],
            ],
            start_offset,
        )

        ship.perform_action1_release()
        self.assertFalse(projectile.held)
        self.assertIsNone(ship.held_a1)
        self.assertEqual(projectile.velocity, [0.0, -180.0])

    def test_held_a1_repairs_nonlethal_damage_and_rebuilds_after_destruction(self):
        ship = self.make_ship()
        projectile = ship.perform_action1()
        projectile.set_hp(1)
        self.assertEqual(projectile.current_hp, 1)

        projectile.update()
        self.assertEqual(projectile.current_hp, 2)

        ship.current_energy = 5
        projectile.set_hp(0)
        effects = []
        collision_responses.destroy_projectile(
            projectile, effects, [0, 1], projectile.current_damage
        )
        self.assertTrue(projectile.is_alive())
        self.assertTrue(projectile.held)
        self.assertEqual(projectile.level, 0)
        self.assertEqual(ship.current_energy, 0)

        projectile.set_hp(0)
        collision_responses.destroy_projectile(
            projectile, effects, [0, 1], projectile.current_damage
        )
        self.assertFalse(projectile.is_alive())
        self.assertIsNone(ship.held_a1)

    def test_held_a1_exchanges_projectile_damage_then_repairs(self):
        projectile = self.make_ship().perform_action1()
        enemy_projectile = SimpleNamespace(
            current_damage=1,
            current_hp=3,
        )

        self.assertTrue(projectile.handle_projectile_contact(enemy_projectile))
        self.assertEqual(projectile.current_hp, 1)
        self.assertEqual(enemy_projectile.current_hp, 1)

        projectile.update()
        self.assertEqual(projectile.current_hp, 2)

    def test_held_a1_charge_pauses_battery_timer(self):
        ship = self.make_ship()
        projectile = ship.perform_action1()
        ship.current_energy = 0
        ship.energy_timer = 0

        for _ in range(20):
            ship.update_timers()
        self.assertEqual((ship.current_energy, ship.energy_timer), (0, 0))

        projectile.release()
        for _ in range(5):
            ship.update_timers()
        self.assertEqual(ship.current_energy, 1)

    def test_a1_button_without_a_charge_does_not_pause_battery_timer(self):
        ship = self.make_ship()
        ship.current_energy = 0
        ship.energy_timer = 0
        ship.action1_active = True

        for _ in range(5):
            ship.update_timers()

        self.assertEqual(ship.current_energy, 1)

    def test_a2_animation_holds_final_frame(self):
        ship = self.make_ship()
        pulse = ship.perform_action2()

        self.assertEqual(pulse.current_frame, 0)
        for _ in range(14):
            self.assertTrue(pulse.update())
        self.assertEqual(pulse.current_frame, 7)
        for _ in range(5):
            self.assertTrue(pulse.update())
            self.assertEqual(pulse.current_frame, 7)
        self.assertFalse(pulse.update())

    def test_a2_only_contacts_enemy_projectiles_without_stopping_them(self):
        pulse = self.make_ship().perform_action2()
        enemy_projectile = SimpleNamespace(
            type="projectile", player=2, current_damage=12, current_hp=3
        )
        friendly_projectile = SimpleNamespace(type="projectile", player=1)
        enemy_special = SimpleNamespace(type="special_object", player=2)

        self.assertTrue(pulse.should_collide_with_projectile_like(enemy_projectile))
        self.assertFalse(
            pulse.should_collide_with_projectile_like(friendly_projectile)
        )
        self.assertFalse(pulse.should_collide_with_projectile_like(enemy_special))

        pulse.handle_projectile_contact(enemy_projectile)
        self.assertEqual(pulse.current_hp, 188)
        self.assertEqual(enemy_projectile.current_hp, 3)

    def test_a2_pipeline_takes_projectile_damage_without_destroying_projectile(self):
        ship = self.make_ship()
        enemy = create_ship("Earthling", 2, resources=self.resources)
        enemy.initialize_in_battle([800, 800], 0)
        ship.opponent = enemy
        enemy.opponent = ship
        pulse = ship.perform_action2()
        projectile = create_ability("EarthlingA1", enemy)
        pulse.position = [650.0, 500.0]
        projectile.position = pulse.position.copy()
        pulse.previous_position = pulse.position.copy()
        projectile.previous_position = projectile.position.copy()
        starting_hp = pulse.current_hp

        collisions.handle_collisions([pulse, projectile])

        self.assertEqual(pulse.current_hp, starting_hp - projectile.current_damage)
        self.assertTrue(projectile.currently_alive)

    def test_a2_confuses_for_400_frames_forces_selected_turn_and_blocks_a2(self):
        pulse = self.make_ship().perform_action2()
        pulse.rng = SimpleNamespace(choice=lambda directions: -1)
        target = create_ship("Earthling", 2, resources=self.resources)
        target.initialize_in_battle([800, 800], 0)

        pulse.handle_ship_contact(target)
        self.assertTrue(target.is_confused)
        self.assertEqual(target.confused_timer, 400)
        self.assertEqual(target.confused_turn_direction, -1)
        self.assertEqual(len(target.confused_frames), 8)

        target.set_control_state("action2", True, frame_id=1)
        energy = target.current_energy
        spawned = target.process_controls(frame_id=1)
        # One fine step to the left of north.
        self.assertEqual(target.heading, const.SHIP_DIRECTIONS - 1)
        self.assertEqual(spawned, [])
        self.assertEqual(target.current_energy, energy)

        for _ in range(399):
            target.update()
        self.assertTrue(target.is_confused)
        target.update()
        self.assertFalse(target.is_confused)

    def test_confusion_masks_held_secondary_for_ship_specific_controls(self):
        for name in ("Orz", "Utwig", "Supox"):
            target = create_ship(name, 2, resources=self.resources)
            target.initialize_in_battle([800, 800], 0)
            target.current_energy = target.max_energy
            target.set_control_state("action2", True, frame_id=1)
            if name == "Utwig":
                target.process_controls(frame_id=1)
                self.assertTrue(target.damage_shield_is_active())
            target.apply_confused((), 20)
            target.set_control_state("action1", True, frame_id=2)
            target.set_control_state("thrust", True, frame_id=2)
            spawned = target.process_controls(frame_id=2)
            self.assertTrue(any(getattr(o, "name", "") == name + "A1" for o in spawned), name)
            self.assertFalse(target.damage_shield_is_active())
            target.update_physics()
            self.assertLess(target.velocity[1], 0, name)
            target.clear_confused()
            self.assertTrue(target.secondary_held)

    def test_confusion_ends_when_its_melnormes_wreck_is_removed(self):
        melnorme = self.make_ship()
        target = create_ship("Earthling", 2, resources=self.resources)
        target.initialize_in_battle([800, 800], 0)
        melnorme.perform_action2().handle_ship_contact(target)
        melnorme.action2_timer = 0
        melnorme.current_energy = melnorme.max_energy
        in_flight = melnorme.perform_action2()
        game_objects = [melnorme, target, in_flight]

        melnorme.current_hp = 0
        melnorme.currently_alive = False
        # As in UQM, it lasts while the wreck explodes.
        target.update()
        self.assertTrue(target.is_confused)

        hide_dead_ship(melnorme, game_objects)

        self.assertFalse(target.is_confused)
        self.assertIsNone(target.confused_by)
        # A pulse still in flight goes with it and cannot confuse again.
        self.assertFalse(in_flight.currently_alive)

    def test_another_ships_wreck_leaves_confusion_alone(self):
        melnorme = self.make_ship()
        other = self.make_ship()
        target = create_ship("Earthling", 2, resources=self.resources)
        target.initialize_in_battle([800, 800], 0)
        melnorme.perform_action2().handle_ship_contact(target)

        other.current_hp = 0
        other.currently_alive = False
        hide_dead_ship(other, [melnorme, other, target])

        self.assertTrue(target.is_confused)
        self.assertIs(target.confused_by, melnorme)

    def simulation(self, player1, player2, *, training):
        audio = RecordingAudioService()
        return BattleSimulation(
            None,
            create_ship(player1, 1, audio_service=audio),
            create_ship(player2, 2, audio_service=audio),
            audio_service=audio,
            rng=random.Random(7),
            include_stars=False,
            training_event_ledger=BattleEventLedger() if training else None,
        )

    def test_a_survivor_is_freed_once_the_melnorme_is_gone(self):
        for training in (False, True):
            with self.subTest(training=training):
                simulation = self.simulation(
                    "Earthling", "Melnorme", training=training
                )
                survivor = simulation.player1
                melnorme = simulation.player2
                melnorme.perform_action2().handle_ship_contact(survivor)
                melnorme.current_hp = 0

                for _ in range(100):
                    simulation.step(actions={1: {}, 2: {}})
                    if melnorme not in simulation.world.objects:
                        break
                else:
                    self.fail("the Melnorme's wreck was not removed")

                self.assertFalse(survivor.is_confused)
                if training:
                    # Its replacement does not inherit the confusion.
                    self.assertIsNot(simulation.player2, melnorme)
                    self.assertIs(simulation.player1, survivor)

    def test_a_reborn_pkunk_is_not_confused(self):
        for training in (False, True):
            with self.subTest(training=training):
                simulation = self.simulation("Pkunk", "Melnorme", training=training)
                if training:
                    simulation.enable_training_rebirth()
                pkunk = simulation.player1
                pkunk.attempt_rebirth = mock.Mock(return_value=True)
                simulation.player2.perform_action2().handle_ship_contact(pkunk)
                pkunk.current_hp = 0

                simulation.step(actions={1: {}, 2: {}})

                pkunk.attempt_rebirth.assert_called_once_with()
                self.assertFalse(pkunk.currently_alive)
                self.assertFalse(pkunk.is_confused)

    def test_both_pilots_see_the_confusion_and_its_turn(self):
        melnorme = self.make_ship()
        target = create_ship("Earthling", 2, resources=self.resources)
        target.initialize_in_battle([800, 800], 0)
        melnorme.opponent, target.opponent = target, melnorme
        pulse = melnorme.perform_action2()
        pulse.rng = SimpleNamespace(choice=lambda directions: 1)
        time_left = OBSERVATION_FIELD_NAMES.index("context.self_confusion_time_left")
        enemy_time_left = OBSERVATION_FIELD_NAMES.index("context.enemy_confusion_time_left")

        def seen():
            mine = encode_observation(target, melnorme, frame_id=1)
            theirs = encode_observation(melnorme, target, frame_id=1)
            self.assertEqual(theirs[enemy_time_left:enemy_time_left + 2], mine[time_left:time_left + 2])
            self.assertEqual(theirs[time_left:time_left + 2], [0.0, 0.0])
            return mine[time_left:time_left + 2]

        self.assertEqual(seen(), [0.0, 0.0])
        pulse.handle_ship_contact(target)
        self.assertEqual(seen(), [1.0, 1.0])
        for _ in range(100):
            target.update()
        self.assertEqual(seen(), [0.75, 1.0])
        for _ in range(300):
            target.update()
        self.assertEqual(seen(), [0.0, 0.0])

    def test_a2_is_unaffected_by_lasers(self):
        pulse = self.make_ship().perform_action2()
        laser = SimpleNamespace(
            parent=None,
            hit_parent=False,
            current_damage=10,
            end_position=[0, 0],
            intercepted=False,
            attached_target=None,
        )

        self.assertFalse(
            collisions.LASER_TARGET_REGISTRY.is_eligible(laser, pulse)
        )


if __name__ == "__main__":
    unittest.main()
