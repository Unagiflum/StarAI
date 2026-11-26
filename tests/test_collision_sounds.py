"""Collision sounds follow the damage done.

Two shots that can each damage the other: the larger HP lost. Only one able
to: the damage it would do. Neither, or no HP lost: no sound."""

import os
from types import SimpleNamespace
import unittest
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

pygame.init()
if pygame.display.get_surface() is None:
    pygame.display.set_mode((1, 1))

from src.Battle import collision_responses
from src.Battle.effects import BattleEffect
from src.Objects.Ships.registry import create_ability, create_ship
from src.Objects.Ships.Yehat.A2.YehatA2 import YehatA2
from src.audio import NullAudioService


class CollisionSoundTests(unittest.TestCase):
    def setUp(self):
        self.ships = {}

    def ship(self, name, player):
        ship = create_ship(name, player, audio_service=NullAudioService())
        ship.initialize_in_battle([1000.0, 1000.0 + 300.0 * player], 0)
        self.ships[player] = ship
        return ship

    def shot(self, ability, ship_name, player, hp=None, damage=None):
        shot = create_ability(ability, self.ships.get(player) or self.ship(ship_name, player))
        shot.position = [1200.0, 1200.0]
        shot.previous_position = shot.position.copy()
        shot.velocity = [0.0, 0.0]
        if hp is not None:
            shot.current_hp = hp
        if damage is not None:
            shot.current_damage = damage
        return shot

    def booms(self, action):
        with (
            mock.patch.object(BattleEffect, "play_boom") as play_boom,
            mock.patch.object(BattleEffect, "from_animation", return_value=object()),
            mock.patch.object(BattleEffect, "from_blast", return_value=object()),
        ):
            action()
        return [call.args[0] for call in play_boom.call_args_list]

    def collide(self, first, second):
        return self.booms(lambda: collision_responses.resolve_projectile_projectile_collision(first, second, []))

    def test_a_blast_that_destroys_a_1_hp_shot_sounds_like_1_point(self):
        blast = self.shot("KzerZaA1", "KzerZa", 1)
        shofixti = self.shot("ShofixtiA1", "Shofixti", 2)
        self.assertEqual(self.collide(blast, shofixti), [1])
        self.assertTrue(blast.currently_alive)
        self.assertFalse(shofixti.currently_alive)

    def test_the_larger_hp_lost_sets_the_sound(self):
        # A blast down to 1 HP and a 2 HP plasmoid destroy each other.
        blast = self.shot("KzerZaA1", "KzerZa", 1, hp=1)
        plasmoid = self.shot("MyconA1", "Mycon", 2, hp=2, damage=2)
        self.assertEqual(self.collide(blast, plasmoid), [2])
        self.assertFalse(blast.currently_alive)
        self.assertFalse(plasmoid.currently_alive)

    def test_shots_of_one_type_destroyed_together_lose_all_their_hp(self):
        first = self.shot("KzerZaA1", "KzerZa", 1)
        second = self.shot("KzerZaA1", "KzerZa", 2)
        self.assertEqual(self.collide(first, second), [10])

    def test_a_blast_into_a_marine_sounds_its_full_damage(self):
        blast = self.shot("KzerZaA1", "KzerZa", 1)
        marine = self.shot("OrzA3", "Orz", 2)
        self.assertEqual(marine.current_damage, 0)
        self.assertEqual(self.collide(blast, marine), [6])

    def test_a_shot_into_a_shielded_ship_sounds_its_full_damage(self):
        yehat = self.ship("Yehat", 2)
        yehat.position = [1200.0, 1200.0]
        yehat.previous_position = yehat.position.copy()
        YehatA2(yehat).activate()
        blast = self.shot("KzerZaA1", "KzerZa", 1)
        crew = yehat.current_hp
        booms = self.booms(lambda: collision_responses.resolve_projectile_ship_collision(blast, yehat, []))
        self.assertEqual(booms, [6])
        self.assertEqual(yehat.current_hp, crew)

    def test_a_laser_sounds_its_damage(self):
        blast = self.shot("KzerZaA1", "KzerZa", 1)
        laser = SimpleNamespace(current_damage=2)
        booms = self.booms(
            lambda: collision_responses.resolve_laser_hit(
                laser,
                blast,
                [],
                [0.0, -1.0],
                blast.position.copy(),
                collision_responses.apply_projectile_laser_impact,
            )
        )
        self.assertEqual(booms, [2])
        self.assertEqual(blast.current_hp, 8)


def _side(damage, hp, alive=True, damages_projectiles=True):
    return SimpleNamespace(
        current_damage=damage,
        current_hp=hp,
        currently_alive=alive,
        special_object_collision_capabilities=SimpleNamespace(damages_projectiles=damages_projectiles),
    )


class ContactSoundDamageTests(unittest.TestCase):
    def sound(self, first, second, after):
        states = collision_responses._contact_sound_state(first), collision_responses._contact_sound_state(second)
        for obj, hp in zip((first, second), after):
            obj.current_hp = hp
            obj.currently_alive = hp > 0
        return collision_responses.contact_sound_damage(first, states[0], second, states[1])

    def test_neither_able_to_damage_is_silent(self):
        self.assertEqual(self.sound(_side(0, 3), _side(0, 1), (3, 0)), 0)

    def test_both_able_but_no_hp_lost_is_silent(self):
        self.assertEqual(self.sound(_side(4, 3), _side(2, 5), (3, 5)), 0)

    def test_a_side_that_cannot_damage_shots_does_not_count(self):
        self.assertEqual(self.sound(_side(5, 2, damages_projectiles=False), _side(3, 4), (0, 4)), 3)

    def test_only_one_able_uses_its_full_damage_whatever_was_lost(self):
        self.assertEqual(self.sound(_side(6, 10), _side(0, 3), (10, 0)), 6)


if __name__ == "__main__":
    unittest.main()
