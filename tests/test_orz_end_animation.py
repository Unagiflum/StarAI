"""The Orz howitzer round shows its end animation only when it hits a target.

Hits are ships (shielded or not), satellites, asteroids and other shots.
Lasers, area blasts and planets destroy it without the animation, as for
the Supox shot, and a round that runs out of range simply vanishes."""

import os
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
from src.Objects.Ships.Chmmr.A3.ChmmrSatellite import ChmmrSatellite
from src.Objects.Ships.registry import create_ability, create_ship
from src.Objects.Ships.Yehat.A2.YehatA2 import YehatA2
from src.audio import NullAudioService


class OrzEndAnimationTests(unittest.TestCase):
    def setUp(self):
        self.orz = create_ship("Orz", 1, audio_service=NullAudioService())
        self.chmmr = create_ship("Chmmr", 2, audio_service=NullAudioService())
        self.orz.initialize_in_battle([1000.0, 1300.0], 0)
        self.chmmr.initialize_in_battle([1000.0, 1000.0], 0)
        self.orz.opponent = self.chmmr
        self.chmmr.opponent = self.orz

    def shot(self):
        shot = create_ability("OrzA1", self.orz)
        shot.position = [1200.0, 1200.0]
        shot.previous_position = shot.position.copy()
        shot.velocity = [0.0, 0.0]
        self.assertTrue(shot.death_animation)
        return shot

    def end_animations(self, action):
        with (
            mock.patch.object(BattleEffect, "from_animation", return_value=object()) as from_animation,
            mock.patch.object(BattleEffect, "from_blast", return_value=object()),
            mock.patch.object(BattleEffect, "play_boom"),
        ):
            action()
        return [call.args[1] for call in from_animation.call_args_list]

    def test_the_orz_shot_is_marked(self):
        self.assertTrue(self.shot().end_anim_on_hit_only)

    def test_animation_plays_when_the_shot_hits_a_satellite(self):
        shot = self.shot()
        satellite = ChmmrSatellite(self.chmmr)
        satellite.position = shot.position.copy()
        satellite.previous_position = satellite.position.copy()

        animations = self.end_animations(
            lambda: collision_responses.resolve_projectile_projectile_collision(satellite, shot, [])
        )

        self.assertFalse(shot.currently_alive)
        self.assertIn(shot.death_animation, animations)

    def test_animation_plays_when_the_shot_hits_a_shielded_ship(self):
        yehat = create_ship("Yehat", 2, audio_service=NullAudioService())
        yehat.initialize_in_battle([1200.0, 1200.0], 0)
        YehatA2(yehat).activate()
        self.assertTrue(yehat.damage_shield_is_active())
        crew = yehat.current_hp
        shot = self.shot()

        animations = self.end_animations(
            lambda: collision_responses.resolve_projectile_ship_collision(shot, yehat, [])
        )

        self.assertEqual(yehat.current_hp, crew)
        self.assertFalse(shot.currently_alive)
        self.assertIn(shot.death_animation, animations)

    def test_no_animation_when_a_laser_shoots_the_shot_down(self):
        shot = self.shot()

        animations = self.end_animations(
            lambda: collision_responses.apply_projectile_laser_impact(
                shot, [], [0.0, -1.0], shot.current_hp, shot.position.copy()
            )
        )

        self.assertFalse(shot.currently_alive)
        self.assertEqual(animations, [])

    def test_no_animation_when_area_damage_destroys_the_shot(self):
        shot = self.shot()

        animations = self.end_animations(
            lambda: collision_responses.apply_projectile_area_damage(
                self.chmmr, shot, [], [1.0, 0.0], 1.0, shot.current_hp
            )
        )

        self.assertFalse(shot.currently_alive)
        self.assertEqual(animations, [])

    def test_no_animation_when_the_shot_strikes_a_planet(self):
        shot = self.shot()
        contact = (shot.position.copy(), [0.0, -1.0])

        with (
            mock.patch.object(collision_responses, "collision_info", return_value=([0.0, -1.0], 0.0, 1.0)),
            mock.patch.object(collision_responses, "projectile_impact", return_value=contact),
        ):
            animations = self.end_animations(
                lambda: collision_responses.resolve_projectile_planet_collision(shot, mock.Mock(), [])
            )

        self.assertFalse(shot.currently_alive)
        self.assertEqual(animations, [])


if __name__ == "__main__":
    unittest.main()
