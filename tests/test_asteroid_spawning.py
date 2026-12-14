"""Replacement asteroids must clear the battle camera, including at wrap."""

import os
import random
import unittest
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import src.const as const
from src.Battle.battle import BattleSimulation
from src.Battle.battle_draw import calculate_view_parameters
from src.Battle.battle_entry import start_entry
from src.Objects.Ships.KohrAh.A1.KohrAhA1 import KohrAhA1
from src.Objects.Ships.registry import create_ship
from src.Objects.Space.space_obj import Asteroid
from src.audio import NullAudioService


class AsteroidSpawnTests(unittest.TestCase):
    def test_blade_hit_during_wreck_view_and_victory_zoom(self):
        audio = NullAudioService()
        with mock.patch.object(const, "ASTEROID_COUNT", 1):
            sim = BattleSimulation(
                None, create_ship("KohrAh", 1), create_ship("Earthling", 2),
                seed=4, audio_service=audio,
            )
        sim.player1.position = [100, 100]
        sim.player2.position = [3100, 100]
        sim.player2.current_hp = 0
        sim.step()

        # The first candidate is visible only while the camera holds the
        # wreck. The second candidate is across the seam from the survivor.
        self.hit_with_blade(sim, [1600, 100])
        while sim.frame_id < sim.aftermath.death_sequence_ready_frame:
            sim.step()
        self.hit_with_blade(sim, [const.ARENA_SIZE - 550, 100])

    def hit_with_blade(self, sim, visible):
        rock, = sim.world.live_asteroids
        blade = KohrAhA1(sim.player1)
        blade.stop_and_track()
        blade.position = [1000, 800]
        rock.position = blade.position.copy()
        blade.velocity = [0, 0]
        rock.velocity = [0, 0]
        sim.world.add(blade)
        outside = [5400, 200]
        candidates = iter([*visible, *outside])
        randint = sim.rng.randint

        def draw(low, high):
            if high == const.ARENA_SIZE:
                return next(candidates)
            return randint(low, high)

        with mock.patch.object(sim.rng, "randint", side_effect=draw):
            sim.step()
        self.assertFalse(rock.currently_alive)
        replacement, = sim.world.live_asteroids
        self.assertEqual(replacement.position, outside)
        self.assertEqual(replacement.previous_position, outside)

    def test_partial_sprite_at_survivor_view_edge_is_visible(self):
        survivor = create_ship("Earthling", 1)
        survivor.initialize_in_battle([100, 100], 0)
        scale, _ = calculate_view_parameters([], [survivor])
        edge = survivor.position[1] + const.SCREEN_HEIGHT / (2 * scale)
        rock = Asteroid(rng=random.Random(2))
        radius = max(max(sprite.get_size()) for sprite in rock.sprites) / 2
        self.assertFalse(rock._position_is_offscreen([100, edge + radius - 1], [survivor]))
        self.assertTrue(rock._position_is_offscreen([100, edge + radius + 10], [survivor]))

    def test_moving_camera_clears_the_whole_interpolated_view(self):
        survivor = create_ship("Earthling", 1)
        survivor.initialize_in_battle([100, 100], 0)
        survivor.position = [200, 200]
        rock = Asteroid(rng=random.Random(3))
        # Just outside different edges at each endpoint, visible in between.
        corner = [900, const.ARENA_SIZE - 600]
        for multiplier in (1, 5):
            with mock.patch.object(const, "VIDEO_FPS_MULTIPLIER", multiplier):
                self.assertFalse(rock._position_is_offscreen(corner, [survivor]))

    def test_two_ship_view_switches_wrapped_paths_at_different_times(self):
        # The vertical midpoint jumps at 1/4 tick, the horizontal at 3/4.
        targets = [
            SimpleNamespace(position=[0, 0]),
            SimpleNamespace(previous_position=[3970, 3990], position=[4010, 4030]),
        ]
        rock = Asteroid(rng=random.Random(3))
        for visible in ([2000, 2000], [2000, 6000], [6000, 6000]):
            self.assertFalse(rock._position_is_offscreen(visible, targets))
        self.assertTrue(rock._position_is_offscreen([6000, 2000], targets))

    def test_exhausted_search_cannot_fall_back_inside_frozen_view(self):
        survivor = create_ship("Earthling", 1)
        survivor.initialize_in_battle([2500, 100], 0)
        survivor.camera_freeze_timer = 1
        survivor.frozen_camera_position = [100, 100]
        rock = Asteroid(rng=random.Random(4))
        rock.rng.randint = lambda low, high: 100
        position = rock.get_respawn_position(None, [survivor], [])
        self.assertTrue(rock._position_is_offscreen(position, [survivor]))

    def test_hidden_arrival_cannot_influence_respawn_before_reveal(self):
        states = []
        for destination in ([3100, 100], [100, 3100]):
            with mock.patch.object(const, "ASTEROID_COUNT", 1):
                sim = BattleSimulation(
                    None, create_ship("Earthling", 1), create_ship("Earthling", 2),
                    seed=5, audio_service=NullAudioService(),
                )
            sim.player1.position = [100, 100]
            sim.player2.position = destination
            sim.entry = start_entry((sim.player2,), sim.player1, sim.player2, 0)
            rock, = sim.world.live_asteroids
            rock.position = const.PLANET_POSITION.copy()
            rock.velocity = [0, 0]
            for _ in range(21):
                sim.step()
                self.assertFalse(sim.world.live_asteroids)
            states.append(sim.rng.getstate())
            sim.step()
            self.assertEqual(sim.player2.entry_frames_left, const.ENTRY_REVEAL_FRAMES_LEFT)
            replacement, = sim.world.live_asteroids
            self.assertTrue(replacement._position_is_offscreen(replacement.position, sim.entry.camera_targets))
            sim.step()
            self.assertEqual(sim.world.live_asteroids, [replacement])
        self.assertEqual(*states)
