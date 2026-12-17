import math
import os
import random
import unittest
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

pygame.init()
if pygame.display.get_surface() is None:
    pygame.display.set_mode((1, 1))

import src.const as const
from src.Battle import collision_responses, collisions, status_bar
from src.Objects.Space.space_obj import Asteroid
from src.Objects.Ships.Slylandro.A1.SlylandroA1 import SlylandroA1
from src.Objects.Ships.Slylandro.A2.SlylandroA2 import SlylandroA2
from src.Objects.Ships.catalog import ABILITY_DEFINITIONS, SHIP_DEFINITIONS
from src.Objects.Ships.registry import create_ship
from src.resources import AssetManager, HeadlessAssetManager
from src.toroidal import wrapped_distance
from src.training.baseline.ship_specs import weapon_spec


class SlylandroTests(unittest.TestCase):
    def setUp(self):
        self.ship = create_ship("Slylandro", 1)
        self.ship.initialize_in_battle([500.0, 500.0], 0)
        self.ship.animation_direction = 1
        self.ship.in_battle = True
        self.target = create_ship("Earthling", 2)
        self.target.initialize_in_battle([500.0, 200.0], 0)
        self.target.in_battle = True
        self.ship.opponent = self.target
        self.target.opponent = self.ship

    def test_catalog_and_non_sentient_crew_configuration(self):
        definition = SHIP_DEFINITIONS["Slylandro"]

        self.assertEqual(definition.ship_type, "Probe")
        self.assertTrue(definition.immune_to_psychic)
        self.assertTrue(self.ship.durability_capabilities.immune_to_psychic)
        self.assertEqual(self.ship.crew_bar_color, const.HUD_NONSENTIENT_HP_COLOR)
        self.assertEqual(ABILITY_DEFINITIONS["SlylandroA1"].number_of_bolts, 1)

    def test_status_bar_draws_probe_crew_in_gray(self):
        hp_bar = mock.Mock(height=20)
        energy_bar = mock.Mock(height=20)
        with mock.patch.object(
            status_bar,
            "_get_status_bar",
            side_effect=(hp_bar, energy_bar),
        ):
            status_bar.draw_player_status(mock.Mock(), self.ship, 0, 100, 10, 2)

        self.assertEqual(
            hp_bar.draw.call_args.args[4],
            const.HUD_NONSENTIENT_HP_COLOR,
        )

    def test_lightning_segment_count_grows_and_decays_over_a1_cooldown(self):
        self.assertEqual(
            [SlylandroA1.segment_count(frame, 5) for frame in range(1, 6)],
            [2, 3, 3, 2, 0],
        )
        self.assertEqual(
            [SlylandroA1.segment_count(frame, 6) for frame in range(1, 7)],
            [2, 3, 4, 3, 2, 0],
        )

        plan = self.ship.plan_action1()
        self.assertEqual(len(plan.spawned_objects), 1)
        bolt = plan.spawned_objects[0]
        self.assertTrue(bolt.update())
        self.assertEqual(bolt.collision_segments(), ())
        for expected_segments in (2, 3, 4):
            self.assertTrue(bolt.update())
            self.assertEqual(len(bolt.collision_segments()), expected_segments)
            self.assertEqual(bolt.points[0], self.ship.position)

    def test_interception_continues_next_frame_at_shortened_length(self):
        bolt = self.ship.perform_action1()
        self.assertTrue(bolt.update())
        for _ in range(8):
            self.ship.update_timers()
            bolt.update()
        self.assertEqual(bolt.weapon_counter, 9)
        self.assertEqual(len(bolt.collision_segments()), 9)
        contact = bolt.points[5]

        collision_responses.resolve_laser_hit(
            bolt,
            self.target,
            [],
            [0.0, 1.0],
            contact,
            lambda *args: None,
            segment_index=4,
        )

        self.assertEqual(bolt.weapon_counter, 4)
        self.assertEqual(self.ship.action1_timer, 5)
        self.ship.update_timers()
        self.assertTrue(bolt.update())
        self.assertEqual(bolt.weapon_counter, 3)
        self.assertEqual(len(bolt.collision_segments()), 4)

    def test_root_interception_can_end_discharge_and_release_weapon_timer(self):
        bolt = self.ship.perform_action1()
        self.assertTrue(bolt.update())
        for _ in range(8):
            self.ship.update_timers()
            bolt.update()

        collision_responses.resolve_laser_hit(
            bolt,
            self.target,
            [],
            [0.0, 1.0],
            bolt.points[1],
            lambda *args: None,
            segment_index=0,
        )

        self.assertEqual(bolt.weapon_counter, 0)
        self.assertEqual(self.ship.action1_timer, 1)
        self.ship.action1_active = True
        next_discharge = self.ship.process_controls(frame_id=20)
        self.assertEqual(len(next_discharge), 1)
        self.assertIsInstance(next_discharge[0], SlylandroA1)

    def test_single_bolt_damages_an_intercepting_target_once(self):
        self.ship.position = [100.0, 500.0]
        self.target.position = [200.0, 500.0]
        bolt = self.ship.plan_action1().spawned_objects[0]
        bolt.points = [[100.0, 500.0], [300.0, 500.0]]
        bolt.calculate_end_position()
        starting_hp = self.target.current_hp

        collisions._handle_laser_collisions(
            [bolt],
            [self.ship, self.target],
            [],
            [],
            [],
            [],
            [],
        )

        self.assertEqual(self.target.current_hp, starting_hp - 1)

    def test_dead_or_cloaked_target_uses_random_segment_directions(self):
        bolt = self.ship.plan_action1().spawned_objects[0]
        bolt.rng = mock.Mock()
        bolt.rng.choice.side_effect = lambda values: values[0]
        bolt.rng.randrange.side_effect = [4, 8]
        bolt.rng.randint.return_value = 5
        self.target.cloaked = True
        self.target.trackable = False

        bolt.update()
        bolt.update()

        first_delta = (
            bolt.points[1][0] - bolt.points[0][0],
            bolt.points[1][1] - bolt.points[0][1],
        )
        second_delta = (
            bolt.points[2][0] - bolt.points[1][0],
            bolt.points[2][1] - bolt.points[1][1],
        )
        self.assertAlmostEqual(first_delta[0], 20)
        self.assertAlmostEqual(first_delta[1], 0)
        self.assertAlmostEqual(second_delta[0], 0)
        self.assertAlmostEqual(second_delta[1], 20)

    def test_lightning_discrete_endpoints_draw_and_collide(self):
        bolt = SlylandroA1(self.ship)
        bolt.rng = mock.Mock()
        bolt.rng.choice.side_effect = lambda values: values[0]
        bolt.rng.randint.side_effect = [4, 35]
        bolt.update()
        bolt.update()
        self.assertEqual(bolt.rng.randint.call_args_list, [mock.call(4, 35)] * 2)
        segments = bolt.collision_segments()
        for segment, length in zip(segments, (16, 140), strict=True):
            self.assertAlmostEqual(wrapped_distance(*segment), length)
        with mock.patch.object(bolt, "draw_aa_laser") as draw:
            bolt.draw(None, 1, [0, 0], 1.0)
        for call, segment in zip(draw.call_args_list, segments, strict=True):
            self.assertEqual(call.args[2:4], tuple(
                (const.SCREEN_LEFT + int(x), int(y)) for x, y in segment
            ))
        self.target.position = list(bolt.points[-1])
        hp = self.target.current_hp
        collisions._handle_laser_collisions([bolt], [self.ship, self.target], [], [], [], [], [])
        self.assertEqual(self.target.current_hp, hp - 1)
        self.assertLess(wrapped_distance(*bolt.collision_segments()[-1]), 140)

    def test_seeded_lightning_bends_inside_total_travel(self):
        def generate():
            bolt = SlylandroA1(self.ship)
            bolt.rng = random.Random(278)
            bolt._generate_bolt(9)
            return bolt

        bolt = generate()
        self.assertEqual(bolt.points, generate().points)
        lengths = [wrapped_distance(*segment) for segment in bolt.collision_segments()]
        self.assertTrue(all(math.isclose(n, 4 * round(n / 4)) for n in lengths))
        self.assertLess(wrapped_distance(bolt.start_position, bolt.end_position), sum(lengths))
        self.assertEqual(weapon_spec("Slylandro", 1).range, 9 * 140)

    def test_lightning_turns_as_close_to_target_as_three_steps_allow(self):
        bolt = self.ship.plan_action1().spawned_objects[0]
        point = [500.0, 500.0]

        self.target.position = [700.0, 500.0]
        self.assertEqual(bolt._next_direction(0, point), 3)
        self.assertEqual(bolt._next_direction(2, point), 4)

        self.target.position = [500.0, 300.0]
        bolt.rng = mock.Mock()
        bolt.rng.choice.return_value = 1
        self.assertEqual(bolt._next_direction(0, point), 1)
        bolt.rng.choice.assert_called_once_with((-1, 1))

    def test_lightning_can_bend_either_way_to_a_target_directly_behind(self):
        bolt = self.ship.plan_action1().spawned_objects[0]
        self.target.position = [500.0, 700.0]
        bolt.rng = mock.Mock()
        bolt.rng.choice.side_effect = (-1, 1)
        self.assertEqual(bolt._next_direction(0, [500., 500.]), 13)
        self.assertEqual(bolt._next_direction(0, [500., 500.]), 3)

    def test_probe_always_moves_at_max_thrust_and_thrust_reverses_once(self):
        self.assertEqual(self.ship.velocity, [0.0, -60.0])

        self.ship.set_control_state("thrust", True, frame_id=1)
        self.ship.process_controls(frame_id=1)
        self.assertEqual(self.ship.heading, const.SHIP_DIRECTIONS // 2)
        self.assertAlmostEqual(math.hypot(*self.ship.velocity), 60)

        self.ship.process_controls(frame_id=2)
        self.assertEqual(self.ship.heading, const.SHIP_DIRECTIONS // 2)

    def test_collision_velocity_is_quantized_and_returns_to_max_thrust(self):
        angle = math.radians(31)
        self.ship.collision_velocity = [
            math.sin(angle) * 42,
            -math.cos(angle) * 42,
        ]

        self.ship.update_physics()

        # 31 degrees rounds to the nearest of the 64 directions.
        self.assertEqual(self.ship.heading * const.TURN_ANGLE, 33.75)
        self.assertAlmostEqual(math.hypot(*self.ship.velocity), 60)
        self.assertEqual(self.ship.rotation, 33.75)

    def test_ship_and_asteroid_bounces_immediately_adopt_a_new_heading(self):
        asteroid = Asteroid(rng=random.Random(5))
        asteroid.position = [500.0, 450.0]
        asteroid.previous_position = asteroid.position.copy()

        def bounce_side_effect(first, second, normal, distance, overlap):
            first.velocity = [60.0, 0.0]

        with (
            mock.patch.object(
                collision_responses, "solid_sweep_overlap", return_value=True
            ),
            mock.patch.object(
                collision_responses,
                "collision_info",
                return_value=([0.0, 1.0], 50.0, 1.0),
            ),
            mock.patch.object(
                collision_responses,
                "elastic_bounce",
                side_effect=bounce_side_effect,
            ),
        ):
            collision_responses.resolve_ship_asteroid_collision(
                self.ship,
                asteroid,
                [],
            )

        east = const.SHIP_DIRECTIONS // 4
        self.assertEqual(self.ship.heading, east)
        self.assertAlmostEqual(self.ship.velocity[0], 60.0)
        self.assertAlmostEqual(self.ship.velocity[1], 0.0)

        self.ship.process_controls(frame_id=1)
        self.assertEqual(self.ship.heading, east)
        self.assertAlmostEqual(self.ship.velocity[0], 60.0)
        self.assertAlmostEqual(self.ship.velocity[1], 0.0)

    def test_trajectory_prediction_preserves_inertialess_max_speed(self):
        predicted = self.ship.predict_unhindered_trajectory(3)
        actual = []
        for _ in range(3):
            self.ship.update_physics()
            actual.append(list(self.ship.position))

        self.assertEqual(predicted, actual)

    def test_animation_advance_is_blocked_by_overlap(self):
        self.ship.animation_frame = 3
        with mock.patch.object(self.ship, "_sprite_would_overlap", return_value=True):
            self.ship.update()
        self.assertEqual(self.ship.animation_frame, 3)

    def test_animation_geometry_matches_original_120_hz_at_every_display_rate(self):
        def display(rate):
            const.apply_display_settings(SimpleNamespace(
                video_frame_rate=rate,
                ship_crosshairs=const.SHIP_CROSSHAIRS,
                show_planet_gravity_marker=const.SHOW_PLANET_GRAVITY_MARKER,
            ))

        self.addCleanup(display, const.VIDEO_FPS)
        display(120)
        reference = AssetManager().ship("Slylandro").masks[::const.DIRECTIONS_MULTIPLIER]
        for rate in (24, 48, 72, 96, 120):
            display(rate)
            for resources in (AssetManager(), HeadlessAssetManager()):
                with self.subTest(rate=rate, assets=type(resources).__name__):
                    ship = create_ship("Slylandro", 1, resources=resources)
                    ship.initialize_in_battle([500.0, 500.0], 0)
                    ship.animation_direction = 1
                    with mock.patch(
                        "src.Objects.Ships.Slylandro.Slylandro.ship_shape_change_blocked",
                        return_value=False,
                    ) as blocked:
                        for frame in range(1, 33):
                            ship.update()
                            phase = frame % 32
                            self.assertEqual(ship.animation_frame, phase)
                            self.assertEqual(tuple(ship.size), AssetManager._opaque_size(reference[phase]))
                            mask = ship.get_collision_mask()
                            expected = reference[(phase % 16) * 5]
                            self.assertEqual(mask.get_size(), expected.get_size())
                            self.assertEqual(mask.count(), expected.count())
                            self.assertEqual(mask.overlap_area(expected, (0, 0)), expected.count())
                            _, candidates, size = blocked.call_args.args
                            self.assertTrue(all(candidate is mask for candidate in candidates))
                            self.assertEqual(size, AssetManager._opaque_size(expected))

    def test_animation_direction_is_randomized_once_per_probe(self):
        probe = create_ship("Slylandro", 1)
        probe.rng = mock.Mock()
        probe.rng.choice.return_value = -1

        probe.initialize_in_battle([500.0, 500.0], 0)
        with mock.patch.object(probe, "_sprite_would_overlap", return_value=False):
            probe.update()
        self.assertEqual(probe.animation_frame, probe.animation_phases - 1)

        probe.initialize_in_battle([600.0, 600.0], 0)
        self.assertEqual(probe.animation_direction, -1)
        probe.rng.choice.assert_called_once_with((-1, 1))

    def test_limpet_tracks_full_rotation_across_two_animation_cycles(self):
        limpet = self.ship.resources.ability("VuxA2").sprites[0]
        clean_sprites = self.ship.base_sprites
        with mock.patch.object(
            self.ship,
            "_new_limpet_visual",
            return_value=(limpet, 20.0, 0.0),
        ):
            self.ship.attach_limpet()

        self.assertEqual(self.ship.limpets_attached, 1)
        self.assertEqual(len(self.ship.sprites), 32)
        self.assertEqual(self.ship._limpet_phase_offset(20, 0, 0), (20, 0))
        phase_8 = self.ship._limpet_phase_offset(20, 0, 8)
        self.assertAlmostEqual(phase_8[0], 0)
        self.assertAlmostEqual(phase_8[1], 20)
        phase_16 = self.ship._limpet_phase_offset(20, 0, 16)
        self.assertAlmostEqual(phase_16[0], -20)
        self.assertAlmostEqual(phase_16[1], 0)
        self.assertNotEqual(
            pygame.image.tobytes(self.ship.sprites[0], "RGBA"),
            pygame.image.tobytes(self.ship.sprites[16], "RGBA"),
        )

        self.ship.animation_frame = 15
        with mock.patch.object(
            self.ship, "_sprite_would_overlap", return_value=False
        ):
            self.ship.update()
        self.assertEqual(self.ship.animation_frame, 16)
        self.assertIs(self.ship.set_sprite(), self.ship.sprites[16])
        self.assertIs(self.ship.get_collision_mask(), self.ship.masks[0])

        self.ship.reset_limpets()
        self.assertEqual(self.ship.sprites, clean_sprites)

    def test_a2_recharges_once_and_only_destroys_in_range_asteroids(self):
        nearby = Asteroid(rng=random.Random(1))
        nearby.position = [600.0, 500.0]
        nearby.previous_position = nearby.position.copy()
        distant = Asteroid(rng=random.Random(2))
        distant.position = [900.0, 500.0]
        distant.previous_position = distant.position.copy()
        self.target.position = [550.0, 500.0]
        target_hp = self.target.current_hp
        self.ship.asteroids = [nearby, distant]
        self.ship.current_energy = 3

        pulse = self.ship.perform_action2()

        self.assertIsInstance(pulse, SlylandroA2)
        self.assertEqual(self.ship.current_energy, self.ship.max_energy)

        collisions._handle_area_damage(
            [pulse, nearby, distant, self.target], []
        )

        self.assertFalse(nearby.currently_alive)
        self.assertTrue(distant.currently_alive)
        self.assertEqual(self.target.current_hp, target_hp)

    def test_a2_without_an_in_range_asteroid_does_not_activate(self):
        distant = Asteroid(rng=random.Random(3))
        distant.position = [900.0, 500.0]
        distant.previous_position = distant.position.copy()
        self.ship.asteroids = [distant]
        self.ship.current_energy = 3

        result = self.ship.perform_action2()

        self.assertIsNone(result)
        self.assertEqual(self.ship.current_energy, 3)
        self.assertEqual(self.ship.action2_timer, 0)

    def test_valid_a2_plays_sound_and_starts_cooldown(self):
        nearby = Asteroid(rng=random.Random(4))
        nearby.position = [600.0, 500.0]
        self.ship.asteroids = [nearby]
        sound = mock.Mock()
        self.ship.audio_service = mock.Mock()
        self.ship.audio_service.load_effect.return_value = sound

        result = self.ship.perform_action2()

        self.assertIsInstance(result, SlylandroA2)
        sound.play.assert_called_once_with()
        self.assertEqual(
            self.ship.action2_timer,
            const.cooldown_frames(self.ship.a2_wait),
        )


if __name__ == "__main__":
    unittest.main()
