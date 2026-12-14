import math
import os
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
from src.Objects.Ships.Chmmr.A1.ChmmrA1 import ChmmrA1Spark
from src.Objects.Ships.Chmmr.A2.ChmmrA2 import ChmmrA2
from src.Objects.Ships.Chmmr.A3.ChmmrSatellite import ChmmrSatellite
from src.Objects.Ships.Chmmr.A3.ChmmrSatelliteLaser import ChmmrSatelliteLaser
from src.Objects.Ships.ability import SPECIAL_OBJECT_AREA_IMMUNITIES
from src.Objects.Ships.catalog import ABILITY_DEFINITIONS, SHIP_DEFINITIONS
from src.Objects.Ships.registry import create_ability, create_ship, get_ship_class
from src.Battle.collision_responses import resolve_projectile_projectile_collision
from src.Battle.battle_aftermath import hide_dead_ship
from src.audio import NullAudioService
from src.training import event_ledger
from src.toroidal import wrapped_delta, wrapped_distance


class ChmmrTests(unittest.TestCase):
    def setUp(self):
        self.chmmr = create_ship(
            "Chmmr",
            1,
            audio_service=NullAudioService(),
        )
        self.target = create_ship(
            "Earthling",
            2,
            audio_service=NullAudioService(),
        )
        self.chmmr.initialize_in_battle([1000.0, 1000.0], 0)
        self.target.initialize_in_battle([1000.0, 700.0], 0)
        self.chmmr.opponent = self.target
        self.target.opponent = self.chmmr

    def test_catalog_and_registry_expose_avatar(self):
        ship = SHIP_DEFINITIONS["Chmmr"]
        tractor = ABILITY_DEFINITIONS["ChmmrA2"]

        self.assertEqual(ship.ship_type, "Avatar")
        self.assertEqual(ship.satellite_count, 3)
        self.assertEqual(ship.satellite_period, 64)
        satellite_laser = ABILITY_DEFINITIONS["ChmmrSatelliteLaser"]
        self.assertEqual(satellite_laser.range, 256)
        self.assertEqual(satellite_laser.colors, ((0, 0, 255, 255),))
        self.assertEqual(satellite_laser.stroke_width, 4)
        self.assertEqual(satellite_laser.weapon_wait, 2)
        self.assertEqual(tractor.base_speed, 12)
        self.assertEqual(tractor.silhouette_count, 5)
        self.assertEqual(
            tractor.silhouette_colors,
            (
                (0, 0, 200, 200),
                (0, 0, 200, 200),
                (0, 0, 200, 150),
                (0, 0, 200, 100),
                (0, 0, 200, 50),
            ),
        )
        self.assertEqual(get_ship_class("Chmmr").__name__, "Chmmr")

    def test_tractor_silhouette_uses_configured_alpha(self):
        sprite = pygame.Surface((1, 1), pygame.SRCALPHA)
        sprite.fill((255, 255, 255, 255))

        silhouette = ChmmrA2._silhouette(
            sprite,
            (0, 0, 200, 73),
            SimpleNamespace(),
        )

        self.assertEqual(silhouette.get_at((0, 0)), (0, 0, 200, 73))

    def test_first_update_spawns_three_evenly_spaced_satellites(self):
        self.chmmr.update()
        satellites = self.chmmr.drain_spawned_objects()

        self.assertEqual(len(satellites), 3)
        self.assertTrue(all(isinstance(satellite, ChmmrSatellite) for satellite in satellites))
        self.assertTrue(
            all(
                math.isclose(
                    wrapped_distance(self.chmmr.position, satellite.position),
                    256,
                )
                for satellite in satellites
            )
        )
        angles = sorted(
            round(
                math.degrees(
                    math.atan2(
                        wrapped_delta(self.chmmr.position, satellite.position)[0],
                        -wrapped_delta(self.chmmr.position, satellite.position)[1],
                    )
                )
                % 360
            )
            for satellite in satellites
        )
        self.assertEqual(angles, [0, 120, 240])
        self.chmmr.update()
        self.assertEqual(self.chmmr.drain_spawned_objects(), [])

    def test_training_spawn_randomizes_satellite_slots_and_combined_hp(self):
        class SatelliteRng:
            @staticmethod
            def choice(values):
                return values[0]

            @staticmethod
            def shuffle(values):
                values.reverse()

            @staticmethod
            def random():
                return 0.6

        satellites = self.chmmr.spawn_satellites(
            rng=SatelliteRng(),
            randomized_health=True,
        )

        self.assertEqual(
            [(satellite.orbit_index, satellite.current_hp) for satellite in satellites],
            [(2, 10), (1, 8)],
        )
        self.assertEqual(self.chmmr.drain_spawned_objects(), list(satellites))
        self.assertEqual(self.chmmr.drain_spawned_objects(), [])
        # The Chmmr keeps them after they leave its spawn list.
        self.assertEqual(self.chmmr.satellites, satellites)
        self.chmmr.initialize_in_battle([1000.0, 1000.0], 0)
        self.assertEqual(self.chmmr.satellites, ())

    def test_satellites_share_and_retain_the_parent_orbit_direction(self):
        rng = mock.Mock()
        rng.choice.return_value = -1

        satellites = self.chmmr.spawn_satellites(rng=rng)

        self.assertEqual(self.chmmr.satellite_orbit_direction, -1)
        self.assertEqual(
            {satellite.orbit_direction for satellite in satellites},
            {-1},
        )
        self.chmmr.initialize_in_battle([1000.0, 1000.0], 0)
        replacement_satellites = self.chmmr.spawn_satellites(rng=rng)
        self.assertEqual(
            {satellite.orbit_direction for satellite in replacement_satellites},
            {-1},
        )
        rng.choice.assert_called_once_with((-1, 1))

    def test_opposite_satellite_directions_follow_mirrored_trajectories(self):
        clockwise = ChmmrSatellite(self.chmmr, orbit_direction=1)
        counterclockwise = ChmmrSatellite(self.chmmr, orbit_direction=-1)
        clockwise.opponent = counterclockwise.opponent = None
        clockwise.enemy_objects = counterclockwise.enemy_objects = []

        clockwise.update()
        counterclockwise.update()

        clockwise_delta = wrapped_delta(self.chmmr.position, clockwise.position)
        counterclockwise_delta = wrapped_delta(
            self.chmmr.position,
            counterclockwise.position,
        )
        self.assertAlmostEqual(clockwise_delta[0], -counterclockwise_delta[0])
        self.assertAlmostEqual(clockwise_delta[1], counterclockwise_delta[1])
        self.assertEqual(clockwise.animation_frame, 1)
        self.assertEqual(counterclockwise.animation_frame, 7)

    def test_reverse_satellite_animation_interpolates_toward_previous_frame(self):
        satellite = ChmmrSatellite(self.chmmr, orbit_direction=-1)
        satellite.animation_frame = 0
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))

        with mock.patch.object(
            pygame.transform,
            "smoothscale_by",
            wraps=pygame.transform.smoothscale_by,
        ) as smoothscale:
            satellite.draw(screen, 1.0, [0.0, 0.0], interp_t=0.99)

        expected_index = 7 * const.VIDEO_FPS_MULTIPLIER + 1
        self.assertIs(
            smoothscale.call_args.args[0],
            satellite._satellite_frames[expected_index],
        )

    def test_training_satellite_pool_can_spawn_no_satellites(self):
        rng = mock.Mock()
        rng.random.return_value = 0.0

        satellites = self.chmmr.spawn_satellites(
            rng=rng,
            randomized_health=True,
        )

        self.assertEqual(satellites, ())
        self.assertEqual(self.chmmr.drain_spawned_objects(), [])

    def test_primary_creates_one_world_fixed_spark_and_ignores_own_satellites(self):
        with mock.patch.object(self.chmmr.rng, "uniform", return_value=300):
            plan = self.chmmr.plan_action1()
        beam = plan.spawned_objects[0]
        spark = beam.drain_spawned_objects()[0]
        satellite = ChmmrSatellite(self.chmmr)

        self.assertIsInstance(spark, ChmmrA1Spark)
        self.assertEqual(spark.render_layer, "after_lasers")
        self.assertAlmostEqual(wrapped_distance(beam.start_position, spark.position), 300)
        original_position = spark.position.copy()
        self.chmmr.position = [1500.0, 1500.0]
        self.chmmr.rotation = 90
        self.assertEqual(spark.position, original_position)
        self.assertFalse(beam.should_consider_laser_target(satellite))
        enemy_satellite = ChmmrSatellite(self.chmmr)
        enemy_satellite.parent = self.target
        self.assertTrue(beam.should_consider_laser_target(enemy_satellite))

    def test_primary_clamps_spark_to_an_intercepted_laser_endpoint(self):
        with mock.patch.object(self.chmmr.rng, "uniform", return_value=300):
            beam = self.chmmr.plan_action1().spawned_objects[0]
        spark = beam.drain_spawned_objects()[0]
        full_delta = wrapped_delta(beam.start_position, beam.end_position)
        full_distance = math.hypot(*full_delta)
        beam.end_position = [
            (beam.start_position[0] + full_delta[0] / full_distance * 100)
            % const.ARENA_SIZE,
            (beam.start_position[1] + full_delta[1] / full_distance * 100)
            % const.ARENA_SIZE,
        ]
        beam.intercepted = True

        beam.on_laser_hit(self.target, beam.end_position)

        self.assertAlmostEqual(wrapped_distance(beam.start_position, spark.position), 100)

    def test_primary_cycles_through_configured_laser_colors(self):
        expected = (
            (189, 0, 0, 255),
            (255, 24, 0, 255),
            (255, 140, 0, 255),
            (255, 24, 0, 255),
        )

        beams = [self.chmmr.plan_action1().spawned_objects[0] for _ in expected]

        self.assertEqual(ABILITY_DEFINITIONS["ChmmrA1"].colors, expected)
        self.assertEqual(tuple(beam.LASER_COLOR for beam in beams), expected)

    def test_primary_overlay_uses_ship_direction_only_while_beam_exists(self):
        self.chmmr.heading = 4
        self.chmmr.previous_heading = 4
        self.chmmr.rotation = 90
        first_beam = self.chmmr.plan_action1().spawned_objects[0]
        second_beam = self.chmmr.plan_action1().spawned_objects[0]
        expected_index = 4 * const.VIDEO_FPS_MULTIPLIER
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))

        with mock.patch.object(
            pygame.transform,
            "smoothscale_by",
            wraps=pygame.transform.smoothscale_by,
        ) as smoothscale:
            first_beam.draw_foreground(
                screen,
                1.0,
                [-520.0, -520.0],
                interp_t=1.0,
            )

        self.assertIs(smoothscale.call_args.args[0], first_beam.sprites[expected_index])
        self.assertIs(
            first_beam.sprites[expected_index],
            second_beam.sprites[expected_index],
        )

    def test_tractor_adds_mass_scaled_impulse_only_to_visible_inertial_targets(self):
        self.chmmr.rotation = 90
        self.chmmr.heading = 4
        tractor = self.chmmr.plan_action2().spawned_objects[0]
        tractor.update()
        delta = wrapped_delta(self.target.position, [1272, 1000])
        distance = math.hypot(*delta)
        expected = 12 / self.target.mass
        self.assertAlmostEqual(self.target.accumulated_impulses[0], delta[0] / distance * expected)
        self.assertAlmostEqual(self.target.accumulated_impulses[1], delta[1] / distance * expected)
        first_impulse = self.target.accumulated_impulses.copy()
        tractor.update()
        self.assertEqual(self.target.accumulated_impulses, first_impulse)

        for inertia, cloaked in ((False, False), (True, True)):
            with self.subTest(inertia=inertia, cloaked=cloaked):
                self.target.accumulated_impulses = [0.0, 0.0]
                self.target.inertia = inertia
                self.target.cloaked = cloaked
                self.target.trackable = not cloaked
                tractor = self.chmmr.plan_action2().spawned_objects[0]
                tractor.update()
                self.assertEqual(self.target.accumulated_impulses, [0.0, 0.0])

    def test_tractor_aims_beyond_muzzle_and_wraps_from_target(self):
        for center, rotation, target, direction in (
            ([1000, 1000], 0, [1000, 850], (0, -1)),
            ([1000, 1000], 0, [1000, 600], (0, 1)),
            ([1000, 1000], 0, [1000, 728], (0, 0)),
            ([1000, 1000], 90, [1272, 1000], (0, 0)),
            ([7950, 1000], 90, [7990, 1000], (1, 0)),
            ([1000, 100], 0, [1000, 7770], (0, 1)),
            ([1000, 1000], 45, [1000, 1000], (math.sqrt(.5), -math.sqrt(.5))),
        ):
            with self.subTest(rotation=rotation, target=target):
                self.chmmr.position = center
                self.chmmr.rotation = rotation
                self.target.position = target
                self.target.accumulated_impulses = [0, 0]
                tractor = ChmmrA2(self.chmmr)
                tractor.update()
                for actual, unit in zip(self.target.accumulated_impulses, direction):
                    self.assertAlmostEqual(actual, unit * 12 / self.target.mass)

    def test_silhouettes_follow_pull_direction_and_stop_at_coincidence(self):
        self.target.position = [1000, 850]
        tractor = ChmmrA2(self.chmmr)
        screen = mock.Mock()
        tractor.draw(screen, 1, [-500, -500], interp_t=1)
        self.assertEqual(screen.blit.call_count, 5)
        for call, offset in zip(screen.blit.call_args_list, reversed(tractor.SILHOUETTE_DIST)):
            sprite, (_, top) = call.args
            self.assertEqual(top + sprite.get_height() // 2, 350 - offset)
        self.target.position = [1000, 728]
        screen.reset_mock()
        tractor.draw(screen, 1, [-500, -500], interp_t=1)
        screen.blit.assert_not_called()

    def test_satellite_chases_orbit_target_at_capped_speed(self):
        satellite = ChmmrSatellite(self.chmmr)
        satellite.enemy_objects = []
        satellite.opponent = None
        satellite.position = [2000.0, 2000.0]
        start = satellite.position.copy()

        satellite.update()

        self.assertAlmostEqual(wrapped_distance(start, satellite.position), 80)

    def test_satellite_survives_parent_explosion_until_cleanup(self):
        satellite = ChmmrSatellite(self.chmmr)
        laser = ChmmrSatelliteLaser(satellite, self.target)
        self.chmmr.current_hp = 0
        self.chmmr.currently_alive = False

        self.assertTrue(satellite.update())

        game_objects = [self.chmmr, satellite, laser]
        hide_dead_ship(self.chmmr, game_objects)
        self.assertFalse(satellite.currently_alive)
        self.assertFalse(laser.currently_alive)
        self.assertNotIn(satellite, game_objects)
        self.assertNotIn(laser, game_objects)

    def test_satellite_targets_lowest_hp_and_waits_two_frames_between_shots(self):
        satellite = ChmmrSatellite(self.chmmr)
        weak = SimpleNamespace(
            name="WeakProjectile",
            player=2,
            currently_alive=True,
            current_hp=1,
            position=satellite.position.copy(),
            trackable=True,
            physical_collision_capabilities=None,
            laser_target_capabilities=None,
        )
        crew = SimpleNamespace(
            name="SyreenCrew",
            player=2,
            currently_alive=True,
            current_hp=0.5,
            position=satellite.position.copy(),
            trackable=True,
            physical_collision_capabilities=None,
            laser_target_capabilities=None,
        )
        self.target.position = satellite.position.copy()
        self.target.current_hp = 5
        satellite.enemy_objects = [crew, weak]

        satellite.update()
        first = satellite.drain_spawned_objects()
        self.assertEqual(len(first), 1)
        self.assertIsInstance(first[0], ChmmrSatelliteLaser)
        self.assertIs(first[0].target, weak)

        satellite.update()
        self.assertEqual(satellite.drain_spawned_objects(), [])
        satellite.update()
        self.assertEqual(satellite.drain_spawned_objects(), [])
        satellite.update()
        self.assertEqual(len(satellite.drain_spawned_objects()), 1)

    def test_satellite_breaks_equal_hp_ties_by_nearest_target(self):
        satellite = ChmmrSatellite(self.chmmr)
        satellite.opponent = None
        far = SimpleNamespace(
            name="FarProjectile",
            player=2,
            currently_alive=True,
            current_hp=1,
            position=[satellite.position[0] + 200, satellite.position[1]],
            trackable=True,
            physical_collision_capabilities=None,
            laser_target_capabilities=None,
        )
        near = SimpleNamespace(
            name="NearProjectile",
            player=2,
            currently_alive=True,
            current_hp=1,
            position=[satellite.position[0] + 20, satellite.position[1]],
            trackable=True,
            physical_collision_capabilities=None,
            laser_target_capabilities=None,
        )
        satellite.enemy_objects = [far, near]

        satellite.update()

        laser = satellite.drain_spawned_objects()[0]
        self.assertIs(laser.target, near)

    def test_satellite_collision_and_area_immunity_contracts(self):
        satellite = ChmmrSatellite(self.chmmr)
        enemy_projectile = SimpleNamespace(type="projectile", player=2)
        friendly_projectile = SimpleNamespace(type="projectile", player=1)
        enemy_fighter = SimpleNamespace(type="special_object", player=2)

        self.assertTrue(satellite.should_collide_with_projectile_like(enemy_projectile))
        self.assertFalse(satellite.should_collide_with_projectile_like(friendly_projectile))
        self.assertFalse(satellite.should_collide_with_projectile_like(enemy_fighter))
        self.assertEqual(
            satellite.area_damage_capabilities.immune_to_sources,
            SPECIAL_OBJECT_AREA_IMMUNITIES,
        )

    def test_enemy_projectile_damages_satellite_and_is_destroyed(self):
        satellite = ChmmrSatellite(self.chmmr)
        projectile = create_ability("EarthlingA1", self.target)
        satellite.position = [1200.0, 1200.0]
        satellite.previous_position = satellite.position.copy()
        projectile.position = satellite.position.copy()
        projectile.previous_position = projectile.position.copy()
        projectile.velocity = [0.0, 0.0]

        resolve_projectile_projectile_collision(satellite, projectile, [])

        self.assertEqual(satellite.current_hp, 6)
        self.assertFalse(projectile.currently_alive)

    def test_satellite_damage_records_source_attributed_hp_event(self):
        satellite = ChmmrSatellite(self.chmmr)
        projectile = create_ability("EarthlingA1", self.target)
        ledger = event_ledger.BattleEventLedger()
        for obj in (self.chmmr, self.target, satellite, projectile):
            event_ledger.bind_ledger(obj, ledger)
        satellite.position = [1200.0, 1200.0]
        satellite.previous_position = satellite.position.copy()
        projectile.position = satellite.position.copy()
        projectile.previous_position = projectile.position.copy()
        projectile.velocity = [0.0, 0.0]

        resolve_projectile_projectile_collision(satellite, projectile, [])

        hp_events = [
            event
            for event in ledger.events
            if event.event_type == event_ledger.EVENT_OBJECT_HP_CHANGED
        ]
        self.assertEqual(len(hp_events), 1)
        self.assertEqual(hp_events[0].magnitude, -4)
        self.assertIs(hp_events[0].owner, self.chmmr)
        self.assertIs(hp_events[0].actor, self.target)


if __name__ == "__main__":
    unittest.main()


class SatelliteHpBarTests(unittest.TestCase):
    def setUp(self):
        self.chmmr = create_ship("Chmmr", 1, audio_service=NullAudioService())
        self.chmmr.initialize_in_battle([1000.0, 1000.0], 0)

    def test_bar_is_white_at_full_hp_then_green_yellow_red(self):
        from src.Objects.Ships.Chmmr.A3.ChmmrSatellite import hp_bar_appearance

        cases = {
            10: (1.0, (255, 255, 255)),
            9: (0.9, (0, 255, 0)),
            7: (0.7, (128, 255, 0)),
            5: (0.5, (255, 255, 0)),
            3: (0.3, (255, 128, 0)),
            1: (0.1, (255, 0, 0)),
        }
        for hp, (fraction, color) in cases.items():
            with self.subTest(hp=hp):
                actual_fraction, actual_color = hp_bar_appearance(hp, 10)
                self.assertAlmostEqual(actual_fraction, fraction)
                self.assertEqual(actual_color, color)

    def test_satellite_draws_its_bar_above_the_sprite(self):
        satellite = ChmmrSatellite(self.chmmr, starting_hp=5)
        satellite.position = [400.0, 400.0]
        satellite.previous_position = satellite.position.copy()
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))

        with mock.patch(
            "src.Objects.Ships.Chmmr.A3.ChmmrSatellite.pygame.draw.rect"
        ) as draw_rect:
            satellite.draw(screen, 1.0, [0.0, 0.0])

        colors = [call.args[1] for call in draw_rect.call_args_list]
        self.assertEqual(colors, [(60, 60, 60), (255, 255, 0)])
        back, filled = (call.args[2] for call in draw_rect.call_args_list)
        self.assertEqual(filled[2], round(back[2] * 0.5))
        sprite_top = 400 - satellite._satellite_frames[0].get_height() // 2
        self.assertLess(back[1] + back[3], sprite_top)


class BlazerRamsSatelliteTests(unittest.TestCase):
    """An Androsynth blazer rams Chmmr satellites; other hulls pass through."""

    def _simulation(self, ship_name):
        import random

        from src.Battle.battle import BattleSimulation
        from src.resources import HeadlessAssetManager
        from src.training.contracts import ACTION_INDEX_TABLE, action_for_index

        resources = HeadlessAssetManager()
        audio = NullAudioService()
        simulation = BattleSimulation(
            None,
            create_ship(ship_name, 1, resources=resources, audio_service=audio),
            create_ship("Chmmr", 2, resources=resources, audio_service=audio),
            audio_service=audio,
            rng=random.Random(3),
            include_stars=False,
            resources=resources,
        )
        simulation.world.objects[:] = [
            obj
            for obj in simulation.world.objects
            if type(obj).__name__ not in ("Asteroid", "Planet")
        ]
        me, chmmr = simulation.player1, simulation.player2
        chmmr.position = [2000.0, 2000.0]
        me.position = [3500.0, 3500.0]
        for ship in (me, chmmr):
            ship.velocity = [0.0, 0.0]
        self.idle = ACTION_INDEX_TABLE[0]
        # Weapon 2 alone: the Androsynth becomes a blazer.
        self.transform = next(
            action for action in ACTION_INDEX_TABLE if action.mask == 16
        )
        return simulation

    def _satellite(self, simulation):
        return next(
            obj
            for obj in simulation.world.objects
            if isinstance(obj, ChmmrSatellite) and obj.currently_alive
        )

    def _touch(self, simulation, satellite):
        me = simulation.player1
        me.position = list(satellite.position)
        me.velocity = [0.0, 0.0]
        simulation.step(actions={1: self.idle, 2: self.idle})

    def test_blazer_rams_a_satellite_once_per_contact(self):
        simulation = self._simulation("Androsynth")
        simulation.step(actions={1: self.transform, 2: self.idle})
        self.assertTrue(simulation.player1.is_blazer)
        satellite = self._satellite(simulation)
        damage = SHIP_DEFINITIONS["Androsynth"].forms["A2"].collision_damage

        self._touch(simulation, satellite)
        self.assertEqual(satellite.current_hp, satellite.start_hp - damage)
        # Still in contact next frame: no second hit.
        me = simulation.player1
        me.position = list(satellite.position)
        simulation.step(actions={1: self.idle, 2: self.idle})
        self.assertEqual(satellite.current_hp, satellite.start_hp - damage)
        # Apart for a frame, then a fresh contact hits again.
        me.position = [3500.0, 3500.0]
        simulation.step(actions={1: self.idle, 2: self.idle})
        self._touch(simulation, satellite)
        self.assertEqual(satellite.current_hp, satellite.start_hp - 2 * damage)
        # The satellite keeps to its orbit.
        self.assertLess(
            wrapped_distance(satellite.position, satellite._orbit_target()),
            satellite.speed + 1.0,
        )

    def test_a_ram_destroys_a_weakened_satellite(self):
        simulation = self._simulation("Androsynth")
        simulation.step(actions={1: self.transform, 2: self.idle})
        satellite = self._satellite(simulation)
        satellite.current_hp = 2

        self._touch(simulation, satellite)

        self.assertFalse(satellite.currently_alive and satellite.current_hp > 0)

    def test_other_hulls_pass_through_satellites(self):
        for ship_name in ("Androsynth", "Spathi"):
            with self.subTest(ship=ship_name):
                simulation = self._simulation(ship_name)
                # Satellites launch on the first frame.
                simulation.step(actions={1: self.idle, 2: self.idle})
                satellite = self._satellite(simulation)

                self._touch(simulation, satellite)

                self.assertEqual(satellite.current_hp, satellite.start_hp)

    def test_blazer_bounces_off_a_satellite(self):
        simulation = self._simulation("Androsynth")
        simulation.step(actions={1: self.transform, 2: self.idle})
        satellite = self._satellite(simulation)
        chmmr, me = simulation.player2, simulation.player1
        out_x, out_y = wrapped_delta(chmmr.position, satellite.position)
        length = math.hypot(out_x, out_y)
        out_x, out_y = out_x / length, out_y / length
        # Just outside the satellite, flying in toward it: a blazer flies
        # along its nose, so the nose points in too.
        me.position = [satellite.position[0] + 30.0 * out_x, satellite.position[1] + 30.0 * out_y]
        me.velocity = [-60.0 * out_x, -60.0 * out_y]
        inward = math.degrees(math.atan2(-out_x, out_y)) % 360.0
        me.heading = round(inward / const.TURN_ANGLE) % const.SHIP_DIRECTIONS
        me.rotation = me.heading * const.TURN_ANGLE

        outward_speeds = []
        for _ in range(4):
            simulation.step(actions={1: self.idle, 2: self.idle})
            outward_speeds.append(me.velocity[0] * out_x + me.velocity[1] * out_y)

        self.assertLess(satellite.current_hp, satellite.start_hp)
        # It ends up moving back out, away from the satellite.
        self.assertGreater(max(outward_speeds), 40.0)
