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
from src.Battle.battle import BattleSimulation
from src.Battle.battle_entry import entry_duration_frames
from src.Battle.effects import BattleEffect
from src.Objects.Ships.registry import create_ship
from src.Objects.Space.space_obj import Asteroid, Planet
from src.audio import RecordingAudioService
from src.resources import AssetManager, HeadlessAssetManager
from src.training.baseline import arena
from src.training.contracts import TrainingAction
from src.training.event_ledger import BattleEventLedger
from src.training.observation import encode_observation


class TrainingGameplayTests(unittest.TestCase):
    def test_replacement_entry_and_asteroid_tracking_match_with_effects_on_and_off(self):
        from src.training.ppo.rollout import flies

        def display(rate):
            const.apply_display_settings(SimpleNamespace(
                video_frame_rate=rate,
                ship_crosshairs=const.SHIP_CROSSHAIRS,
                show_planet_gravity_marker=const.SHOW_PLANET_GRAVITY_MARKER,
            ))

        def flight(resources, effects):
            with mock.patch.object(arena, "_match_resources", return_value=resources):
                sim, _ = arena.new_arena_battle(arena.ArenaMatch("Yehat", "Earthling", 14))
            sim.set_visual_effects_enabled(effects)
            old = sim.player1
            old.current_hp = 0
            sim.step()
            entrant = sim.player1
            self.assertIsNot(entrant, old)
            self.assertEqual(entrant.visual_effects_enabled, effects)
            rock = sim.world.live_asteroids[0]
            rock.position = entrant.position.copy()
            rock.previous_position = rock.position.copy()
            frames = []
            for elapsed in range(entry_duration_frames() + 2):
                active = elapsed >= entry_duration_frames()
                self.assertEqual(flies(sim), active)
                self.assertEqual(entrant.current_hp, entrant.start_hp)
                sim.step(actions={1: TrainingAction.from_mask(1), 2: TrainingAction.from_mask(1)})
                self.assertEqual(entrant in rock.ships, active)
                frames.append((tuple(rock.position), tuple(rock.velocity), rock.current_sprite,
                               tuple(entrant.position), tuple(entrant.velocity), sim.rng.getstate()))
            return frames

        self.addCleanup(display, const.VIDEO_FPS)
        display(24)
        compact = flight(HeadlessAssetManager(), False)
        display(120)
        self.assertEqual(flight(AssetManager(), True), compact)

    def test_pkunk_audio_leaves_the_battle_random_sequence_unchanged(self):
        for sound in (True, False):
            with self.subTest(sound=sound):
                audio = RecordingAudioService(enabled=sound)
                ship = create_ship("Pkunk", 1, audio_service=audio)
                ship.rng = random.Random(739)
                ship.current_energy = 1
                state = ship.rng.getstate()
                ship.perform_action2()
                self.assertGreater(ship.current_energy, 1)
                self.assertEqual(ship.last_insult_index is not None, sound)
                self.assertEqual(ship.rng.getstate(), state)

    def test_compact_arena_and_game_match_frame_by_frame_during_combat(self):
        def display(rate):
            const.apply_display_settings(SimpleNamespace(
                video_frame_rate=rate,
                ship_crosshairs=const.SHIP_CROSSHAIRS,
                show_planet_gravity_marker=const.SHOW_PLANET_GRAVITY_MARKER,
            ))

        def replay(sim):
            # The two modes intentionally draw different spawns. Start both
            # at the same active frame, facing each other across the seam.
            sim.rng.seed(742)
            planet = Planet.create_center(sim.resources, sim.rng)
            rock = Asteroid(sim.resources, sim.rng)
            rock.set_planet(planet)
            rock.position = [3200, 1200]
            rock.previous_position = rock.position.copy()
            a, b = sim.player1, sim.player2
            a.animation_direction = 1
            a.initialize_in_battle([const.ARENA_SIZE - 100, 1200], 16)
            b.initialize_in_battle([650, 1200], 48)
            for ship in (a, b):
                ship.input_repeat_delay_frames = const.AI_INPUT_REPEAT_DELAY_FRAMES
                ship.set_planet(planet)
            sim.game_objects = [a, b, planet, rock]
            frames = []
            for frame in range(72):
                sim.step(actions={
                    1: TrainingAction.from_mask(4 if 12 <= frame < 28 else 0),
                    2: TrainingAction.from_mask(8 if frame == 0 else 0),
                })
                self.assertIs(sim.player1, a)
                self.assertIs(sim.player2, b)
                frames.append((
                    a.animation_frame, tuple(a.size),
                    tuple((tuple(s.position), tuple(s.velocity), s.heading, s.current_hp,
                           s.current_energy) for s in (a, b)),
                    tuple(encode_observation(s, enemy, frame_id=sim.frame_id,
                                             game_objects=sim.world, validate=False)
                          for s, enemy in ((a, b), (b, a))),
                ))
            self.assertLess(a.current_hp, a.start_hp)
            return frames

        self.addCleanup(display, const.VIDEO_FPS)
        match = arena.ArenaMatch("Slylandro", "Yehat", 7)
        with (
            mock.patch.object(arena, "_COMPACT_RESOURCES", HeadlessAssetManager()),
            mock.patch.object(arena, "_RESOURCES", None),
        ):
            training, _ = arena.new_arena_battle(match)
            expected = replay(training)
        for rate in (24, 48, 72, 96, 120):
            with self.subTest(rate=rate):
                display(rate)
                resources = AssetManager()
                game = BattleSimulation(
                    None,
                    create_ship(match.ship, 1, resources=resources),
                    create_ship(match.opponent, 2, resources=resources),
                    audio_service=RecordingAudioService(),
                    resources=resources,
                    seed=7,
                )
                for frame, actual in enumerate(replay(game)):
                    self.assertEqual(expected[frame], actual, msg=f"combat frame {frame + 1}")

    def create_simulation(self, trainee="Earthling", opponent="Earthling", seed=7):
        audio = RecordingAudioService()
        simulation = BattleSimulation(
            None,
            create_ship(trainee, 1, audio_service=audio),
            create_ship(opponent, 2, audio_service=audio),
            audio_service=audio,
            rng=random.Random(seed),
            include_stars=False,
            training_event_ledger=BattleEventLedger(),
        )
        return simulation, audio

    def test_training_death_immediately_respawns_without_stopping_music(self):
        simulation, audio = self.create_simulation()
        old_trainee = simulation.player1
        surviving_opponent = simulation.player2
        old_trainee.current_hp = 0

        state = simulation.step(actions={1: {}, 2: {}})

        self.assertEqual(state["training_episode_deaths"], (1,))
        self.assertIsNot(simulation.player1, old_trainee)
        self.assertIs(simulation.player2, surviving_opponent)
        self.assertGreater(simulation.player1.current_hp, 0)
        self.assertTrue(simulation.player1.currently_alive)
        self.assertIs(simulation.player1.opponent, surviving_opponent)
        self.assertIs(surviving_opponent.opponent, simulation.player1)
        self.assertNotIn(old_trainee, simulation.world.objects)
        self.assertTrue(any(isinstance(obj, BattleEffect) for obj in simulation.world))
        operation_names = [operation[0] for operation in audio.operations]
        self.assertIn("play_effect", operation_names)
        self.assertNotIn("stop_music", operation_names)
        self.assertNotIn("play_victory_ditty", operation_names)

    def test_training_pkunk_uses_normal_immediate_respawn(self):
        simulation, _audio = self.create_simulation(trainee="Pkunk")
        old_pkunk = simulation.player1
        old_pkunk.attempt_rebirth = mock.Mock(return_value=True)
        old_pkunk.current_hp = 0

        simulation.step(actions={1: {}, 2: {}})

        old_pkunk.attempt_rebirth.assert_not_called()
        self.assertIsNot(simulation.player1, old_pkunk)
        self.assertEqual(simulation.training_episode_deaths, (1,))

    def _rebirth_timeline(self, simulation, pkunk):
        """Frames from death to wreck hidden, to rebirth, to controllable."""
        pkunk.attempt_rebirth = mock.Mock(return_value=True)
        for _ in range(3):
            simulation.step(actions={1: {}, 2: {}})
        pkunk.current_hp = 0
        start = simulation.frame_id
        hidden = reborn = None
        for _ in range(300):
            simulation.step(actions={1: {}, 2: {}})
            elapsed = simulation.frame_id - start
            if hidden is None and pkunk not in simulation.world.objects:
                hidden = elapsed
            if reborn is None and pkunk.currently_alive:
                reborn = elapsed
            entry = simulation.entry
            if reborn is not None and (entry is None or pkunk not in entry.entering_ships):
                return hidden, reborn, elapsed
        self.fail("the Pkunk was not reborn")

    def test_training_pkunk_rebirth_matches_a_real_battle(self):
        audio = RecordingAudioService()
        real = BattleSimulation(
            None,
            create_ship("Pkunk", 1, audio_service=audio),
            create_ship("Earthling", 2, audio_service=audio),
            audio_service=audio,
            rng=random.Random(5),
            include_stars=False,
        )
        training, _audio = self.create_simulation(trainee="Pkunk", seed=5)
        training.enable_training_rebirth()

        real_timeline = self._rebirth_timeline(real, real.player1)
        training_pkunk = training.player1
        training_timeline = self._rebirth_timeline(training, training_pkunk)

        self.assertEqual(training_timeline, real_timeline)
        hidden, reborn, _controllable = training_timeline
        self.assertEqual(reborn - hidden, const.PKUNK_REBIRTH_PAUSE_FRAMES)
        self.assertIs(training.player1, training_pkunk)
        self.assertEqual(training_pkunk.current_hp, training_pkunk.max_hp)
        self.assertEqual(training_pkunk.current_energy, training_pkunk.max_energy)

    def test_training_trainee_rebirth_is_not_a_death_and_keeps_its_opponent(self):
        simulation, _audio = self.create_simulation(trainee="Pkunk")
        simulation.enable_training_rebirth()
        pkunk = simulation.player1
        opponent = simulation.player2
        pkunk.attempt_rebirth = mock.Mock(return_value=True)
        pkunk.current_hp = 0

        state = simulation.step(actions={1: {}, 2: {}})

        pkunk.attempt_rebirth.assert_called_once_with()
        self.assertEqual(state["training_episode_deaths"], ())
        self.assertIs(simulation.player1, pkunk)
        self.assertIs(simulation.player2, opponent)
        self.assertFalse(pkunk.currently_alive)
        self.assertTrue(simulation.training_rebirth_pending)
        self.assertTrue(simulation.training_ship_absent(1))
        self.assertFalse(simulation.training_ship_absent(2))

    def test_training_opponent_pkunk_rebirth_skips_the_replacement_pause(self):
        simulation, _audio = self.create_simulation(opponent="Pkunk")
        simulation.enable_training_rebirth()
        trainee = simulation.player1
        pkunk = simulation.player2
        pkunk.attempt_rebirth = mock.Mock(return_value=True)
        pkunk.current_hp = 0
        pkunk.last_lethal_damage_source = SimpleNamespace(parent=trainee)

        state = simulation.step(actions={1: {}, 2: {}})

        self.assertEqual(state["training_episode_deaths"], ())
        self.assertEqual(state["training_episode_kills"], ())
        self.assertFalse(state["training_opponent_absent"])
        self.assertIs(simulation.player2, pkunk)
        self.assertTrue(simulation.training_ship_absent(2))

    def test_training_pkunk_failed_rebirth_roll_respawns_normally(self):
        simulation, _audio = self.create_simulation(trainee="Pkunk")
        simulation.enable_training_rebirth()
        old_pkunk = simulation.player1
        old_pkunk.attempt_rebirth = mock.Mock(return_value=False)
        old_pkunk.current_hp = 0

        state = simulation.step(actions={1: {}, 2: {}})

        old_pkunk.attempt_rebirth.assert_called_once_with()
        self.assertEqual(state["training_episode_deaths"], (1,))
        self.assertIsNot(simulation.player1, old_pkunk)
        for _ in range(entry_duration_frames()):
            self.assertTrue(simulation.training_ship_absent(1))
            simulation.step()
        self.assertFalse(simulation.training_ship_absent(1))

    def test_opponent_death_during_trainee_rebirth_keeps_the_trainee(self):
        simulation, _audio = self.create_simulation(trainee="Pkunk")
        simulation.enable_training_rebirth()
        pkunk = simulation.player1
        old_opponent = simulation.player2
        pkunk.attempt_rebirth = mock.Mock(return_value=True)
        pkunk.current_hp = 0
        simulation.step(actions={1: {}, 2: {}})
        old_opponent.current_hp = 0

        state = simulation.step(actions={1: {}, 2: {}})

        self.assertEqual(state["training_episode_deaths"], (2,))
        self.assertIs(simulation.player1, pkunk)
        self.assertIsNot(simulation.player2, old_opponent)
        self.assertTrue(simulation.training_ship_absent(1))

    def test_training_kill_requires_trainee_owned_lethal_source(self):
        simulation, _audio = self.create_simulation()
        trainee = simulation.player1
        old_opponent = simulation.player2
        old_opponent.current_hp = 0
        old_opponent.last_lethal_damage_source = SimpleNamespace(parent=trainee)

        state = simulation.step(actions={1: {}, 2: {}})

        self.assertEqual(state["training_episode_kills"], (1,))
        self.assertEqual(state["training_episode_deaths"], (2,))

    def test_opponent_respawn_waits_for_three_targetless_seconds(self):
        simulation, _audio = self.create_simulation()
        trainee = simulation.player1
        trainee.position = [1000.0, 1000.0]
        trainee.previous_position = trainee.position.copy()
        trainee.velocity = [0.0, 0.0]
        trainee.current_hp = 1000
        old_opponent = simulation.player2
        old_opponent.current_hp = 0
        old_opponent.last_lethal_damage_source = SimpleNamespace(parent=trainee)

        death_state = simulation.step(actions={1: {}, 2: {}})
        replacement = simulation.player2

        self.assertTrue(death_state["training_opponent_absent"])
        self.assertFalse(replacement.currently_alive)
        self.assertNotIn(replacement, simulation.world.objects)
        self.assertIsNone(trainee.opponent)

        for _ in range(const.TRAINING_POST_OPPONENT_DEATH_FRAMES - 1):
            state = simulation.step(actions={1: {}, 2: {}})

        self.assertTrue(state["training_opponent_absent"])
        completion = simulation.step(actions={1: {}, 2: {}})
        self.assertFalse(completion["training_opponent_absent"])
        self.assertTrue(completion["training_post_death_completed"])
        self.assertTrue(replacement.currently_alive)
        self.assertIn(replacement, simulation.world.objects)
        self.assertIs(trainee.opponent, replacement)
        self.assertIs(replacement.opponent, trainee)

    def test_opponent_self_destruct_does_not_credit_trainee_kill(self):
        simulation, _audio = self.create_simulation(opponent="Shofixti")
        old_opponent = simulation.player2
        old_opponent.current_hp = 0
        old_opponent.last_lethal_damage_source = SimpleNamespace(
            name="ShofixtiA2",
            parent=old_opponent,
        )

        state = simulation.step(actions={1: {}, 2: {}})

        self.assertEqual(state["training_episode_kills"], ())
        self.assertEqual(state["training_episode_deaths"], (2,))

    def test_planet_death_counts_without_trainee_kill(self):
        simulation, _audio = self.create_simulation()
        old_trainee = simulation.player1
        old_trainee.current_hp = 0
        old_trainee.last_lethal_damage_source = SimpleNamespace(name="Planet")

        state = simulation.step(actions={1: {}, 2: {}})

        self.assertEqual(state["training_episode_kills"], ())
        self.assertEqual(state["training_episode_deaths"], (1,))

    def test_training_chmmr_satellite_spawn_is_resolved_before_first_step(self):
        simulation, _audio = self.create_simulation(trainee="Chmmr", seed=11)

        satellites = [
            obj
            for obj in simulation.world
            if getattr(obj, "name", None) == "ChmmrSatellite"
            and getattr(obj, "parent", None) is simulation.player1
        ]

        self.assertTrue(simulation.player1._satellites_spawned)
        self.assertLessEqual(len(satellites), 3)
        self.assertEqual(simulation.player1.drain_spawned_objects(), [])
        simulation.player1.update()
        self.assertEqual(simulation.player1.drain_spawned_objects(), [])
        self.assertEqual(simulation.frame_id, 0)


if __name__ == "__main__":
    unittest.main()
