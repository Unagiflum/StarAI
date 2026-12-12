import os
import importlib
import math
import unittest
from unittest import mock


os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

pygame.init()
pygame.display.set_mode((1, 1))

import src.const as const
from src.Battle.battle import BattleSimulation
from src.Battle.battle_aftermath import (
    AftermathState,
    PendingRebirth,
    aftermath_camera_targets,
    release_dead_opponents,
    restore_reborn_opponents,
)
from src.Battle.world import World
from src.Objects.Ships.ability import Ability
from src.Objects.Ships.catalog import SHIP_DEFINITIONS
from src.Objects.Ships.Chenjesu.A2.ChenjesuA2 import ChenjesuA2
from src.Objects.Ships.registry import create_ship
from src.audio import RecordingAudioService


class LongDurationRecordingAudioService(RecordingAudioService):
    def play_effect(self, path, volume=const.SOUND_EFFECT_VOLUME):
        super().play_effect(path, volume)
        return 999.0


class PkunkRebirthTests(unittest.TestCase):
    def test_hud_indicator_reports_current_rebirth_chance(self):
        ship = create_ship("Pkunk", 1)

        self.assertEqual(ship.hud_indicator_color, (0, 255, 0))
        self.assertEqual(
            ship.hud_indicator_size,
            SHIP_DEFINITIONS["Pkunk"].circle_size,
        )
        self.assertEqual(ship.hud_indicator_gap, 3)
        self.assertEqual(ship.hud_indicator_style, "heart")
        self.assertEqual(ship.hud_indicator_fraction, 0.7)

        ship.rebirth_count = 2
        self.assertAlmostEqual(ship.hud_indicator_fraction, 0.175)

    def test_both_pilots_see_the_rebirth_chance(self):
        from src.training.contracts import OBSERVATION_FIELD_NAMES
        from src.training.observation import encode_observation

        pkunk = create_ship("Pkunk", 1)
        pkunk.initialize_in_battle([500, 500], 0)
        enemy = create_ship("Earthling", 2)
        enemy.initialize_in_battle([800, 800], 0)
        own = OBSERVATION_FIELD_NAMES.index("context.self_rebirth_chance")
        theirs = OBSERVATION_FIELD_NAMES.index("context.enemy_rebirth_chance")

        for rebirths, chance in ((0, 0.7), (1, 0.35)):
            pkunk.rebirth_count = rebirths
            self.assertAlmostEqual(encode_observation(pkunk, enemy, frame_id=1)[own], chance)
            self.assertAlmostEqual(encode_observation(enemy, pkunk, frame_id=1)[theirs], chance)
            self.assertEqual(encode_observation(enemy, pkunk, frame_id=1)[own], 0.0)

    def test_rebirth_restores_opponent_for_all_tracking_ability_types(self):
        pkunk = create_ship("Pkunk", 1)
        chenjesu = create_ship("Chenjesu", 2)
        pkunk.opponent = chenjesu
        chenjesu.opponent = pkunk
        dogi = ChenjesuA2(chenjesu)
        abilities = [
            Ability("EarthlingA1", chenjesu),
            Ability("ArilouA1", chenjesu),
            Ability("KzerZaA2", chenjesu),
            dogi,
        ]
        world = World([pkunk, chenjesu, *abilities])

        release_dead_opponents(world, [pkunk])

        self.assertTrue(all(ability.opponent is None for ability in abilities))

        pkunk.complete_rebirth()
        restore_reborn_opponents(world, [pkunk])

        self.assertTrue(all(ability.opponent is pkunk for ability in abilities))
        dogi.launch_frames_remaining = 0
        dogi.update()
        self.assertAlmostEqual(math.hypot(*dogi.velocity), dogi.speed)

    def test_rebirth_chance_uses_configured_decay_after_each_success(self):
        ship = create_ship("Pkunk", 1)
        self.assertEqual(ship.initial_rebirth_chance, 0.7)
        self.assertEqual(ship.rebirth_chance_decay, 0.5)
        ship.audio_service = RecordingAudioService()
        ship.rng = mock.Mock()
        ship.rng.random.side_effect = [0.69, 0.34, 0.17]

        chances = []
        for _ in range(3):
            chances.append(ship.current_rebirth_chance)
            ship.current_hp = 0
            self.assertTrue(ship.attempt_rebirth())
            self.assertEqual(ship.current_hp, 0)
            ship.complete_rebirth()

        for actual, expected in zip(chances, [0.7, 0.35, 0.175]):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(ship.rebirth_count, 3)
        self.assertEqual(ship.current_hp, ship.max_hp)
        self.assertEqual(
            [operation[0] for operation in ship.audio_service.operations],
            ["play_effect"] * 3,
        )
        self.assertEqual(
            ship.audio_service.operations[0][1].name,
            "Pkunk-rebirth.wav",
        )

    def test_successful_rebirth_restores_full_battery(self):
        ship = create_ship("Pkunk", 1)
        ship.current_hp = 0
        ship.current_energy = 1
        ship.energy_timer = 7
        ship.audio_service = RecordingAudioService()

        ship.complete_rebirth()

        self.assertEqual(ship.current_energy, ship.max_energy)
        self.assertEqual(ship.energy_timer, 0)

    def test_failed_roll_does_not_restore_ship_or_play_sound(self):
        ship = create_ship("Pkunk", 1)
        ship.current_hp = 0
        ship.audio_service = RecordingAudioService()
        ship.rng = mock.Mock()
        ship.rng.random.return_value = 0.75

        self.assertFalse(ship.attempt_rebirth())

        self.assertEqual(ship.current_hp, 0)
        self.assertEqual(ship.rebirth_count, 0)
        self.assertEqual(ship.audio_service.operations, [])

    def test_battle_rebirth_repositions_ship_and_starts_entry(self):
        ship = create_ship("Pkunk", 1)
        opponent = create_ship("Earthling", 2)
        ship.current_hp = 0
        ship.position = [100, 100]
        opponent.position = [4000, 4000]
        audio = LongDurationRecordingAudioService()
        rng = mock.Mock()
        rng.random.return_value = 0
        rng.randint.return_value = 7
        rng.uniform.return_value = 0
        ship.audio_service = audio
        ship.rng = rng

        simulation = BattleSimulation.__new__(BattleSimulation)
        simulation.player1 = ship
        simulation.player2 = opponent
        simulation.world = World([ship, opponent])
        simulation.frame_id = 20
        simulation.aftermath = None
        simulation.sound_enabled = True
        simulation.audio = audio
        simulation.rng = rng
        simulation.entry = None
        simulation.entry_animations_enabled = True
        simulation.needs_selection = False

        battle_module = importlib.import_module("src.Battle.battle")
        with mock.patch.object(
            battle_module,
            "random_position_away_from",
            return_value=(2000, 2500),
        ):
            simulation._update_aftermath()

            self.assertEqual(ship.current_hp, 0)
            self.assertFalse(ship.currently_alive)
            self.assertIsNone(simulation.entry)
            self.assertIsNotNone(simulation.aftermath)
            self.assertEqual(
                aftermath_camera_targets(
                    simulation.aftermath,
                    ship,
                    opponent,
                    simulation.frame_id,
                ),
                [opponent, ship],
            )
            final_death_frame = max(
                item.frame
                for item in simulation.aftermath.pending_explosions
                if item.ship is ship
            )

            while (
                simulation.aftermath is not None
                and ship in simulation.aftermath.pending_rebirths
            ):
                simulation.frame_id += 1
                simulation._update_aftermath()
                if simulation.aftermath is not None:
                    self.assertEqual(
                        aftermath_camera_targets(
                            simulation.aftermath,
                            ship,
                            opponent,
                            simulation.frame_id,
                        ),
                        [opponent, ship],
                    )

        self.assertEqual(ship.position, [2000, 2500])
        self.assertEqual(ship.heading, 7)
        self.assertEqual(ship.current_hp, ship.max_hp)
        self.assertTrue(ship.currently_alive)
        self.assertFalse(ship.trackable)
        self.assertIsNone(simulation.aftermath)
        self.assertEqual(simulation.entry.entering_ships, (ship,))
        self.assertEqual(
            simulation.entry.trail_styles,
            {ship: ship.rebirth_entry_trail_style()},
        )
        self.assertEqual(
            simulation.frame_id,
            final_death_frame + const.PKUNK_REBIRTH_PAUSE_FRAMES,
        )
        played_effects = [
            operation[1].name
            for operation in audio.operations
            if operation[0] == "play_effect"
        ]
        self.assertEqual(played_effects[0], "shipdies.wav")
        self.assertEqual(played_effects[-2:], ["shipdies.wav", "Pkunk-rebirth.wav"])
        self.assertFalse(any(
            operation[0] == "play_victory_ditty"
            for operation in audio.operations
        ))

    def test_controls_held_through_rebirth_reach_the_reborn_ship(self):
        ship = create_ship("Pkunk", 1)
        opponent = create_ship("Earthling", 2)
        ship.position = [100, 100]
        opponent.position = [4000, 4000]
        audio = LongDurationRecordingAudioService()
        rng = mock.Mock()
        rng.random.return_value = 0
        rng.randint.return_value = 7
        rng.uniform.return_value = 0
        ship.audio_service = audio
        ship.rng = rng

        battle_module = importlib.import_module("src.Battle.battle")
        simulation = BattleSimulation.__new__(BattleSimulation)
        simulation.player1 = ship
        simulation.player2 = opponent
        simulation.world = World([ship, opponent])
        simulation.frame_id = 20
        simulation.aftermath = None
        simulation.sound_enabled = True
        simulation.audio = audio
        simulation.rng = rng
        simulation.entry = None
        simulation.entry_animations_enabled = True
        simulation.needs_selection = False
        simulation.settings = {
            f"Player {player}: {control}": f"{player}-{control}"
            for player in (1, 2)
            for control in battle_module.CONTROL_NAMES
        }
        simulation.key_states = simulation._initial_key_states()

        # The AI holds the same keys before, through and after the death.
        held = {"forward": True, "left": True, "action1": True}
        simulation.apply_actions({1: held})
        self.assertTrue(ship.thrust_active)
        ship.current_hp = 0

        with mock.patch.object(
            battle_module,
            "random_position_away_from",
            return_value=(2000, 2500),
        ):
            simulation._update_aftermath()
            while (
                simulation.aftermath is not None
                and ship in simulation.aftermath.pending_rebirths
            ):
                simulation.frame_id += 1
                simulation.apply_actions({1: held})
                simulation._update_aftermath()

        self.assertTrue(ship.currently_alive)
        simulation.apply_actions({1: held})

        self.assertTrue(ship.thrust_active)
        self.assertTrue(ship.turn_left_active)
        self.assertTrue(ship.action1_active)
        self.assertFalse(ship.turn_right_active)
        self.assertFalse(ship.action2_active)

    def test_round_start_preserves_rebirth_chance_when_reset_is_disabled(self):
        ship = create_ship("Pkunk", 1)
        ship.rebirth_count = 3

        ship.on_round_started()

        self.assertEqual(ship.rebirth_count, 3)
        self.assertAlmostEqual(ship.current_rebirth_chance, 0.0875)

    def test_preserved_winner_keeps_rebirth_chance_for_next_opponent(self):
        ship = create_ship("Pkunk", 1)
        first_opponent = create_ship("Earthling", 2)
        simulation = BattleSimulation(
            None,
            ship,
            first_opponent,
            audio_service=RecordingAudioService(),
            include_stars=False,
        )
        ship.rebirth_count = 2
        next_opponent = create_ship("Vux", 2)

        simulation.select_next_round((ship, next_opponent))

        self.assertIs(simulation.player1, ship)
        self.assertIs(ship.opponent, next_opponent)
        self.assertEqual(ship.rebirth_count, 2)
        self.assertAlmostEqual(ship.current_rebirth_chance, 0.175)

    def test_staggered_pending_rebirth_does_not_count_as_a_win(self):
        first = create_ship("Pkunk", 1)
        second = create_ship("Pkunk", 2)
        first.rebirth_count = 2
        second.rebirth_count = 1
        first.current_hp = 0
        second.current_hp = 0
        first.currently_alive = False
        second.currently_alive = False

        simulation = BattleSimulation.__new__(BattleSimulation)
        simulation.player1 = first
        simulation.player2 = second
        simulation.world = World([])
        simulation.frame_id = const.PKUNK_REBIRTH_PAUSE_FRAMES
        simulation.aftermath = AftermathState(
            started_frame=0,
            latest_death_frame=0,
            pending_rebirths={
                first: PendingRebirth(first, ready_frame=simulation.frame_id),
                second: PendingRebirth(
                    second,
                    ready_frame=(
                        simulation.frame_id + const.PKUNK_REBIRTH_PAUSE_FRAMES
                    ),
                ),
            },
        )
        simulation.entry = None
        simulation.entry_animations_enabled = False
        simulation.audio = RecordingAudioService()
        simulation.rng = mock.Mock()
        simulation.rng.randint.return_value = 0
        simulation.rng.uniform.return_value = 0

        simulation._complete_ready_rebirths()

        self.assertTrue(first.currently_alive)
        self.assertEqual(first.rebirth_count, 2)
        self.assertEqual(set(simulation.aftermath.pending_rebirths), {second})


if __name__ == "__main__":
    unittest.main()
