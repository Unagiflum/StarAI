"""Each ship's own repeat-key and perception delays (spec D2 and D3).

Computer-controlled ships use a repeat-key delay of 0 whatever the player's
setting, and a ship can be given its own perception delay.
"""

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
from src.Battle.battle_ai import BattleAIManager
from src.Battle.computer_control import prepare_computer_controlled_ship
from src.Objects.Ships.registry import create_ship
from src.resources import AssetManager
from src.training.baseline.arena import ArenaMatch, apply_arena_settings, new_arena_battle


class DelayLookupTests(unittest.TestCase):
    def test_a_ship_without_its_own_delays_follows_the_settings(self):
        ship = SimpleNamespace()
        with mock.patch.multiple(
            const, INPUT_REPEAT_DELAY_FRAMES=7, PERCEPTION_DELAY_FRAMES=4
        ):
            self.assertEqual(const.input_repeat_delay_for(ship), 7)
            self.assertEqual(const.perception_delay_for(ship), 4)
            ship.input_repeat_delay_frames = None
            ship.perception_delay_frames = None
            self.assertEqual(const.input_repeat_delay_for(ship), 7)
            self.assertEqual(const.perception_delay_for(ship), 4)

    def test_a_ships_own_delays_win(self):
        ship = SimpleNamespace(input_repeat_delay_frames=0, perception_delay_frames=9)
        with mock.patch.multiple(
            const, INPUT_REPEAT_DELAY_FRAMES=7, PERCEPTION_DELAY_FRAMES=4
        ):
            self.assertEqual(const.input_repeat_delay_for(ship), 0)
            self.assertEqual(const.perception_delay_for(ship), 9)


class RepeatDelayTests(unittest.TestCase):
    def setUp(self):
        self.resources = AssetManager()

    def held_turn_ready_after(self, ship, frames):
        ship.set_control_state("turn_right", True, frame_id=0)
        ship.process_controls(frame_id=0)
        ship.newly_pressed_controls.clear()
        return ship.control_ready("turn_right", frames)

    def test_a_new_ship_follows_the_players_setting(self):
        ship = create_ship("Earthling", 1, resources=self.resources)
        ship.initialize_in_battle([500.0, 500.0], 0)

        self.assertIsNone(ship.input_repeat_delay_frames)
        self.assertIsNone(ship.perception_delay_frames)
        with mock.patch.object(const, "INPUT_REPEAT_DELAY_FRAMES", 3):
            self.assertFalse(self.held_turn_ready_after(ship, 1))

    def test_a_computer_controlled_ship_repeats_at_once(self):
        ship = create_ship("Earthling", 1, resources=self.resources)
        ship.initialize_in_battle([500.0, 500.0], 0)
        prepare_computer_controlled_ship(ship)

        self.assertEqual(ship.input_repeat_delay_frames, const.AI_INPUT_REPEAT_DELAY_FRAMES)
        self.assertEqual(const.AI_INPUT_REPEAT_DELAY_FRAMES, 0)
        with mock.patch.object(const, "INPUT_REPEAT_DELAY_FRAMES", 3):
            self.assertTrue(self.held_turn_ready_after(ship, 1))

    def test_battles_give_only_computer_players_the_computer_delay(self):
        human = SimpleNamespace(name="Earthling", player=1, input_repeat_delay_frames=None)
        computer = SimpleNamespace(name="Spathi", player=2, input_repeat_delay_frames=None)
        simulation = SimpleNamespace(player1=human, player2=computer)
        manager = BattleAIManager({1: False, 2: True}, model_inference_available=False)

        manager.bind_round(simulation)

        self.assertIsNone(human.input_repeat_delay_frames)
        self.assertEqual(computer.input_repeat_delay_frames, 0)


class ArenaDelayTests(unittest.TestCase):
    def setUp(self):
        apply_arena_settings()

    def test_each_side_flies_its_own_perception_delay_and_the_computers_repeat_delay(self):
        simulation, _ = new_arena_battle(
            ArenaMatch(
                "Earthling",
                "Spathi",
                1,
                ship_perception_delay=0,
                opponent_perception_delay=10,
            )
        )
        first = simulation.player1

        self.assertEqual(first.perception_delay_frames, 0)
        self.assertEqual(simulation.player2.perception_delay_frames, 10)
        self.assertEqual(first.input_repeat_delay_frames, 0)
        self.assertEqual(simulation.player2.input_repeat_delay_frames, 0)

        # A replacement ship keeps its side's delays.
        first.current_hp = 0
        for _ in range(5):
            simulation.step(actions={1: {}, 2: {}})
            if simulation.player1 is not first:
                break
        self.assertIsNot(simulation.player1, first)
        self.assertEqual(simulation.player1.perception_delay_frames, 0)
        self.assertEqual(simulation.player1.input_repeat_delay_frames, 0)

    def test_without_its_own_delay_a_side_follows_the_process_setting(self):
        simulation, _ = new_arena_battle(ArenaMatch("Earthling", "Spathi", 1))

        self.assertIsNone(simulation.player1.perception_delay_frames)
        with mock.patch.object(const, "PERCEPTION_DELAY_FRAMES", 6):
            self.assertEqual(const.perception_delay_for(simulation.player1), 6)


if __name__ == "__main__":
    unittest.main()
