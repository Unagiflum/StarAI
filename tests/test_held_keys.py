"""Keys held through a new ship, a rebirth or the resume countdown."""

from types import SimpleNamespace
import unittest

import pygame

from src.Battle.battle import held_key_changes
from src.Battle.battle_ai import BattleAIManager

SETTINGS = {
    "Player 1: Forward": 10,
    "Player 1: Left": 11,
    "Player 1: Right": 12,
    "Player 1: Action 1": 13,
    "Player 1: Action 2": 14,
    "Player 2: Forward": 20,
    "Player 2: Left": 21,
    "Player 2: Right": 22,
    "Player 2: Action 1": 23,
    "Player 2: Action 2": 24,
}


def _simulation(held=()):
    return SimpleNamespace(
        settings=dict(SETTINGS),
        key_states={key: key in held for key in SETTINGS.values()},
    )


def _keyboard(*keys):
    pressed = [False] * 64
    for key in keys:
        pressed[key] = True
    return pressed


class HeldKeyTests(unittest.TestCase):
    def setUp(self):
        self.humans = BattleAIManager({1: False, 2: False})

    def test_a_key_held_through_a_reset_is_pressed_again(self):
        changes = held_key_changes(_simulation(), self.humans, pressed=_keyboard(10, 13, 22))
        self.assertEqual(changes, [(10, True), (13, True), (22, True)])

    def test_nothing_for_keys_already_held_or_not_held(self):
        changes = held_key_changes(_simulation(held=(10,)), self.humans, pressed=_keyboard(10))
        self.assertEqual(changes, [])
        self.assertEqual(held_key_changes(_simulation(), self.humans, pressed=_keyboard()), [])

    def test_this_frames_events_count(self):
        simulation = _simulation()
        # Pressed this frame: already on its way, so not pressed twice.
        self.assertEqual(held_key_changes(simulation, self.humans, [(10, True)], _keyboard(10)), [])
        # A tap within the frame (pressed, then released) is left alone.
        self.assertEqual(held_key_changes(simulation, self.humans, [(11, True), (11, False)], _keyboard()), [])

    def test_ai_players_keys_are_left_alone(self):
        manager = BattleAIManager({1: True, 2: False})
        changes = held_key_changes(_simulation(), manager, pressed=_keyboard(10, 20))
        self.assertEqual(changes, [(20, True)])

    def test_old_system_key_bindings_never_become_held_flight_controls(self):
        simulation = _simulation()
        held = {}
        for name, key in (("Left", pygame.K_ESCAPE), ("Right", pygame.K_F1), ("Forward", pygame.K_F10)):
            simulation.settings[f"Player 1: {name}"] = key
            simulation.key_states[key] = False
            held[key] = True
        self.assertEqual(held_key_changes(simulation, self.humans, pressed=held), [])

    def test_keys_beyond_the_keyboard_state_count_as_released(self):
        simulation = _simulation()
        simulation.settings["Player 1: Forward"] = 1000
        simulation.key_states[1000] = False
        self.assertEqual(held_key_changes(simulation, self.humans, pressed=_keyboard()), [])


if __name__ == "__main__":
    unittest.main()
