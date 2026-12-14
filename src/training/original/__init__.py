"""Standalone, Awesome-only adaptation of UQM's regular melee pilots."""

import random

from src.training.baseline.observation_view import ObservationView
from src.training.observation import encode_observation
from .cyborg import Frame, Memory
from .ships import TACTICS


class OriginalController:
    """One pilot with its own stream of draws, independent of battle physics."""

    def __init__(self, ship_name, seed):
        self.ship_name = ship_name
        self.tactic = TACTICS[ship_name]
        self.random = random.Random(seed)
        self.reset()

    @classmethod
    def for_player(cls, ship_name, seed, player):
        """Use the same side-specific stream in live and headless play."""
        return cls(ship_name, f"original|{seed}|{player}")

    def reset(self):
        # New hull in the same fight. Continue the stream across replacements.
        self.memory = Memory()

    @staticmethod
    def observe(ship, enemy, **kwargs):
        return encode_observation(ship, enemy, perception_delay=0, **kwargs)

    def decide(self, observation):
        frame = Frame(self.ship_name, ObservationView(observation), self.random, self.memory)
        self.tactic(frame)
        return frame.action()
