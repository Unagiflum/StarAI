"""Standalone, Awesome-only adaptation of UQM's regular melee pilots."""

import random

import src.const as const
from src.Objects.Ships.catalog import SHIP_DEFINITIONS
from src.training.baseline.observation_view import ObservationView
from src.training.observation import encode_observation
from .cyborg import Frame
from .ships import TACTICS


class OriginalController:
    """One pilot with its own stream of draws, independent of battle physics."""

    def __init__(self, ship_name, seed):
        self.ship_name = ship_name
        self.tactic = TACTICS[ship_name]
        self.random = random.Random(seed)
        self.reset()

    def reset(self):
        # New hull in the same fight. Continue the stream across replacements.
        self.shield_age = 0

    @staticmethod
    def observe(ship, enemy, **kwargs):
        return encode_observation(ship, enemy, perception_delay=0, **kwargs)

    def decide(self, observation):
        frame = Frame(self.ship_name, ObservationView(observation), self.random)
        if self.ship_name == "Yehat" and frame.me.damage_shield_active:
            # Date actual payments by the observed cooldown, including a
            # refresh. The last paid tick ends before the next collision.
            paid = round(frame.me.raw("a2_timer") * const.FPS) == SHIP_DEFINITIONS["Yehat"].a2_wait
            self.shield_age = 1 if paid else self.shield_age + 1
        else:
            self.shield_age = 0
        frame.shield_age = self.shield_age
        self.tactic(frame)
        return frame.action()
