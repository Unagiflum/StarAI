from src.Objects.Ships.ability import Ability
from src.Objects.Ships.launch_geometry import direction_vector
from src.Objects.Ships.projectile_motion import SPEED_CURVES


class EarthlingA1(Ability):
    def __init__(self, parent):
        super().__init__("EarthlingA1", parent)
        self.place_self()

    def place_self(self):
        self.launch_from_gun()

    def update_heading(self):
        self.speed = SPEED_CURVES[self.name][self._duration - self.expiration_timer]
        super().update_heading()
        # The generic tracker only resets velocity with a visible target.
        if not self._live_trackable_opponent():
            dx, dy = direction_vector(self.rotation)
            self.velocity = [dx * self.speed, dy * self.speed]
