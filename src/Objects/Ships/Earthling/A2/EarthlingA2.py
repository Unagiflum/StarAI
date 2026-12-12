from src.Objects.Ships.ability import Ability
from src.Objects.Ships.catalog import ABILITY_DEFINITIONS
import pygame
import src.const as const
from src.toroidal import wrapped_delta, wrapped_distance


class EarthlingA2(Ability):
    # Point defense ignores the ship's own nukes for this many frames after
    # launch so it cannot shoot them down as they leave the gun. Afterwards a
    # nuke that turns back toward the ship can still be intercepted.
    OWN_NUKE_GRACE_FRAMES = const.FPS

    def __init__(self, parent, target=None):
        super().__init__("EarthlingA2", parent)
        definition = ABILITY_DEFINITIONS["EarthlingA2"]
        self.LASER_RANGE = definition.range
        self.configure_laser_colors(definition.colors)
        self.LASER_WIDTH = definition.stroke_width
        self.target = target
        self.end_position = [0, 0]
        self.position = self.configured_gun_position()
        self.previous_position = self.position.copy()
        if self.target:
            self.calculate_end_position()

    def _distance_to(self, target):
        return wrapped_distance(self.parent.position, target.position)

    def _is_in_range(self, target):
        return self._distance_to(target) <= self.LASER_RANGE

    def get_shots(self):
        valid_targets = []

        if (
            self.parent.opponent
            and self._is_in_range(self.parent.opponent)
            and self.parent.opponent.trackable
        ):
            valid_targets.append(self.parent.opponent)

        for obj, distance in self._targets_by_distance(self.parent.enemy_objects):
            if distance <= self.LASER_RANGE:
                valid_targets.append(obj)

        for obj, distance in self._targets_by_distance(self.parent.friendly_objects):
            if distance <= self.LASER_RANGE and not self._is_new_own_nuke(obj):
                valid_targets.append(obj)

        for obj, distance in self._targets_by_distance(self.parent.asteroids):
            if distance <= self.LASER_RANGE:
                valid_targets.append(obj)

        # Use the same explicit-target rules as the collision pass before
        # committing battery, including boarded marines and immune pulses.
        from src.Battle.collisions import laser_target_is_eligible

        valid_targets = [
            obj for obj in valid_targets
            if laser_target_is_eligible(self, obj, explicit=True)
        ]
        if not valid_targets:
            return None

        return [EarthlingA2(self.parent, target) for target in valid_targets]

    def _is_new_own_nuke(self, obj):
        if getattr(obj, "name", None) != "EarthlingA1":
            return False
        if getattr(obj, "parent", None) is not self.parent:
            return False
        duration = getattr(obj, "_duration", None)
        remaining = getattr(obj, "expiration_timer", None)
        if duration is None or remaining is None:
            return False
        return duration - remaining < self.OWN_NUKE_GRACE_FRAMES

    def _targets_by_distance(self, targets):
        return sorted(
            ((target, self._distance_to(target)) for target in targets),
            key=lambda item: item[1],
        )

    def calculate_end_position(self):
        self.position = self.configured_gun_position()
        dx, dy = wrapped_delta(self.position, self.target.position)
        self.end_position[0] = self.position[0] + dx
        self.end_position[1] = self.position[1] + dy

    def update_physics(self):
        self.position = self.configured_gun_position()

    def update(self):
        if not self.currently_alive:
            return False

        self.previous_position = self.position.copy()
        self.update_physics()
        self.expiration_timer -= 1
        return self.expiration_timer >= 0

    def draw(self, screen, scale_factor, translation, interp_t=0.0):
        from src.Battle.interpolation import (
            interpolated_position,
            interpolated_sprite_index,
        )

        parent_pos = interpolated_position(self.parent, interp_t)
        visual_idx = interpolated_sprite_index(self.parent, interp_t)
        visual_rotation = (
            visual_idx / const.VIDEO_FPS_MULTIPLIER * const.TURN_ANGLE
        )
        pos = self.configured_gun_position(
            rotation=visual_rotation, position=parent_pos
        )

        if not getattr(self, "intercepted", False):
            target_pos = interpolated_position(self.target, interp_t)
            dx, dy = wrapped_delta(pos, target_pos)
            draw_end_position = [
                pos[0] + dx,
                pos[1] + dy,
            ]
        else:
            end_offset = wrapped_delta(self.position, self.end_position)
            draw_end_position = [pos[0] + end_offset[0], pos[1] + end_offset[1]]

        screen_start_x = int((pos[0] + translation[0]) * scale_factor)
        screen_start_y = int((pos[1] + translation[1]) * scale_factor)
        screen_end_x = int((draw_end_position[0] + translation[0]) * scale_factor)
        screen_end_y = int((draw_end_position[1] + translation[1]) * scale_factor)
        view_rect = pygame.Rect(0, 0, const.SCREEN_HEIGHT, const.SCREEN_HEIGHT)

        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                start_x = screen_start_x + dx * const.ARENA_SIZE * scale_factor
                start_y = screen_start_y + dy * const.ARENA_SIZE * scale_factor
                end_x = screen_end_x + dx * const.ARENA_SIZE * scale_factor
                end_y = screen_end_y + dy * const.ARENA_SIZE * scale_factor

                if view_rect.clipline((start_x, start_y), (end_x, end_y)):
                    self.draw_aa_laser(
                        screen,
                        self.LASER_COLOR,
                        (const.SCREEN_LEFT + start_x, start_y),
                        (const.SCREEN_LEFT + end_x, end_y),
                        max(1, int(self.LASER_WIDTH * scale_factor)),
                    )
