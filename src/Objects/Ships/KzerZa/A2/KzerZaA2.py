from dataclasses import replace
import math

import pygame

import src.const as const
from src.Battle.collision_physics import separate_from_static_body
from src.collision_capabilities import ProjectileContactPolicy
from src.Objects.Ships.ability import (
    Ability,
    ABILITIES_DATA,
    SPECIAL_OBJECT_AREA_IMMUNITIES,
)
from src.Objects.Ships.KzerZa.A2.KzerZaA2Laser import KzerZaA2Laser
from src.Objects.Ships.catalog import ABILITY_DEFINITIONS
from src.training import event_ledger
from src.toroidal import wrapped_delta


class KzerZaA2(Ability):
    # Fighters are removed with their dead carrier, like every other weapon.
    # UQM lets them fight on, but their harm could then be credited to no ship.
    LAUNCHING = "launching"
    ATTACKING = "attacking"
    RETURNING = "returning"
    OFF_STATION_WAIT = 2
    COLLIDING_SPECIAL_OBJECTS = {"ChenjesuA2", "OrzA3"}

    def __init__(
        self,
        parent,
        launch_angle=None,
        formation_index=0,
        gun_location=None,
        *,
        formation_direction=1,
    ):
        super().__init__("KzerZaA2", parent)
        self.area_damage_capabilities = replace(
            self.area_damage_capabilities,
            immune_to_sources=SPECIAL_OBJECT_AREA_IMMUNITIES,
        )
        self.special_object_collision_capabilities = replace(
            self.special_object_collision_capabilities,
            projectile_contact_policy=ProjectileContactPolicy.FRAGILE,
        )
        self.physical_collision_capabilities = replace(
            self.physical_collision_capabilities,
            is_fragile=True,
        )
        data = ABILITIES_DATA["KzerZaA2"]
        laser_definition = ABILITY_DEFINITIONS["KzerZaA2Laser"]
        fighter_sounds = self._load_fighter_sounds(data["file_path"])
        self.launch_sound = fighter_sounds["launch"]
        self.laser_sound = fighter_sounds["laser"]
        self.return_sound = fighter_sounds["return"]

        self.one_way_flight = data["one_way_flight"]
        self.launch_time = data.get("launch_time", 0)
        self.mass = data.get("mass", 0)
        self.weapon_wait = data["weapon_wait"]
        self.laser_offset = data["offset"]
        self.laser_range = laser_definition.range
        self.track_directions = data["track_directions"]

        configured_location, configured_direction = self.configured_gun()
        self.launch_from_gun(
            gun_location=gun_location or configured_location,
            relative_direction=(
                configured_direction if launch_angle is None else launch_angle
            ),
            inherit_parent_velocity=False,
        )
        self.mode = self.LAUNCHING
        self.launch_timer = self.launch_time
        self.attack_elapsed = 0
        # UQM reuses its initial tracking delay as the fighter's initial
        # weapon cooldown, then advances that cooldown every active frame.
        self.weapon_timer = self.launch_time
        self.off_station_frames = 0
        self.formation_index = formation_index
        self.formation_direction = -1 if formation_direction < 0 else 1
        self.spawned_objects = []
        self.planet_avoidance = None
        self._crew_loss_recorded = False
        self._crew_recovered = False
        self.jitter_angle_toggle = self.rng.choice([True, False])
        self.jitter_dist_toggle = self.rng.choice([True, False])
        self.steering_tie_direction = self.rng.choice((-1, 1))

    def update(self):
        if not self.currently_alive:
            return False

        if self.current_hp <= 0:
            self.record_crew_loss()
            self.currently_alive = False
            return False
        if self.expiration_timer <= 0:
            self.record_crew_loss(
                loss_reason=event_ledger.LAUNCHED_CREW_LOSS_TIMER_EXPIRATION,
            )
            self.currently_alive = False
            return False
        self.previous_position = self.position.copy()

        if self.mode == self.LAUNCHING:
            if self.planet_avoidance is not None:
                angle = math.radians(self.rotation)
                dest = [
                    self.position[0] + math.sin(angle) * 1000,
                    self.position[1] - math.cos(angle) * 1000,
                ]
                self._move_around_planet(dest)
            else:
                self.update_physics()

            self.launch_timer -= 1
            if self.launch_timer <= 0:
                target = self._live_trackable_opponent()
                self.mode = self.ATTACKING if target else self.RETURNING
            return self._finish_active_frame()

        self.attack_elapsed += 1
        if self.weapon_timer > 0:
            self.weapon_timer -= 1
        if self.rng.random() < 0.20:
            if self.rng.choice([True, False]):
                self.jitter_angle_toggle = not self.jitter_angle_toggle
            else:
                self.jitter_dist_toggle = not self.jitter_dist_toggle

        target = self._live_trackable_opponent()
        parent_alive = self._parent_alive()

        if not parent_alive:
            if target:
                self.mode = self.ATTACKING
            else:
                self.off_station_frames = 0
                self.velocity = [0.0, 0.0]
                return self._finish_active_frame()
        elif self.expiration_timer < self.one_way_flight:
            self.mode = self.RETURNING
        elif target:
            self.mode = self.ATTACKING
        else:
            self.mode = self.RETURNING

        destination = self._destination(target)
        if destination is None:
            self.off_station_frames = 0
            self.velocity = [0.0, 0.0]
            return self._finish_active_frame()

        if self.planet_avoidance is not None:
            self._move_around_planet(destination)
        else:
            self._move_toward(destination)

        self._update_weapon(target, destination)
        return self._finish_active_frame()

    def _finish_active_frame(self):
        self.expiration_timer -= 1
        return self.currently_alive and self.current_hp > 0

    def _destination(self, target):
        if self.mode == self.RETURNING:
            return self.parent.position.copy() if self._parent_alive() else None
        if target is None:
            return None

        flank_destinations = [self._attack_position(target, side) for side in (90, 270)]
        flank_distances = [
            sum(
                component * component
                for component in wrapped_delta(self.position, position)
            )
            for position in flank_destinations
        ]
        if math.isclose(flank_distances[0], flank_distances[1]):
            flank_index = 0 if self.steering_tie_direction > 0 else 1
        else:
            flank_index = min(range(2), key=flank_distances.__getitem__)
        destination = flank_destinations[flank_index]

        # SpecialObjects may share a flank. Fan them out around its center instead of
        # assigning every other special_object to the far side of the target.
        spread_slot = self.formation_index % 13
        spread_index = (spread_slot + 1) // 2
        spread = (
            spread_index
            * (5 if spread_slot % 2 else -5)
            * self.formation_direction
        )
        if spread == 0:
            return destination

        side = 90 if destination is flank_destinations[0] else 270
        return self._attack_position(target, side + spread)

    def frames_until_laser(self, target):
        """Estimate the next shot assuming stationary ships and full speed."""
        if (
            target is None
            or not target.trackable
            or not target.currently_alive
            or target.current_hp <= 0
            or self.expiration_timer <= 0
        ):
            return math.inf
        launch = self.launch_timer if self.mode == self.LAUNCHING else 0
        speed = self.speed * const.SPEED_SCALE
        if self.mode == self.RETURNING or (
            self._parent_alive() and self.expiration_timer - launch < self.one_way_flight
        ):
            return self._return_shot_delay(target, speed)

        dx, dy = wrapped_delta(self.position, self._destination(target))
        station = max(self.weapon_timer, math.hypot(dx, dy) / speed)
        dx, dy = wrapped_delta(self.position, target.position)
        approach = (math.hypot(dx, dy) - self.laser_range) / speed
        wait = self.OFF_STATION_WAIT - self.off_station_frames
        passing = max(self.weapon_timer, approach) + wait
        return launch + min(station, passing)

    def _return_shot_delay(self, target, speed):
        if not self._parent_alive():
            return math.inf
        px, py = wrapped_delta(self.position, self.parent.position)
        distance = math.hypot(px, py)
        if not distance:
            return math.inf
        # Intersect the straight route home with the target's range circle.
        dx, dy = wrapped_delta(self.position, target.position)
        along = (dx * px + dy * py) / distance
        lateral = (dx * py - dy * px) / distance
        if abs(lateral) > self.laser_range:
            return math.inf
        half_width = math.sqrt(self.laser_range ** 2 - lateral ** 2)
        delay = max(self.weapon_timer, math.ceil((along - half_width) / speed))
        # Each shot follows movement, even when the laser is already ready.
        step = max(1, delay)
        if step > self.expiration_timer or step > math.ceil(distance / speed):
            return math.inf
        travel = min(step * speed, distance)
        if not along - half_width <= travel <= along + half_width:
            return math.inf
        return delay

    def _attack_position(self, target, angle_offset):
        jitter_angle = (
            5 * self.formation_direction if self.jitter_angle_toggle else 0
        )
        angle = math.radians((target.rotation + angle_offset + jitter_angle) % 360)
        dist = self.laser_range - (5 if self.jitter_dist_toggle else 0)
        return [
            (target.position[0] + math.sin(angle) * dist)
            % const.ARENA_SIZE,
            (target.position[1] - math.cos(angle) * dist)
            % const.ARENA_SIZE,
        ]

    def _move_toward(self, destination):
        dx, dy = wrapped_delta(self.position, destination)
        distance = math.hypot(dx, dy)
        if distance <= 0:
            self.velocity = [0.0, 0.0]
            return

        velocity_speed = min(self.speed, distance / const.SPEED_SCALE)
        self.velocity = [dx / distance * velocity_speed, dy / distance * velocity_speed]
        self._update_rotation_from_vector(dx, dy)
        self.position[0] = (
            self.position[0] + self.velocity[0] * const.SPEED_SCALE
        ) % const.ARENA_SIZE
        self.position[1] = (
            self.position[1] + self.velocity[1] * const.SPEED_SCALE
        ) % const.ARENA_SIZE

    def _is_at_position(self, destination):
        dx, dy = wrapped_delta(self.position, destination)
        return math.hypot(dx, dy) <= 0.5

    def _move_around_planet(self, destination):
        planet, direction = self.planet_avoidance
        if not _segment_intersects_body(self.position, destination, planet, self.size):
            self.planet_avoidance = None
            self._move_toward(destination)
            return

        cx, cy = wrapped_delta(planet.position, self.position)
        dist = math.hypot(cx, cy)
        if dist > 0:
            normal = [cx / dist, cy / dist]
            base_tangent = [-normal[1], normal[0]]
        else:
            base_tangent = [1.0, 0.0]

        if direction is None:
            dx, dy = wrapped_delta(self.position, destination)
            tangent_progress = base_tangent[0] * dx + base_tangent[1] * dy
            if math.isclose(tangent_progress, 0.0, abs_tol=1e-9):
                direction = self.steering_tie_direction
            elif tangent_progress < 0:
                direction = -1
            else:
                direction = 1
            self.planet_avoidance = (planet, direction)

        tangent = [base_tangent[0] * direction, base_tangent[1] * direction]

        self.velocity = [tangent[0] * self.speed, tangent[1] * self.speed]
        self._update_rotation_from_vector(*self.velocity)
        self.position[0] = (
            self.position[0] + self.velocity[0] * const.SPEED_SCALE
        ) % const.ARENA_SIZE
        self.position[1] = (
            self.position[1] + self.velocity[1] * const.SPEED_SCALE
        ) % const.ARENA_SIZE

    def handle_planet_contact(self, planet, outward_normal, overlap):
        separate_from_static_body(
            self,
            planet,
            outward_normal,
            overlap,
            extra_clearance=1.0,
        )
        self.planet_avoidance = (planet, None)
        return True

    def should_collide_with_projectile_like(self, other):
        if getattr(other, "type", None) == "special_object":
            return getattr(other, "name", None) in self.COLLIDING_SPECIAL_OBJECTS
        return True

    def handle_ship_contact(self, ship, normal=None):
        self.record_crew_loss(actor=ship, source=ship)
        self.set_hp(0)
        return True

    def handle_projectile_contact(self, projectile):
        self.set_hp(0)
        return True

    def _update_weapon(self, target, destination):
        if self.weapon_timer > 0 or target is None:
            self.off_station_frames = 0
            return
        dx, dy = wrapped_delta(self.position, target.position)
        if dx * dx + dy * dy > self.laser_range ** 2 + 1e-6:
            self.off_station_frames = 0
            return
        # Give the formation time to settle, but a turning target can't
        # indefinitely deny a shot. Returning fighters never break course.
        if self.mode == self.ATTACKING and not self._is_at_position(destination):
            if self.off_station_frames < self.OFF_STATION_WAIT:
                self.off_station_frames += 1
                return
        self.off_station_frames = 0
        self.spawned_objects.append(KzerZaA2Laser(self, target))
        if self.laser_sound:
            self.laser_sound.play()
        self.weapon_timer = self.weapon_wait

    def drain_spawned_objects(self):
        result = self.spawned_objects
        self.spawned_objects = []
        return result

    def can_recover_with_parent(self):
        return self.mode == self.RETURNING and self._parent_alive()

    def on_opponent_lost(self, opponent):
        super().on_opponent_lost(opponent)
        self.off_station_frames = 0
        if self._parent_alive() and self.mode != self.LAUNCHING:
            self.mode = self.RETURNING

    def recover_with_parent(self):
        if not self.currently_alive or not self._parent_alive():
            return
        self.parent.current_hp = min(self.parent.max_hp, self.parent.current_hp + 1)
        event_ledger.record_launched_crew_recovered(self)
        if self.return_sound:
            self.return_sound.play()
        self._crew_recovered = True
        self.current_hp = 0
        self.currently_alive = False

    def on_destroyed(self):
        self.record_crew_loss()

    def record_crew_loss(
        self,
        *,
        actor=None,
        source=None,
        loss_reason=None,
    ):
        if self._crew_loss_recorded or self._crew_recovered:
            return
        self._crew_loss_recorded = True
        destroying_source = source or getattr(self, "_training_destroying_source", None)
        event_ledger.record_launched_crew_lost(
            self,
            actor=actor,
            source=destroying_source if destroying_source is not None else self,
            loss_reason=loss_reason,
        )

    def _load_fighter_sounds(self, file_path):
        sound_files = {
            "launch": "KzerZaA2Launch.wav",
            "laser": "KzerZaA2Laser.wav",
            "return": "KzerZaA2Return.wav",
        }
        return {
            sound_name: self.audio_service.load_effect(
                const.source_path(file_path) / filename,
                const.SOUND_EFFECT_VOLUME,
            )
            for sound_name, filename in sound_files.items()
        }

    def _parent_alive(self):
        return (
            self.parent is not None
            and self.parent.currently_alive
            and self.parent.current_hp > 0
        )

    def _set_velocity_for_angle(self, angle_degrees, speed):
        angle = math.radians(angle_degrees)
        parent_velocity = self.parent.velocity if self.parent is not None else (0, 0)
        self.velocity = [
            math.sin(angle) * speed + parent_velocity[0] * self.parent_vel,
            -math.cos(angle) * speed + parent_velocity[1] * self.parent_vel,
        ]
        self._update_rotation_from_vector(*self.velocity)

    def _update_rotation_from_vector(self, dx, dy):
        if dx == 0 and dy == 0:
            return
        self.rotation = math.degrees(math.atan2(dx, -dy)) % 360
        self.heading = round(self.rotation / const.TURN_ANGLE) % const.SHIP_DIRECTIONS


def _segment_intersects_body(start, end, body, fighter_size):
    dx, dy = wrapped_delta(start, end)
    cx, cy = wrapped_delta(start, body.position)
    length_squared = dx * dx + dy * dy
    if length_squared == 0:
        return False
    ratio = max(0.0, min(1.0, (cx * dx + cy * dy) / length_squared))
    nearest_x = dx * ratio
    nearest_y = dy * ratio
    radius = body.diameter / 2 + max(fighter_size) / 2
    return math.hypot(cx - nearest_x, cy - nearest_y) < radius
