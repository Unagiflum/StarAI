"""Authoritative battle object storage and typed object queries."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, TypeVar

from src.Battle.effects import BattleEffect
from src.collision_capabilities import CollisionRole
from src.Objects.object import Object, ThrustMarker
from src.Objects.Space.space_obj import Asteroid, Planet, Star
from src.Objects.Ships.ability import Ability
from src.Objects.Ships.space_ship import SpaceShip
from src.training import event_ledger

T = TypeVar("T")

_COLLISION_GROUP_BY_ROLE = {
    CollisionRole.SHIP: "ships",
    CollisionRole.PROJECTILE: "projectiles",
    CollisionRole.SPECIAL_OBJECT: "special_objects",
    CollisionRole.ASTEROID: "asteroids",
    CollisionRole.PLANET: "planets",
}


@dataclass
class WorldFrameSnapshot:
    """One stable-order classification pass for frame consumers.

    This object is frame-local.  ``World`` remains the sole authoritative
    store, while tracking and collision code avoid repeatedly deriving the
    same typed lists from it.
    """

    objects: list[Any] = field(default_factory=list)
    ships: list[SpaceShip] = field(default_factory=list)
    tracked_objects: list[Any] = field(default_factory=list)
    tracked_projectiles: list[Ability] = field(default_factory=list)
    projectiles: list[Ability] = field(default_factory=list)
    special_objects: list[Ability] = field(default_factory=list)
    lasers: list[Ability] = field(default_factory=list)
    area_abilities: list[Ability] = field(default_factory=list)
    asteroids: list[Asteroid] = field(default_factory=list)
    planets: list[Planet] = field(default_factory=list)
    live_ships: list[SpaceShip] = field(default_factory=list)
    colliding_projectiles: list[Ability] = field(default_factory=list)
    colliding_special_objects: list[Ability] = field(default_factory=list)
    colliding_lasers: list[Ability] = field(default_factory=list)
    live_asteroids: list[Asteroid] = field(default_factory=list)
    pending_area_damage: list[Any] = field(default_factory=list)
    spatial_categories: dict[int, frozenset[str]] = field(default_factory=dict)


# Compatibility name retained for collision-focused callers and tests.
CollisionFrameSnapshot = WorldFrameSnapshot


class World:
    """Owns battle objects in their stable simulation order.

    Typed properties are snapshots derived from the authoritative list. No
    secondary collection is retained, so additions and removals cannot leave
    an index out of sync.
    """

    def __init__(self, objects: Iterable[Any] | None = None):
        # The simulation frame objects added now enter on; the battle keeps
        # it current. Observations use it to age objects (perception delay).
        self.frame_id = 0
        self.pending_asteroid_respawns = 0
        if isinstance(objects, World):
            self._objects = objects.objects
            self.training_event_ledger = objects.training_event_ledger
            self.frame_id = objects.frame_id
            self.pending_asteroid_respawns = objects.pending_asteroid_respawns
        elif isinstance(objects, list):
            self._objects = objects
            self.training_event_ledger = None
        else:
            self._objects = list(objects or [])
            self.training_event_ledger = None

    @classmethod
    def coerce(cls, objects: "World | list[Any]") -> "World":
        return objects if isinstance(objects, cls) else cls(objects)

    @property
    def objects(self) -> list[Any]:
        """The compatibility list, also used as the sole source of ordering."""
        return self._objects

    def __iter__(self) -> Iterator[Any]:
        return iter(self._objects)

    def __len__(self) -> int:
        return len(self._objects)

    def __contains__(self, obj: Any) -> bool:
        return obj in self._objects

    def snapshot(self) -> list[Any]:
        return self._objects[:]

    def frame_snapshot(
        self,
        *,
        include_tracking=True,
        include_collision=True,
    ) -> WorldFrameSnapshot:
        """Classify one stable object snapshot for frame-local consumers."""
        snapshot = WorldFrameSnapshot(objects=self.snapshot())
        for obj in snapshot.objects:
            if isinstance(obj, SpaceShip):
                snapshot.ships.append(obj)
                if include_tracking:
                    snapshot.tracked_objects.append(obj)
                if include_collision and self.is_alive(obj):
                    snapshot.live_ships.append(obj)
            elif isinstance(obj, Asteroid):
                snapshot.asteroids.append(obj)
                if include_collision and obj.currently_alive:
                    snapshot.live_asteroids.append(obj)
            elif isinstance(obj, Planet):
                snapshot.planets.append(obj)
            elif isinstance(obj, Ability):
                if include_tracking:
                    snapshot.tracked_objects.append(obj)
                if obj.type == "projectile":
                    snapshot.projectiles.append(obj)
                    if include_tracking:
                        snapshot.tracked_projectiles.append(obj)
                    if include_collision and self.is_colliding_ability_kind(
                        obj, "projectile"
                    ):
                        snapshot.colliding_projectiles.append(obj)
                elif obj.type == "special_object":
                    snapshot.special_objects.append(obj)
                    if include_tracking:
                        snapshot.tracked_projectiles.append(obj)
                    if include_collision and self.is_colliding_ability_kind(
                        obj, "special_object"
                    ):
                        snapshot.colliding_special_objects.append(obj)
                elif obj.type == "laser":
                    snapshot.lasers.append(obj)
                    if include_collision and self.is_colliding_ability_kind(
                        obj, "laser"
                    ):
                        snapshot.colliding_lasers.append(obj)
                elif obj.type == "area":
                    snapshot.area_abilities.append(obj)

            if not include_collision:
                continue

            categories = set()
            collision_capabilities = getattr(obj, "collision_capabilities", None)
            role = getattr(collision_capabilities, "role", CollisionRole.NONE)
            role_category = _COLLISION_GROUP_BY_ROLE.get(role)
            if role_category is not None:
                categories.update(
                    (role_category, "laser_targets", "area_targets")
                )
            elif role is CollisionRole.AREA:
                categories.add("laser_targets")

            area_capabilities = getattr(obj, "area_damage_capabilities", None)
            if (
                area_capabilities is not None
                and area_capabilities.emits
                and getattr(obj, "currently_alive", True)
                and getattr(obj, "area_damage_pending", False)
            ):
                snapshot.pending_area_damage.append(obj)

            if categories:
                snapshot.spatial_categories[id(obj)] = frozenset(categories)
        return snapshot

    def collision_snapshot(self) -> CollisionFrameSnapshot:
        """Return the post-update classification used by collision handling."""
        return self.frame_snapshot(include_tracking=False, include_collision=True)

    def add(self, obj: Any) -> None:
        if hasattr(obj, "position") and hasattr(obj, "previous_position"):
            obj.previous_position = obj.position.copy()
        self._stamp_entry_frame(obj)
        event_ledger.bind_ledger(obj, self.training_event_ledger)
        self._objects.append(obj)
        event_ledger.record_spawned(obj)

    def add_all(self, objects: Iterable[Any]) -> None:
        objects_list = list(objects)
        for obj in objects_list:
            if hasattr(obj, "position") and hasattr(obj, "previous_position"):
                obj.previous_position = obj.position.copy()
            self._stamp_entry_frame(obj)
            event_ledger.bind_ledger(obj, self.training_event_ledger)
        self._objects.extend(objects_list)
        for obj in objects_list:
            event_ledger.record_spawned(obj)

    def _stamp_entry_frame(self, obj: Any) -> None:
        try:
            obj.world_entry_frame = self.frame_id
        except AttributeError:
            pass

    def set_training_event_ledger(self, ledger) -> None:
        self.training_event_ledger = ledger
        for obj in self._objects:
            event_ledger.bind_ledger(obj, ledger)

    def remove(self, obj: Any) -> None:
        self._objects.remove(obj)

    def remove_where(self, predicate) -> None:
        self._objects[:] = [obj for obj in self._objects if not predicate(obj)]

    def retain(self, objects: Iterable[Any]) -> None:
        self._objects[:] = list(objects)

    def objects_of_type(self, object_type: type[T]) -> list[T]:
        return [obj for obj in self._objects if isinstance(obj, object_type)]

    def objects_of_types(self, *object_types: type[T]) -> list[T]:
        return [obj for obj in self._objects if isinstance(obj, object_types)]

    def objects_excluding_types(self, *object_types: type) -> list[Any]:
        return [obj for obj in self._objects if not isinstance(obj, object_types)]

    @property
    def ships(self) -> list[SpaceShip]:
        return self.objects_of_type(SpaceShip)

    @property
    def abilities(self) -> list[Ability]:
        return self.objects_of_type(Ability)

    def abilities_of_kind(self, *kinds: str) -> list[Ability]:
        return [ability for ability in self.abilities if ability.type in kinds]

    @property
    def projectiles(self) -> list[Ability]:
        return self.abilities_of_kind("projectile")

    @property
    def special_objects(self) -> list[Ability]:
        return self.abilities_of_kind("special_object")

    @property
    def lasers(self) -> list[Ability]:
        return self.abilities_of_kind("laser")

    @property
    def area_abilities(self) -> list[Ability]:
        return self.abilities_of_kind("area")

    @property
    def asteroids(self) -> list[Asteroid]:
        return self.objects_of_type(Asteroid)

    @property
    def planets(self) -> list[Planet]:
        return self.objects_of_type(Planet)

    @property
    def stars(self) -> list[Star]:
        return self.objects_of_type(Star)

    @property
    def effects(self) -> list[BattleEffect]:
        return self.objects_of_type(BattleEffect)

    @property
    def thrust_markers(self) -> list[ThrustMarker]:
        return self.objects_of_type(ThrustMarker)

    @staticmethod
    def is_alive(obj: Any) -> bool:
        if isinstance(obj, Object):
            return obj.is_alive()

        # Compatibility boundary for lightweight test and integration doubles.
        return (
            getattr(obj, "currently_alive", True) and getattr(obj, "current_hp", 1) > 0
        )

    @staticmethod
    def participates_in_collision(obj: Any) -> bool:
        if isinstance(obj, Object):
            return obj.can_collide and World.is_alive(obj)
        return getattr(obj, "can_collide", False) and World.is_alive(obj)

    @staticmethod
    def is_colliding_ability_kind(obj: Any, kind: str) -> bool:
        return (
            isinstance(obj, Ability)
            and obj.type == kind
            and World.participates_in_collision(obj)
        )

    @property
    def live_ships(self) -> list[SpaceShip]:
        return [ship for ship in self.ships if self.is_alive(ship)]

    def colliding_abilities_of_kind(self, kind: str) -> list[Ability]:
        return [
            ability
            for ability in self.abilities_of_kind(kind)
            if self.is_colliding_ability_kind(ability, kind)
        ]

    @property
    def colliding_projectiles(self) -> list[Ability]:
        return self.colliding_abilities_of_kind("projectile")

    @property
    def colliding_special_objects(self) -> list[Ability]:
        return self.colliding_abilities_of_kind("special_object")

    @property
    def colliding_lasers(self) -> list[Ability]:
        return self.colliding_abilities_of_kind("laser")

    @property
    def live_asteroids(self) -> list[Asteroid]:
        return [asteroid for asteroid in self.asteroids if asteroid.currently_alive]

    @property
    def pending_area_damage(self) -> list[Any]:
        return [
            obj
            for obj in self._objects
            if (
                obj.area_damage_capabilities.emits
                and obj.currently_alive
                and obj.area_damage_pending
            )
        ]

    @property
    def asteroid_spawn_avoid_bodies(self) -> list[Any]:
        avoid_bodies = []
        for obj in self._objects:
            if isinstance(obj, Planet):
                continue
            if isinstance(obj, Asteroid):
                if obj.currently_alive:
                    avoid_bodies.append(obj)
                continue
            if isinstance(obj, SpaceShip):
                if obj.current_hp > 0 and not getattr(obj, "entry_frames_left", 0):
                    avoid_bodies.append(obj)
                continue
            if isinstance(obj, Ability):
                if self.participates_in_collision(obj):
                    avoid_bodies.append(obj)
                continue
            if isinstance(obj, Object):
                if obj.can_collide and obj.is_alive():
                    avoid_bodies.append(obj)
                continue
            if getattr(obj, "can_collide", False) and getattr(
                obj, "currently_alive", True
            ):
                avoid_bodies.append(obj)
        return avoid_bodies

    def update_objects(
        self,
        excluded_objects=(),
        *,
        frame_snapshot: WorldFrameSnapshot | None = None,
    ) -> None:
        """Update one stable snapshot and append drained spawns afterward."""
        excluded_ids = {id(obj) for obj in excluded_objects}
        spawned_objects = []
        stable_objects = (
            frame_snapshot.objects
            if frame_snapshot is not None
            else self.snapshot()
        )
        for obj in stable_objects:
            if id(obj) in excluded_ids:
                continue
            if isinstance(obj, SpaceShip) and obj.current_hp <= 0:
                continue
            alive = obj.update()
            spawned_objects.extend(self._drain_spawned_objects(obj))
            if not alive:
                self._record_removed_after_update(obj)
                self.remove(obj)
        self.add_all(spawned_objects)

    @staticmethod
    def _drain_spawned_objects(obj: Any) -> Iterable[Any]:
        if isinstance(obj, Object):
            return obj.drain_spawned_objects()

        # Compatibility boundary for lightweight simulation test doubles.
        drain = getattr(obj, "drain_spawned_objects", None)
        return drain() if drain is not None else ()

    def remove_dead_collision_objects(self) -> None:
        for obj in self._objects:
            if isinstance(obj, (Ability, Asteroid)) and not obj.currently_alive:
                event_ledger.record_removed(
                    obj,
                    destroyed=getattr(obj, "current_hp", 1) <= 0,
                    reason=(
                        "destruction"
                        if getattr(obj, "current_hp", 1) <= 0
                        else "natural_expiration"
                    ),
                )
        self.remove_where(
            lambda obj: (
                isinstance(obj, (Ability, Asteroid)) and not obj.currently_alive
            )
        )

    def finalize_collision_frame(self) -> None:
        """Run post-contact hooks and publish anything they spawn."""
        self.remove_dead_collision_objects()
        spawned_objects = []
        for obj in self.snapshot():
            finalize = getattr(obj, "finalize_collision_frame", None)
            if finalize is None:
                continue
            finalize()
            spawned_objects.extend(self._drain_spawned_objects(obj))
        self.remove_dead_collision_objects()
        self.add_all(spawned_objects)

    @staticmethod
    def _record_removed_after_update(obj: Any) -> None:
        if not isinstance(obj, Ability) and getattr(obj, "type", None) not in {
            "projectile",
            "special_object",
            "laser",
            "area",
        }:
            return
        destroyed = getattr(obj, "current_hp", 1) <= 0 or not getattr(
            obj,
            "currently_alive",
            True,
        )
        event_ledger.record_removed(
            obj,
            destroyed=destroyed,
            reason="destruction" if destroyed else "natural_expiration",
        )
