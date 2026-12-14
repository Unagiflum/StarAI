"""Phase 17 private World methods, also compiled by _world.pyx."""

from src.Battle.world import (
    Ability, Asteroid, CollisionRole, Object, Planet, SpaceShip, WorldFrameSnapshot,
    _COLLISION_GROUP_BY_ROLE, event_ledger,
)


_CATEGORIES = {
    role: frozenset((group, "laser_targets", "area_targets"))
    for role, group in _COLLISION_GROUP_BY_ROLE.items()
}
_CATEGORIES[CollisionRole.AREA] = frozenset(("laser_targets",))
_REMOVABLE = (Ability, Asteroid)


def frame_snapshot(self, *, include_tracking=True, include_collision=True):
    objects: list = self.snapshot()
    frame = WorldFrameSnapshot(objects=objects)
    spatial: dict = frame.spatial_categories
    for obj in objects:
        if isinstance(obj, SpaceShip):
            frame.ships.append(obj)
            if include_tracking:
                frame.tracked_objects.append(obj)
            if include_collision and obj.is_alive():
                frame.live_ships.append(obj)
        elif isinstance(obj, Asteroid):
            frame.asteroids.append(obj)
            if include_collision and obj.currently_alive:
                frame.live_asteroids.append(obj)
        elif isinstance(obj, Planet):
            frame.planets.append(obj)
        elif isinstance(obj, Ability):
            if include_tracking:
                frame.tracked_objects.append(obj)
            # Already an Ability of the selected kind. Keep its own life check.
            kind = obj.type
            if kind == "projectile":
                frame.projectiles.append(obj)
                if include_tracking:
                    frame.tracked_projectiles.append(obj)
                if include_collision and obj.can_collide and obj.is_alive():
                    frame.colliding_projectiles.append(obj)
            elif kind == "special_object":
                frame.special_objects.append(obj)
                if include_tracking:
                    frame.tracked_projectiles.append(obj)
                if include_collision and obj.can_collide and obj.is_alive():
                    frame.colliding_special_objects.append(obj)
            elif kind == "laser":
                frame.lasers.append(obj)
                if include_collision and obj.can_collide and obj.is_alive():
                    frame.colliding_lasers.append(obj)
            elif kind == "area":
                frame.area_abilities.append(obj)

        if include_collision:
            capabilities = getattr(obj, "collision_capabilities", None)
            categories = _CATEGORIES.get(getattr(capabilities, "role", None))
            if categories is not None:
                spatial[id(obj)] = categories
            area = getattr(obj, "area_damage_capabilities", None)
            if (area is not None and area.emits and getattr(obj, "currently_alive", True)
                    and getattr(obj, "area_damage_pending", False)):
                frame.pending_area_damage.append(obj)
    return frame


def update_objects(self, excluded_objects=(), *, frame_snapshot=None):
    excluded = () if type(excluded_objects) is tuple and not excluded_objects else {
        id(obj) for obj in excluded_objects
    }
    spawned: list = []
    objects: list = frame_snapshot.objects if frame_snapshot is not None else self.snapshot()
    for obj in objects:
        if excluded and id(obj) in excluded:
            continue
        if isinstance(obj, SpaceShip) and obj.current_hp <= 0:
            continue
        alive = obj.update()
        if isinstance(obj, Object):
            spawned.extend(obj.drain_spawned_objects())
        else:
            spawned.extend(self._drain_spawned_objects(obj))
        if not alive:
            self._record_removed_after_update(obj)
            self.remove(obj)
    if spawned:
        self.add_all(spawned)


def remove_dead_collision_objects(self):
    objects: list = self._objects
    removed = False
    for obj in objects:
        if isinstance(obj, _REMOVABLE) and not obj.currently_alive:
            destroyed = getattr(obj, "current_hp", 1) <= 0
            event_ledger.record_removed(
                obj, destroyed=destroyed,
                reason="destruction" if destroyed else "natural_expiration",
            )
            removed = True
    if removed:
        objects[:] = [obj for obj in objects if not isinstance(obj, _REMOVABLE) or obj.currently_alive]
