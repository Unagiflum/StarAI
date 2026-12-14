import os
import unittest
from unittest import mock


os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

pygame.init()

from src.Battle.effects import BattleEffect
from src.Battle.world import World
from src.Battle import battle_init
from src.Battle.battle import (
    BattleSimulation,
    stop_tracking_projectiles,
    update_preserved_abilities,
)
from src.Objects.object import Object, ThrustMarker
from src.Objects.Space.space_obj import Asteroid, Planet, Star
from src.Objects.Ships.ability import Ability
from src.Objects.Ships.space_ship import SpaceShip
from src.collision_capabilities import AreaDamageCapabilities, CollisionCapabilities, CollisionRole
from src.training import event_ledger


class WorldCharacterizationTests(unittest.TestCase):
    @staticmethod
    def ability(kind, *, alive=True, hp=1, can_collide=True):
        ability = Ability.__new__(Ability)
        ability.type = kind
        ability.currently_alive = alive
        ability.current_hp = hp
        ability.can_collide = can_collide
        return ability

    def test_wraps_one_authoritative_list_and_mutates_it_in_place(self):
        first = object()
        second = object()
        objects = [first]
        world = World(objects)

        world.add(second)
        world.remove(first)

        self.assertIs(world.objects, objects)
        self.assertEqual(objects, [second])

    def test_base_object_supplies_hp_free_lifecycle_defaults(self):
        obj = Object("plain", None, [10, 10])

        self.assertTrue(obj.is_alive())
        self.assertEqual(obj.drain_spawned_objects(), [])
        self.assertIsNone(obj.get_collision_mask())
        self.assertFalse(hasattr(obj, "current_hp"))

        obj.currently_alive = False
        self.assertFalse(World.is_alive(obj))

    def test_ability_supplies_default_round_and_laser_hooks(self):
        ability = Ability.__new__(Ability)
        ability.currently_alive = True
        ability.current_hp = 1

        self.assertTrue(ability.is_alive())
        self.assertIsNone(ability.stop_and_track())
        self.assertIsNone(ability.calculate_end_position())

        ability.current_hp = 0
        self.assertFalse(World.is_alive(ability))

    def test_update_contract_keeps_simple_double_compatibility(self):
        class SimpleDouble:
            def update(self):
                return True

        obj = SimpleDouble()
        objects = [obj]

        World(objects).update_objects()

        self.assertEqual(objects, [obj])

    def test_round_transition_calls_tracking_hook_only_for_live_abilities(self):
        live = self.ability("projectile")
        dead = self.ability("projectile", alive=False)
        live.stop_and_track = mock.Mock()
        dead.stop_and_track = mock.Mock()

        stop_tracking_projectiles([live, dead])

        live.stop_and_track.assert_called_once_with()
        dead.stop_and_track.assert_not_called()

    def test_preserved_ability_retargets_dead_opponent_and_keeps_planet(self):
        player1 = SpaceShip.__new__(SpaceShip)
        player1.player = 1
        player2 = SpaceShip.__new__(SpaceShip)
        player2.player = 2
        old_target = SpaceShip.__new__(SpaceShip)
        old_target.currently_alive = False
        old_target.current_hp = 1
        planet = object()
        ability = self.ability("projectile")
        ability.player = 1
        ability.target = old_target
        ability.stop_and_track = mock.Mock()

        update_preserved_abilities([ability], player1, player2, planet)

        ability.stop_and_track.assert_called_once_with()
        self.assertIs(ability.opponent, player2)
        self.assertIs(ability.target, player2)
        self.assertIs(ability.planet, planet)

    def test_typed_snapshots_follow_authoritative_order_after_mutation(self):
        ship = SpaceShip.__new__(SpaceShip)
        projectile = self.ability("projectile")
        special_object = self.ability("special_object")
        laser = self.ability("laser")
        asteroid = Asteroid.__new__(Asteroid)
        planet = Planet.__new__(Planet)
        star = Star.__new__(Star)
        effect = BattleEffect.__new__(BattleEffect)
        thrust = ThrustMarker.__new__(ThrustMarker)
        world = World([
            star,
            projectile,
            ship,
            asteroid,
            special_object,
            planet,
            thrust,
            laser,
            effect,
        ])

        self.assertEqual(world.ships, [ship])
        self.assertEqual(world.abilities, [projectile, special_object, laser])
        self.assertEqual(world.projectiles, [projectile])
        self.assertEqual(world.special_objects, [special_object])
        self.assertEqual(world.lasers, [laser])
        self.assertEqual(world.asteroids, [asteroid])
        self.assertEqual(world.planets, [planet])
        self.assertEqual(world.stars, [star])
        self.assertEqual(world.effects, [effect])
        self.assertEqual(world.thrust_markers, [thrust])

        world.remove(projectile)
        self.assertEqual(world.abilities, [special_object, laser])

    def test_frame_snapshot_consolidates_tracking_groups_in_world_order(self):
        first_ship = SpaceShip.__new__(SpaceShip)
        first_ship.player = 1
        second_ship = SpaceShip.__new__(SpaceShip)
        second_ship.player = 2
        projectile = self.ability("projectile")
        projectile.player = 1
        special_object = self.ability("special_object")
        special_object.player = 2
        asteroid = Asteroid.__new__(Asteroid)
        world = World(
            [projectile, asteroid, first_ship, special_object, second_ship]
        )

        snapshot = world.frame_snapshot(include_collision=False)

        self.assertEqual(snapshot.objects, world.objects)
        self.assertIsNot(snapshot.objects, world.objects)
        self.assertEqual(snapshot.ships, [first_ship, second_ship])
        self.assertEqual(snapshot.asteroids, [asteroid])
        self.assertEqual(
            snapshot.tracked_objects,
            [projectile, first_ship, special_object, second_ship],
        )
        self.assertEqual(
            snapshot.tracked_projectiles,
            [projectile, special_object],
        )
        self.assertEqual(snapshot.spatial_categories, {})

    def test_battle_tracking_reuses_classified_snapshot_for_object_updates(self):
        ship = SpaceShip.__new__(SpaceShip)
        ship.player = 1
        ship.current_hp = 1
        ship.currently_alive = True
        ship.update = mock.Mock(return_value=True)
        ship.drain_spawned_objects = mock.Mock(return_value=())
        projectile = self.ability("projectile")
        projectile.player = 1
        projectile.update = mock.Mock(return_value=True)
        projectile.drain_spawned_objects = mock.Mock(return_value=())
        world = World([projectile, ship])
        simulation = BattleSimulation.__new__(BattleSimulation)
        simulation.world = world

        with mock.patch.object(
            world,
            "frame_snapshot",
            wraps=world.frame_snapshot,
        ) as classify:
            snapshot = simulation._update_tracking_lists()
        with mock.patch.object(
            world,
            "snapshot",
            side_effect=AssertionError("object updates rebuilt the snapshot"),
        ):
            simulation._update_objects(frame_snapshot=snapshot)

        classify.assert_called_once_with(include_collision=False)
        ship.update.assert_called_once_with()
        projectile.update.assert_called_once_with()

    def test_live_and_collision_queries_preserve_order_and_rules(self):
        live_ship = SpaceShip.__new__(SpaceShip)
        live_ship.currently_alive = True
        live_ship.current_hp = 1
        dead_ship = SpaceShip.__new__(SpaceShip)
        dead_ship.currently_alive = False
        dead_ship.current_hp = 1
        live_projectile = self.ability("projectile")
        disabled_projectile = self.ability("projectile", can_collide=False)
        zero_hp_fighter = self.ability("special_object", hp=0)
        live_laser = self.ability("laser")
        live_asteroid = Asteroid.__new__(Asteroid)
        live_asteroid.currently_alive = True
        dead_asteroid = Asteroid.__new__(Asteroid)
        dead_asteroid.currently_alive = False
        world = World([
            dead_ship,
            live_projectile,
            live_ship,
            disabled_projectile,
            live_asteroid,
            zero_hp_fighter,
            dead_asteroid,
            live_laser,
        ])

        self.assertEqual(world.live_ships, [live_ship])
        self.assertEqual(world.colliding_projectiles, [live_projectile])
        self.assertEqual(world.colliding_special_objects, [])
        self.assertEqual(world.colliding_lasers, [live_laser])
        self.assertEqual(world.live_asteroids, [live_asteroid])

        snapshot = world.collision_snapshot()
        self.assertEqual(snapshot.live_ships, [live_ship])
        self.assertEqual(snapshot.colliding_projectiles, [live_projectile])
        self.assertEqual(snapshot.colliding_special_objects, [])
        self.assertEqual(snapshot.colliding_lasers, [live_laser])
        self.assertEqual(snapshot.live_asteroids, [live_asteroid])

    def test_stars_are_not_spatial_collision_candidates(self):
        star = Star.__new__(Star)
        ship = SpaceShip.__new__(SpaceShip)
        ship.currently_alive = True
        ship.current_hp = 1
        ship.collision_capabilities = CollisionCapabilities(CollisionRole.SHIP)
        world = World([star, ship])

        snapshot = world.collision_snapshot()

        self.assertNotIn(id(star), snapshot.spatial_categories)
        self.assertIn(id(ship), snapshot.spatial_categories)

    def test_held_snapshots_keep_roles_order_and_duplicates_after_mutation(self):
        first = self.ability("projectile")
        other = self.ability("projectile")
        for obj in (first, other):
            obj.collision_capabilities = CollisionCapabilities(CollisionRole.PROJECTILE)
        world = World([first, other, first])
        held = world.frame_snapshot()
        other.collision_capabilities = CollisionCapabilities(CollisionRole.AREA)
        other.type = "area"
        other.area_damage_capabilities = AreaDamageCapabilities(emits=True)
        other.area_damage_pending = True
        world.remove(first)
        current = world.collision_snapshot()
        pending = world.frame_snapshot(include_tracking=False, include_collision=False)

        self.assertEqual(held.objects, [first, other, first])
        self.assertEqual(held.tracked_objects, held.objects)
        self.assertEqual(held.colliding_projectiles, held.objects)
        self.assertEqual(list(held.spatial_categories), [id(first), id(other)])
        for categories in held.spatial_categories.values():
            self.assertIsInstance(categories, frozenset)
            self.assertEqual(categories, {"projectiles", "area_targets", "laser_targets"})
        self.assertEqual(current.objects, [other, first])
        self.assertEqual(current.tracked_objects, [])
        self.assertEqual(current.spatial_categories[id(other)], {"laser_targets"})
        self.assertEqual(current.pending_area_damage, [other])
        self.assertEqual(pending.area_abilities, [other])
        self.assertEqual(pending.pending_area_damage, [])
        self.assertEqual(pending.spatial_categories, {})
        current.objects.clear()
        current.spatial_categories.clear()
        current.colliding_projectiles.clear()
        self.assertEqual(world.objects, [other, first])
        self.assertEqual(held.colliding_projectiles, [first, other, first])
        self.assertEqual(len(held.spatial_categories), 2)

    def test_update_excludes_by_identity_and_keeps_repeated_occurrences(self):
        class EqualDouble:
            def __eq__(self, other):
                return True

        active, excluded = EqualDouble(), EqualDouble()
        dead = SpaceShip.__new__(SpaceShip)
        dead.current_hp = 0
        active.update = mock.Mock(return_value=True)
        excluded.update = dead.update = mock.Mock()
        world = World([active, excluded, dead, active, excluded])
        world.update_objects(iter([excluded]))
        self.assertEqual(active.update.call_count, 2)
        excluded.update.assert_not_called()
        self.assertEqual(len(world.objects), 5)

    def test_update_spawns_collide_this_tick_without_being_updated(self):
        parent = self.ability("special_object")
        child = self.ability("projectile")
        child.position, child.previous_position = [2, 3], [0, 0]
        child.update = mock.Mock()
        parent.update = lambda: False
        parent.drain_spawned_objects = lambda: iter([child])
        world = World([parent])
        ledger = event_ledger.BattleEventLedger()
        world.set_training_event_ledger(ledger)
        ledger.current_frame = world.frame_id = 71
        tracking = world.frame_snapshot(include_collision=False)
        world.update_objects(frame_snapshot=tracking)
        collision = world.collision_snapshot()

        self.assertEqual(tracking.tracked_projectiles, [parent])
        self.assertEqual(collision.objects, [child])
        self.assertEqual(collision.colliding_projectiles, [child])
        child.update.assert_not_called()
        self.assertEqual(child.world_entry_frame, 71)
        self.assertEqual(child.previous_position, [2, 3])
        self.assertIsNot(child.previous_position, child.position)
        self.assertIs(event_ledger.ledger_for(child), ledger)
        self.assertEqual([(e.frame_id, e.event_type, e.obj, e.removal_reason) for e in ledger.events], [
            (71, event_ledger.EVENT_OBJECT_REMOVED, parent, "natural_expiration"),
            (71, event_ledger.EVENT_OBJECT_SPAWNED, child, None),
        ])

    def test_cleanup_before_and_after_finalizers_preserves_ledger_and_list(self):
        expired = self.ability("laser", alive=False)
        destroyed = self.ability("projectile")
        survivor = self.ability("special_object")
        child = self.ability("projectile")
        expired.finalize_collision_frame = mock.Mock()
        child.finalize_collision_frame = mock.Mock()
        objects = [expired, survivor, expired, destroyed]
        world = World(objects)
        ledger = event_ledger.BattleEventLedger()
        world.set_training_event_ledger(ledger)
        world.frame_id = 9

        def finalize():
            self.assertEqual(objects, [survivor, destroyed])
            destroyed.currently_alive = False
            destroyed.current_hp = 0

        destroyed.finalize_collision_frame = finalize
        destroyed.drain_spawned_objects = lambda: [child]
        world.finalize_collision_frame()
        self.assertIs(world.objects, objects)
        self.assertEqual(objects, [survivor, child])
        self.assertEqual(child.world_entry_frame, 9)
        expired.finalize_collision_frame.assert_not_called()
        child.finalize_collision_frame.assert_not_called()
        self.assertEqual([(e.obj, e.event_type, e.destroyed) for e in ledger.events], [
            (expired, event_ledger.EVENT_OBJECT_REMOVED, False),
            (destroyed, event_ledger.EVENT_OBJECT_REMOVED, True),
            (child, event_ledger.EVENT_OBJECT_SPAWNED, None),
        ])

    def test_battle_initialization_keeps_stars_out_of_world_objects(self):
        class Ship:
            def __init__(self):
                self.name = "TestShip"
                self.battles_fought = 0
                
            def initialize_in_battle(self, position, rotation):
                self.position = position
                self.rotation = rotation

            def set_planet(self, planet):
                self.planet = planet

        class ReplacementAsteroid:
            created = []

            def __init__(self):
                self.created.append(self)

            def set_planet(self, planet):
                self.planet = planet

            def get_valid_asteroid_position(self, planet, ships, objects):
                return [len(self.created), 0]

        player1 = Ship()
        player2 = Ship()
        planet = object()

        with (
            mock.patch.object(
                battle_init, "get_valid_ship_positions", return_value=([1, 2], [3, 4])
            ),
            mock.patch.object(
                battle_init.Planet, "create_center", return_value=planet
            ),
            mock.patch.object(battle_init, "Asteroid", ReplacementAsteroid),
            mock.patch.object(battle_init.const, "ASTEROID_COUNT", 2),
        ):
            state = battle_init.initialize_battle(None, player1, player2)

        self.assertEqual(
            state["world"].objects,
            [player1, player2, planet] + ReplacementAsteroid.created,
        )
        self.assertEqual(state["world"].stars, [])
        self.assertIs(state["game_objects"], state["world"].objects)

    def test_battle_initialization_ignores_legacy_include_stars_flag(self):
        class Ship:
            name = "TestShip"
            battles_fought = 0

            def initialize_in_battle(self, position, rotation):
                self.position = position
                self.rotation = rotation

            def set_planet(self, planet):
                self.planet = planet

        player1 = Ship()
        player2 = Ship()

        with (
            mock.patch(
                "src.Objects.Space.space_obj.Star.create_random_stars"
            ) as create_stars,
            mock.patch.object(
                battle_init, "get_valid_ship_positions", return_value=([1, 2], [3, 4])
            ),
            mock.patch.object(battle_init.Planet, "create_center", return_value=object()),
            mock.patch.object(battle_init.const, "ASTEROID_COUNT", 0),
        ):
            state = battle_init.initialize_battle(
                None,
                player1,
                player2,
                include_stars=True,
            )

        create_stars.assert_not_called()
        self.assertEqual(state["world"].stars, [])


if __name__ == "__main__":
    unittest.main()
