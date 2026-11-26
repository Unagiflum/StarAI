"""Gameplay policies applied after collision geometry identifies contact."""

import inspect
import math

import src.const as const
from src.Battle.collision_contract import (
    CollisionOutcome,
    collision_context,
)
from src.Battle.collision_geometry import (
    collision_info,
    collision_size,
    projectile_impact,
    radius,
    solid_sweep_overlap,
    swept_overlap_positions,
)
from src.Battle.collision_physics import (
    bounce_off_static_body,
    elastic_bounce,
    stop_at_static_body,
)
from src.Battle.effects import BattleEffect
from src.Battle.world import World
from src.collision_capabilities import (
    ProjectileContactPolicy,
    SameTypeContactPolicy,
    SpecialObjectPairOutcome,
)
from src.Objects.Ships.ability import Ability
from src.toroidal import view_center_and_size, wrapped_delta
from src.training import event_ledger

PLANET_CONTACT_EXIT_MARGIN = 4.0

ONE_SIDED_SPECIAL_OBJECT_BOUNCES = {
    ("OrzA3", "ChenjesuA2"): SpecialObjectPairOutcome.BOUNCE_FIRST,
    ("ChenjesuA2", "OrzA3"): SpecialObjectPairOutcome.BOUNCE_SECOND,
}


def _notify_collision_contact(first, second):
    for obj, other in ((first, second), (second, first)):
        handler = getattr(obj, "on_collision_contact", None)
        if handler is not None:
            handler(other)


def damage_ship(ship, damage, *, shieldable=True, non_lethal=False, source=None):
    """Route combat damage through a ship's defenses.

    The fallback keeps lightweight collision test doubles compatible.
    """
    take_damage = getattr(ship, "take_damage", None)
    if take_damage is not None:
        applied = _take_damage(
            take_damage,
            damage,
            shieldable=shieldable,
            non_lethal=non_lethal,
            source=source,
        )
    else:
        previous_hp = ship.current_hp
        min_hp = 1 if non_lethal else 0
        ship.current_hp = max(min_hp, ship.current_hp - max(0, damage))
        applied = previous_hp - ship.current_hp

    if applied > 0 and ship.current_hp <= 0:
        ship.last_lethal_damage_source = source
    return applied


def _take_planet_impact_damage(handler, damage, *, source):
    try:
        signature = inspect.signature(handler)
    except (TypeError, ValueError):
        return handler(damage)
    if "source" in signature.parameters:
        return handler(damage, source=source)
    return handler(damage)


def _take_damage(handler, damage, *, shieldable, non_lethal, source):
    try:
        signature = inspect.signature(handler)
    except (TypeError, ValueError):
        return handler(damage, shieldable=shieldable, non_lethal=non_lethal)
    kwargs = {
        "shieldable": shieldable,
        "non_lethal": non_lethal,
    }
    if "source" in signature.parameters:
        kwargs["source"] = source
    return handler(damage, **kwargs)


def ship_is_area_target(source, ship):
    if not _area_target_is_active(source, ship):
        return False
    if ship is getattr(source, "parent", None):
        return getattr(source, "hit_parent", False)
    if getattr(source, "is_psychic", False):
        durability = getattr(ship, "durability_capabilities", None)
        if durability and durability.immune_to_psychic:
            return False
    capabilities = source.special_object_collision_capabilities
    if ship.player == source.player:
        return capabilities.collides_with_friendly_ships
    return capabilities.collides_with_enemy_ships


def projectile_is_area_target(source, projectile):
    if not _area_target_is_active(source, projectile):
        return False
    return source.special_object_collision_capabilities.collides_with_projectiles


def special_object_is_area_target(source, special_object):
    accepts_source = getattr(special_object, "should_take_area_damage_from", None)
    target_capabilities = getattr(
        special_object, "area_damage_capabilities", None
    )
    immune_sources = (
        target_capabilities.immune_to_sources
        if target_capabilities is not None
        else frozenset()
    )
    return (
        getattr(source, "name", None) not in immune_sources
        and (accepts_source is None or accepts_source(source))
        and projectile_is_area_target(source, special_object)
    )


def asteroid_is_area_target(source, asteroid):
    if not _area_target_is_active(source, asteroid):
        return False
    return source.special_object_collision_capabilities.collides_with_asteroids


def planet_is_area_target(source, planet):
    if not _area_target_is_active(source, planet):
        return False
    return source.special_object_collision_capabilities.collides_with_planets


def _area_target_is_active(source, target):
    if target is source or not getattr(target, "currently_alive", True):
        return False
    target_capabilities = getattr(target, "area_damage_capabilities", None)
    if not target_capabilities or not target_capabilities.vulnerable:
        return False
    physics = getattr(target, "physical_collision_capabilities", None)
    if physics is None or physics.is_intangible:
        return False
    return getattr(source, "special_object_collision_capabilities", None) is not None


def apply_ship_area_damage(source, ship, effects, delta, distance, damage):
    shieldable = not getattr(source, "ignores_shields", False)
    non_lethal = getattr(source, "is_psychic", False)
    return damage_ship(
        ship,
        damage,
        shieldable=shieldable,
        non_lethal=non_lethal,
        source=source,
    )


def apply_projectile_area_damage(
    source,
    projectile,
    effects,
    delta,
    distance,
    damage,
):
    previous_hp = projectile.current_hp
    remaining_hp = projectile.current_hp - damage
    if remaining_hp <= 0:
        direction = (
            [delta[0] / distance, delta[1] / distance]
            if distance > 0
            else [0, -1]
        )
        destroy_projectile(
            projectile, effects, direction, damage, source=source, dealt_damage=False
        )
    else:
        set_projectile_hp(projectile, remaining_hp, source=source)
    return previous_hp - projectile.current_hp


def apply_special_object_area_damage(
    source,
    special_object,
    effects,
    delta,
    distance,
    damage,
):
    return apply_projectile_area_damage(
        source,
        special_object,
        effects,
        delta,
        distance,
        damage,
    )


def apply_asteroid_area_damage(
    source,
    asteroid,
    effects,
    delta,
    distance,
    damage,
):
    was_alive = getattr(asteroid, "currently_alive", True)
    destroy_asteroid(asteroid, effects)
    return damage if was_alive and not asteroid.currently_alive else 0


def apply_planet_area_damage(source, planet, effects, delta, distance, damage):
    handler = getattr(source, "on_planet_area_hit", None)
    if handler is not None:
        handler(planet, effects, delta, distance, damage)
    return 0


def _resolve_mobile_solid_contact(
    first,
    second,
):
    """Apply shared overlap and bounce behavior for movable solid bodies."""
    phys_first = getattr(first, "physical_collision_capabilities", None)
    phys_second = getattr(second, "physical_collision_capabilities", None)
    if (
        not phys_first
        or not phys_second
        or not phys_first.is_solid
        or not phys_second.is_solid
        or phys_first.is_immovable
        or phys_second.is_immovable
    ):
        return False

    if not getattr(first, "currently_alive", True) or not getattr(
        second, "currently_alive", True
    ):
        return False

    if not solid_sweep_overlap(first, second):
        return False

    normal, distance, overlap = collision_info(first, second)

    elastic_bounce(first, second, normal, distance, overlap)
    for obj, other in ((first, second), (second, first)):
        on_elastic_bounce = getattr(obj, "on_elastic_bounce", None)
        if on_elastic_bounce is not None:
            on_elastic_bounce(other)

    return True


def _apply_ramming_damage_to_ship(source, ship):
    impact = getattr(source, "impact_capabilities", None)
    if impact and impact.ramming_damage > 0:
        damage_ship(ship, impact.ramming_damage, source=source)
        BattleEffect.play_boom(impact.ramming_damage)


def _apply_ramming_damage_to_asteroid(source, asteroid, effects):
    impact = getattr(source, "impact_capabilities", None)
    if impact and impact.ramming_damage > 0:
        destroy_asteroid(asteroid, effects)
        BattleEffect.play_boom(impact.ramming_damage)


def _apply_ramming_damage_to_projectile_like(
    source,
    projectile,
    effects,
    normal,
    contact,
):
    """Apply a ship's weapon-like impact to projectile-vulnerable objects."""
    impact = getattr(source, "impact_capabilities", None)
    if (
        not impact
        or impact.ramming_damage <= 0
        or not is_live_special_object(projectile)
    ):
        return False
    contact_allowed = getattr(projectile, "ram_contact_allowed", None)
    if contact_allowed is not None and not contact_allowed(source):
        return False

    capabilities = getattr(
        projectile,
        "special_object_collision_capabilities",
        None,
    )
    if capabilities is None:
        return False

    policy = capabilities.projectile_contact_policy
    if policy is ProjectileContactPolicy.DEFAULT:
        return False

    if policy is ProjectileContactPolicy.FRAGILE:
        set_projectile_hp(projectile, 0, source=source)
    else:
        set_projectile_hp(
            projectile,
            projectile.current_hp - impact.ramming_damage,
            source=source,
        )

    BattleEffect.play_boom(impact.ramming_damage)
    _finalize_dead_projectile_like(
        projectile,
        effects,
        normal,
        impact.ramming_damage,
        contact,
        source=source,
    )
    return True


def resolve_ship_ship_collision(
    first_ship,
    second_ship,
    context_or_effects,
    environment=None,
):
    """Bounce two ships and exchange ship-specific ramming payloads."""
    if not _resolve_mobile_solid_contact(first_ship, second_ship):
        return CollisionOutcome.IGNORED

    _apply_ramming_damage_to_ship(first_ship, second_ship)
    _apply_ramming_damage_to_ship(second_ship, first_ship)
    return CollisionOutcome.RESOLVED


def resolve_asteroid_asteroid_collision(
    first_asteroid,
    second_asteroid,
    context_or_effects,
    environment=None,
):
    """Bounce two asteroids and exchange asteroid-specific ramming payloads."""
    context = collision_context(context_or_effects, environment)
    if not _resolve_mobile_solid_contact(first_asteroid, second_asteroid):
        return CollisionOutcome.IGNORED

    _apply_ramming_damage_to_asteroid(
        first_asteroid,
        second_asteroid,
        context.effects,
    )
    _apply_ramming_damage_to_asteroid(
        second_asteroid,
        first_asteroid,
        context.effects,
    )
    return CollisionOutcome.RESOLVED


def resolve_ship_asteroid_collision(
    ship,
    asteroid,
    context_or_effects,
    environment=None,
):
    """Bounce a ship and asteroid and apply payloads to explicit target roles."""
    context = collision_context(context_or_effects, environment)
    if not _resolve_mobile_solid_contact(ship, asteroid):
        return CollisionOutcome.IGNORED

    _apply_ramming_damage_to_asteroid(ship, asteroid, context.effects)
    _apply_ramming_damage_to_ship(asteroid, ship)
    return CollisionOutcome.RESOLVED


def resolve_asteroid_planet_collision(
    asteroid,
    planet,
    context_or_effects,
    environment=None,
):
    """Destroy an asteroid that contacts a planet."""
    context = collision_context(context_or_effects, environment)
    asteroid_physics = getattr(asteroid, "physical_collision_capabilities", None)
    planet_physics = getattr(planet, "physical_collision_capabilities", None)
    if (
        not asteroid_physics
        or not planet_physics
        or not asteroid_physics.fragile_to_immovable
        or not planet_physics.is_immovable
        or not getattr(asteroid, "currently_alive", True)
    ):
        return CollisionOutcome.IGNORED

    if not solid_sweep_overlap(asteroid, planet):
        return CollisionOutcome.IGNORED

    on_screen = context.object_on_screen_policy or object_on_screen
    if on_screen(asteroid, context.environment.ships):
        BattleEffect.play_boom(1)

    destroy_asteroid(asteroid, context.effects)
    return CollisionOutcome.CONSUMED_FIRST


def resolve_ship_planet_collision(
    ship,
    planet,
    context_or_effects,
    environment=None,
):
    """Bounce a ship from a planet and exchange configured impact payloads."""
    context = collision_context(context_or_effects, environment)
    ship_physics = getattr(ship, "physical_collision_capabilities", None)
    planet_physics = getattr(planet, "physical_collision_capabilities", None)
    if (
        not ship_physics
        or not planet_physics
        or not ship_physics.bounces_on_immovable
        or not planet_physics.is_immovable
    ):
        return CollisionOutcome.IGNORED

    overlaps = solid_sweep_overlap(ship, planet)
    normal, distance, overlap = collision_info(ship, planet)
    contact_id = id(planet)

    contacts_set = getattr(ship, "planet_contacts", None)
    if contacts_set is None:
        contacts_set = set()
        setattr(ship, "planet_contacts", contacts_set)

    if contact_id in contacts_set and not overlaps:
        contact_distance = radius(ship) + radius(planet)
        if distance > contact_distance + PLANET_CONTACT_EXIT_MARGIN:
            contacts_set.remove(contact_id)

    if not overlaps:
        return CollisionOutcome.IGNORED

    new_contact = contact_id not in contacts_set
    contacts_set.add(contact_id)

    if new_contact:
        collided_while_approaching = bounce_off_static_body(
            ship,
            planet,
            normal,
            overlap,
        )
        if collided_while_approaching and not getattr(ship, "inertia", True):
            ship.collision_velocity = ship.velocity.copy()
    else:
        collided_while_approaching = False
        stop_at_static_body(ship, planet, normal, overlap)

    if new_contact and collided_while_approaching:
        planet_impact = getattr(planet, "impact_capabilities", None)
        if planet_impact and planet_impact.impact_damage_percent > 0:
            if getattr(ship, "current_hp", 0) > 0:
                damage = max(
                    1,
                    math.floor(
                        ship.current_hp * planet_impact.impact_damage_percent
                    ),
                )
                take_planet_damage = getattr(
                    ship, "take_planet_impact_damage", None
                )
                if take_planet_damage is None:
                    damage_ship(ship, damage, source=planet)
                else:
                    _take_planet_impact_damage(
                        take_planet_damage,
                        damage,
                        source=planet,
                    )
                BattleEffect.play_boom(damage)

        ship_impact = getattr(ship, "impact_capabilities", None)
        if ship_impact and ship_impact.ramming_damage > 0:
            BattleEffect.play_boom(ship_impact.ramming_damage)

    return CollisionOutcome.RESOLVED


def _contact_sound_state(obj):
    """What a contact's sound needs from one side, read before the contact:
    whether it can damage the other (a shot-like object, here), its damage
    and its HP."""
    damage = getattr(obj, "current_damage", 0) or 0
    capabilities = getattr(obj, "special_object_collision_capabilities", None)
    can_damage = damage > 0 and (capabilities is None or capabilities.damages_projectiles)
    return can_damage, damage, getattr(obj, "current_hp", 0)


def _hp_lost(obj, hp_before):
    """HP lost in a contact; a destroyed object loses all it had."""
    alive = getattr(obj, "currently_alive", True) and obj.current_hp > 0
    return max(0, hp_before - (obj.current_hp if alive else 0))


def contact_sound_damage(first, first_state, second, second_state):
    """The damage the sound of a contact between two shot-like objects follows.

    Both able to damage the other: the larger HP lost, so a big blast that
    takes out a 1 HP shot sounds like 1 point. Only one able: the damage it
    would do, however much the other lost (a blast into a marine). Neither,
    or no HP lost: 0, for no sound."""

    first_can, first_damage, first_hp = first_state
    second_can, second_damage, second_hp = second_state
    if first_can and second_can:
        return max(_hp_lost(first, first_hp), _hp_lost(second, second_hp))
    if first_can:
        return first_damage
    if second_can:
        return second_damage
    return 0


def _play_contact_sound(first, first_state, second, second_state):
    damage = contact_sound_damage(first, first_state, second, second_state)
    if damage > 0:
        BattleEffect.play_boom(damage)


def _special_object_name(obj):
    return getattr(obj, "name", getattr(obj, "projectile_name", None))


def special_object_pair_outcome(first, second):
    """Return the configured response for one ordered special-object pair."""
    if not is_live_special_object(first) or not is_live_special_object(second):
        return SpecialObjectPairOutcome.DEFAULT

    first_capabilities = getattr(
        first, "special_object_collision_capabilities", None
    )
    second_capabilities = getattr(
        second, "special_object_collision_capabilities", None
    )
    if first_capabilities is None or second_capabilities is None:
        return SpecialObjectPairOutcome.DEFAULT

    first_name = _special_object_name(first)
    second_name = _special_object_name(second)
    if first_name == second_name:
        first_policy = first_capabilities.same_type_contact_policy
        second_policy = second_capabilities.same_type_contact_policy
        if (
            first_policy is SameTypeContactPolicy.IGNORE
            or second_policy is SameTypeContactPolicy.IGNORE
        ):
            return SpecialObjectPairOutcome.IGNORE
        if (
            first_policy is SameTypeContactPolicy.BOUNCE
            and second_policy is SameTypeContactPolicy.BOUNCE
        ):
            return SpecialObjectPairOutcome.BOUNCE_BOTH

    explicit_outcome = ONE_SIDED_SPECIAL_OBJECT_BOUNCES.get(
        (first_name, second_name)
    )
    if explicit_outcome is not None:
        return explicit_outcome

    first_physics = getattr(first, "physical_collision_capabilities", None)
    second_physics = getattr(second, "physical_collision_capabilities", None)
    if (
        first_capabilities.destroys_fragile
        and second_physics
        and second_physics.is_fragile
    ):
        return SpecialObjectPairOutcome.DESTROY_SECOND
    if (
        second_capabilities.destroys_fragile
        and first_physics
        and first_physics.is_fragile
    ):
        return SpecialObjectPairOutcome.DESTROY_FIRST
    return SpecialObjectPairOutcome.DEFAULT


def _finalize_dead_projectile_like(
    projectile,
    effects,
    direction,
    damage,
    contact,
    source=None,
    dealt_damage=True,
):
    if projectile.current_hp <= 0:
        destroy_projectile(
            projectile,
            effects,
            direction,
            damage,
            contact,
            source=source,
            dealt_damage=dealt_damage,
        )


def _resolve_configured_special_object_pair(
    first,
    second,
    outcome,
    effects,
    impact_normal,
    contact,
):
    if outcome is SpecialObjectPairOutcome.DEFAULT:
        return None
    if outcome is SpecialObjectPairOutcome.IGNORE:
        return CollisionOutcome.IGNORED

    if outcome is SpecialObjectPairOutcome.BOUNCE_BOTH:
        normal, distance, overlap = collision_info(first, second)
        elastic_bounce(first, second, normal, distance, overlap)
        _notify_collision_contact(first, second)
        return CollisionOutcome.RESOLVED
    if outcome in (
        SpecialObjectPairOutcome.BOUNCE_FIRST,
        SpecialObjectPairOutcome.BOUNCE_SECOND,
    ):
        moving, stationary = (
            (first, second)
            if outcome is SpecialObjectPairOutcome.BOUNCE_FIRST
            else (second, first)
        )
        normal, _, overlap = collision_info(moving, stationary)
        bounce_off_static_body(moving, stationary, normal, overlap)
        _notify_collision_contact(first, second)
        return CollisionOutcome.RESOLVED

    first_state, second_state = _contact_sound_state(first), _contact_sound_state(second)
    if outcome is SpecialObjectPairOutcome.DESTROY_FIRST:
        set_projectile_hp(first, 0, source=second)
        first_source = second
        second_source = None
    elif outcome is SpecialObjectPairOutcome.DESTROY_SECOND:
        set_projectile_hp(second, 0, source=first)
        first_source = None
        second_source = first
    else:
        first_source = second
        second_source = first

    damage = max(first.current_damage, second.current_damage)
    _play_contact_sound(first, first_state, second, second_state)
    _finalize_dead_projectile_like(
        first,
        effects,
        impact_normal,
        damage,
        contact,
        source=first_source,
    )
    _finalize_dead_projectile_like(
        second,
        effects,
        [-impact_normal[0], -impact_normal[1]],
        damage,
        contact,
        source=second_source,
    )
    return _consumption_outcome(first, second)


def _resolve_configured_projectile_contact(
    first,
    second,
    effects,
    impact_normal,
    contact,
):
    first_is_special = is_live_special_object(first)
    second_is_special = is_live_special_object(second)
    if first_is_special == second_is_special:
        return None

    special_object, projectile = (
        (first, second) if first_is_special else (second, first)
    )
    capabilities = getattr(
        special_object, "special_object_collision_capabilities", None
    )
    if capabilities is None:
        return None

    policy = capabilities.projectile_contact_policy
    if policy is ProjectileContactPolicy.DEFAULT:
        return None

    projectile_capabilities = getattr(
        projectile, "special_object_collision_capabilities", None
    )
    projectile_damage = (
        projectile.current_damage
        if (
            projectile_capabilities is None
            or projectile_capabilities.damages_projectiles
        )
        else 0
    )

    special_state, projectile_state = (
        _contact_sound_state(special_object),
        _contact_sound_state(projectile),
    )
    if policy is ProjectileContactPolicy.FRAGILE:
        set_projectile_hp(special_object, 0, source=projectile)
    else:
        set_projectile_hp(
            special_object,
            special_object.current_hp - projectile_damage,
            source=projectile,
        )
        if policy is ProjectileContactPolicy.TAKE_DAMAGE_AND_DESTROY_PROJECTILE:
            set_projectile_hp(projectile, 0, source=special_object)

    damage = max(special_object.current_damage, projectile.current_damage)
    _play_contact_sound(special_object, special_state, projectile, projectile_state)
    for obj, direction in (
        (first, impact_normal),
        (second, [-impact_normal[0], -impact_normal[1]]),
    ):
        _finalize_dead_projectile_like(
            obj,
            effects,
            direction,
            damage,
            contact,
            source=second if obj is first else first,
            dealt_damage=obj is special_object or projectile_damage > 0,
        )
    return _consumption_outcome(first, second)


def resolve_projectile_projectile_collision(
    first,
    second,
    context_or_effects,
    environment=None,
):
    """Resolve contact between two projectile-like objects."""
    context = collision_context(context_or_effects, environment)
    effects = context.effects
    if not is_live_projectile_like(first) or not is_live_projectile_like(second):
        return CollisionOutcome.IGNORED
    if not projectile_like_objects_can_hit_each_other(first, second):
        return CollisionOutcome.IGNORED

    _, _, overlap = collision_info(first, second)
    contact, impact_normal = projectile_impact(first, second, overlap)
    if contact is None:
        return CollisionOutcome.IGNORED

    pair_outcome = special_object_pair_outcome(first, second)
    configured_outcome = _resolve_configured_special_object_pair(
        first,
        second,
        pair_outcome,
        effects,
        impact_normal,
        contact,
    )
    if configured_outcome is not None:
        return configured_outcome

    configured_outcome = _resolve_configured_projectile_contact(
        first,
        second,
        effects,
        impact_normal,
        contact,
    )
    if configured_outcome is not None:
        return configured_outcome

    first_state, second_state = _contact_sound_state(first), _contact_sound_state(second)
    first_handler = getattr(first, "handle_projectile_contact", None)
    second_handler = getattr(second, "handle_projectile_contact", None)
    first_handled = bool(first_handler and first_handler(second))
    second_handled = bool(second_handler and second_handler(first))

    if first_handled or second_handled:
        _play_contact_sound(first, first_state, second, second_state)
        if first.current_hp <= 0:
            destroy_projectile(
                first,
                effects,
                impact_normal,
                first.current_damage,
                contact,
                source=second,
            )
        if second.current_hp <= 0:
            destroy_projectile(
                second,
                effects,
                [-impact_normal[0], -impact_normal[1]],
                second.current_damage,
                contact,
                source=first,
            )
        return _consumption_outcome(first, second)

    if first.projectile_name == second.projectile_name:
        first_caps = getattr(first, "special_object_collision_capabilities", None)
        second_caps = getattr(second, "special_object_collision_capabilities", None)
        if (
            first_caps
            and first_caps.bounces_off_same_type
            and second_caps
            and second_caps.bounces_off_same_type
        ):
            normal, distance, actual_overlap = collision_info(first, second)
            elastic_bounce(first, second, normal, distance, actual_overlap)
            _notify_collision_contact(first, second)
            return CollisionOutcome.RESOLVED

        destroy_projectile(
            first,
            effects,
            impact_normal,
            first.current_damage,
            contact,
            source=second,
        )
        destroy_projectile(
            second,
            effects,
            [-impact_normal[0], -impact_normal[1]],
            second.current_damage,
            contact,
            source=first,
        )
        _play_contact_sound(first, first_state, second, second_state)
        return CollisionOutcome.CONSUMED_BOTH

    first_caps = getattr(first, "special_object_collision_capabilities", None)
    second_caps = getattr(second, "special_object_collision_capabilities", None)
    first_damage = (
        first.current_damage
        if not first_caps or first_caps.damages_projectiles
        else 0
    )
    second_damage = (
        second.current_damage
        if not second_caps or second_caps.damages_projectiles
        else 0
    )

    first_hp = first.current_hp - second_damage
    second_hp = second.current_hp - first_damage

    if first_hp <= 0 and second_hp <= 0:
        destroy_projectile(
            first,
            effects,
            impact_normal,
            first.current_damage,
            contact,
            source=second,
            dealt_damage=first_damage > 0,
        )
        destroy_projectile(
            second,
            effects,
            [-impact_normal[0], -impact_normal[1]],
            second.current_damage,
            contact,
            source=first,
            dealt_damage=second_damage > 0,
        )
    elif first_hp > 0 and first_hp > second_hp:
        set_projectile_hp(first, first_hp, source=second)
        destroy_projectile(
            second,
            effects,
            [-impact_normal[0], -impact_normal[1]],
            second.current_damage,
            contact,
            source=first,
            dealt_damage=second_damage > 0,
        )
    elif second_hp > 0 and second_hp > first_hp:
        destroy_projectile(
            first,
            effects,
            impact_normal,
            first.current_damage,
            contact,
            source=second,
            dealt_damage=first_damage > 0,
        )
        set_projectile_hp(second, second_hp, source=first)
    else:
        destroy_projectile(
            first,
            effects,
            impact_normal,
            first.current_damage,
            contact,
            source=second,
            dealt_damage=first_damage > 0,
        )
        destroy_projectile(
            second,
            effects,
            [-impact_normal[0], -impact_normal[1]],
            second.current_damage,
            contact,
            source=first,
            dealt_damage=second_damage > 0,
        )
    _play_contact_sound(first, first_state, second, second_state)
    return _consumption_outcome(first, second)


def resolve_projectile_planet_collision(
    projectile,
    planet,
    context_or_effects,
    environment=None,
):
    """Resolve projectile contact with an immovable planet."""
    context = collision_context(context_or_effects, environment)
    if not is_live_projectile_like(projectile):
        return CollisionOutcome.IGNORED

    capabilities = getattr(
        projectile,
        "special_object_collision_capabilities",
        None,
    )
    if capabilities and not capabilities.collides_with_planets:
        return CollisionOutcome.IGNORED

    _, _, overlap = collision_info(projectile, planet)
    contact, impact_normal = projectile_impact(projectile, planet, overlap)
    if contact is None:
        return CollisionOutcome.IGNORED

    handler = getattr(projectile, "handle_planet_contact", None)
    if handler and handler(planet, impact_normal, overlap):
        return _consumption_outcome(projectile, planet)

    damage = projectile.current_damage
    if damage > 0:
        BattleEffect.play_boom(damage)
    destroy_projectile(
        projectile,
        context.effects,
        impact_normal,
        damage,
        contact,
        planet,
        dealt_damage=False,
    )
    return CollisionOutcome.CONSUMED_FIRST


def resolve_projectile_ship_collision(
    projectile,
    ship,
    context_or_effects,
    environment=None,
):
    """Resolve projectile contact with a ship."""
    context = collision_context(context_or_effects, environment)
    if (
        not is_live_projectile_like(projectile)
        or not getattr(ship, "currently_alive", True)
        or getattr(ship, "current_hp", 1) <= 0
        or not projectile_can_hit_ship(projectile, ship)
    ):
        return CollisionOutcome.IGNORED

    _, _, overlap = collision_info(projectile, ship)
    contact, impact_normal = projectile_impact(projectile, ship, overlap)
    if contact is None:
        return CollisionOutcome.IGNORED

    _apply_ramming_damage_to_projectile_like(
        ship,
        projectile,
        context.effects,
        impact_normal,
        contact,
    )

    capabilities = getattr(
        projectile,
        "special_object_collision_capabilities",
        None,
    )
    incoming_handler = getattr(
        ship,
        "handle_incoming_special_object_contact",
        None,
    )
    if capabilities and incoming_handler and incoming_handler(
        projectile,
        impact_normal,
    ):
        return _consumption_outcome(projectile, ship)

    if ship is projectile.parent:
        can_recover = getattr(projectile, "can_recover_with_parent", None)
        if can_recover and can_recover():
            recover = getattr(projectile, "recover_with_parent", None)
            if recover:
                recover()
                return _consumption_outcome(projectile, ship)

    handler = getattr(projectile, "handle_ship_contact", None)
    if handler and handler(ship, impact_normal):
        return _consumption_outcome(projectile, ship)

    damage = projectile.current_damage
    if damage > 0:
        BattleEffect.play_boom(damage)
    damage_ship(ship, damage, source=projectile)
    projectile.on_ship_impact(ship)
    motion_handler = getattr(ship, "on_projectile_motion_contact", None)
    if motion_handler is not None:
        _, ship_contact_position = swept_overlap_positions(projectile, ship)
        motion_handler(projectile, ship_contact_position)
    attached = ship if ship.current_hp > 0 else None
    destroy_projectile(
        projectile,
        context.effects,
        impact_normal,
        damage,
        contact,
        attached,
    )
    return _consumption_outcome(projectile, ship)


def resolve_projectile_asteroid_collision(
    projectile,
    asteroid,
    context_or_effects,
    environment=None,
):
    """Resolve projectile contact with an asteroid."""
    context = collision_context(context_or_effects, environment)
    if (
        not is_live_projectile_like(projectile)
        or not getattr(asteroid, "currently_alive", True)
        or getattr(asteroid, "current_hp", 1) <= 0
    ):
        return CollisionOutcome.IGNORED

    capabilities = getattr(
        projectile,
        "special_object_collision_capabilities",
        None,
    )
    if capabilities and not capabilities.collides_with_asteroids:
        return CollisionOutcome.IGNORED

    _, _, overlap = collision_info(projectile, asteroid)
    contact, impact_normal = projectile_impact(projectile, asteroid, overlap)
    if contact is None:
        return CollisionOutcome.IGNORED

    handler = getattr(projectile, "handle_asteroid_contact", None)
    if handler and handler(asteroid, impact_normal):
        return _consumption_outcome(projectile, asteroid)

    damage = projectile.current_damage
    if damage > 0:
        BattleEffect.play_boom(damage)
    attached = (
        asteroid
        if capabilities and not capabilities.damages_asteroids
        else None
    )
    destroy_projectile(
        projectile,
        context.effects,
        impact_normal,
        damage,
        contact,
        attached,
    )
    if not capabilities or capabilities.damages_asteroids:
        destroy_asteroid(asteroid, context.effects)
    return _consumption_outcome(projectile, asteroid)


def _consumption_outcome(first, second):
    first_consumed = (
        not getattr(first, "currently_alive", True)
        or getattr(first, "current_hp", 1) <= 0
    )
    second_consumed = (
        not getattr(second, "currently_alive", True)
        or getattr(second, "current_hp", 1) <= 0
    )
    if first_consumed and second_consumed:
        return CollisionOutcome.CONSUMED_BOTH
    if first_consumed:
        return CollisionOutcome.CONSUMED_FIRST
    if second_consumed:
        return CollisionOutcome.CONSUMED_SECOND
    return CollisionOutcome.RESOLVED

def projectile_like_objects_can_hit_each_other(first, second):
    configured_outcome = special_object_pair_outcome(first, second)
    if configured_outcome is SpecialObjectPairOutcome.IGNORE:
        return False
    if configured_outcome is not SpecialObjectPairOutcome.DEFAULT:
        return True

    first_filter = getattr(first, "should_collide_with_projectile_like", None)
    second_filter = getattr(second, "should_collide_with_projectile_like", None)
    if first_filter is not None and not first_filter(second):
        return False
    if second_filter is not None and not second_filter(first):
        return False

    first_is_special_object = is_live_special_object(first)
    second_is_special_object = is_live_special_object(second)
    first_capabilities = getattr(
        first,
        "special_object_collision_capabilities",
        None,
    )
    second_capabilities = getattr(
        second,
        "special_object_collision_capabilities",
        None,
    )

    if first_is_special_object and second_is_special_object:
        first_hits = first_capabilities.collides_with_fighters
        second_hits = second_capabilities.collides_with_fighters
        if not first_hits and not second_hits:
            return False
        return True

    if first_is_special_object and not second_is_special_object:
        if not first_capabilities.collides_with_projectiles:
            return False
        return True

    if not first_is_special_object and second_is_special_object:
        if not second_capabilities.collides_with_projectiles:
            return False
        return True

    if first.player != second.player:
        return True

    if first.projectile_name == second.projectile_name:
        return getattr(first, "hit_self", False) and getattr(
            second,
            "hit_self",
            False,
        )

    return getattr(first, "hit_team", False) and getattr(
        second,
        "hit_team",
        False,
    )


def is_live_projectile_like(obj):
    return (
        World.is_colliding_ability_kind(obj, "projectile")
        or World.is_colliding_ability_kind(obj, "special_object")
    )


def is_live_special_object(obj):
    return World.is_colliding_ability_kind(obj, "special_object")


def is_live_laser(obj):
    return World.is_colliding_ability_kind(obj, "laser")


def projectile_can_hit_ship(projectile, ship):
    collision_filter = getattr(projectile, "should_collide_with_ship", None)
    if collision_filter is not None:
        return collision_filter(ship)

    if ship is projectile.parent:
        can_recover = getattr(projectile, "can_recover_with_parent", None)
        if can_recover is not None and can_recover():
            return True
        return projectile.hit_parent

    special_object_capabilities = getattr(
        projectile,
        "special_object_collision_capabilities",
        None,
    )
    if special_object_capabilities:
        if ship.player == projectile.player:
            return special_object_capabilities.collides_with_friendly_ships
        return special_object_capabilities.collides_with_enemy_ships

    if ship.player != projectile.player:
        return True

    return False


def ship_is_laser_target(laser, ship, explicit=False):
    if not _laser_target_is_active(laser, ship, require_targetable=True):
        return False
    if getattr(ship, "current_hp", 1) <= 0:
        return False
    return explicit or ship.player != laser.player


def projectile_is_laser_target(laser, projectile, explicit=False):
    if not _laser_target_is_active(laser, projectile, require_targetable=True):
        return False
    return (
        getattr(projectile, "can_collide", True)
        and getattr(projectile, "current_hp", 1) > 0
    )


def special_object_is_laser_target(laser, special_object, explicit=False):
    if not _laser_target_is_active(
        laser,
        special_object,
        require_targetable=False,
    ):
        return False
    return (
        getattr(special_object, "can_collide", True)
        and getattr(special_object, "current_hp", 1) > 0
    )


def asteroid_is_laser_target(laser, asteroid, explicit=False):
    return _laser_target_is_active(laser, asteroid, require_targetable=True)


def planet_is_laser_target(laser, planet, explicit=False):
    return _laser_target_is_active(laser, planet, require_targetable=True)


def area_is_laser_target(laser, area, explicit=False):
    return _laser_target_is_active(laser, area, require_targetable=True)


def _laser_target_is_active(laser, target, *, require_targetable):
    if not getattr(target, "currently_alive", True):
        return False
    if target is laser.parent and not laser.hit_parent:
        return False
    physics = getattr(target, "physical_collision_capabilities", None)
    if physics is not None and physics.is_intangible:
        return False
    capabilities = getattr(target, "laser_target_capabilities", None)
    if (
        capabilities is not None
        and not capabilities.vulnerable
        and not capabilities.blocks_lasers
    ):
        return False
    if require_targetable:
        if capabilities is None or not capabilities.targetable:
            return False
    return True


def apply_ship_laser_impact(ship, effects, normal, damage, contact, *, source=None):
    damage_ship(ship, damage, source=source)


def apply_projectile_laser_impact(
    projectile,
    effects,
    normal,
    damage,
    contact,
    *,
    source=None,
):
    set_projectile_hp(projectile, projectile.current_hp - damage, source=source)
    if projectile.current_hp <= 0:
        destroy_projectile(
            projectile,
            effects,
            normal,
            damage,
            contact,
            source=source,
            dealt_damage=False,
        )


def apply_special_object_laser_impact(
    special_object,
    effects,
    normal,
    damage,
    contact,
    *,
    source=None,
):
    apply_projectile_laser_impact(
        special_object,
        effects,
        normal,
        damage,
        contact,
        source=source,
    )


def apply_asteroid_laser_impact(
    asteroid,
    effects,
    normal,
    damage,
    contact,
    *,
    source=None,
):
    destroy_asteroid(asteroid, effects)


def apply_planet_laser_impact(planet, effects, normal, damage, contact, *, source=None):
    return None


def apply_area_laser_impact(area, effects, normal, damage, contact, *, source=None):
    area.set_hp(area.current_hp - damage)


def resolve_laser_hit(
    laser,
    target,
    effects,
    normal,
    contact,
    apply_impact,
    *,
    segment_index=None,
):
    damage = laser.current_damage
    target_capabilities = getattr(target, "laser_target_capabilities", None)
    blocks_laser = (
        target_capabilities is None
        or getattr(target_capabilities, "blocks_lasers", True)
    )
    if blocks_laser:
        laser.end_position = [
            contact[0] % const.ARENA_SIZE,
            contact[1] % const.ARENA_SIZE,
        ]
        laser.intercepted = True
    on_laser_hit = getattr(laser, "on_laser_hit", None)
    if on_laser_hit is not None:
        on_laser_hit(target, contact, segment_index)
    
    vulnerable = target_capabilities is None or target_capabilities.vulnerable
    should_damage = getattr(laser, "should_damage_target", None)
    if vulnerable and (should_damage is None or should_damage(target)):
        apply_impact(target, effects, normal, damage, contact)

    attached = target if (
        blocks_laser
        and getattr(target, 'current_hp', 1) > 0
        and getattr(target, 'currently_alive', True)
        and not is_live_projectile_like(target)
    ) else None
    
    laser.attached_target = attached
    if attached:
        laser.target_contact_offset = wrapped_delta(attached.position, contact)
        laser.initial_target_heading = getattr(attached, "heading", 0)

    effects.append(BattleEffect.from_blast(contact, normal, damage, attached_target=attached))
    if damage > 0:
        BattleEffect.play_boom(damage)


def destroy_projectile(
    projectile,
    effects,
    direction,
    damage,
    contact_position=None,
    attached_target=None,
    *,
    source=None,
    dealt_damage=True,
):
    """Remove a destroyed projectile and show its end animation or blast.

    ``dealt_damage`` is false when the projectile was the victim, such as a
    shot struck by a laser or area blast; shots that show their end animation
    only on hits then vanish without it.
    """
    if getattr(projectile, "_destruction_finalized", False):
        return
    if not projectile.currently_alive and getattr(projectile, "current_hp", 0) > 0:
        return
    projectile._destruction_finalized = True

    effect_position = (
        contact_position if contact_position is not None else projectile.position
    )
    animation = getattr(projectile, "death_animation", None)
    if not dealt_damage and getattr(projectile, "end_anim_on_hit_only", False):
        pass
    elif animation:
        effects.append(
            BattleEffect.from_animation(
                effect_position,
                animation,
                direction_vector=direction,
                align_edge=contact_position is not None,
                attached_target=attached_target,
                video_multiplier=const.VIDEO_FPS_MULTIPLIER
            )
        )
    elif damage > 0:
        effects.append(
            BattleEffect.from_blast(
                effect_position,
                direction,
                damage,
                attached_target=attached_target,
            )
        )

    set_projectile_hp(projectile, 0, source=source)
    event_ledger.record_removed(
        projectile,
        destroyed=True,
        reason="destruction",
        source=source,
    )
    on_destroyed = getattr(projectile, "on_destroyed", None)
    if on_destroyed is not None:
        on_destroyed()


def destroy_asteroid(asteroid, effects):
    if not asteroid.currently_alive:
        return

    if asteroid.death_animation:
        effects.append(
            BattleEffect.from_animation(
                asteroid.position, 
                asteroid.death_animation,
                video_multiplier=const.VIDEO_FPS_MULTIPLIER
            )
        )
    asteroid.currently_alive = False
    event_ledger.record_removed(
        asteroid,
        destroyed=True,
        reason="destruction",
    )


def object_on_screen(obj, ships):
    if len(ships) != 2:
        return True

    view_center, view_size = view_center_and_size([ship.position for ship in ships])
    delta = wrapped_delta(view_center, obj.position)
    margin = max(collision_size(obj)) / 2
    return (
        abs(delta[0]) <= view_size / 2 + margin
        and abs(delta[1]) <= view_size / 2 + margin
    )


def set_projectile_hp(projectile, hp, *, source=None):
    previous_hp = max(0, getattr(projectile, "current_hp", 0))
    hp = max(0, hp)
    if isinstance(projectile, Ability):
        projectile.set_hp(hp)
    else:
        # Compatibility boundary for lightweight collision test doubles.
        set_hp = getattr(projectile, "set_hp", None)
        if set_hp is not None:
            set_hp(hp)
        else:
            projectile.current_hp = hp
    damage = previous_hp - max(0, getattr(projectile, "current_hp", 0))
    if damage > 0:
        if max(0, getattr(projectile, "current_hp", 0)) <= 0 and source is not None:
            projectile._training_destroying_source = source
        event_ledger.record_object_hp_changed(
            projectile,
            damage,
            source=source,
        )
