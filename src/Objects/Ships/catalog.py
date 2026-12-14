"""Validated, immutable ship and ability definitions loaded from JSON."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar

import src.const as const
from src.persistence import read_json


class CatalogValidationError(ValueError):
    """Raised when a catalog entry does not match its definition schema."""


def _json_value(value):
    if isinstance(value, Mapping):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    return value


class _DefinitionMapping(Mapping):
    """Read-only JSON-key access retained for unmigrated consumers."""

    _json_key_to_attribute: ClassVar[dict[str, str]]
    _source_keys: tuple[str, ...]

    def __getitem__(self, key):
        if key not in self._source_keys:
            raise KeyError(key)
        try:
            attribute = self._json_key_to_attribute[key]
        except KeyError:
            raise KeyError(key) from None
        return _json_value(getattr(self, attribute))

    def __iter__(self):
        return iter(self._source_keys)

    def __len__(self):
        return len(self._source_keys)

    def to_json_dict(self):
        """Return a mutable JSON-compatible copy in the original key format."""
        return {key: self[key] for key in self}


@dataclass(frozen=True)
class ShipFormDefinition(_DefinitionMapping):
    energy_regen: int
    energy_wait: int
    max_thrust: float
    thrust_increment: float
    thrust_wait: float
    turn_wait: float
    a1_cost: int
    a1_wait: float
    sprite_path: str
    sprite_scale: float = 1.0
    sprite_prefix: str | None = None
    inertia: bool | None = None
    mass: float | None = None
    collision_damage: float = 0.0
    _source_keys: tuple[str, ...] = field(default=(), repr=False, compare=False)

    _json_key_to_attribute = {
        "energy_regen": "energy_regen",
        "energy_wait": "energy_wait",
        "max_thrust": "max_thrust",
        "thrust_increment": "thrust_increment",
        "thrust_wait": "thrust_wait",
        "turn_wait": "turn_wait",
        "a1_cost": "a1_cost",
        "a1_wait": "a1_wait",
        "sprite_path": "sprite_path",
        "sprite_scale": "sprite_scale",
        "sprite_prefix": "sprite_prefix",
        "inertia": "inertia",
        "mass": "mass",
        "collision_damage": "collision_damage",
    }


@dataclass(frozen=True)
class ShipDefinition(_DefinitionMapping):
    ship_type: str
    cost: int
    max_hp: int
    start_hp: int
    max_energy: int
    start_energy: int
    energy_regen: int
    energy_wait: int
    max_thrust: float
    thrust_increment: float
    thrust_wait: float
    turn_wait: float
    a1_cost: int
    a2_cost: int
    a3_cost: int
    a1_wait: float
    a2_wait: float
    a3_wait: float
    mass: float
    inertia: bool
    sprite_path: str
    sprite_scale: float = 1.0
    menu_overlay_path: str | None = None
    fade_duration: int = 8
    saw_count: int = 8
    gas_count: int = 16
    initial_rebirth_chance: float | None = None
    rebirth_chance_decay: float | None = None
    reset_rebirth_chance: bool = True
    immune_to_psychic: bool = False
    circle_size: int | None = None
    circle_gap: int | None = None
    default_form: str | None = None
    forms: Mapping[str, ShipFormDefinition] = field(
        default_factory=lambda: MappingProxyType({})
    )
    satellite_hp: int | None = None
    satellite_speed: float | None = None
    satellite_count: int | None = None
    satellite_period: int | None = None
    satellite_distance: float | None = None
    _source_keys: tuple[str, ...] = field(default=(), repr=False, compare=False)

    _json_key_to_attribute = {
        "ship_type": "ship_type",
        "cost": "cost",
        "max_hp": "max_hp",
        "start_hp": "start_hp",
        "max_energy": "max_energy",
        "start_energy": "start_energy",
        "energy_regen": "energy_regen",
        "energy_wait": "energy_wait",
        "max_thrust": "max_thrust",
        "thrust_increment": "thrust_increment",
        "thrust_wait": "thrust_wait",
        "turn_wait": "turn_wait",
        "a1_cost": "a1_cost",
        "a2_cost": "a2_cost",
        "a3_cost": "a3_cost",
        "a1_wait": "a1_wait",
        "a2_wait": "a2_wait",
        "a3_wait": "a3_wait",
        "mass": "mass",
        "inertia": "inertia",
        "sprite_path": "sprite_path",
        "sprite_scale": "sprite_scale",
        "menu_overlay_path": "menu_overlay_path",
        "fade_duration": "fade_duration",
        "saw_count": "saw_count",
        "gas_count": "gas_count",
        "initial_rebirth_chance": "initial_rebirth_chance",
        "rebirth_chance_decay": "rebirth_chance_decay",
        "reset_rebirth_chance": "reset_rebirth_chance",
        "immune_to_psychic": "immune_to_psychic",
        "circle_size": "circle_size",
        "circle_gap": "circle_gap",
        "default_form": "default_form",
        "forms": "forms",
        "satellite_hp": "satellite_hp",
        "satellite_speed": "satellite_speed",
        "satellite_count": "satellite_count",
        "satellite_period": "satellite_period",
        "satellite_distance": "satellite_distance",
    }


@dataclass(frozen=True)
class AbilityDefinition(_DefinitionMapping):
    ship_name: str
    ability_type: str
    action: str
    start_hp: tuple[int, ...]
    damage: tuple[int, ...]
    tracking: bool
    parent_vel: float
    speed: float
    life_time: float
    inertia: bool
    hit_parent: bool
    hit_self: bool
    hit_team: bool
    omnidirectional: bool
    file_path: str
    turn_wait: float = 0
    end_anim: int = 0
    end_anim_on_hit_only: bool = False
    sprite_scale: float = 1.0
    sprite_scale_x: float = 1.0
    sprite_scale_y: float = 1.0
    frames: int = 1
    frame_delay: int = 0
    has_sprites: bool = True
    has_sound: bool = True
    laser_vulnerable: bool = True
    blocks_lasers: bool = True
    collide_planets: bool = True
    collide_asteroids: bool = True
    damage_asteroids: bool = True
    collide_projectiles: bool = True
    damage_projectiles: bool = True
    collide_enemy_ships: bool = True
    collide_friendly_ships: bool = False
    collide_fighters: bool = True
    range: float | None = None
    one_way_flight: float | None = None
    life_margin: float | None = None
    launch_time: float | None = None
    mass: float | None = None
    offset: float | None = None
    track_directions: int | None = None
    weapon_wait: float | None = None
    colors: tuple[tuple[int, int, int, int], ...] | None = None
    stroke_width: int | None = None
    max_recoil: float | None = None
    recoil_increment: float | None = None
    energy_gain: int | None = None
    hp_gain: int | None = None
    is_psychic: bool = False
    ignores_shields: bool = False
    backup_speed: float | None = None
    track_speed: float | None = None
    track_range: float | None = None
    deceleration_time: int | None = None
    projectile_damage: int | None = None
    reunk_thrust: float | None = None
    reunk_increment: float | None = None
    spread_angle: float | None = None
    max_thrust: float | None = None
    thrust_increment: float | None = None
    thrust_wait: float | None = None
    look_ahead: int | None = None
    planet_look_ahead: int | None = None
    fade_duration: int | None = None
    max_marines: int | None = None
    retraction_frames: int | None = None
    advancing_frames: int | None = None
    retracting_frames: int | None = None
    area_width: int | None = None
    area_length: int | None = None
    gun_locations: tuple[tuple[int, int], ...] | None = None
    gun_directions: tuple[float, ...] | None = None
    radius: int | None = None
    separation_distance: int | None = None
    spawn_angle_increment: float | None = None
    number_of_bolts: int | None = None
    segment_length_min: int | None = None
    segment_length_max: int | None = None
    battery_gain: int | None = None
    excluded_radius: int | None = None
    recharge_on_planet: bool = True
    gun_levels: int | None = None
    gun_level_mult: int | None = None
    gun_level_timer: int | None = None
    effect_frames: int | None = None
    effect_duration: int | None = None
    fragment_count: int | None = None
    fragment_life_time: int | None = None
    fragment_speed: float | None = None
    fragment_damage: int | None = None
    fragment_hp: int | None = None
    max_count: int | None = None
    jitter: float | None = None
    drain: int | None = None
    avoid_angle: float | None = None
    collision_wait: int | None = None
    ship_collision_wait: int | None = None
    ship_turn_wait: int | None = None
    base_speed: float | None = None
    silhouette_count: int | None = None
    silhouette_colors: tuple[tuple[int, int, int, int], ...] | None = None
    silhouette_distances: tuple[float, ...] | None = None
    anim_length: int | None = None
    _source_keys: tuple[str, ...] = field(default=(), repr=False, compare=False)

    _json_key_to_attribute = {
        "ship_name": "ship_name",
        "type": "ability_type",
        "action": "action",
        "start_hp": "start_hp",
        "damage": "damage",
        "tracking": "tracking",
        "parent_vel": "parent_vel",
        "speed": "speed",
        "life_time": "life_time",
        "turn_wait": "turn_wait",
        "inertia": "inertia",
        "hit_parent": "hit_parent",
        "hit_self": "hit_self",
        "hit_team": "hit_team",
        "omnidirectional": "omnidirectional",
        "frames": "frames",
        "frame_delay": "frame_delay",
        "file_path": "file_path",
        "end_anim": "end_anim",
        "end_anim_on_hit_only": "end_anim_on_hit_only",
        "sprite_scale": "sprite_scale",
        "sprite_scale_x": "sprite_scale_x",
        "sprite_scale_y": "sprite_scale_y",
        "has_sprites": "has_sprites",
        "has_sound": "has_sound",
        "laser_vulnerable": "laser_vulnerable",
        "blocks_lasers": "blocks_lasers",
        "collide_planets": "collide_planets",
        "collide_asteroids": "collide_asteroids",
        "damage_asteroids": "damage_asteroids",
        "collide_projectiles": "collide_projectiles",
        "damage_projectiles": "damage_projectiles",
        "collide_enemy_ships": "collide_enemy_ships",
        "collide_friendly_ships": "collide_friendly_ships",
        "collide_fighters": "collide_fighters",
        "range": "range",
        "one_way_flight": "one_way_flight",
        "life_margin": "life_margin",
        "launch_time": "launch_time",
        "mass": "mass",
        "offset": "offset",
        "track_directions": "track_directions",
        "weapon_wait": "weapon_wait",
        "colors": "colors",
        "stroke_width": "stroke_width",
        "max_recoil": "max_recoil",
        "recoil_increment": "recoil_increment",
        "energy_gain": "energy_gain",
        "hp_gain": "hp_gain",
        "is_psychic": "is_psychic",
        "ignores_shields": "ignores_shields",
        "backup_speed": "backup_speed",
        "track_speed": "track_speed",
        "track_range": "track_range",
        "deceleration_time": "deceleration_time",
        "projectile_damage": "projectile_damage",
        "reunk_thrust": "reunk_thrust",
        "reunk_increment": "reunk_increment",
        "spread_angle": "spread_angle",
        "max_thrust": "max_thrust",
        "thrust_increment": "thrust_increment",
        "thrust_wait": "thrust_wait",
        "look_ahead": "look_ahead",
        "planet_look_ahead": "planet_look_ahead",
        "fade_duration": "fade_duration",
        "max_marines": "max_marines",
        "retraction_frames": "retraction_frames",
        "advancing_frames": "advancing_frames",
        "retracting_frames": "retracting_frames",
        "area_width": "area_width",
        "area_length": "area_length",
        "gun_locations": "gun_locations",
        "gun_directions": "gun_directions",
        "radius": "radius",
        "separation_distance": "separation_distance",
        "spawn_angle_increment": "spawn_angle_increment",
        "number_of_bolts": "number_of_bolts",
        "segment_length_min": "segment_length_min",
        "segment_length_max": "segment_length_max",
        "battery_gain": "battery_gain",
        "excluded_radius": "excluded_radius",
        "recharge_on_planet": "recharge_on_planet",
        "gun_levels": "gun_levels",
        "gun_level_mult": "gun_level_mult",
        "gun_level_timer": "gun_level_timer",
        "effect_frames": "effect_frames",
        "effect_duration": "effect_duration",
        "fragment_count": "fragment_count",
        "fragment_life_time": "fragment_life_time",
        "fragment_speed": "fragment_speed",
        "fragment_damage": "fragment_damage",
        "fragment_hp": "fragment_hp",
        "max_count": "max_count",
        "jitter": "jitter",
        "drain": "drain",
        "avoid_angle": "avoid_angle",
        "collision_wait": "collision_wait",
        "ship_collision_wait": "ship_collision_wait",
        "ship_turn_wait": "ship_turn_wait",
        "base_speed": "base_speed",
        "silhouette_count": "silhouette_count",
        "silhouette_colors": "silhouette_colors",
        "silhouette_distances": "silhouette_distances",
        "anim_length": "anim_length",
    }


def _entry_mapping(kind, name, data):
    if not isinstance(name, str) or not name:
        raise CatalogValidationError(f"{kind} names must be non-empty strings")
    if not isinstance(data, Mapping):
        raise CatalogValidationError(f"{kind} '{name}' must be a JSON object")
    return data


def _check_keys(kind, name, data, allowed, required):
    unknown = set(data) - allowed
    if unknown:
        fields = ", ".join(sorted(unknown))
        raise CatalogValidationError(f"{kind} '{name}' has unknown field(s): {fields}")
    missing = required - set(data)
    if missing:
        fields = ", ".join(sorted(missing))
        raise CatalogValidationError(f"{kind} '{name}' is missing field(s): {fields}")


def _typed(kind, name, field_name, value, expected_type):
    if expected_type is int:
        valid = isinstance(value, int) and not isinstance(value, bool)
    elif expected_type is float:
        valid = isinstance(value, (int, float)) and not isinstance(value, bool)
    else:
        valid = isinstance(value, expected_type)
    if not valid:
        expected_name = "number" if expected_type is float else expected_type.__name__
        raise CatalogValidationError(
            f"{kind} '{name}' field '{field_name}' must be {expected_name}"
        )
    return value


def _optional_typed(kind, name, data, field_name, expected_type, default):
    if field_name not in data:
        return default
    return _typed(kind, name, field_name, data[field_name], expected_type)


def _int_tuple(kind, name, data, field_name, length=None):
    value = data[field_name]
    if not isinstance(value, list) or not value:
        raise CatalogValidationError(
            f"{kind} '{name}' field '{field_name}' must be a non-empty array"
        )
    result = tuple(
        _typed(kind, name, f"{field_name}[{index}]", item, int)
        for index, item in enumerate(value)
    )
    if length is not None and len(result) != length:
        raise CatalogValidationError(
            f"{kind} '{name}' field '{field_name}' must contain {length} values"
        )
    return result


def _int_pair_tuple(kind, name, data, field_name):
    value = data[field_name]
    if not isinstance(value, list) or not value:
        raise CatalogValidationError(
            f"{kind} '{name}' field '{field_name}' must be a non-empty array"
        )
    result = []
    for index, item in enumerate(value):
        if not isinstance(item, list) or len(item) != 2:
            raise CatalogValidationError(
                f"{kind} '{name}' field '{field_name}[{index}]' must be a 2-element array"
            )
        result.append(
            (
                _typed(kind, name, f"{field_name}[{index}][0]", item[0], int),
                _typed(kind, name, f"{field_name}[{index}][1]", item[1], int),
            )
        )
    return tuple(result)


def _rgba_tuple(kind, name, data, field_name, *, length=None):
    value = data[field_name]
    if not isinstance(value, list) or not value:
        raise CatalogValidationError(
            f"{kind} '{name}' field '{field_name}' must be a non-empty array"
        )
    if length is not None and len(value) != length:
        raise CatalogValidationError(
            f"{kind} '{name}' field '{field_name}' must contain {length} colors"
        )
    result = []
    for index, item in enumerate(value):
        if not isinstance(item, list) or len(item) != 4:
            raise CatalogValidationError(
                f"{kind} '{name}' field '{field_name}[{index}]' must contain 4 values"
            )
        color = tuple(
            _typed(kind, name, f"{field_name}[{index}][{channel}]", channel_value, int)
            for channel, channel_value in enumerate(item)
        )
        if any(channel < 0 or channel > 255 for channel in color):
            raise CatalogValidationError(
                f"{kind} '{name}' {field_name} channels must be between 0 and 255"
            )
        result.append(color)
    return tuple(result)


def _number_tuple(kind, name, data, field_name):
    value = data[field_name]
    if not isinstance(value, list) or not value:
        raise CatalogValidationError(
            f"{kind} '{name}' field '{field_name}' must be a non-empty array"
        )
    return tuple(
        _typed(kind, name, f"{field_name}[{index}]", item, float)
        for index, item in enumerate(value)
    )


def parse_ship_form_definition(ship_name, form_name, data):
    """Validate one runtime form belonging to a ship definition."""
    kind = "Ship form"
    name = f"{ship_name}.{form_name}"
    data = _entry_mapping(kind, name, data)
    allowed = set(ShipFormDefinition._json_key_to_attribute)
    required = allowed - {
        "sprite_scale",
        "sprite_prefix",
        "inertia",
        "mass",
        "collision_damage",
    }
    _check_keys(kind, name, data, allowed, required)

    values = {
        "energy_regen": _typed(kind, name, "energy_regen", data["energy_regen"], int),
        "energy_wait": _typed(kind, name, "energy_wait", data["energy_wait"], int),
        "max_thrust": _typed(kind, name, "max_thrust", data["max_thrust"], float),
        "thrust_increment": _typed(
            kind, name, "thrust_increment", data["thrust_increment"], float
        ),
        "thrust_wait": _typed(kind, name, "thrust_wait", data["thrust_wait"], float),
        "turn_wait": _typed(kind, name, "turn_wait", data["turn_wait"], float),
        "a1_cost": _typed(kind, name, "a1_cost", data["a1_cost"], int),
        "a1_wait": _typed(kind, name, "a1_wait", data["a1_wait"], float),
        "sprite_path": _typed(kind, name, "sprite_path", data["sprite_path"], str),
        "sprite_scale": _optional_typed(
            kind, name, data, "sprite_scale", float, 1.0
        ),
        "sprite_prefix": _optional_typed(
            kind, name, data, "sprite_prefix", str, None
        ),
        "inertia": _optional_typed(kind, name, data, "inertia", bool, None),
        "mass": _optional_typed(kind, name, data, "mass", float, None),
        "collision_damage": _optional_typed(
            kind, name, data, "collision_damage", float, 0.0
        ),
        "_source_keys": tuple(data),
    }
    if values["sprite_scale"] <= 0:
        raise CatalogValidationError(
            f"Ship form '{name}' sprite_scale must be positive"
        )
    return ShipFormDefinition(**values)


def parse_ship_definition(name, data):
    """Validate one JSON ship object and return its immutable definition."""
    kind = "Ship"
    data = _entry_mapping(kind, name, data)
    allowed = set(ShipDefinition._json_key_to_attribute)
    required = allowed - {
        "sprite_scale",
        "menu_overlay_path",
        "fade_duration",
        "saw_count",
        "gas_count",
        "initial_rebirth_chance",
        "rebirth_chance_decay",
        "reset_rebirth_chance",
        "immune_to_psychic",
        "circle_size",
        "circle_gap",
        "default_form",
        "forms",
        "satellite_hp",
        "satellite_speed",
        "satellite_count",
        "satellite_period",
        "satellite_distance",
    }
    _check_keys(kind, name, data, allowed, required)

    string_fields = ("ship_type", "sprite_path")
    integer_fields = (
        "cost",
        "max_hp",
        "start_hp",
        "max_energy",
        "start_energy",
        "energy_regen",
        "energy_wait",
        "a1_cost",
        "a2_cost",
        "a3_cost",
    )
    number_fields = (
        "max_thrust",
        "thrust_increment",
        "thrust_wait",
        "turn_wait",
        "a1_wait",
        "a2_wait",
        "a3_wait",
        "mass",
    )
    values = {key: _typed(kind, name, key, data[key], str) for key in string_fields}
    values.update(
        {key: _typed(kind, name, key, data[key], int) for key in integer_fields}
    )
    values.update(
        {key: _typed(kind, name, key, data[key], float) for key in number_fields}
    )
    values["inertia"] = _typed(kind, name, "inertia", data["inertia"], bool)
    values["sprite_scale"] = _optional_typed(
        kind, name, data, "sprite_scale", float, 1.0
    )
    values["menu_overlay_path"] = _optional_typed(
        kind, name, data, "menu_overlay_path", str, None
    )
    values["fade_duration"] = _optional_typed(kind, name, data, "fade_duration", int, 8)
    values["saw_count"] = _optional_typed(kind, name, data, "saw_count", int, 8)
    values["gas_count"] = _optional_typed(kind, name, data, "gas_count", int, 16)
    values["initial_rebirth_chance"] = _optional_typed(
        kind, name, data, "initial_rebirth_chance", float, None
    )
    values["rebirth_chance_decay"] = _optional_typed(
        kind, name, data, "rebirth_chance_decay", float, None
    )
    values["reset_rebirth_chance"] = _optional_typed(
        kind, name, data, "reset_rebirth_chance", bool, True
    )
    values["immune_to_psychic"] = _optional_typed(
        kind, name, data, "immune_to_psychic", bool, False
    )
    values["circle_size"] = _optional_typed(
        kind, name, data, "circle_size", int, None
    )
    values["circle_gap"] = _optional_typed(
        kind, name, data, "circle_gap", int, None
    )
    values["default_form"] = _optional_typed(
        kind, name, data, "default_form", str, None
    )
    satellite_fields = {
        "satellite_hp": ("satellite_hp", int),
        "satellite_speed": ("satellite_speed", float),
        "satellite_count": ("satellite_count", int),
        "satellite_period": ("satellite_period", int),
        "satellite_distance": ("satellite_distance", float),
    }
    for json_key, (attribute, expected_type) in satellite_fields.items():
        values[attribute] = _optional_typed(
            kind, name, data, json_key, expected_type, None
        )
    forms_data = data.get("forms", {})
    if not isinstance(forms_data, Mapping):
        raise CatalogValidationError(f"Ship '{name}' field 'forms' must be an object")
    forms = {
        form_name: parse_ship_form_definition(name, form_name, form_data)
        for form_name, form_data in forms_data.items()
    }
    values["forms"] = MappingProxyType(forms)
    values["_source_keys"] = tuple(data)

    if values["start_hp"] > values["max_hp"]:
        raise CatalogValidationError(f"Ship '{name}' start_hp exceeds max_hp")
    if values["start_energy"] > values["max_energy"]:
        raise CatalogValidationError(f"Ship '{name}' start_energy exceeds max_energy")
    if values["sprite_scale"] <= 0:
        raise CatalogValidationError(f"Ship '{name}' sprite_scale must be positive")
    if values["circle_size"] is not None and values["circle_size"] < 3:
        raise CatalogValidationError(f"Ship '{name}' circle_size must be at least 3")
    if values["circle_gap"] is not None and values["circle_gap"] < 0:
        raise CatalogValidationError(f"Ship '{name}' circle_gap cannot be negative")
    satellite_values = (
        values["satellite_hp"],
        values["satellite_speed"],
        values["satellite_count"],
        values["satellite_period"],
        values["satellite_distance"],
    )
    if any(value is not None for value in satellite_values) and any(
        value is None for value in satellite_values
    ):
        raise CatalogValidationError(
            f"Ship '{name}' must define the complete satellite configuration"
        )
    for field_name in (
        "satellite_hp",
        "satellite_speed",
        "satellite_count",
        "satellite_period",
        "satellite_distance",
    ):
        if values[field_name] is not None and values[field_name] <= 0:
            raise CatalogValidationError(
                f"Ship '{name}' {field_name} must be positive"
            )
    if values["forms"]:
        if values["default_form"] is None:
            raise CatalogValidationError(
                f"Ship '{name}' with forms must define default_form"
            )
        if values["default_form"] not in values["forms"]:
            raise CatalogValidationError(
                f"Ship '{name}' default_form references an unknown form"
            )
    elif values["default_form"] is not None:
        raise CatalogValidationError(
            f"Ship '{name}' defines default_form without forms"
        )
    if (
        values["initial_rebirth_chance"] is not None
        and not 0 <= values["initial_rebirth_chance"] <= 1
    ):
        raise CatalogValidationError(
            f"Ship '{name}' initial_rebirth_chance must be between 0 and 1"
        )
    if (
        values["rebirth_chance_decay"] is not None
        and not 0 <= values["rebirth_chance_decay"] <= 1
    ):
        raise CatalogValidationError(
            f"Ship '{name}' rebirth_chance_decay must be between 0 and 1"
        )
    return ShipDefinition(**values)


def parse_ability_definition(name, data):
    """Validate one JSON ability object and return its immutable definition."""
    kind = "Ability"
    data = _entry_mapping(kind, name, data)
    allowed = set(AbilityDefinition._json_key_to_attribute)
    optional = {
        "turn_wait",
        "end_anim",
        "end_anim_on_hit_only",
        "sprite_scale",
        "sprite_scale_x",
        "sprite_scale_y",
        "frames",
        "frame_delay",
        "has_sprites",
        "has_sound",
        "hit_parent",
        "hit_self",
        "hit_team",
        "inertia",
        "laser_vulnerable",
        "blocks_lasers",
        "life_time",
        "omnidirectional",
        "parent_vel",
        "speed",
        "tracking",
        "collide_planets",
        "collide_asteroids",
        "damage_asteroids",
        "collide_projectiles",
        "damage_projectiles",
        "collide_enemy_ships",
        "collide_friendly_ships",
        "collide_fighters",
        "range",
        "one_way_flight",
        "life_margin",
        "launch_time",
        "mass",
        "offset",
        "track_directions",
        "weapon_wait",
        "colors",
        "stroke_width",
        "max_recoil",
        "recoil_increment",
        "energy_gain",
        "is_psychic",
        "ignores_shields",
        "hp_gain",
        "backup_speed",
        "radius",
        "separation_distance",
        "spawn_angle_increment",
        "track_speed",
        "track_range",
        "deceleration_time",
        "projectile_damage",
        "reunk_thrust",
        "reunk_increment",
        "spread_angle",
        "max_thrust",
        "thrust_increment",
        "thrust_wait",
        "look_ahead",
        "planet_look_ahead",
        "fade_duration",
        "max_marines",
        "retraction_frames",
        "advancing_frames",
        "retracting_frames",
        "area_width",
        "area_length",
        "gun_locations",
        "gun_directions",
        "number_of_bolts",
        "segment_length_min",
        "segment_length_max",
        "battery_gain",
        "excluded_radius",
        "recharge_on_planet",
        "gun_levels",
        "gun_level_mult",
        "gun_level_timer",
        "effect_frames",
        "effect_duration",
        "fragment_count",
        "fragment_life_time",
        "fragment_speed",
        "fragment_damage",
        "fragment_hp",
        "max_count",
        "jitter",
        "drain",
        "avoid_angle",
        "collision_wait",
        "ship_collision_wait",
        "ship_turn_wait",
        "base_speed",
        "silhouette_count",
        "silhouette_colors",
        "silhouette_distances",
        "anim_length",
    }
    _check_keys(kind, name, data, allowed, allowed - optional)

    values: dict[str, Any] = {
        "ship_name": _typed(kind, name, "ship_name", data["ship_name"], str),
        "ability_type": _typed(kind, name, "type", data["type"], str),
        "action": _typed(kind, name, "action", data["action"], str),
        "start_hp": _int_tuple(kind, name, data, "start_hp"),
        "damage": _int_tuple(kind, name, data, "damage"),
        "file_path": _typed(kind, name, "file_path", data["file_path"], str),
    }


    defaults = {
        "turn_wait": (float, 0),
        "end_anim": (int, 0),
        "end_anim_on_hit_only": (bool, False),
        "sprite_scale": (float, 1.0),
        "frames": (int, 1),
        "sprite_scale_x": (float, 1.0),
        "sprite_scale_y": (float, 1.0),
        "frame_delay": (int, 0),
        "has_sprites": (bool, True),
        "has_sound": (bool, True),
        "hit_parent": (bool, False),
        "hit_self": (bool, False),
        "hit_team": (bool, False),
        "inertia": (bool, False),
        "laser_vulnerable": (bool, True),
        "blocks_lasers": (bool, True),
        "life_time": (float, 0.0),
        "omnidirectional": (bool, False),
        "parent_vel": (float, 0.0),
        "speed": (float, 0.0),
        "tracking": (bool, False),
        "collide_planets": (bool, True),
        "collide_asteroids": (bool, True),
        "damage_asteroids": (bool, True),
        "collide_projectiles": (bool, True),
        "damage_projectiles": (bool, True),
        "collide_enemy_ships": (bool, True),
        "collide_friendly_ships": (bool, False),
        "collide_fighters": (bool, True),
        "is_psychic": (bool, False),
        "ignores_shields": (bool, False),
    }
    for key, (expected_type, default) in defaults.items():
        values[key] = _optional_typed(kind, name, data, key, expected_type, default)
    values["recharge_on_planet"] = _optional_typed(
        kind, name, data, "recharge_on_planet", bool, True
    )

    optional_fields = {
        "range": ("range", float),
        "one_way_flight": ("one_way_flight", float),
        "life_margin": ("life_margin", float),
        "launch_time": ("launch_time", float),
        "mass": ("mass", float),
        "offset": ("offset", float),
        "track_directions": ("track_directions", int),
        "weapon_wait": ("weapon_wait", float),
        "stroke_width": ("stroke_width", int),
        "max_recoil": ("max_recoil", float),
        "recoil_increment": ("recoil_increment", float),
        "energy_gain": ("energy_gain", int),
        "hp_gain": ("hp_gain", int),
        "backup_speed": ("backup_speed", float),
        "track_speed": ("track_speed", float),
        "track_range": ("track_range", float),
        "deceleration_time": ("deceleration_time", int),
        "projectile_damage": ("projectile_damage", int),
        "reunk_thrust": ("reunk_thrust", float),
        "reunk_increment": ("reunk_increment", float),
        "spread_angle": ("spread_angle", float),
        "max_thrust": ("max_thrust", float),
        "thrust_increment": ("thrust_increment", float),
        "thrust_wait": ("thrust_wait", float),
        "look_ahead": ("look_ahead", int),
        "planet_look_ahead": ("planet_look_ahead", int),
        "fade_duration": ("fade_duration", int),
        "max_marines": ("max_marines", int),
        "retraction_frames": ("retraction_frames", int),
        "advancing_frames": ("advancing_frames", int),
        "retracting_frames": ("retracting_frames", int),
        "area_width": ("area_width", int),
        "area_length": ("area_length", int),
        "radius": ("radius", int),
        "separation_distance": ("separation_distance", int),
        "spawn_angle_increment": ("spawn_angle_increment", float),
        "number_of_bolts": ("number_of_bolts", int),
        "segment_length_min": ("segment_length_min", int),
        "segment_length_max": ("segment_length_max", int),
        "battery_gain": ("battery_gain", int),
        "excluded_radius": ("excluded_radius", int),
        "gun_levels": ("gun_levels", int),
        "gun_level_mult": ("gun_level_mult", int),
        "gun_level_timer": ("gun_level_timer", int),
        "effect_frames": ("effect_frames", int),
        "effect_duration": ("effect_duration", int),
        "fragment_count": ("fragment_count", int),
        "fragment_life_time": ("fragment_life_time", int),
        "fragment_speed": ("fragment_speed", float),
        "fragment_damage": ("fragment_damage", int),
        "fragment_hp": ("fragment_hp", int),
        "max_count": ("max_count", int),
        "jitter": ("jitter", float),
        "drain": ("drain", int),
        "avoid_angle": ("avoid_angle", float),
        "collision_wait": ("collision_wait", int),
        "ship_collision_wait": ("ship_collision_wait", int),
        "ship_turn_wait": ("ship_turn_wait", int),
        "base_speed": ("base_speed", float),
        "silhouette_count": ("silhouette_count", int),
        "anim_length": ("anim_length", int),
    }
    for json_key, (attribute, expected_type) in optional_fields.items():
        values[attribute] = _optional_typed(
            kind, name, data, json_key, expected_type, None
        )
    values["colors"] = (
        _rgba_tuple(kind, name, data, "colors") if "colors" in data else None
    )
    if "gun_locations" in data:
        values["gun_locations"] = _int_pair_tuple(kind, name, data, "gun_locations")
    else:
        values["gun_locations"] = None
    if "gun_directions" in data:
        values["gun_directions"] = _number_tuple(
            kind, name, data, "gun_directions"
        )
    else:
        values["gun_directions"] = None
    if values["gun_directions"] is not None:
        if values["gun_locations"] is None:
            raise CatalogValidationError(
                f"Ability '{name}' defines gun_directions without gun_locations"
            )
        if len(values["gun_directions"]) != len(values["gun_locations"]):
            raise CatalogValidationError(
                f"Ability '{name}' gun_directions must match gun_locations"
            )
        if any(
            direction < 0 or direction >= 360
            for direction in values["gun_directions"]
        ):
            raise CatalogValidationError(
                f"Ability '{name}' gun_directions must be in [0, 360)"
            )
    values["silhouette_colors"] = (
        _rgba_tuple(kind, name, data, "silhouette_colors")
        if "silhouette_colors" in data
        else None
    )
    values["silhouette_distances"] = (
        _number_tuple(kind, name, data, "silhouette_distances")
        if "silhouette_distances" in data
        else None
    )
    values["_source_keys"] = tuple(data)

    if values["ability_type"] not in {
        "area",
        "special_object",
        "laser",
        "other",
        "projectile",
        "shield",
    }:
        raise CatalogValidationError(f"Ability '{name}' has unsupported type")
    if values["action"] not in {"A1", "A2", "A3"}:
        raise CatalogValidationError(f"Ability '{name}' has unsupported action")
    if values["frames"] <= 0:
        raise CatalogValidationError(f"Ability '{name}' frames must be positive")
    for field_name in (
        "gun_levels",
        "gun_level_mult",
        "gun_level_timer",
        "effect_frames",
        "effect_duration",
        "fragment_count",
        "fragment_life_time",
        "fragment_speed",
        "fragment_damage",
        "fragment_hp",
        "max_count",
        "jitter",
        "drain",
        "avoid_angle",
        "collision_wait",
        "ship_collision_wait",
        "ship_turn_wait",
        "anim_length",
        "stroke_width",
    ):
        if values[field_name] is not None and values[field_name] <= 0:
            raise CatalogValidationError(
                f"Ability '{name}' {field_name} must be positive"
            )
    if values["sprite_scale"] <= 0:
        raise CatalogValidationError(f"Ability '{name}' sprite_scale must be positive")
    if values["sprite_scale_x"] <= 0 or values["sprite_scale_y"] <= 0:
        raise CatalogValidationError(
            f"Ability '{name}' directional sprite scales must be positive"
        )
    silhouette_values = (
        values["silhouette_count"],
        values["silhouette_colors"],
        values["silhouette_distances"],
    )
    if any(value is not None for value in silhouette_values):
        if any(value is None for value in silhouette_values):
            raise CatalogValidationError(
                f"Ability '{name}' must define the complete silhouette configuration"
            )
        if values["silhouette_count"] <= 0:
            raise CatalogValidationError(
                f"Ability '{name}' silhouette_count must be positive"
            )
        if not (
            values["silhouette_count"]
            == len(values["silhouette_colors"])
            == len(values["silhouette_distances"])
        ):
            raise CatalogValidationError(
                f"Ability '{name}' silhouette configuration lengths must match"
            )
    if values["range"] is not None and values["range"] <= 0:
        raise CatalogValidationError(f"Ability '{name}' range must be positive")
    if values["ability_type"] == "laser":
        if values["colors"] is None or values["stroke_width"] is None:
            raise CatalogValidationError(
                f"Ability '{name}' laser requires colors and stroke_width"
            )
    if values["anim_length"] is not None:
        if values["colors"] is None or values["stroke_width"] is None:
            raise CatalogValidationError(
                f"Ability '{name}' circle effect requires colors and stroke_width"
            )
        if len(values["colors"]) != 2:
            raise CatalogValidationError(
                f"Ability '{name}' circle effect colors must contain 2 colors"
            )
        if values["range"] is None:
            raise CatalogValidationError(
                f"Ability '{name}' circle effect requires range"
            )
        if values["gun_locations"] is None:
            raise CatalogValidationError(
                f"Ability '{name}' circle effect requires gun_locations"
            )
    if (
        values["segment_length_min"] is not None
        and values["segment_length_max"] is not None
        and values["segment_length_min"] > values["segment_length_max"]
    ):
        raise CatalogValidationError(
            f"Ability '{name}' segment_length_min exceeds segment_length_max"
        )
    return AbilityDefinition(**values)


def build_catalogs(ship_entries, ability_entries):
    """Build validated catalogs and verify every ability references a known ship."""
    if not isinstance(ship_entries, Mapping):
        raise CatalogValidationError("Ship catalog must be a JSON object")
    if not isinstance(ability_entries, Mapping):
        raise CatalogValidationError("Ability catalog must be a JSON object")
    ships = {
        name: parse_ship_definition(name, data) for name, data in ship_entries.items()
    }
    abilities = {
        name: parse_ability_definition(name, data)
        for name, data in ability_entries.items()
    }
    for name, definition in abilities.items():
        if definition.ship_name not in ships:
            raise CatalogValidationError(
                f"Ability '{name}' references unknown ship '{definition.ship_name}'"
            )
    return MappingProxyType(ships), MappingProxyType(abilities)


SHIP_DEFINITIONS, ABILITY_DEFINITIONS = build_catalogs(
    read_json(const.SHIPS_JSON_PATH),
    read_json(const.ABILITIES_JSON_PATH),
)

# Temporary read-compatible aliases for specialized definitions and tests that
# still use JSON-key lookup. Values are immutable typed definitions, not dicts.
SHIPS_DATA = SHIP_DEFINITIONS
ABILITIES_DATA = ABILITY_DEFINITIONS
