"""Standalone accelerator build. Run with python -B -m native.ppo.build."""
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from src.persistence import atomic_copy_file
from src.training.ppo import native_manifest as manifest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def tables(assets, out):
    """Pack pygame bitmaps in little-endian row order with a zero guard word."""
    import numpy as np
    import pygame
    from src import const
    from src.Objects.Space.space_obj import Planet
    from src.Objects.Ships.launch_geometry import direction_vector, mask_projection_bounds
    from src.Objects.Ships.catalog import ABILITY_DEFINITIONS, SHIP_DEFINITIONS
    from src.training.baseline import engine, ship_specs
    from src.training import contracts as schema
    from src.training.baseline import arena
    from src.training.ppo import reflection
    from src.training.ppo.native import CODED, PROJECTILES, SHIPS
    from src.training.harm import harm_profile_for_name

    ships = {name: arena.new_arena_battle(arena.ArenaMatch(name, "Yehat", 0))[0].player1
             for name in SHIPS}
    bodies = list(ships.values())
    from dataclasses import replace
    from src.Objects.Ships.Chenjesu.A1.ChenjesuA1 import ChenjesuA1Shard
    definitions = dict(ABILITY_DEFINITIONS)
    crystal = definitions["ChenjesuA1"]
    definitions["ChenjesuA1Shard"] = replace(
        crystal, start_hp=(crystal.fragment_hp,), damage=(crystal.fragment_damage,),
        speed=crystal.fragment_speed, life_time=crystal.fragment_life_time)
    for name in PROJECTILES:
        if name == "ChenjesuA1Shard":
            shard = ChenjesuA1Shard(bodies[-1], 0)
            shard.masks = (shard.shard_mask,)
            bodies.append(shard)
            continue
        ship, slot = ABILITY_DEFINITIONS[name].ship_name, name[-2:]
        cls = getattr(import_module(f"src.Objects.Ships.{ship}.{slot}.{name}"), name)
        bodies.append(cls(ships[ship]))
        if name == "OrzA3":
            marine = bodies[-1]
            marine.masks = (marine.red_flight_mask, marine.green_flight_mask)
    from src.Objects.Ships.ZoqFotPik.A2.ZoqFotPikA2 import ZoqFotPikA2
    parent = ships["ZoqFotPik"]
    tongue = ZoqFotPikA2(parent)
    masks_by_age, lengths = [], []
    for age in range(tongue._duration):
        for heading in range(64):
            parent.heading = heading
            parent.rotation = heading * const.TURN_ANGLE
            tongue._sync_to_parent(age)
            masks_by_age.append(tongue.get_collision_mask())
        lengths.append(tongue.current_length)
    blocks = [b.masks for b in bodies] + [assets.asteroid().masks]
    charge = bodies[len(ships) + PROJECTILES.index("MelnormeA1")]
    blocks[len(ships) + PROJECTILES.index("MelnormeA1")] = [m for level in charge.level_masks for m in level]
    forms = (("Androsynth", "A2", ship_specs.FORM_BLAZER, "blazer"),
             ("Mmrnmrhm", "YWing", ship_specs.FORM_YWING, "ywing"))
    planets = []
    for item in Planet._planet_data.values():
        assert (item['Diameter'], item['Gravity']) == (300, 1.0)
        planets.append(assets.image(item['Image'], (300, 300), with_mask=True).mask)
    from src.Objects.Ships.Umgah.A1.UmgahA1 import UmgahA1
    cone = UmgahA1(ships['Umgah'])
    from src.Objects.Ships.Syreen.A2.SyreenCrew import SyreenCrew
    blocks.extend([planets, masks_by_age, [m for frame in cone.masks for m in frame],
                   [SyreenCrew(ships["Syreen"]).get_collision_mask()]])
    for name, form, _, _ in forms:
        blocks.append(assets.ship_form(name, form).masks)
    blocks.append(list(ships["Chmmr"].satellites[0].masks))
    alpha = [s.base_sprites[0] for s in ships.values()]
    alpha.extend(assets.ship_form(name, form).sprites[0] for name, form, _, _ in forms)
    blocks.append([pygame.mask.from_surface(sprite, threshold=200) for sprite in alpha])
    code = ['// Generated from compact assets and schemas 15/1.']
    assert (schema.OBSERVATION_SCHEMA_VERSION, schema.OBSERVATION_INPUT_SIZE,
            schema.ACTION_SCHEMA_VERSION, const.SHIP_DIRECTIONS) == (15, 682, 1, 64)

    def array(kind, name, values):
        code.append(f'constexpr {kind} {name}[] = {{' + ','.join(map(str, values)) + '};')

    assert const.FPS == 24 and const.ARENA_SIZE == 8000 and const.MAX_GRAV_WHIP == 72
    assert const.DEFAULT_GAMEPLAY["asteroid_count"] == 5 and len(schema.ACTION_INDEX_TABLE) == 24
    assert all(len(b.masks) == 64 or b.name == "Slylandro" or b.omnidirectional for b in bodies) and len(planets) > 0
    words, masks = [], []
    labels = (*SHIPS, *PROJECTILES, "ROCK", "PLANET", "TONGUE", "CONE", "CREW", "BLAZER", "YWING", "SATELLITE", "ALPHA")
    for label, block in zip(labels, blocks, strict=True):
        label += "_MASK"
        code.append(f'constexpr int {label} = {len(masks)}, {label}_COUNT = {len(block)};')
        for mask in block:
            w, h = mask.get_size()
            stride = (w + 63)//64 + 1
            data = np.zeros((h, stride*64), np.uint8)
            data[:, :w] = pygame.surfarray.array_red(mask.to_surface()).T > 0
            packed = np.packbits(data, axis=1, bitorder='little').view('<u8')
            assert sum(int(n).bit_count() for n in packed.flat) == mask.count()
            masks.append(f'{{{w},{h},{stride},{len(words)}}}')
            words.extend(map(int, packed.flat))
    code.append('constexpr unsigned long long bits[] = {')
    for pos in range(0, len(words), 16):
        code.append(','.join(hex(n)+'ULL' for n in words[pos:pos+16])+',')
    code.append('};')
    code.append(f"constexpr double chargeDistance = {const.PROJ_GAP*2 - mask_projection_bounds(charge.reference_mask, 0)[0]};")
    code.append(f"constexpr int chargePeriod = {charge.gun_level_timer}, chargeMax = {charge.gun_levels-1}, chargeGrowth = {charge.gun_level_mult};")
    code.append(f"constexpr int confusionFrames = {ABILITY_DEFINITIONS['MelnormeA2'].effect_duration};")
    array('Mask', 'masks', masks)
    array('int', 'actions', [a.mask for a in schema.ACTION_INDEX_TABLE])
    array('int', 'flip', reflection.COLUMNS)
    array('int', 'signs', reflection.SIGNS.astype(int))
    array('int', 'opposite', reflection.ACTIONS)
    array('int', 'type_index', [schema.SHIP_TYPE_CATALOG_ORDER.index(x) for x in SHIPS])
    array('double', 'baseValue', [harm_profile_for_name(x).scale for x in SHIPS])
    array('double', 'normalCrew', [harm_profile_for_name(x).normal_crew for x in SHIPS])
    array('double', 'scale_harm', [harm_profile_for_name(x).scale * harm_profile_for_name(x).life_factor for x in SHIPS])
    angles = [i*const.TURN_ANGLE for i in range(64)]
    array('Vec', 'forward', ['{%r,%r}' % direction_vector(a) for a in angles])

    def row(values):
        return "{" + ",".join(map(str, values)) + "}"

    array("int", "firstMask", [f"{name}_MASK" for name in (*SHIPS, *PROJECTILES)])
    array("Vec", "sizes", [row(b.size) for b in bodies])
    array("int", "extension", lengths)
    array("Vec", "probeSizes", [row(p) for p in ships['Slylandro']._hull_sizes])
    array("Vec", "probeCandidates", [row(p) for p in ships['Slylandro']._candidate_sizes])
    array("Vec", "anchors", [row(p) for p in cone.anchor_offsets])
    hulls = []
    for name in SHIPS:
        spec = ship_specs.ship_spec(name)
        h = SHIP_DEFINITIONS[name]
        assert h.inertia or name in ("Arilou", "Slylandro")
        hulls.append(row([h.max_hp, h.max_energy, h.energy_regen, h.energy_wait, h.max_thrust,
                          h.thrust_increment, h.thrust_wait, h.turn_wait, h.a1_cost, h.a1_wait,
                          h.a2_cost, h.a2_wait, h.mass, engine.planet_horizon_frames(spec), h.start_energy,
                          spec.planet_reach + ship_specs.PLANET_RADIUS]))
    array("Hull", "hulls", hulls)
    for name, form, flight, label in forms:
        h = SHIP_DEFINITIONS[name]
        a = h.forms[form]
        spec = ship_specs.ship_spec(name, flight)
        stats = row([h.max_hp, h.max_energy, a.energy_regen, a.energy_wait, a.max_thrust,
                     a.thrust_increment, a.thrust_wait, a.turn_wait, a.a1_cost, a.a1_wait,
                     h.a2_cost, h.a2_wait, a.mass or h.mass, engine.planet_horizon_frames(spec),
                     h.start_energy, spec.planet_reach + ship_specs.PLANET_RADIUS])
        code.append(f"constexpr Hull {label}Stats = {stats};")
        code.append(f"constexpr Vec {label}Size = {row(assets.ship_form(name, form).size)};")
    array("int", "primary", [len(SHIPS) + PROJECTILES.index(name + "A1")
                             if name + "A1" in PROJECTILES else 0 for name in SHIPS])
    shots, guns = [], []
    for name, b in zip(PROJECTILES, bodies[len(SHIPS):], strict=True):
        a = definitions[name]
        gap = const.PROJ_GAP * (2 if a.omnidirectional else 1)
        array("double", name + "Gap",
              [gap - mask_projection_bounds(b.masks[0 if a.omnidirectional else i], angle)[0]
               for i, angle in enumerate(angles)])
        if name == "ZoqFotPikA1":
            array("double", "spitLaunch",
                  [gap - mask_projection_bounds(m, angle)[0] for m in b.masks for angle in angles])
            array("Vec", "spitSizes", [row(v) for v in b.sizes])
        data = (a.start_hp[0], a.damage[0], a.speed, a.life_time, a.turn_wait,
                round((a.gun_directions or (0,))[0] / const.TURN_ANGLE), len(guns), a.omnidirectional, a.frames,
                max(1, round(a.frame_delay)), a.inertia, name.endswith(("A2", "A3")), a.tracking, a.hit_parent, a.hit_self,
                len(a.gun_locations or ()), a.parent_vel)
        shots.append(row([*map(int, data), name + "Gap"]))
        w, h = ships[a.ship_name].sprites[0].get_size()
        if name == "MmrnmrhmYWingA1":
            w, h = assets.ship_form(a.ship_name, "YWing").sprites[0].get_size()
        guns.extend(row((x - w//2, y - h//2)) for x, y in (a.gun_locations or ()))
    array("Shot", "shots", shots)
    cannon = ABILITY_DEFINITIONS["DruugeA1"]
    code.append(f"constexpr int furnaceGain = {ABILITY_DEFINITIONS['DruugeA2'].energy_gain};")
    code.append(f"constexpr double recoilMax = {cannon.max_recoil}, recoilStep = {cannon.recoil_increment};")
    for ship, slot, label in (("Earthling", "A2", "laserGun"), ("Shofixti", "A2", "gloryGun"),
                              ("ZoqFotPik", "A2", "tongueGun"), ("Umgah", "A1", "coneGun"),
                              ("Syreen", "A2", "songGun"), ("Arilou", "A1", "autoGun"),
                              ("Chmmr", "A1", "avatarGun"), ("Vux", "A1", "vuxGun")):
        w, h = ships[ship].sprites[0].get_size()
        x, y = ABILITY_DEFINITIONS[ship + slot].gun_locations[0]
        code.append(f"constexpr int {label} = {len(guns)};")
        guns.append(row((x - w//2, y - h//2)))
    code.append(f"constexpr double projectileGap = {const.PROJ_GAP};")
    code.append(f"constexpr double gloryRange = {ABILITY_DEFINITIONS['ShofixtiA2'].range};")
    code.append(f"constexpr int twinGun = {len(guns)};")
    w, h = ships["Mmrnmrhm"].sprites[0].get_size()
    guns.extend(row((x-w//2, y-h//2)) for x, y in ABILITY_DEFINITIONS["MmrnmrhmXFormA1"].gun_locations)
    array("Vec", "guns", guns)

    # Original aims from the observed centre using its own mount geometry,
    # including the Y-wing sprite. The live simulation uses different gaps.
    from src.training.original import cyborg, geometry
    from src.Objects.Ships.projectile_motion import collision_ticks, SPEED_CURVES
    from src.training.baseline.threats import PLASMA_RADII

    array("double", "preferred", [cyborg.RANGES[name] for name in SHIPS])
    array("double", "shotReach", [ship_specs.ship_spec(name).shot_reach for name in SHIPS])
    array("double", "plasmaRadii", PLASMA_RADII)
    for key, label in (("EarthlingA1", "nukeCurve"), ("ZoqFotPikA1", "spitCurve")):
        array("double", label, SPEED_CURVES[key])
    mounts, weapons = [], []
    variants = [(name, "base", 1) for name in SHIPS]
    variants.extend([("Mmrnmrhm", "ywing", 1), ("Melnorme", "base", 2)])
    for name, form, action in variants:
        spec = ship_specs.weapon_spec(name, action, form)
        kind = 1 if spec.auto_aims else {"laser": 2, "area": 3}.get(spec.kind, 0)
        offsets = geometry.mounts(name, form, action) if kind in (0, 2) else ()
        weapons.append(row([kind, len(mounts), len(offsets), spec.range, spec.speed,
                            spec.parent_velocity, collision_ticks(spec.ability_name, spec.life_frames)]))
        mounts.extend(row(values) for values in offsets)
    array("AimMount", "aimMounts", mounts)
    array("AimWeapon", "aimWeapons", weapons)
    code.append(f"constexpr double satelliteRange = {definitions['ChmmrSatelliteLaser'].range};")
    code.append(f"constexpr int marinesLimit = {definitions['OrzA3'].max_marines};")
    code.append(f"constexpr double retroSpeed = {definitions['UmgahA2'].backup_speed * const.SPEED_SCALE};")
    code.append(f"constexpr double shieldLife = {definitions['YehatA2'].life_time};")
    code.append(f"constexpr double plasmaPeriod = {definitions['MyconA1'].frame_delay};")
    # Resolve Python's pair overrides once, including the no-visible-foe
    # rules. Keep the order of specials and of weapon claims intact.
    from src.training.baseline import behaviours as behaviour
    from src.training.baseline.threats import enemy_weapon_for
    import math

    def literal(v):
        if v is None:
            return "-1"
        if isinstance(v, bool):
            return str(int(v))
        return "INFINITY" if math.isinf(v) else repr(v)

    def record(*values):
        return row(map(literal, values))

    def band(v):
        if v is None:
            return "{}"
        return record(True, v.near, v.far, v.outside_reach_margin, v.min_width, v.reach_cap,
                      v.approach_speed, behaviour.BAND_INSIDE_POSTURES.index(v.inside),
                      v.run_offset, v.back_off, v.intercept)

    def weapon_use(v):
        if v is None:
            return "{}"
        return record(1 + behaviour.FIRE_KINDS.index(v.kind), v.range_fraction, v.reserve,
                      v.aim, v.satellites, v.tolerance, v.threat_seconds, v.on_crew_loss, v.fire_share)

    rules = []
    plans = []
    def action_range(keys):
        start = len(rules)
        rules.extend(keys)
        return start, len(rules)

    for name in SHIPS:
        for foe in (*SHIPS, None):
            b = behaviour.ship_behaviour(name, foe)
            early = action_range(b.specials + ((b.form_switch,) if b.form_switch else ()))
            late = action_range(b.late_specials)
            flags = [b.evade, b.evade_headings, b.shoot_down, b.run_from_threats, b.dodge_unseen,
                     b.keep_moving, b.keep_moving_takes_aim, b.coast_above_top_speed, b.confusion_aware,
                     b.planet_horizon_frames, *early, *late, b.recharge_battery, b.recharge_resume,
                     b.recharge_run_offset, b.satellite_band_above, behaviour.REENGAGE_AFTER.get((name, foe))]
            plans.append(row([*map(literal, flags), band(b.band), band(b.satellite_band),
                              weapon_use(b.weapon_use(1)), weapon_use(b.weapon_use(2))]))
    code.append("enum class Rule {" + ",".join(sorted(set(rules))) + "};")
    array("Rule", "rules", ["Rule::" + name for name in rules])
    array("Behaviour", "plans", plans)
    weapons = []
    for name, form, _ in variants[:-1]:
        for slot in (1, 2):
            w = ship_specs.weapon_spec(name, slot, form)
            category = {"projectile": 1, "laser": 2, "area": 3, "special_object": 4}.get(w.kind, 0)
            weapons.append(record(category, w.range, w.speed, w.parent_velocity, w.tracking, w.damage,
                                  w.inertial, w.life_frames, w.turn_wait, bool(w.speeds), w.auto_aims, w.gun_directions[0]))
    array("Weapon", "weapons", weapons)
    array("bool", "psychicImmune", [int(bool(getattr(SHIP_DEFINITIONS[n], "immune_to_psychic", False)))
                                   for n in SHIPS])
    array("bool", "nativeCoded", [int(n in CODED) for n in SHIPS])
    code.append(f"constexpr double gloryPower = {definitions['ShofixtiA2'].damage[0]};")
    code.append(f"constexpr double tongueWidth = {definitions['ZoqFotPikA2'].area_width or 10};")
    code.append(f"constexpr double myconGain = {ship_specs.ship_spec('Mycon').hp_gain};")
    code.append(f"constexpr double cloakFrames = {definitions['IlwrathA2'].fade_duration or 5};")
    tracks = []
    for name, form, _ in variants[:-1]:
        for group in ("enemy_a1", "enemy_non_a1"):
            gun = enemy_weapon_for(name, group, form)
            vulnerable = bool(gun and gun.kind in ("projectile", "special_object")
                              and definitions[gun.ability_name].laser_vulnerable)
            tracks.append(record(gun.turn_wait + 1, gun.inertial, vulnerable) if gun else "{}")
    array("Tracking", "tracking", tracks)
    code.append(f"constexpr double fighterRange = {definitions['KzerZaA2Laser'].range};")
    code.append(f"constexpr double orbitRadius = {engine.SATELLITE_ORBIT};")
    code.append(f"constexpr double orbitStep = {engine.SATELLITE_TURN_RADIANS};")
    (out/'tables.inc').write_text('\n'.join(code), encoding='ascii')


def find_vcvars():
    for variable in ("ProgramFiles(x86)", "ProgramFiles"):
        if folder := os.environ.get(variable):
            root = Path(folder) / "Microsoft Visual Studio"
            for path in sorted(root.glob("*/*/VC/Auxiliary/Build/vcvars64.bat"), reverse=True):
                if path.is_file():
                    return path
    raise RuntimeError("Install the x64 Visual Studio C++ tools to build the PPO accelerator")


def compile_dll(directory):
    import numpy

    vcvars = find_vcvars()
    base = Path(numpy.__file__).parent
    flags = "/nologo /std:c++17 /O2 /GL /MD /EHsc /DNDEBUG /fp:strict /W3 /LD /I."
    script = directory / "compile.cmd"
    script.write_text(
        f'@call "{vcvars}"\n@if errorlevel 1 exit /b 1\n'
        f'cl /nologo /c /std:c++17 /O2 /MD /arch:AVX2 /fp:strict /W3 "{HERE / "packed.cpp"}"\n'
        '@if errorlevel 1 exit /b 1\n'
        f'cl {flags} "{HERE / "native.cpp"}" packed.obj "{base / "random/lib/npyrandom.lib"}" '
        f'"{base / "_core/lib/npymath.lib"}" /link /LIBPATH:"{Path(sys.base_prefix) / "libs"}" '
        f'/LTCG /OUT:{manifest.DLL}\n')
    subprocess.run([str(script)], cwd=directory, check=True)


def publish(directory):
    # A Windows rename preserves the private build directory's permissions.
    # Create each file in the checkout so the trainer and packager can read it.
    for name in (manifest.DLL, manifest.MANIFEST):
        atomic_copy_file(directory / name, directory.parent / name)


def build(directory):
    os.environ.update(STARAI_DATA_DIR=str(directory / "data"), SDL_VIDEODRIVER="dummy",
                      SDL_AUDIODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1",
                      STARAI_PPO_NATIVE="0")
    from src.resources import HeadlessAssetManager
    from src.training.baseline import arena
    from src.training.ppo import identity

    arena.apply_arena_settings()
    arena._COMPACT_RESOURCES = HeadlessAssetManager()
    game = identity.loaded()
    code, assets = identity._tree_digests(ROOT / "src", game.stamp[0], [])
    hashes = {k: manifest.sha256(v) for k, v in manifest.sources(ROOT).items()}
    tables(arena._COMPACT_RESOURCES, directory)
    compile_dll(directory)
    identity.require_current()
    if hashes != {k: manifest.sha256(v) for k, v in manifest.sources(ROOT).items()}:
        raise RuntimeError("Native sources changed while compiling")
    hashes.update(game.simulation["dependencies"])
    hashes[manifest.DLL] = manifest.sha256(directory / manifest.DLL)
    info = dict(abi=manifest.ABI, code=code, assets=assets, python=game.simulation["abi"],
                numpy=game.simulation["numpy"], dependencies=manifest.dependencies(hashes))
    (directory / manifest.MANIFEST).write_text(json.dumps(info, indent=2, sort_keys=True), encoding="utf-8")
    publish(directory)
    print("Built", directory.parent / manifest.DLL)


if __name__ == "__main__":
    if sys.platform != "win32" or sys.maxsize < 2**32 or not __debug__:
        raise SystemExit("Use Windows x64 Python without -O for the schema checks.")
    output = ROOT / manifest.DIRECTORY
    if output.resolve() != output:
        raise SystemExit("The accelerator output must be a local checkout directory.")
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        build(Path(temporary))
