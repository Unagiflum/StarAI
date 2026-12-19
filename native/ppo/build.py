"""Standalone optional accelerator build. Run with python -B -m native.ppo.build."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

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
    from src.Objects.Ships.catalog import ABILITY_DEFINITIONS
    from src.Objects.Ships.Yehat.A1.YehatA1 import YehatA1
    from src.Objects.Ships.Earthling.A1.EarthlingA1 import EarthlingA1
    from src.training import contracts as schema
    from src.training.baseline import arena
    from src.training.ppo import reflection
    from src.training.ppo.native import SHIPS
    from src.training.harm import harm_profile_for_name

    s, _ = arena.new_arena_battle(arena.ArenaMatch('Yehat', 'Earthling', 0))
    bodies = [s.player1, s.player2, YehatA1(s.player1), EarthlingA1(s.player2)]
    blocks = [b.masks for b in bodies] + [assets.asteroid().masks]
    planets = []
    for item in Planet._planet_data.values():
        assert (item['Diameter'], item['Gravity']) == (300, 1.0)
        planets.append(assets.image(item['Image'], (300, 300), with_mask=True).mask)
    blocks.append(planets)
    code = ['// Generated from compact assets and schemas 15/1.']
    assert (schema.OBSERVATION_SCHEMA_VERSION, schema.OBSERVATION_INPUT_SIZE,
            schema.ACTION_SCHEMA_VERSION, const.SHIP_DIRECTIONS) == (15, 682, 1, 64)

    def array(kind, name, values):
        code.append(f'constexpr {kind} {name}[] = {{' + ','.join(map(str, values)) + '};')

    words, masks = [], []
    for label, block in zip(('Y_MASK', 'E_MASK', 'BOLT_MASK', 'NUKE_MASK', 'ROCK_MASK', 'PLANET_MASK'),
                            blocks, strict=True):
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
    array('Mask', 'masks', masks)
    array('int', 'actions', [a.mask for a in schema.ACTION_INDEX_TABLE])
    array('int', 'flip', reflection.COLUMNS)
    array('int', 'signs', reflection.SIGNS.astype(int))
    array('int', 'opposite', reflection.ACTIONS)
    array('int', 'type_index', [schema.SHIP_TYPE_CATALOG_ORDER.index(x) for x in SHIPS])
    array('double', 'scale_harm', [harm_profile_for_name(x).scale for x in SHIPS])
    angles = [i*const.TURN_ANGLE for i in range(64)]
    array('Vec', 'forward', ['{%r,%r}' % direction_vector(a) for a in angles])
    for b in bodies[2:]:
        array('double', b.name+'Gap',
              [const.PROJ_GAP-mask_projection_bounds(m, a)[0] for m, a in zip(b.masks, angles)])
    guns = []
    for b, key in [(bodies[0], 'YehatA1'), (bodies[1], 'EarthlingA1'), (bodies[1], 'EarthlingA2')]:
        w, h = b.sprites[0].get_size()
        guns += ['{%d,%d}' % (x-w//2, y-h//2) for x, y in ABILITY_DEFINITIONS[key].gun_locations]
    array('Vec', 'guns', guns)
    (out/'tables.inc').write_text('\n'.join(code), encoding='ascii')
    return blocks


def compile_dll(directory):
    import numpy

    vcvars = next(Path("C:/Program Files (x86)/Microsoft Visual Studio").glob(
        "*/*/VC/Auxiliary/Build/vcvars64.bat"), None)
    if vcvars is None:
        raise RuntimeError("Install the x64 Visual Studio C++ tools to build the optional accelerator")
    base = Path(numpy.__file__).parent
    flags = "/nologo /std:c++17 /O2 /GL /MD /EHsc /DNDEBUG /fp:strict /W3 /LD /I."
    script = directory / "compile.cmd"
    script.write_text(
        f'@call "{vcvars}"\n@if errorlevel 1 exit /b 1\n'
        f'cl {flags} "{HERE / "native.cpp"}" "{base / "random/lib/npyrandom.lib"}" '
        f'"{base / "_core/lib/npymath.lib"}" /link /LIBPATH:"{Path(sys.base_prefix) / "libs"}" '
        f'/LTCG /OUT:{manifest.DLL}\n')
    subprocess.run([str(script)], cwd=directory, check=True)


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
    for name in (manifest.DLL, manifest.MANIFEST):
        (directory / name).replace(directory.parent / name)
    print("Built", directory.parent / manifest.DLL)


if __name__ == "__main__":
    if sys.platform != "win32" or sys.maxsize < 2**32 or not __debug__:
        raise SystemExit("Use Windows x64 Python without -O for the schema checks.")
    output = ROOT / manifest.DIRECTORY
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        build(Path(temporary))
