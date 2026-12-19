"""Build only the private DLL. No application build or install."""
import json
from pathlib import Path
import subprocess

from . import HERE
from .fixtures import digest, tables


def compile_dll(run, specialized=False):
    vc = next(Path('C:/Program Files (x86)/Microsoft Visual Studio').glob('*/*/VC/Auxiliary/Build/vcvars64.bat'))
    name = 'pair' if specialized else 'general'
    flags = '/nologo /std:c++17 /O2 /GL /MD /EHsc /DNDEBUG /fp:strict /W3 /LD /I. /Qvec-report:1'
    if specialized:
        flags += ' /DSPECIALIZED'
    import sys
    import numpy
    base = Path(numpy.__file__).parent
    libs = f'"{base / "random/lib/npyrandom.lib"}" "{base / "_core/lib/npymath.lib"}"'
    command = f'cl {flags} "{HERE / "native.cpp"}" {libs} /link /LIBPATH:"{Path(sys.base_prefix)/"libs"}" /LTCG /MAP:{name}.map /OUT:{name}.dll'
    script = run / (name+'.cmd')
    script.write_text(f'@call "{vc}"\n@if errorlevel 1 exit /b 1\n{command}\n@if errorlevel 1 exit /b 1\n'
                      f'@dumpbin /dependents {name}.dll > {name}.imports\n'
                      f'@dumpbin /disasm {name}.dll > {name}.asm\n')
    p = subprocess.run([str(script)], cwd=run, capture_output=True, text=True, errors='replace')
    (run/(name+'.log')).write_text(p.stdout+p.stderr)
    if p.returncode:
        raise RuntimeError((p.stdout+p.stderr)[-2600:])
    path = run/(name+'.dll')
    stamp = dict(command=command, vc=str(vc), flags=flags, size=path.stat().st_size, dll=digest(path), tables=digest(run/'tables.inc'),
                 source={f.name:digest(f) for f in HERE.iterdir() if f.suffix in ('.cpp','.hpp')})
    (run/(name+'.json')).write_text(json.dumps(stamp, indent=2))
    return path


def build(run, assets, pair=False):
    from .bridge import library
    blocks = tables(assets, run)
    dll = library(compile_dll(run, pair))
    masks = [m for block in blocks for m in block]
    checks = 0
    for i, a in enumerate(masks):
        j = (13*i+57)%len(masks)
        b = masks[j]
        for dx,dy in [(0,0), (-7,13), (45,-16), (64,64), (-80,12)]:
            expected = a.overlap(b, (dx,dy)) is not None
            assert bool(dll.masks_overlap(i,j,dx,dy)) == expected
            checks += 1
    print(run.name, 'verified', checks, 'overlaps')


def edges(run, build):
    """Compile the source-only invariant driver with the same private headers."""
    import random
    import shutil
    import numpy as np
    from .fixtures import job, rollout
    key = rollout.battle_key(job(run).match)
    rng = random.Random(key)
    with (run/'states.bin').open('wb') as out:
        for s in (key,'speed|'+key,'original|'+key+'|2'):
            np.asarray(random.Random(s).getstate()[1],np.uint32).tofile(out)
        np.asarray([rng.getrandbits(32) for _ in range(2048)],np.uint32).tofile(out)
    shutil.copyfile(build/'tables.inc',run/'tables.inc')
    config = json.loads((build/'general.json').read_text())
    flags = config['flags'].replace(' /LD ',' ')
    script = run/'edges.cmd'
    script.write_text(f'@call "{config["vc"]}"\n@if errorlevel 1 exit /b 1\n'
                      f'cl {flags} "{HERE/"edges.cc"}" /link /LTCG /OUT:edges.exe\n')
    subprocess.run([str(script)],cwd=run,check=True)
    subprocess.run([str(run/'edges.exe')],cwd=run,check=True)
