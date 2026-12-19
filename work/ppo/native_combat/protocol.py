"""Pure schedule and manifests. No clocks or worker startup here."""
import json
from . import HERE


def cases(index,serial,arm):
    """Repeated arms share multiple panels in one fresh, warmed process."""
    tests = []
    if arm in ('python','general','pair','py-sim','sim','pair-sim'):
        if not serial:
            tests.append(('populated',300))
        if serial or index<3:
            tests.append(('populated',36))
        if not serial and index<3 and arm in ('python','general','pair'):
            tests.extend([('populated',12),('empty',36)])
    elif arm in ('process','record') and not serial and index<3:
        tests.append(('populated',300))
    elif arm=='control' and not serial and index<3:
        tests.append(('populated',36))
    elif arm in ('tick','once') and serial:
        tests.append(('populated',36))
    return tests


def schedule(pairs=5):
    for index in range(pairs):
        for serial in (True,False):
            arms = ['control','python','general','pair','py-sim','sim','pair-sim',
                    'process','record','once','tick']
            for arm in arms[::(-1 if index%2 else 1)]:
                if cases(index,serial,arm):
                    yield index,serial,arm


def freeze(build,panel):
    from .fixtures import digest
    from .panels import verify_inputs
    inputs = verify_inputs(panel)
    if len(inputs['pilots'])!=2:
        raise ValueError('Use fitted pilots')
    source = {p.name:digest(p) for p in HERE.iterdir() if p.suffix in ('.cpp','.hpp','.py','.cc')}
    variants = {}
    for name in ('general','pair'):
        manifest = json.loads((build/(name+'.json')).read_text())
        if (manifest['dll']!=digest(build/(name+'.dll'))
                or manifest['tables']!=digest(build/'tables.inc')
                or manifest['source']!={f:h for f,h in source.items() if f.endswith(('.hpp','.cpp'))}):
            raise RuntimeError('Native source or build changed')
        variants[name] = manifest
    return dict(build=build.name,panel=panel.name,panel_hash=digest(panel/'panel.json'),
                game=inputs['game'],variants=variants,source=source,schedule=list(schedule()))
