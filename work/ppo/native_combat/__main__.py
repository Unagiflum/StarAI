"""Run from the repository root with python -B -m work.ppo.native_combat."""
import argparse
import os

from . import start, compact, directory, isolate


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='command',required=True)
    commands.add_parser('check-reference')
    commands.add_parser('prepare')
    commands.add_parser('build').add_argument('variant',nargs='?',default='both',
                                               choices=('general','pair','both'))
    for command in ('check-outputs','edges','grid','replay','check-update','smoke','freeze','window','_arm'):
        p = commands.add_parser(command)
        if command=='_arm':
            p.add_argument('run',type=directory)
        p.add_argument('build',type=directory)
        if command in ('check-update','replay'):
            p.add_argument('variant',choices=('general','pair'))
        if command=='replay':
            p.add_argument('values',type=int,nargs='*')
        if command in ('check-outputs','smoke','freeze','window','_arm'):
            p.add_argument('panel',type=directory)
        if command=='check-outputs':
            p.add_argument('saved',type=directory)
        if command=='window':
            p.add_argument('--training-paused',action='store_true',required=True,
                           help='Only after explicit user confirmation for this window')
        if command=='_arm':
            p.add_argument('arm',nargs='+')
    return cli.parse_args()


def main():
    args = arguments()
    cmd = args.command
    if cmd=='_arm':
        if os.environ.get('STARAI_CPP_WINDOW')!=args.run.name:
            raise SystemExit('Internal arm only')
        isolate(args.run)
        from .window import execute_child
        execute_child(args.run,args.build,args.panel,args.arm)
        return
    run = start()
    print(run.name,flush=True)
    if cmd=='window':
        from .window import window
        window(run,args.build,args.panel)
        return
    assets = compact()
    if cmd=='check-reference':
        from .fixtures import self_test
        self_test(run,assets)
    elif cmd=='edges':
        from .build import edges
        edges(run,args.build)
    elif cmd=='prepare':
        from .panels import prepare
        prepare(run)
    elif cmd=='build':
        from .build import build
        for name in ('general','pair'):
            if args.variant in (name,'both'):
                build(run,assets,name=='pair')
    elif cmd=='check-outputs':
        from .check import check_outputs
        check_outputs(run,args.build,args.panel,args.saved)
    elif cmd=='smoke':
        from .delivery import smoke
        smoke(run,args.build,args.panel)
    elif cmd=='freeze':
        import json
        from .fixtures import digest
        from .protocol import freeze
        path = run/'manifest.json'
        path.write_text(json.dumps(freeze(args.build,args.panel),indent=2))
        print(digest(path))
    else:
        from .check import grid,check_update,library,replay
        if cmd=='grid':
            grid(run,[args.build/(name+'.dll') for name in ('general','pair')])
        elif cmd=='check-update':
            check_update(run,library(args.build/(args.variant+'.dll')))
        elif cmd=='replay':
            replay(run,args.build/(args.variant+'.dll'),*args.values)


if __name__ == '__main__':
    main()
