from . import start, compact


def main():
    import sys
    if sys.argv[1:] == ['check-reference']:
        run = start()
        assets = compact()
        from .fixtures import self_test
        self_test(run, assets)
    elif sys.argv[1] == 'grid':
        from . import directory
        run = start()
        compact()
        from .check import grid
        print(run.name,flush=True)
        grid(run,[directory(sys.argv[2])/(name+'.dll') for name in ('general','pair')])
    elif sys.argv[1] == 'check-update':
        from . import directory
        run = start()
        compact()
        from .check import check_update, library
        check_update(run,library(directory(sys.argv[2])/(sys.argv[3]+'.dll')))
    elif sys.argv[1] in ('build','replay'):
        from . import directory
        if sys.argv[1]=='build':
            run=start()
            assets=compact()
            from .build import build
            build(run,assets, 'pair' in sys.argv)
        else:
            run=start()
            compact()
            from .check import replay
            replay(run,directory(sys.argv[2])/(sys.argv[3]+'.dll'),*map(int,sys.argv[4:]))
    else:
        raise SystemExit('Expected check-reference')


if __name__ == '__main__':
    main()
