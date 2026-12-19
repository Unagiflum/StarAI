from . import start, compact


def main():
    import sys
    if sys.argv[1:] == ['check-reference']:
        run = start()
        assets = compact()
        from .fixtures import self_test
        self_test(run, assets)
    else:
        raise SystemExit('Expected check-reference')


if __name__ == '__main__':
    main()
