"""Private Yehat/Earthling investigation. No game imports at module load."""

import os
from pathlib import Path
import sys
import tempfile
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUTPUT = ROOT / 'work/measurements/ppo/performance'


def directory(name):
    if not name.isascii() or not name.replace('-', '').replace('_', '').isalnum():
        raise ValueError(name)
    path = OUTPUT / ('cpp-' + name)
    if path.resolve() != path:
        raise ValueError(f'Linked output path {path}')
    return path


def isolate(run):
    if 'src.const' in sys.modules:
        raise RuntimeError('isolate before importing the game')
    if run.resolve() != run or not run.is_relative_to(OUTPUT):
        raise ValueError(run)
    root = run / ('process-' + uuid.uuid4().hex)
    root.mkdir(parents=True)
    os.environ.update(STARAI_DATA_DIR=str(root / 'data'), SDL_VIDEODRIVER='dummy',
                      SDL_AUDIODRIVER='dummy', PYGAME_HIDE_SUPPORT_PROMPT='1',
                      TEMP=str(root), TMP=str(root), TMPDIR=str(root))
    tempfile.tempdir = str(root)
    return root


def start(name=None):
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    run = directory(name or uuid.uuid4().hex[:12])
    run.mkdir(parents=True)
    isolate(run)
    return run


def compact():
    from src.training.baseline import arena
    from src.resources import HeadlessAssetManager
    arena.apply_arena_settings()
    arena._COMPACT_RESOURCES = HeadlessAssetManager()
    return arena._match_resources(arena.ArenaMatch('Yehat', 'Earthling', 0))
