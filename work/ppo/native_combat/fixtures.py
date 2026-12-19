"""Frozen, private Python inputs and diagnostics. Import only after isolate()."""
import hashlib
import json
import math
from dataclasses import replace, fields
from pathlib import Path
from unittest.mock import patch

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
from src.training.ppo import rollout, reflection
from src.training.harm import harm_profile_for_name
from work.ppo.performance_inputs import fixture_pilot, identity
from work.ppo.performance_replay import trace_frames, difference

SHIPS = ('Yehat', 'Earthling')
KINDS = (*SHIPS, 'YehatA1', 'EarthlingA1', 'YehatA2', 'EarthlingA2', 'Asteroid', 'Planet')
STATE = ('kind', 'side', 'born', 'x', 'y', 'vx', 'vy', 'heading', 'hp', 'energy',
         'ttl', 'turn', 'credits', 'progress', 'spend', 'regen', 'a1', 'a2',
         'thrust', 'entry', 'sprite', 'spin', 'trackable', 'tracking', 'prev_x', 'prev_y')
MAX_OBJECTS = 64
STRIDE = 8 + len(STATE) * MAX_OBJECTS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixtures(root, symmetric=True):
    for name in SHIPS:
        w = fixture_pilot(name)
        if symmetric:
            cols = reflection.COLUMNS
            w = replace(w, mean=(w.mean + w.mean[cols]*reflection.SIGNS)*0.5,
                        scale=(w.scale + w.scale[cols])*0.5, enforce_symmetry=True)
        w.save(root / (name + '.npz'))


def job(root, seed=131700, cell=0, mode=0, frames=1200, reverse=False, **opts):
    ship, other = SHIPS[::(-1 if reverse else 1)]
    match = arena.ArenaMatch(ship, other, seed, ship_condition=arena.CELLS[cell][0],
                             opponent_condition=arena.CELLS[cell][1])
    vs = (rollout.Opponent(str(root / (other+'.npz'))), rollout.BASELINE, rollout.ORIGINAL)
    return rollout.RolloutJob(match, str(root / (ship+'.npz')), vs[mode], frames=frames, **opts)


def tables(assets, out):
    """Pack pygame bitmaps in little-endian row order with a zero guard word."""
    s, _ = arena.new_arena_battle(job(out).match)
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
    array('double', 'radii', [max(b.size)*.5 for b in bodies])
    guns = []
    for b, key in [(bodies[0], 'YehatA1'), (bodies[1], 'EarthlingA1'), (bodies[1], 'EarthlingA2')]:
        w, h = b.sprites[0].get_size()
        guns += ['{%d,%d}' % (x-w//2, y-h//2) for x, y in ABILITY_DEFINITIONS[key].gun_locations]
    array('Vec', 'guns', guns)
    (out/'tables.inc').write_text('\n'.join(code), encoding='ascii')
    return blocks


def state(sim, row):
    objects = sim.world.objects
    if len(objects) > MAX_OBJECTS:
        raise OverflowError(len(objects))
    row[:8] = (len(objects), sim.rng.getstate()[1][-1], sim.training_opponent_absent,
               sim.player1.current_hp, sim.player2.current_hp,
               getattr(sim.player1, 'pressure_quiet_frames', 0),
               getattr(sim.player2, 'pressure_quiet_frames', 0), len(sim.training_event_ledger.events))
    for dst, o in zip(row[8:].reshape(-1, len(STATE)), objects):
        dst[:] = (KINDS.index('Planet' if isinstance(o, Planet) else o.name),
                  getattr(o, 'player', 0), o.world_entry_frame, *o.position,
                  *getattr(o, 'velocity', (0, 0)), getattr(o, 'heading', 0),
                  getattr(o, 'current_hp', 0), getattr(o, 'current_energy', 0), o.expiration_timer,
                  *(getattr(o, name, 0) for name in ('turn_timer', 'turn_credits', 'turn_credit_progress',
                    'turn_spend_progress', 'energy_timer', 'action1_timer', 'action2_timer',
                    'thrust_timer', 'entry_frames_left', 'current_sprite', 'rotation_timer',
                    'trackable', 'tracking')), *o.previous_position)


def fight_hash(fight):
    def signature(a):
        if not isinstance(a, np.ndarray):
            return a
        return str(a.dtype), a.shape, hashlib.sha256(a.tobytes()).hexdigest()
    return identity({f.name: signature(getattr(fight, f.name)) for f in fields(fight)})


def reference(j, detail=False):
    """Read observations without advancing history twice. Row t contains post-step state t."""
    from src.Battle import computer_control
    from src.training import observation, original
    trace = np.zeros((j.frames+1, STRIDE))
    controls = np.full((j.frames, 2), -1, np.int32)
    raw = np.zeros((j.frames+1, 2, 682))
    logits = np.zeros((j.frames, 2, 24), np.float32)
    tick = -1
    side = 0
    run, guard = arena.run_match, computer_control.guard_computer_controls
    calc = rollout.PilotWeights.logits_from_standardized

    def instrument(match, *, on_step, **kw):
        def step(sim):
            nonlocal tick
            on_step(sim)
            tick = sim.frame_id
            state(sim, trace[tick])
        return run(match, on_step=step, **kw)

    def capture(fn):
        def wrapped(ship, *args, **kw):
            nonlocal side
            side = ship.player-1
            values = fn(ship, *args, **kw)
            raw[tick, side] = values
            return values
        return wrapped

    def policy(w, x):
        result = calc(w, x)
        logits[tick, side] = result
        return result

    def applied(action, ship, enemy):
        result = guard(action, ship, enemy)
        controls[tick, ship.player-1] = result.mask
        return result

    with (patch.object(arena, 'run_match', instrument),
          patch.object(computer_control, 'guard_computer_controls', applied),
          patch.object(observation, 'pilot_observation', capture(observation.pilot_observation)),
          patch.object(original, 'encode_observation', capture(original.encode_observation)),
          patch.object(rollout.PilotWeights, 'logits_from_standardized', policy)):
        if detail:
            with trace_frames(j.frames) as events:
                fight = rollout.rollout(j)
        else:
            events = []
            fight = rollout.rollout(j)
    return fight, trace, controls, raw, logits, events


def self_test(root, assets):
    fixtures(root)
    tables(assets, root)
    j = job(root, frames=240)
    f, trace, actions, raw, logits, events = reference(j, True)
    assert fight_hash(f) == fight_hash(rollout.rollout(j))
    assert len(events) == 241 and np.any(logits) and np.any(raw)
    altered = json.loads(json.dumps(events[5]))
    altered['state'][2]['position'][0] += 1
    delta = difference(events[5], altered, 'job[0].tick[5]')
    assert delta['field'] == 'job[0].tick[5].state[2].position[0]'
    hashes = [identity(row) for row in events]
    (root/'frames.json').write_text(json.dumps(hashes))
    print('reference', identity(hashes), fight_hash(f), digest(root/'tables.inc'), delta)


if __name__ == '__main__':
    raise SystemExit('Run python -B -m work.ppo.native_combat check-reference')
