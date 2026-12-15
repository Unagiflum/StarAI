"""Run the full D18 compact arena versus displayed game comparison on demand."""

import argparse
import json
import os
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from work.ppo import performance_records as records
from work.ppo.probe_environment import new_run
from work.ppo.training_performance import check_paths, environment, write_json


RATES = (24, 48, 72, 96, 120)
LIMIT = 120


def pairings(ships):
    """Each hull appears once on each side, with no mirror matches."""
    return [(ship, ships[(i + 7) % len(ships)], 112345 + i) for i, ship in enumerate(ships)]


def display(rate):
    from src import const

    const.apply_display_settings(SimpleNamespace(
        video_frame_rate=rate, ship_crosshairs=const.SHIP_CROSSHAIRS,
        show_planet_gravity_marker=const.SHOW_PLANET_GRAVITY_MARKER,
    ))


def active_start(sim, seed):
    """Replace the two modes' intentionally different openings with one active state."""
    from src import const
    from src.Objects.Space.space_obj import Asteroid, Planet

    sim.rng.seed(seed)
    planet = Planet.create_center(sim.resources, sim.rng)
    ships = (sim.player1, sim.player2)
    for ship, x, heading in zip(ships, (const.ARENA_SIZE - 100, 530), (16, 48), strict=True):
        if ship.name == "Slylandro":
            ship.animation_direction = 1
        if ship.name == "Chmmr":
            ship.satellite_orbit_direction = 1
        ship.initialize_in_battle([x, 1200], heading)
        ship.input_repeat_delay_frames = const.AI_INPUT_REPEAT_DELAY_FRAMES
        ship.set_planet(planet)
    rocks = []
    for i in range(const.DEFAULT_GAMEPLAY["asteroid_count"]):
        rock = Asteroid(sim.resources, sim.rng)
        rock.set_planet(planet)
        rock.position = [215 + i * 1100, 1200 + i * 230]
        rock.previous_position = rock.position.copy()
        rocks.append(rock)
    sim.game_objects = [*ships, planet, *rocks]


def replay(sim, seed):
    from src.Battle.effects import BattleEffect
    from src.Objects.object import ThrustMarker
    from src.training.contracts import TrainingAction
    from src.training.observation import encode_observation
    from work.ppo.performance_replay import Occurrences, rng_state

    active_start(sim, seed)
    refs = Occurrences()
    frames = []
    a, b = sim.player1, sim.player2
    aftermath = sim._update_aftermath

    def capture():
        # Compare the lethal frame before training replaces a ship or play starts aftermath.
        objects = [obj for obj in sim.world if not isinstance(obj, (BattleEffect, ThrustMarker))]
        frames.append(dict(
            frame=sim.frame_id, rng=rng_state(sim.rng),
            objects=[dict(refs.state(obj), size=list(obj.size)) for obj in objects],
            observations=[list(map(float, encode_observation(
                ship, enemy, frame_id=sim.frame_id, game_objects=sim.world, validate=False,
            ))) for ship, enemy in ((a, b), (b, a))],
            death=min(a.current_hp, b.current_hp) <= 0,
        ))
        aftermath()

    with patch.object(sim, "_update_aftermath", capture):
        for tick in range(LIMIT):
            sim.step(actions={
                side: TrainingAction.from_mask(
                    (1 if tick % 30 < 18 else 0) | (turn if 34 <= tick < 41 else 0)
                    | (8 if tick % 8 < 4 else 0) | (16 if tick % 23 == 9 else 0))
                for side, turn in ((1, 2), (2, 4))
            })
            if frames[-1]["death"]:
                break
    if len(frames) != LIMIT and not frames[-1]["death"]:
        raise RuntimeError("Combat ended early")
    return frames


def compare(run):
    check_paths(run)
    import pygame
    from src import const
    from src.Battle.battle import BattleSimulation
    from src.Objects.Ships.registry import create_ship
    from src.audio import RecordingAudioService
    from src.resources import AssetManager, HeadlessAssetManager
    from src.training.baseline import arena
    from src.training.ppo import trainer
    from work.ppo.performance_inputs import CATALOG, identity
    from work.ppo.performance_replay import difference

    pygame.init()
    pygame.display.set_mode((1, 1))
    arena.apply_arena_settings()
    pairs = pairings(CATALOG)
    manifest = records.base_manifest(run)
    manifest.update(rates=RATES, pairs=pairs, limit=LIMIT, backend="python", extension=None)
    write_json(run / "manifest.json", manifest)
    initial_rate = const.VIDEO_FPS
    rows = []
    try:
        expected = {}
        with patch.object(arena, "_COMPACT_RESOURCES", HeadlessAssetManager()), patch.object(arena, "_RESOURCES", None):
            for pair in pairs:
                sim, _ = arena.new_arena_battle(arena.ArenaMatch(*pair))
                expected[pair] = replay(sim, pair[2])
        with (run / "runs.jsonl").open("x", encoding="utf-8") as log:
            for rate in RATES:
                display(rate)
                resources = AssetManager()
                for pair in pairs:
                    first, second, seed = pair
                    audio = RecordingAudioService()
                    sim = BattleSimulation(
                        None, create_ship(first, 1, resources=resources, audio_service=audio),
                        create_ship(second, 2, resources=resources, audio_service=audio),
                        resources=resources, audio_service=audio, seed=seed,
                    )
                    actual = replay(sim, seed)
                    key = identity(actual)
                    if key != identity(expected[pair]):
                        delta = difference(expected[pair], actual)
                        write_json(run / "mismatch.json", dict(rate=rate, pair=pair, first=delta))
                        raise RuntimeError(f"{rate} Hz {pair} differs at {delta}")
                    row = dict(rate=rate, pair=pair, frames=len(actual), death=actual[-1]["death"],
                               audio_calls=len(audio.operations), digest=key)
                    rows.append(row)
                    log.write(json.dumps(row) + "\n")
                    log.flush()
                print(rate, len(rows), flush=True)
    finally:
        display(initial_rate)
        pygame.quit()
    if trainer.game_changed():
        raise RuntimeError("Game changed during comparison")
    (run / "summary.md").write_text(
        f"# D18 combat\n\n{len(rows)} comparisons, {sum(r['frames'] for r in rows)} ticks, "
        f"{sum(r['death'] for r in rows)} first deaths. Digest `{identity(rows)}`.\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    run = new_run(parser.parse_args().run_id)
    with patch.dict(os.environ, environment(run)), patch.object(tempfile, "tempdir", str(run)):
        compare(run)


if __name__ == "__main__":
    main()
