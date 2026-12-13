"""The final silhouette, pilot inputs and contact must agree in every mode."""

from dataclasses import replace
import unittest
from unittest import mock

import numpy as np

import src.const as const
from src.Battle.battle import BattleSimulation
from src.Battle.battle_ai import BaselineBattleController, TrainedModelController
from src.Battle.battle_entry import visible_silhouettes
from src.Objects.Ships.Earthling.A1.EarthlingA1 import EarthlingA1
from src.Objects.Ships.Vux.A2.VuxA2 import VuxA2
from src.Objects.Ships.registry import create_ship
from src.audio import NullAudioService
from src.training.baseline import arena
from src.training.contracts import SHIP_TYPE_COUNT
from src.training.ppo import rollout


MODES = ("fight", "training", "fixed", "rotating")


def player(sim, slot):
    return sim.player1 if slot == 1 else sim.player2


def arrival(mode, slot, rebirth):
    """Drive a real replacement or rebirth through the start of its trail."""
    names = ["Earthling", "Earthling"]
    if rebirth:
        names[slot - 1] = "Pkunk"
    if mode == "fight":
        audio = NullAudioService()
        sim = BattleSimulation(
            None, create_ship(names[0], 1, audio_service=audio),
            create_ship(names[1], 2, audio_service=audio),
            audio_service=audio, seed=14, include_stars=False,
        )
        if not rebirth:
            selected = [sim.player1, sim.player2]
            selected[slot - 1] = create_ship("Earthling", slot, audio_service=audio)
            sim.select_next_round(selected)
            return sim
    else:
        match = arena.ArenaMatch(*names, 14)
        if mode == "training":
            match = rollout.with_training_delays(match)
        else:
            match = rollout.with_evaluation_delays(match)
        if mode == "rotating":
            match = replace(match, opponent_successors=("Spathi",))
        sim, _ = arena.new_arena_battle(match, rebirth=True)
    dead = player(sim, slot)
    if rebirth:
        dead.attempt_rebirth = lambda: True
    dead.current_hp = 0
    for _ in range(300):
        sim.step()
        if sim.entry:
            return sim
    raise AssertionError("No arrival")


class WarpVisibilityTests(unittest.TestCase):
    def test_hidden_destinations_reveal_on_first_final_silhouette(self):
        for mode in MODES:
            for slot in (1, 2):
                for rebirth in (False, True):
                    with self.subTest(mode=mode, slot=slot, rebirth=rebirth):
                        self.check_destinations(mode, slot, rebirth)

    def check_destinations(self, mode, slot, rebirth):
        pair = [arrival(mode, slot, rebirth) for _ in range(2)]
        viewer = 3 - slot
        for sim, destination in zip(pair, ((1200, 1200), (3500, 1800))):
            entrant = player(sim, slot)
            self.assertEqual(entrant.name == "Pkunk", rebirth)
            if mode == "rotating" and slot == 2 and not rebirth:
                self.assertEqual(entrant.name, "Spathi")
            entrant.position = list(destination)
            entrant.previous_position = list(destination)
            sim.entry.arrival_targets[entrant] = destination
        for elapsed in range(35):
            observations = []
            for sim in pair:
                entrant = player(sim, slot)
                self.assertFalse(entrant.trackable)
                self.assertFalse(rollout.flies(sim, slot))
                self.assertTrue(rollout.flies(sim, viewer))
                self.assertEqual(entrant.entry_frames_left, 35 - elapsed)
                trail = visible_silhouettes(sim.entry, entrant, sim.frame_id)
                self.assertEqual(tuple(entrant.position) in [p for p, _ in trail], elapsed >= 22)
                values = rollout.observe(sim, viewer)
                self.assertEqual(any(values[:SHIP_TYPE_COUNT]), elapsed >= 22)
                observations.append(values)
                sim.step()
            self.assertEqual(np.array_equal(*observations), elapsed < 22)
        for sim in pair:
            self.assertIsNone(sim.entry)
            self.assertTrue(player(sim, slot).trackable)
            self.assertTrue(rollout.flies(sim, slot))

    def test_fight_coded_and_neural_controllers_receive_the_masked_vector(self):
        sim = arrival("fight", 2, False)
        coded = BaselineBattleController(1)
        neural = TrainedModelController(1, object())
        with (
            mock.patch("src.training.baseline.BaselineController.decide", return_value=0) as decide,
            mock.patch("src.training.checkpoint.best_action_index", return_value=0) as infer,
        ):
            for elapsed in range(23):
                coded.actions_for_frame(sim)
                neural.actions_for_frame(sim)
                self.assertEqual(decide.call_args.args[0], infer.call_args.args[1])
                self.assertEqual(any(infer.call_args.args[1][:SHIP_TYPE_COUNT]), elapsed == 22)
                sim.step()

    def test_first_hit_is_on_the_first_active_step(self):
        for mode in MODES:
            for slot in (1, 2):
                for rebirth in (False, True):
                    with self.subTest(mode=mode, slot=slot, rebirth=rebirth):
                        sim = arrival(mode, slot, rebirth)
                        entrant, survivor = player(sim, slot), player(sim, 3 - slot)
                        sim.world.objects[:] = [entrant, survivor]
                        # Keep a real collision body at the destination throughout.
                        shot = EarthlingA1(survivor)
                        shot.position = entrant.position.copy()
                        shot.previous_position = shot.position.copy()
                        shot.update = lambda: True
                        sim.world.add(shot)
                        hp = entrant.current_hp
                        for _ in range(35):
                            sim.step()
                            self.assertEqual(entrant.current_hp, hp)
                            self.assertTrue(shot.currently_alive)
                        self.assertTrue(rollout.flies(sim, slot))
                        sim.step()
                        self.assertLess(entrant.current_hp, hp)

    def test_offscreen_wait_and_satellites_cannot_give_away_a_replacement(self):
        sim, _ = arena.new_arena_battle(arena.ArenaMatch(
            "Earthling", "Spathi", 1, opponent_successors=("Chmmr",),
            opponent_condition=arena.WEAK,
        ))
        sim.player2.current_hp = 0
        sim.step()
        for _ in range(const.TRAINING_POST_OPPONENT_DEATH_FRAMES):
            self.assertTrue(sim.training_opponent_absent)
            self.assertIsNone(sim.entry)
            self.assertFalse(any(rollout.observe(sim)[:SHIP_TYPE_COUNT]))
            sim.step()
        for _ in range(35):
            self.assertFalse(rollout.flies(sim, 2))
            self.assertFalse(any(s in sim.world.objects for s in sim.player2.satellites))
            sim.step()
        self.assertEqual(sum(s in sim.world.objects for s in sim.player2.satellites), 1)

    def test_arena_keeps_survivor_decisions_and_delays_the_successor(self):
        match = arena.ArenaMatch("Earthling", "Spathi", 4, opponent_successors=("Druuge",))
        survivor, initial, successor = (mock.Mock() for _ in range(3))
        for controller in (survivor, initial, successor):
            controller.decide.return_value = 0

        def step(sim):
            if sim.frame_id == 1:
                sim.player2.current_hp = 0

        start = 2 + const.TRAINING_POST_OPPONENT_DEATH_FRAMES
        arena.run_match(
            match, frames=start + 36, controllers={1: survivor}, on_step=step,
            opponent_factory={"Spathi": initial, "Druuge": successor}.__getitem__,
        )
        self.assertEqual(survivor.decide.call_count, start + 36)
        self.assertEqual(successor.decide.call_count, 1)
        for frame, call in enumerate(survivor.decide.call_args_list):
            if frame >= 1:
                self.assertEqual(any(call.args[0][:SHIP_TYPE_COUNT]), frame >= start + 22)

    def test_asteroid_updates_ignore_protected_hulls(self):
        sim = arrival("fixed", 1, False)
        sim.step()
        self.assertNotIn(sim.player1, sim.world.asteroid_spawn_avoid_bodies)
        self.assertIn(sim.player2, sim.world.asteroid_spawn_avoid_bodies)
        for asteroid in sim.world.asteroids:
            self.assertNotIn(sim.player1, asteroid.ships)
            self.assertIn(sim.player2, asteroid.ships)

    def test_simultaneous_and_overlapping_replacements_have_independent_clocks(self):
        for delay in (0, 9, 34):
            sim, _ = arena.new_arena_battle(arena.ArenaMatch("Earthling", "Earthling", 5))
            sim.player2.current_hp = 0
            if delay:
                for _ in range(const.TRAINING_POST_OPPONENT_DEATH_FRAMES + delay):
                    sim.step()
            sim.player1.current_hp = 0
            sim.step()
            for elapsed in range(36):
                self.assertEqual(rollout.flies(sim, 2), elapsed + delay >= 35)
                self.assertEqual(rollout.flies(sim, 1), elapsed >= 35)
                sim.step()

    def test_vux_limpet_cannot_auto_aim_before_materialization(self):
        sim, _ = arena.new_arena_battle(arena.ArenaMatch("Earthling", "Vux", 2))
        sim.player1.current_hp = 0
        sim.step()
        sim.player2.position = [1200, 1200]
        sim.player2.rotation = sim.player2.heading = 0
        for _ in range(35):
            sim.player1.position = [2200, 1200]
            right = VuxA2(sim.player2)
            sim.player1.position = [200, 1200]
            left = VuxA2(sim.player2)
            self.assertEqual(left.velocity, right.velocity)
            sim.step()
        self.assertNotEqual(VuxA2(sim.player2).velocity, left.velocity)
