"""Utwig timing from the same pilot inputs and actions used for deployments."""

from collections import Counter
from types import SimpleNamespace
import unittest

from src import const
from src.Objects.Ships.KzerZa.A1.KzerZaA1 import KzerZaA1
from src.Objects.Ships.registry import get_ability_class
from src.training.baseline import arena
from src.training.baseline.controller import BaselineController
from src.training.baseline.engine import ACTION_INDEX_BY_MASK, BaselineMemory
from src.training.baseline.observation_view import ObservationView
from src.training.contracts import TrainingAction, action_for_index
from src.training.ppo.rollout import observe
from tests.test_shield_timing import battle, fighter, step
from work.ppo import shield_trials as trials, utwig_trials as utwig


def command(pilot, sim, player=1):
    return action_for_index(pilot.decide(observe(sim, player)))


def cannon(sim, enemy):
    shot = KzerZaA1(enemy)
    shot.velocity = [0., -80.]
    shot.position = [3000., 3100.]
    shot.previous_position = shot.position.copy()
    shot.rotation = 0
    sim.world.add(shot)
    sim._update_tracking_lists()


class UtwigTimingTests(unittest.TestCase):
    def test_counter_midpoint_cycle_and_last_absorption(self):
        for energy in (1, 5, 10):
            for absorb in (False, True):
                sim, me, _, _ = battle("Utwig")
                me.current_energy = energy
                for tick in range(1, 13):
                    step(sim, 16)
                    view = ObservationView(observe(sim))
                    self.assertTrue(view.me.damage_shield_active)
                    self.assertEqual(round(view.me.timer_seconds("a2_timer") * const.FPS), 12 - tick)
                    self.assertEqual(round(view.me.battery), max(0, energy - 1 - (tick > 6)))
                if absorb:
                    me.take_damage(1)
                ctx = utwig.BaselineContext(ship_name=me.name, view=ObservationView(observe(sim)),
                                            memory=BaselineMemory())
                self.assertEqual(ctx.shield_battery, max(0, energy - 2) + int(absorb))
                self.assertEqual(ctx.utwig_can_shield(), energy > 2 or absorb)
                step(sim, 16)
                self.assertEqual(me.current_energy, max(0, max(0, energy - 2) + int(absorb) - 1))
                self.assertEqual(me.shield_lost_for_good(), energy == 1 and not absorb)
                self.assertEqual(me._shield_drain_timer, 11 if energy > 2 or absorb else 0)

    def test_final_charge_through_chmmr_gap_and_next_free_shot(self):
        sim, me, enemy, ledger = battle("Utwig", opponent="Chmmr")
        me.current_energy = 1
        pilot = BaselineController("Utwig")
        step(sim, 16)
        for _ in range(11):
            self.assertTrue(command(pilot, sim).a2)
            step(sim, 16)
        enemy.position = [3000., 2450.]
        decision = command(pilot, sim)
        self.assertTrue(decision.a1)
        self.assertFalse(decision.a2)
        step(sim, decision.mask)
        self.assertTrue(me.shield_lost_for_good())
        self.assertEqual(sum(e.ability_name == "UtwigA1" and e.event_type == "object_spawned"
                             for e in ledger.events), 6)

    def test_exact_last_point_against_two_fighters_and_cannon_in_both_slots(self):
        for player in (1, 2):
            for name in ("teacher", "late", "gap", "absorb"):
                with self.subTest(player=player, pilot=name):
                    sim, me, enemy, _ = battle("Utwig", player=player)
                    me.current_energy = 1
                    enemy.position = [3000., 2200.]
                    fighter(sim, enemy, timer=1)
                    fighter(sim, enemy, timer=1, x=2829.)
                    cannon(sim, enemy)
                    pilot = trials.coded(me.name, utwig.RULES[name])
                    action = command(pilot, sim, player)
                    self.assertTrue(action.a2)
                    self.assertFalse(action.a1)
                    step(sim, action.mask, player)
                    self.assertEqual((me.current_hp, me.current_energy, me._pending_shield_energy), (20, 0, 8))
                    step(sim, 0, player)
                    self.assertEqual(me.current_energy, 8)

    def test_late_window_only_delays_low_energy_fighter_payment(self):
        for energy, first in ((1, 3), (2, 3), (5, 1), (10, 1)):
            sim, me, enemy, _ = battle("Utwig")
            me.current_energy = energy
            fighter(sim, enemy, timer=4)
            pilot = trials.coded(me.name, utwig.Late)
            for tick in range(1, 5):
                decision = command(pilot, sim)
                self.assertEqual(decision.a2, tick >= first)
                step(sim, decision.mask & 16)
            self.assertEqual(me._pending_shield_energy, 1)

    def test_gap_releases_for_six_bolts_and_rearms_next_tick(self):
        sim, me, enemy, ledger = battle("Utwig")
        enemy.position = [3000., 2200.]
        me.current_energy = 2
        step(sim, 16)
        fighter(sim, enemy, timer=3)
        pilot = trials.coded(me.name, utwig.Gap)
        me.action1_timer = 2
        self.assertTrue(command(pilot, sim).a2)
        me.action1_timer = 1
        shot = command(pilot, sim)
        self.assertEqual(shot.mask & 24, 8)
        step(sim, shot.mask & 24)
        self.assertEqual(me.current_energy, 1)
        self.assertFalse(me.damage_shield_is_active())
        self.assertEqual(sum(e.ability_name == "UtwigA1" and e.event_type == "object_spawned"
                             for e in ledger.events), 6)
        for _ in range(2):
            decision = command(pilot, sim)
            self.assertEqual(decision.mask & 24, 16)
            step(sim, decision.mask & 24)
        self.assertEqual((me.current_hp, me.current_energy, me._pending_shield_energy), (20, 0, 1))

    def test_gap_does_not_throw_away_unbanked_last_chance(self):
        sim, me, enemy, _ = battle("Utwig")
        enemy.position = [3000., 2200.]
        me.current_energy = 1
        step(sim, 16)
        pilot = trials.coded(me.name, utwig.Gap)
        self.assertEqual(command(pilot, sim).mask & 24, 16)
        me.take_damage(1)
        self.assertEqual(command(pilot, sim).mask & 24, 8)
        self.assertEqual(command(BaselineController("Utwig"), sim).mask & 24, 16)
        step(sim, 8)
        self.assertEqual(me.current_energy, 1)
        self.assertFalse(me.shield_lost_for_good())

    def test_charged_interception_and_shield_fallback(self):
        sim, me, enemy, ledger = battle("Utwig")
        # The carrier is off the nose, beyond bolt range. The pilot can
        # hold its heading for an interception during the ordinary approach.
        enemy.position = [4500., 1500.]
        target = fighter(sim, enemy, timer=3, x=3000.)
        target.position[1] = 2740.
        target.velocity = [0., 32.]
        me.current_energy = 1
        pilot = trials.coded(me.name, utwig.Gap)
        self.assertEqual(command(BaselineController(me.name), sim).mask & 24, 16)
        action = command(pilot, sim)
        self.assertEqual(action.mask & 24, 8)
        step(sim, action.mask)
        self.assertEqual(me.current_energy, 1)
        self.assertTrue(target.currently_alive)
        fallback = command(pilot, sim)
        self.assertEqual(fallback.mask & 24, 16)
        step(sim, fallback.mask)
        self.assertTrue(me.damage_shield_is_active())
        self.assertFalse(target.currently_alive)
        self.assertTrue(any(e.ability_name == "UtwigA1" and e.metadata.get("launched_crew_loss")
                            for e in ledger.events))

    def test_chmmr_with_just_enough_energy_for_a_laser(self):
        for name in ("teacher", "absorb", "gap"):
            sim, me, enemy, _ = battle("Utwig", opponent="Chmmr")
            enemy.position = [3000., 2450.]
            enemy.heading = const.SHIP_DIRECTIONS // 2
            enemy.rotation = 180.
            enemy.current_energy = 2
            me.current_energy = 1
            decision = command(trials.coded(me.name, utwig.RULES[name]), sim)
            self.assertEqual(decision.mask & 24, 16)
            sim.step(actions={1: decision, 2: TrainingAction.from_mask(8)})
            self.assertEqual((me.current_energy, me._pending_shield_energy), (0, 2))

    def test_bypass_alone_never_requests_a_shield(self):
        for name in ("teacher", "late", "gap", "absorb"):
            for enemy_name in ("Vux", "Chenjesu", "Melnorme"):
                sim, me, enemy, _ = battle("Utwig", opponent=enemy_name)
                obj = get_ability_class(enemy_name + "A2")(enemy)
                obj.position = me.position.copy()
                sim.world.add(obj)
                pilot = trials.coded(me.name, utwig.RULES[name])
                self.assertFalse(command(pilot, sim).a2)
                me.take_damage(1, shieldable=False)
                self.assertFalse(command(pilot, sim).a2)


class DiagnosticTests(unittest.TestCase):
    def test_teacher_observes_the_same_state_and_override_is_diagnostic_only(self):
        for name in ("trained", "override"):
            sim, me, enemy, ledger = battle("Utwig")
            fighter(sim, enemy, timer=1)
            counts = Counter()
            pilot = SimpleNamespace(decide=lambda _: ACTION_INDEX_BY_MASK[8])
            trace = utwig.Trace(pilot, name)
            trace.measure(me, (), counts)
            action = command(trace, sim)
            self.assertTrue(trace.demonstration.a2)
            self.assertEqual(action.a2, name == "override")
            step(sim, action.mask)
            trace.measure(me, ledger.events, counts)
            self.assertEqual(counts["teacher_only"], 1)
            self.assertEqual(counts["fighter_teacher_shield"], int(name == "trained"))
            self.assertEqual(counts["fighter_charged"], int(name == "trained"))
            self.assertEqual(counts["fighter_fire"], int(name == "trained"))
            self.assertEqual(counts["failed_requests"], int(name == "override"))
            self.assertEqual(counts["bolts"], 6 if name == "trained" else 0)

    def test_battery_challenges_preserve_the_four_cells_and_geometry(self):
        for mine, theirs in arena.CELLS:
            args = SimpleNamespace(ship="Utwig", opponent="KzerZa", energy=None)
            match = trials.make_match(args, 84200, "teacher", mine, theirs)
            base, _ = arena.new_arena_battle(match)
            for energy in (5, 1, 0):
                args.energy = energy
                trial, _ = arena.new_arena_battle(trials.make_match(args, 84200, "late", mine, theirs))
                self.assertEqual(trial.player1.current_energy, energy)
                for a, b in ((base.player1, trial.player1), (base.player2, trial.player2)):
                    self.assertEqual((a.position, a.heading, a.velocity, a.current_hp),
                                     (b.position, b.heading, b.velocity, b.current_hp))
