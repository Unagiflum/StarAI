"""Observe actual controls, object expiry and hits in the headless arena."""

from dataclasses import replace
import math
import unittest

from src import const
from src.Objects.Ships.KzerZa.A2.KzerZaA2 import KzerZaA2
from src.training.baseline import arena, strategies
from src.training.baseline.engine import BaselineMemory
from src.training.baseline.observation_view import ObservationView
from src.training.contracts import TrainingAction, action_for_index
from src.training.ppo.rollout import observe
from tests.test_baseline_strategy import _rule_context, _seen
from work.ppo import shield_trials as trials


def battle(ship="Yehat", *, player=1, delay=0, opponent="KzerZa"):
    names = (ship, opponent) if player == 1 else (opponent, ship)
    sim, ledger = arena.new_arena_battle(arena.ArenaMatch(*names, 83000))
    me, enemy = (sim.player1, sim.player2) if player == 1 else (sim.player2, sim.player1)
    sim.world.objects[:] = [me, enemy]
    for hull, x in ((me, 3000.), (enemy, 5000.)):
        hull.position = [x, 3000.]
        hull.velocity = [0., 0.]
        hull.heading = hull.rotation = 0
        hull.perception_delay_frames = delay
    return sim, me, enemy, ledger


def fighter(sim, carrier, *, timer=3, x=3171.):
    unit = KzerZaA2(carrier)
    unit.mode = unit.ATTACKING
    unit.weapon_timer = timer
    unit.position = [x, 3000.]
    sim.world.add(unit)
    return unit


def step(sim, mask, player=1):
    sim.step(actions={player: TrainingAction.from_mask(mask), 3 - player: TrainingAction.from_mask(0)})


class YehatTimingTests(unittest.TestCase):
    def test_stationary_volley_and_final_protected_tick_in_either_slot(self):
        for player in (1, 2):
            for name, expected, crew in (("control", [1], 19), ("renew", [1, 11], 20),
                                         ("two", [2], 20), ("motion", [2], 20)):
                with self.subTest(player=player, rule=name):
                    sim, me, carrier, ledger = battle(player=player)
                    unit = fighter(sim, carrier)
                    pilot = trials.coded("Yehat", trials.YEHAT[name])
                    payments, shots = [], []
                    for tick in range(1, 12):
                        action = action_for_index(pilot.decide(observe(sim, player)))
                        # Hold heading and position fixed for this timing case.
                        step(sim, action.mask & 16, player)
                        if action.a2:
                            payments.append(tick)
                        if unit.weapon_timer == 8:
                            shots.append(tick)
                    self.assertEqual(shots, [3, 11])
                    self.assertEqual(payments, expected)
                    self.assertEqual(sum(e.action == "A2" and e.event_type == "action_used"
                                         for e in ledger.events), len(expected))
                    self.assertEqual(me.current_hp, crew)

    def test_safe_expiry_and_reused_controller(self):
        sim, me, _, ledger = battle()
        pilot = trials.coded("Yehat", trials.BaselineContext)
        step(sim, 16)
        for _ in range(12):
            decision = action_for_index(pilot.decide(observe(sim)))
            self.assertFalse(decision.a2)
            step(sim, decision.mask & 16)
        self.assertFalse(me.damage_shield_is_active())
        self.assertEqual(sum(e.event_type == "action_used" for e in ledger.events), 1)
        step(sim, 16)
        pilot.decide(observe(sim))
        self.assertEqual(pilot.memory.yehat_shield_age, 1)
        pilot.interrupt()
        self.assertEqual(pilot.memory.yehat_shield_age, 0)

    def test_primary_commits_first_even_when_evasion_already_claimed_it(self):
        for energy, force_both, expected in ((3, True, ["A1"]), (3, False, ["A2"]),
                                             (4, False, ["A1", "A2"])):
            sim, me, enemy, ledger = battle()
            me.current_energy = energy
            fighter(sim, enemy, timer=1)
            ctx = trials.BaselineContext(ship_name=me.name, view=ObservationView(observe(sim)),
                                         memory=BaselineMemory())
            ctx.a1(True)
            strategies.shared(ctx)
            step(sim, 24 if force_both else ctx.plan.mask())
            self.assertEqual([e.action for e in ledger.events if e.event_type == "action_used"], expected)
            self.assertEqual(me.current_hp, 19 if force_both else 20)

    def test_moving_out_of_reach_and_multiple_ready_fighters(self):
        sim, me, enemy, _ = battle()
        fighter(sim, enemy, timer=1, x=3220.)
        me.velocity = [-40., 0.]
        pilot = trials.coded("Yehat", trials.Motion)
        self.assertTrue(action_for_index(trials.coded("Yehat", trials.TwoTicks).decide(observe(sim))).a2)
        self.assertFalse(action_for_index(pilot.decide(observe(sim))).a2)
        fighter(sim, enemy, timer=1, x=2800.)
        self.assertTrue(action_for_index(pilot.decide(observe(sim))).a2)
        step(sim, 0)
        self.assertEqual(me.current_hp, 19)

    def test_delayed_slot_then_reload_and_return_route(self):
        sim, me, enemy, _ = battle(delay=2)
        unit = fighter(sim, enemy, timer=3)
        pilot = trials.coded("Yehat", trials.Motion)
        for _ in range(2):
            self.assertFalse(action_for_index(pilot.decide(observe(sim))).a2)
            step(sim, 0)
        self.assertTrue(action_for_index(pilot.decide(observe(sim))).a2)
        step(sim, 16)
        ctx = trials.Motion(ship_name=me.name, view=ObservationView(observe(sim)), memory=BaselineMemory())
        obj = next(o for o in ctx.threats() if math.isfinite(o.unit_attack_seconds))
        self.assertEqual(trials.fighter_shot(ctx, obj, 8), 8)
        unit.mode = unit.RETURNING
        unit.expiration_timer = 100
        unit.weapon_timer = 1
        unit.position = [2800., 3000.]
        ctx = trials.Motion(ship_name=me.name, view=ObservationView(observe(sim)), memory=BaselineMemory())
        self.assertTrue(any(ctx.fighter_due(o, 2) for o in ctx.threats()))
        unit.position = [3200., 3000.]
        ctx = trials.Motion(ship_name=me.name, view=ObservationView(observe(sim)), memory=BaselineMemory())
        self.assertFalse(any(ctx.fighter_due(o, 2) for o in ctx.threats()))

    def test_off_station_wait_matches_the_first_shot(self):
        sim, me, carrier, _ = battle()
        unit = fighter(sim, carrier, timer=0, x=3000.)
        unit.position[1] -= 145
        for remaining in (3, 2, 1):
            ctx = trials.Motion(ship_name=me.name, view=ObservationView(observe(sim)), memory=BaselineMemory())
            self.assertEqual(trials.fighter_shot(ctx, ctx.threats()[0], 3), remaining)
            step(sim, 0)
        self.assertEqual((unit.weapon_timer, me.current_hp), (8, 19))

    def test_blast_special_respects_paid_time(self):
        ctx = _rule_context("Yehat", enemy_name="Shofixti", enemy=_seen(0, 250))
        ctx.me.crew = 4
        ctx.me.damage_shield_active = True
        ctx.memory.yehat_shield_age = 9
        strategies.shared(ctx)
        self.assertFalse(ctx.plan.a2)
        ctx.memory.yehat_shield_age = 10
        strategies.shared(ctx)
        self.assertTrue(ctx.plan.a2)

    def test_fighter_window_does_not_shorten_cannon_or_boarder_window(self):
        cannon = _seen(0, 350, closing=80, group="enemy_a1", crew_effect=-6)
        marine = replace(_seen(0, 130, closing=25, group="enemy_non_a1"), unit_attack_seconds=0)
        late = replace(marine, unit_attack_seconds=8 / const.FPS)
        for enemy, objects in (("KzerZa", [late, cannon]), ("Orz", [marine])):
            view = _rule_context("Yehat", enemy_name=enemy, enemy_objects=objects).view
            ctx = trials.Motion(ship_name="Yehat", view=view, memory=BaselineMemory())
            self.assertTrue(ctx.shield_needed(.2, on_crew_loss=False))
            ctx.memory.yehat_shield_age = 10
            ctx.me.damage_shield_active = True
            self.assertFalse(ctx.shield_needed(.2, on_crew_loss=False))
