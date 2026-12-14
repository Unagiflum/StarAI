"""Stage 12 projections and actual decisions on the same headless fights."""

import math
import unittest

from src import const
from src.Battle.computer_control import guard_computer_controls
from src.Objects.Ships.Druuge.A1.DruugeA1 import DruugeA1
from src.Objects.Ships.registry import get_ability_class
from src.training.baseline.engine import BaselineMemory, DRUUGE_RECOIL
from src.training.baseline.observation_view import ObservationView
from src.training.contracts import OMITTED_ATTACK_INDEX, STATUS_INPUTS_INDEX, action_for_index
from src.training.ppo.rollout import observe
from tests.test_shield_timing import battle, fighter, step
from work.ppo.recoil_trials import Choice, Move, Recoil, RecoilWatch, pilot


def crossing(distance=600, angle=90, player=1, wrap=False):
    sim, me, enemy, _ = battle("Druuge", opponent="Druuge", player=player)
    if wrap:
        me.position[0] = const.ARENA_SIZE - 100
    shot = DruugeA1(enemy)
    shot.rotation = angle + 180
    x, y = math.sin(math.radians(angle)), -math.cos(math.radians(angle))
    shot.position = [(me.position[0] + distance * x) % const.ARENA_SIZE, me.position[1] + distance * y]
    shot.previous_position = shot.position.copy()
    shot.velocity = [-120 * x, -120 * y]
    sim.world.add(shot)
    sim._update_tracking_lists()
    return sim, me


def context(sim, rule=Choice):
    return rule(ship_name="Druuge", view=ObservationView(observe(sim)), memory=BaselineMemory())


class RecoilTests(unittest.TestCase):
    def test_lateral_shot_misses_both_hulls_and_saves_six_crew(self):
        for player in (1, 2):
            for name in ("control", "now", "choice"):
                sim, me = crossing(player=player, wrap=player == 2)
                controller = pilot(me.name, name)
                for tick in range(8):
                    action = action_for_index(controller.decide(observe(sim, player)))
                    if not tick and name != "control":
                        self.assertEqual(action.mask, 8)
                    step(sim, action.mask, player)
                self.assertEqual(me.current_hp, 8 if name == "control" else 14)
                self.assertEqual(me.current_energy, 32 if name == "control" else 28)
                self.assertEqual((sim.player2 if player == 1 else sim.player1).current_hp, 14)

    def test_turned_escape_earns_credits_and_releases_on_schedule(self):
        sim, me = crossing(1500, 180)
        ctx = context(sim)
        self.assertIsNone(context(sim, Recoil).choose())
        move = ctx.choose()
        self.assertEqual((abs(move.nose), move.fire), (22.5, 5))
        path, damage = ctx.project(move, ctx.dangers())
        self.assertEqual(damage, 0)
        controller = pilot(me.name, "choice")
        for tick in range(1, 14):
            action = action_for_index(controller.decide(observe(sim)))
            if tick <= 6:
                self.assertEqual(action.a1, tick == 6)
            step(sim, action.mask)
            if tick <= 6:
                self.assertAlmostEqual(me.position[0], 3000 + path.ys[tick], places=3)
                self.assertAlmostEqual(me.position[1], 3000 - path.xs[tick], places=3)
        self.assertEqual(me.current_hp, 14)

    def test_live_impulse_and_general_velocity_limit(self):
        self.assertEqual(DRUUGE_RECOIL, (24, 96))
        for drift, expected in ((0, 24), (48, 72), (72, 72), (96, 72)):
            sim, me, _, _ = battle("Druuge")
            me.velocity[1] = drift
            ctx = context(sim)
            path, _ = ctx.project(Move("recoil", fire=0), [])
            step(sim, 8)
            self.assertAlmostEqual(me.velocity[1], expected)
            self.assertAlmostEqual(-path.vxs[1], expected, places=4)
            self.assertEqual(me.action1_timer, 11)

    def test_thrust_interception_and_mixed_bearings(self):
        sim, _ = crossing(1100)
        ctx = context(sim)
        self.assertEqual(ctx.project(Move("thrust"), ctx.dangers())[1], 0)
        self.assertIsNone(ctx.choose())
        sim, _ = crossing(600, 0)
        ctx = context(sim)
        tracks = ctx.dangers()
        path, _ = ctx.project(Move("coast"), tracks)
        shot = next(m for m in ctx.shots(path, tracks, None) if m.kind == "intercept")
        self.assertEqual(ctx.project(shot, tracks)[1], 0)
        self.assertIsNone(ctx.choose())
        sim, _ = crossing()
        ctx = context(sim)
        self.assertIsNotNone(ctx.choose())
        # A second shell across the recoil path would cost the same six crew.
        follow = DruugeA1(sim.player2)
        follow.position = [2040., 3192.]
        follow.previous_position = follow.position.copy()
        follow.velocity = [120., 0.]
        follow.rotation = 90
        sim.world.add(follow)
        sim._update_tracking_lists()
        self.assertIsNone(context(sim).choose())

    def test_planet_and_unresolved_or_involuntary_controls(self):
        sim, _ = crossing()
        sim.player1.planet.position = [3000., 3450.]
        self.assertIsNone(context(sim).choose())
        sim, _ = crossing()
        for index in (STATUS_INPUTS_INDEX, OMITTED_ATTACK_INDEX):
            ctx = context(sim)
            ctx.view.values[index] = .1
            self.assertIsNone(ctx.choose())
        ctx = context(sim)
        ctx.plan.claim_turn(1)
        self.assertIsNone(ctx.choose())

    def test_observed_chasers_and_live_contact_accounting(self):
        for name, action in (("Chenjesu", 2), ("Vux", 2), ("KzerZa", 2),
                             ("Earthling", 1), ("Mycon", 1), ("Orz", 1)):
            with self.subTest(name=name):
                sim, me, enemy, ledger = battle("Druuge", opponent=name)
                if name == "KzerZa":
                    obj = fighter(sim, enemy)
                else:
                    obj = get_ability_class(f"{name}A{action}")(enemy)
                    sim.world.add(obj)
                obj.rotation = 270
                obj.position = [3300., 3000.]
                obj.previous_position = obj.position.copy()
                obj.velocity = [-obj.speed, 0.]
                sim._update_tracking_lists()
                ctx = context(sim)
                tracks = ctx.dangers()
                self.assertEqual(len(tracks), 1)
                self.assertEqual(tracks[0].homing, name != "Orz")
                self.assertGreater(ctx.project(Move("coast"), tracks)[1], 0)
                if name in ("Vux", "Chenjesu"):
                    self.assertEqual(ctx.choose().fire, 0)
                    watch = RecoilWatch(pilot(me.name, "choice"))
                    obj.handle_ship_contact(me)
                    watch.measure(me, ledger.events)
                    self.assertEqual(watch.counts["drain"], 10 if name == "Chenjesu" else 0)
                    self.assertEqual(watch.counts["limpets" if name == "Vux" else "dogi_contacts"], 1)

    def test_closing_hull_without_projectiles(self):
        sim, _, enemy, _ = battle("Druuge", opponent="Orz")
        enemy.position = [3000., 2750.]
        enemy.velocity = [0., 20.]
        self.assertEqual(context(sim, Recoil).choose().fire, 0)
        enemy.velocity[1] = -20.
        self.assertIsNone(context(sim, Recoil).choose())

    def test_cooldown_energy_and_furnace_restriction(self):
        sim, me = crossing()
        me.action1_timer = 2
        self.assertIsNone(context(sim, Recoil).choose())
        me.action1_timer = 1
        me.current_energy = 4
        self.assertIsNotNone(context(sim, Recoil).choose())
        controller = pilot(me.name, "now")
        action = action_for_index(controller.decide(observe(sim)))
        self.assertEqual(guard_computer_controls(action, me, sim.player2).mask, 8)
        step(sim, 8)
        self.assertIsNone(context(sim).choose())
        action = action_for_index(controller.decide(observe(sim)))
        self.assertTrue(guard_computer_controls(action, me, sim.player2).a2)
        step(sim, action.mask)
        self.assertEqual((me.current_hp, me.current_energy), (13, 16))
