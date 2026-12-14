"""Regression checks for the observation-only coded pilots."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import src.const as const
from src.Battle.battle_ai import BaselineBattleController, PilotPressure
from src.Battle.computer_control import guard_computer_controls
from src.training.baseline import arena, deployment, strategies
from src.training.baseline.controller import BaselineController
from src.training.baseline.behaviours import REENGAGE_AFTER
from src.training.baseline.engine import BaselineContext, BaselineMemory
from src.training.baseline.flight import ShipFlight
from src.training.baseline.observation_view import ObservationView
from src.training.baseline.threats import contact_soon
from src.training.contracts import ACTION_INDEX_TABLE, QUIET_CLOCK_INDEX, action_for_index
from src.training.observation import QUIET_CLOCK_ATTRIBUTE
from tests.test_baseline_strategy import _observation, _rule_context, _seen, _simulation


class QuietClockTests(unittest.TestCase):
    def test_copy_records_the_clock_that_changes_the_expert_label(self):
        from src.training.ppo.rollout import CopyRecorder

        sim = _simulation("Ilwrath", "Thraddash")
        me, enemy = sim.player1, sim.player2
        me.position, enemy.position = [1000., 4000.], [1000., 2000.]
        me.velocity, enemy.velocity = [0., 0.], [0., -40.]
        me.heading = me.rotation = 0
        recorder = CopyRecorder("Ilwrath", None, 0, 1)
        boundary = REENGAGE_AFTER[me.name, enemy.name] * const.FPS
        for frame in (boundary - 1, boundary, 0):
            setattr(me, QUIET_CLOCK_ATTRIBUTE, frame)
            recorder.reset()
            recorder.decide(_observation(sim))
            row = recorder.observations[-1]
            self.assertEqual(ObservationView(row).quiet_frames, frame)
        before, after, reset = recorder.labels
        self.assertNotEqual(before, after)
        self.assertEqual(before, reset)
        left, right, _ = recorder.observations
        self.assertEqual((left != right).nonzero()[0].tolist(), [QUIET_CLOCK_INDEX])

    def test_arena_clocks_either_side_and_reuses_existing_measurement(self):
        for side in (1, 2):
            names = ("Ilwrath", "Thraddash")
            match = arena.ArenaMatch(*(names if side == 1 else names[::-1]), seed=37)
            times = []
            watch = deployment.PressureWatch(1)

            def record(sim):
                watch.on_step(sim)
                ship = sim.player1 if side == 1 else sim.player2
                times.append(getattr(ship, QUIET_CLOCK_ATTRIBUTE, 0))

            with patch.object(deployment, "PressureWatch", wraps=deployment.PressureWatch) as new:
                arena.run_match(match, frames=5, on_step=record)
                self.assertEqual(new.call_count, side - 1)
            self.assertEqual(times, list(range(6)))

    def test_battle_clock_runs_once_per_tick_only_for_selected_side(self):
        sim = _simulation("Spathi", "Arilou")
        first, second = BaselineBattleController(1), BaselineBattleController(2)
        first.actions_for_frame(sim)
        self.assertFalse(hasattr(sim, PilotPressure.ATTRIBUTE))
        for _ in range(4):
            second.actions_for_frame(sim)
            second.actions_for_frame(sim)
            sim.step(actions={})
        second.actions_for_frame(sim)
        self.assertEqual(getattr(sim.player2, QUIET_CLOCK_ATTRIBUTE), 4)
        self.assertEqual(list(PilotPressure.of(sim).watches), [2])


class ProjectionTests(unittest.TestCase):
    def test_turn_and_thrust_match_live_controls_with_and_without_limpets(self):
        for name, limpets in (("Spathi", 0), ("Earthling", 3), ("Chmmr", 0)):
            with self.subTest(name=name):
                sim = _simulation(name, "Vux")
                ship = sim.player1
                ship.position = [1000., 4000.]
                ship.heading = ship.rotation = 0
                ship.velocity = [0., 0.]
                for _ in range(limpets):
                    ship.attach_limpet()
                ship.set_control_state("turn_right", True)
                ship.set_control_state("thrust", True)
                ship.process_controls()
                ship.update_physics()
                self.assertEqual(ship.rotation, const.TURN_ANGLE)
                ship.thrust_timer = 3
                start = ship.rotation

                def context():
                    return BaselineContext(
                        ship_name=name, view=ObservationView(_observation(sim)), memory=BaselineMemory()
                    )

                ctx = context()
                self.assertEqual(ctx.spec.turn_wait, ship.turn_wait)
                self.assertEqual(ctx.spec.thrust_wait, ship.thrust_wait)
                self.assertEqual(ctx.timing.held, 1)
                flight = ShipFlight(
                    ctx.spec, (0, 0), (ctx.me.velocity_forward, ctx.me.velocity_right), timing=ctx.timing
                )
                target = 11 * const.TURN_ANGLE
                duration = round(ctx.turn_seconds(target) * const.FPS)
                for frame in range(duration + 2):
                    error = target - (ship.rotation - start)
                    ship.set_control_state("turn_right", context().turn_toward(error) == 1)
                    ship.process_controls()
                    ship.update_physics()
                    flight.step(error, True)
                    self.assertAlmostEqual(flight.nose, ship.rotation - start)
                    self.assertEqual(flight.nose == target, frame + 1 >= duration)
                    self.assertAlmostEqual(context().me.speed, (flight.vx**2 + flight.vy**2)**0.5, places=4)

    def test_plasma_reaches_hull_early_and_ignores_expired_shots(self):
        shot = replace(
            _seen(0, 140, group="enemy_a1", closing=12, crew_effect=-8),
            expires=True, remaining_seconds=2.0,
        )
        self.assertTrue(contact_soon(shot, "Mycon", 45, 3))
        self.assertFalse(contact_soon(shot, "Spathi", 45, 3))
        self.assertFalse(contact_soon(replace(shot, remaining_seconds=0), "Mycon", 45, 5))

    def test_arilou_predicts_a_melnorme_release_only_during_perception_delay(self):
        def teleport(*, distance=480, heading=180, delay=5, just_fired=True, battery=3):
            ctx = _rule_context("Arilou", enemy_name="Melnorme", enemy=_seen(0, distance), battery=battery)
            ctx.view.perception_delay = delay
            ctx.enemy_block.heading = heading
            if just_fired:
                cooldown = const.cooldown_frames(strategies.SHIP_DEFINITIONS["Melnorme"].a1_wait)
                ctx.enemy_block.timer_seconds.return_value = cooldown / const.FPS
            ctx.fire_weapon(2)
            return ctx.plan.a2

        self.assertTrue(teleport())
        self.assertFalse(teleport(just_fired=False))
        self.assertFalse(teleport(heading=90))
        self.assertFalse(teleport(battery=2))
        self.assertFalse(teleport(distance=1100))
        self.assertFalse(teleport(delay=0))

    def test_orz_prediction_uses_turret_cooldown_and_delay(self):
        ctx = _rule_context("Arilou", enemy_name="Orz", enemy=_seen(0, 400, closing=10))
        ctx.view.perception_delay = 5
        ctx.enemy_block.heading = 90
        ctx.enemy_block.orz_turret_bearing = 90
        ctx.enemy_block.battery = 0
        self.assertFalse(ctx.unseen_shots())
        cooldown = const.cooldown_frames(strategies.SHIP_DEFINITIONS["Orz"].a1_wait)
        ctx.enemy_block.timer_seconds.return_value = cooldown / const.FPS
        shot, = ctx.unseen_shots()
        self.assertGreater(shot.closing_speed, 0)
        self.assertAlmostEqual(shot.velocity_right, 0)
        ctx.enemy_block.orz_turret_bearing = 0
        self.assertGreater(ctx.unseen_shots()[0].velocity_right, 0)
        ctx.view.perception_delay = 0
        self.assertFalse(ctx.unseen_shots())


class MatchupTests(unittest.TestCase):
    def test_melnorme_holds_through_pulse_flight_and_remaining_shield(self):
        shield = next(a for a in ACTION_INDEX_TABLE if a.a2 and a.mask == 16)
        for target in ("Yehat", "Utwig"):
            with self.subTest(target=target):
                sim, _ = arena.new_arena_battle(arena.ArenaMatch("Melnorme", target, seed=37))
                me, enemy = sim.player1, sim.player2
                me.position, enemy.position = [1000., 4000.], [1000., 3100.]
                me.velocity, enemy.velocity = [0., 0.], [0., 0.]
                me.heading = me.rotation = 0
                me.current_energy, enemy.current_energy = 42, 10
                me.input_repeat_delay_frames = const.AI_INPUT_REPEAT_DELAY_FRAMES
                ctrl = BaselineController("Melnorme")
                for frame in range(20):
                    obs = _observation(sim)
                    view = ObservationView(obs)
                    action = action_for_index(ctrl.decide(obs))
                    self.assertEqual(action.a2, frame == 0)
                    if frame == 1:
                        pulse, = view.objects("friendly_non_a1")
                        self.assertAlmostEqual(pulse.forward, 92.5 + 120, places=3)
                        self.assertAlmostEqual(pulse.right, 0, places=3)
                    if not action.a1:
                        self.assertGreater(view.enemy_confusion_frames, 0)
                        self.assertFalse(view.enemy_block.damage_shield_active)
                        break
                    sim.step(actions={1: guard_computer_controls(action, me, enemy), 2: shield})
                else:
                    self.fail("Melnorme never released its charge")

    def test_melnorme_missed_pulse_allows_release_and_no_shield_skips_setup(self):
        for target in ("Yehat", "Utwig"):
            ctx = _rule_context("Melnorme", enemy_name=target, enemy=_seen(0, 600), held=("a1",), battery=12)
            ctx.enemy_block.damage_shield_active = False
            ctx.enemy_block.crew = 10
            ctx.view.objects.side_effect = None
            ctx.view.objects.return_value = (_seen(0, 400, group="friendly_non_a1"),)
            strategies._melnorme_charge(ctx)
            self.assertTrue(ctx.plan.a1)
            ctx.view.objects.return_value = ()
            ctx.plan.a1 = None
            strategies._melnorme_charge(ctx)
            self.assertFalse(ctx.plan.a1)
            ctx.me.battery = 42
            ctx.enemy_block.battery = 0
            ctx.plan.a1 = ctx.plan.a2 = None
            strategies._melnorme_charge(ctx)
            self.assertFalse(ctx.plan.a1)
            self.assertFalse(ctx.plan.a2)

    def test_melnorme_abandons_a_stalled_setup_but_respects_a_live_shield(self):
        for target, active in (("Yehat", True), ("Utwig", False), ("Thraddash", False)):
            ctx = _rule_context("Melnorme", enemy_name=target, enemy=_seen(0, 950), held=("a1",))
            ctx.enemy_block.damage_shield_active = active
            ctx.view.quiet_frames = 6 * const.FPS
            strategies._melnorme_charge(ctx)
            self.assertFalse(ctx.plan.a2)
            self.assertEqual(ctx.plan.a1, active)

    def test_druuge_recoil_and_hop_cancelled_drift_change_the_umgah_pass(self):
        enemy = _seen(180, 1200)
        ctx = _rule_context("Umgah", enemy_name="Druuge", enemy=enemy, battery=12)
        ctx.me.velocity_right = 5
        ctx.enemy_block.heading = 0
        ctx.enemy_block.opponent_bearing = 0
        firing = strategies._umgah_druuge_pass(ctx, enemy)
        ctx.enemy_block.timer_seconds.return_value = 0.5
        coasting = strategies._umgah_druuge_pass(ctx, enemy)
        self.assertLess(firing.forward, coasting.forward)
        # Eight consecutive 160-unit movements to pass 1,200.
        self.assertAlmostEqual(coasting.right - enemy.right, 8 * 5)

    def test_arilou_repositions_only_after_an_unsuccessful_pass(self):
        for seconds, closing, jump in ((2, 0, False), (6, 30, False), (6, 0, True)):
            ctx = _rule_context("Arilou", enemy_name="Spathi", enemy=_seen(0, 900, closing=closing))
            ctx.view.quiet_frames = seconds * const.FPS
            strategies._resume_pursuit(ctx)
            self.assertEqual(bool(ctx.plan.a2), jump)

    def test_saved_comet_is_not_spent_on_bubbles(self):
        for opponent in ("Earthling", "Thraddash"):
            for battery in (20, 30):
                ctx = _rule_context("Androsynth", enemy_name=opponent, enemy=_seen(0, 3500), battery=battery)
                strategies.shared(ctx)
                self.assertFalse(ctx.plan.a1)
                self.assertEqual(ctx.plan.a2, battery == 30)

    def test_yehat_spends_once_and_prioritizes_a_needed_shield(self):
        shot = _seen(0, 150, group="enemy_a1", closing=40, crew_effect=-6)
        for active in (False, True):
            ctx = _rule_context(
                "Yehat", enemy_name="Mycon", enemy=_seen(0, 300), battery=3, enemy_objects=[shot]
            )
            ctx.view.me.damage_shield_active = active
            strategies.shared(ctx)
            self.assertEqual(bool(ctx.plan.a2), not active)
            self.assertEqual(bool(ctx.plan.a1), active)

    def test_melnorme_releases_at_a_window_or_for_a_kill(self):
        for shield, crew, charge, hold in (
            (True, 2, 1., True), (False, 2, 0., False),
            (False, 8, 0., False), (False, 8, 0.25, True), (False, 8, 0.7, False),
        ):
            ctx = _rule_context("Melnorme", enemy_name="Yehat", enemy=_seen(0, 800), held=("a1",), battery=10)
            ctx.view.readiness.return_value = charge
            ctx.enemy_block.damage_shield_active = shield
            ctx.enemy_block.crew = crew
            strategies._melnorme_charge(ctx)
            self.assertEqual(ctx.plan.a1, hold)

    def test_tractor_extends_range_when_torch_runs_low_without_changing_shofixti(self):
        for enemy, fuel, distance, pull in (
            ("Thraddash", 8, 1800, False), ("Thraddash", 1, 1800, True),
            ("Thraddash", 8, 1200, True), ("Shofixti", 8, 1200, True),
        ):
            ctx = _rule_context("Chmmr", enemy_name=enemy, enemy=_seen(0, distance))
            ctx.enemy_block.battery = fuel
            ctx.enemy_block.trackable = True
            self.assertEqual(strategies._chmmr_tractor_helps(ctx), pull)
