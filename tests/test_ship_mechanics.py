"""Live 24 Hz battle rules and the corresponding pilot projections."""

from dataclasses import replace
import math
import unittest
from unittest.mock import patch

import src.const as const
from src.Battle.computer_control import prepare_computer_controlled_ship
from src.Objects.Ships.Earthling.A1.EarthlingA1 import EarthlingA1
from src.Objects.Ships.registry import create_ability
from src.toroidal import wrapped_delta
from src.training.baseline import deployment, strategies, threats
from src.training.baseline.engine import BaselineContext, BaselineMemory
from src.training.baseline.observation_view import ObservationView
from src.training.baseline.ship_specs import ship_spec, weapon_spec
from src.training.baseline.shot_outcomes import ShotTracker
from src.training.baseline.strategies import STRATEGIES, _melnorme_pulse_bearing
from src.training.contracts import TrainingAction
from tests.test_baseline_strategy import _duel, _observation, _rule_context, _seen, _simulation
from tests.test_shot_outcomes import _A1, _A2


def stationary_path(frames):
    return threats.fly_move(
        ship_spec("Supox"), (0, 0), frames, lambda _: (0, False, False), planet=None
    )[0]


class TractorObservationTests(unittest.TestCase):
    def test_spathi_escape_uses_motion_after_pulse(self):
        sim = _duel("Spathi", "Chmmr")
        ship = sim.player1
        sim.player2.position = [3000, 2000]
        sim.step(actions={2: _A2})
        self.assertEqual(ship.velocity, [0, 0])
        idle = TrainingAction.from_mask(0)
        sim.step(actions={2: idle})
        scale = 12 / ship.mass / math.hypot(1000, 272)
        ctx = BaselineContext(ship_name="Spathi", view=ObservationView(_observation(sim)), memory=BaselineMemory())
        self.assertAlmostEqual(ctx.me.velocity_forward, 272 * scale, places=5)
        self.assertAlmostEqual(ctx.me.velocity_right, 1000 * scale, places=5)
        predicted = ctx.closing_reach("spathi_chmmr", 1 / const.FPS)
        sim.step(actions={2: idle})
        actual = ObservationView(_observation(sim)).enemy.distance
        self.assertAlmostEqual(predicted, actual, delta=0.001)


class UmgahRunTests(unittest.TestCase):
    def duel(self, gap=2000):
        sim = _duel("Umgah", "Supox", gap=gap)
        prepare_computer_controlled_ship(sim.player1)
        return sim

    def test_player_repeat_delay_still_applies(self):
        sim = _duel("Umgah", "Supox", gap=2000)
        sim.player1.input_repeat_delay_frames = 3
        for distance in (160, 160, 160, 320):
            sim.step(actions={1: _A2})
            self.assertEqual(sim.player1.position[1], 2000 + distance)

    def test_held_cone_release_and_empty_battery(self):
        sim = self.duel()
        ship = sim.player1
        ship.current_energy = 3
        ship.velocity = [12, 8]
        for mask, distance, energy in ((24, 160, 2), (24, 320, 1), (0, 320, 1),
                                       (16, 480, 0), (16, 480, 0)):
            sim.step(actions={1: TrainingAction.from_mask(mask)})
            self.assertEqual(ship.position, [2000, 2000 + distance])
            self.assertEqual(ship.current_energy, energy)
            self.assertEqual(ship.velocity, [0, 0])
        self.assertEqual(ship._a1_animation_frame, 2)

    def test_evasion_projection_includes_pre_control_countdown(self):
        for timer in (0, 1, 3):
            sim = self.duel()
            ship = sim.player1
            ship.thrust_timer = timer
            ship.action2_timer = 1
            ctx = BaselineContext(ship_name="Umgah", view=ObservationView(_observation(sim)), memory=BaselineMemory())
            moves = ctx._evade_moves(None, None, False)
            controller = next(move for (_, count), move, _, _ in moves if count == 2)
            path, _ = threats.fly_move(ctx.spec, (0, 0), 4, controller, planet=None, timing=ctx.timing)
            for frame in range(1, 5):
                sim.step(actions={1: _A2 if ship.current_energy > 28 else TrainingAction.from_mask(0)})
                self.assertEqual(ship.position[1] - 2000, -path.xs[frame])
            self.assertEqual(ship.current_energy, 28)
            self.assertEqual(path.xs[-1], -320)

    def test_consecutive_run_stops_at_collision(self):
        sim = self.duel(280)
        for _ in range(2):
            sim.step(actions={1: _A2})
        self.assertEqual(sim.player1.current_energy, 28)
        self.assertGreater(sim.player1.position[1], 2160)
        self.assertLess(sim.player1.position[1], 2320)
        self.assertGreater(sim.player2.velocity[1], 0)
        self.assertEqual(sim.player1.velocity, [0, 0])

    def test_approach_matches_moving_target(self):
        sim = self.duel(460)
        ship, target = sim.player1, sim.player2
        target.position[0] += 90
        target.velocity = [0, 10]
        enemy = replace(_seen(180, 460), right=90, velocity_forward=-10)
        hops = strategies._umgah_hops_needed(enemy)
        self.assertEqual(hops, 4)
        for tick in range(1, hops + 1):
            sim.step(actions={1: _A2})
            lead = ship.position[1] - target.position[1]
            self.assertEqual(lead >= strategies._umgah_cone_entry(90), tick == hops)
        self.assertEqual(ship.position[1], 2000 + 160 * hops)


class SpitTests(unittest.TestCase):
    def test_tick_nine_is_last_hit(self):
        for travel in (792, 864):
            sim = _duel("ZoqFotPik", "Supox")
            ship, enemy = sim.player1, sim.player2
            shot = create_ability("ZoqFotPikA1", ship)
            enemy.position = [shot.position[0], shot.position[1] - travel - 20]
            predicted = deployment.attack_frames(shot, ship, enemy, sim.world)
            sim.world.add(shot)
            with patch.object(shot.rng, "choice", return_value=0):
                for _ in range(8):
                    sim.step(actions={})
                hp = enemy.current_hp
                sim.step(actions={})
                self.assertEqual(hp - enemy.current_hp, int(travel == 792))
                sim.step(actions={})
            self.assertEqual(hp - enemy.current_hp, int(travel == 792))
            self.assertEqual(predicted, 9 if travel == 792 else None)

    def test_remaining_travel_lead_and_interception(self):
        path = stationary_path(10)
        for age, distance in ((0, 792), (3, 504), (6, 240), (8, 80)):
            obj = replace(_seen(0, 1100, group="enemy_a1", closing=96, crew_effect=-1),
                          expires=True, remaining_seconds=(10 - age) / const.FPS)
            track, = threats.threat_tracks([obj], (0, 0), enemy_name="ZoqFotPik", enemy_form="base")
            xs, _ = threats.threat_path(track, path, planet=None)
            self.assertAlmostEqual(xs[0] - xs[-1], distance)
        gun = weapon_spec("ZoqFotPik", 1)
        self.assertAlmostEqual(gun.range, 777.6)
        self.assertIsNone(threats.shot_meets([840] * 11, [0] * 11, path, 0, gun, 0))
        self.assertEqual(threats.shot_meets([780] * 11, [0] * 11, path, 0, gun, 0), 9)
        # At tick 8 the target and shot are both at radius 712.
        ctx = _rule_context("ZoqFotPik", enemy=replace(
            _seen(0, math.sqrt(712**2 - 160**2)), velocity_right=20
        ))
        self.assertAlmostEqual(ctx.aim_bearing(1), math.degrees(math.asin(160 / 712)))


class LimpetTests(unittest.TestCase):
    def test_repeated_attachment_observation_prediction_and_reset(self):
        for name, increment in (("Earthling", 3), ("Androsynth", 3), ("Chenjesu", 3), ("Druuge", 2)):
            with self.subTest(name=name):
                sim = _simulation(name, "Vux")
                ship = sim.player1
                initial = ship.max_thrust, ship.turn_wait, ship.thrust_wait
                for count in range(1, 4):
                    ship.attach_limpet()
                    self.assertEqual(ship.thrust_increment, increment)
                    self.assertEqual(ship.max_thrust, 2 * increment)
                    self.assertEqual(ship.turn_wait, initial[1] + count)
                    self.assertEqual(ship.thrust_wait, initial[2] + count)
                    ctx = BaselineContext(ship_name=name, view=ObservationView(_observation(sim)), memory=BaselineMemory())
                    self.assertAlmostEqual(ctx.spec.max_thrust, ship.max_thrust, places=5)
                    self.assertAlmostEqual(ctx.spec.thrust_increment, increment, places=5)
                ship.reset_limpets()
                self.assertEqual((ship.max_thrust, ship.turn_wait, ship.thrust_wait), initial)

    def test_increment_four_and_external_recoil(self):
        ship = _duel("Druuge", "Vux").player1
        definition = replace(ship._intrinsic_movement_definition(), thrust_increment=4)
        with patch.object(ship, "_intrinsic_movement_definition", return_value=definition):
            ship.attach_limpet()
            self.assertEqual((ship.thrust_increment, ship.max_thrust), (4, 8))
        ship.reset_limpets()
        ship.attach_limpet()
        ship.perform_action1()
        ship.update_physics()
        self.assertAlmostEqual(math.hypot(*ship.velocity), 24)
        self.assertEqual(ship.max_thrust, 4)


class IndependentLaunchTests(unittest.TestCase):
    def check_launch(self, ship, action, bearing, speed, life):
        angle = math.radians(bearing)
        dx, dy = math.sin(angle), -math.cos(angle)
        start = None
        for along, across in ((0, 0), (30, 0), (-30, 0), (0, 30)):
            ship.velocity = [along * dx - across * dy, along * dy + across * dx]
            shot = create_ability(f"{ship.name}A{action}", ship)
            if start is None:
                start = shot.position.copy()
            self.assertEqual(shot.position, start)
            self.assertAlmostEqual(shot.velocity[0], dx * speed)
            self.assertAlmostEqual(shot.velocity[1], dy * speed)
            for tick in range(1, life + 1):
                self.assertEqual(shot.update(), tick < life)
                self.assertAlmostEqual(math.hypot(*wrapped_delta(start, shot.position)), speed * tick)

        # Target stationary in world space, sliding left in the pilot's frame.
        ctx = _rule_context(ship.name, enemy=replace(_seen(0, 800), velocity_right=-30))
        ctx.me.velocity_right = 30
        self.assertEqual(weapon_spec(ship.name, action).parent_velocity, 0)
        lead = ctx.aim_bearing(1) if action == 1 else _melnorme_pulse_bearing(ctx)
        self.assertAlmostEqual(lead, 0)

    def test_confusion_pulse(self):
        self.check_launch(_duel("Melnorme", "Yehat").player1, 2, 0, 120, 20)

    def test_drifting_pulse_last_sweep_bypasses_shield(self):
        for tick in (19, 20):
            sim = _duel("Melnorme", "Yehat")
            ship, target = sim.player1, sim.player2
            ship.velocity = [30, 0]
            shot = create_ability("MelnormeA2", ship)
            target.position = [shot.position[0], (shot.position[1] - tick * 120) % const.ARENA_SIZE]
            sim.world.add(shot)
            for _ in range(18):
                sim.step(actions={})
            self.assertEqual(target.confused_timer, 0)
            sim.step(actions={2: _A2})
            self.assertTrue(target.damage_shield_is_active())
            self.assertEqual(target.confused_timer, 400 if tick == 19 else 0)
            sim.step(actions={})
            self.assertEqual(target.confused_timer, 399 if tick == 19 else 0)

    def test_rotated_howitzer(self):
        ship = _duel("Orz", "Supox").player1
        ship.turret.relative_heading = 4
        self.check_launch(ship, 1, 90, 120, 12)

    def test_howitzer_last_sweep(self):
        for tick in (11, 12):
            sim = _duel("Orz", "Supox")
            ship, target = sim.player1, sim.player2
            ship.velocity = [30, 0]
            shot = create_ability("OrzA1", ship)
            target.position = [shot.position[0], shot.position[1] - tick * 120]
            due = deployment.attack_frames(shot, ship, target, sim.world)
            sim.world.add(shot)
            for _ in range(10):
                sim.step(actions={})
            hp = target.current_hp
            for _ in range(2):
                sim.step(actions={})
            self.assertEqual(hp - target.current_hp, 3 if tick == 11 else 0)
            self.assertEqual(due, 11 if tick == 11 else None)


class EarthlingFlightTests(unittest.TestCase):
    def test_launch_coast_and_expiry(self):
        ship = _duel("Earthling", "Supox").player1
        ship.velocity = [50, -90]
        ship.opponent.trackable = False
        shot = EarthlingA1(ship)
        self.assertEqual(shot.velocity, [0, -40])
        self.assertTrue(shot.hit_parent)
        trace = []
        for tick in range(1, 61):
            self.assertEqual(shot.update(), tick < 60)
            trace.append(-wrapped_delta(shot.previous_position, shot.position)[1])
        self.assertEqual(trace, list(range(40, 80, 4)) + [80] * 50)
        self.assertEqual(sum(trace), 4580)
        self.assertEqual(sum(trace[:-1]), 4500)

    def test_tracking_and_acceleration_are_independent(self):
        ship = _duel("Earthling", "Supox").player1
        ship.opponent.position = [3600, 2000]
        shot = EarthlingA1(ship)
        for age in range(10):
            shot.update()
            self.assertAlmostEqual(math.hypot(*shot.velocity), 40 + age * 4)
        self.assertGreater(shot.rotation, 0)
        self.assertLess(shot.rotation, 90)

    def test_projected_pursuit_follows_fine_heading_steps(self):
        sim = _duel("Supox", "Earthling")
        ship, enemy = sim.player1, sim.player2
        ship.position = [3600, 2000]
        enemy.position = [2000, 2000]
        ship.perception_delay_frames = 0
        shot = EarthlingA1(enemy)
        sim.world.add(shot)
        view = ObservationView(_observation(sim))
        track, = threats.threat_tracks(view.enemy_objects, (0, 0), enemy_name="Earthling", enemy_form="base")
        xs, ys = threats.threat_path(track, stationary_path(20), planet=None)
        for tick in range(1, 21):
            shot.update()
            right, down = wrapped_delta(ship.position, shot.position)
            self.assertAlmostEqual(xs[tick], -down, places=3)
            self.assertAlmostEqual(ys[tick], right, places=3)

    def test_fast_cruiser_can_overrun_its_own_launch(self):
        sim = _duel("Earthling", "Supox")
        ship = sim.player1
        ship.velocity = [0, -70]
        hp = ship.current_hp
        sim.step(actions={1: _A1})
        self.assertEqual(hp - ship.current_hp, 4)

    def test_final_hit_and_first_unreachable_segment(self):
        for extra, outcome in ((0, "hit"), (80, "missed")):
            sim = _duel("Earthling", "Supox")
            ship, enemy = sim.player1, sim.player2
            shot = EarthlingA1(ship)
            enemy.position = [shot.position[0], (shot.position[1] - 4540 - extra) % const.ARENA_SIZE]
            enemy.trackable = False  # Hold the long course across the arena seam.
            tracker = ShotTracker()
            tracker.on_step(sim)
            sim.world.add(shot)
            for tick in range(1, 61):
                sim.step(actions={})
                tracker.on_step(sim)
                if tracker.finished:
                    break
            self.assertEqual((tick, tracker.finished[0].outcome), (59 if not extra else 60, outcome))

    def test_pressure_and_intercept_against_receding_ship(self):
        sim = _duel("Earthling", "Supox")
        ship, enemy = sim.player1, sim.player2
        shot = EarthlingA1(ship)
        enemy.position = [shot.position[0], (shot.position[1] - 3000) % const.ARENA_SIZE]
        enemy.velocity = [0, -20]
        due = deployment.attack_frames(shot, ship, enemy, sim.world)
        self.assertIsNotNone(due)
        self.assertIn(due, range(51, 55))
        sim.world.add(shot)
        hp = enemy.current_hp
        for tick in range(1, 61):
            sim.step(actions={})
            if enemy.current_hp < hp:
                break
        self.assertLessEqual(abs(tick - due), 1)
        ctx = _rule_context("Earthling", enemy=_seen(0, 3000, closing=-20))
        self.assertEqual(ctx.intercept(1, lambda t: (3000 + 20 * t, 0)), (0, 54))
        self.assertIsNone(ctx.intercept(1, lambda t: (3000 + 40 * t, 0)))

    def test_evasion_uses_remaining_segments(self):
        for age, remaining in ((0, 4500), (5, 4260), (10, 3920), (58, 80), (59, 0)):
            incoming = replace(
                _seen(0, 4800, group="enemy_a1", closing=min(80, 40 + 4 * max(0, age - 1)), crew_effect=-4),
                expires=True, remaining_seconds=(60 - age) / const.FPS,
            )
            track, = threats.threat_tracks([incoming], (0, 0), enemy_name="Earthling", enemy_form="base")
            xs, _ = threats.threat_path(track, stationary_path(60), planet=None)
            self.assertAlmostEqual(xs[0] - xs[-1], remaining)

    def test_launch_restraint_and_defence(self):
        self.assertEqual(weapon_spec("Earthling", 1).range, 4122)
        for speed, battery, fires in ((0, 13, True), (30, 13, False), (0, 9, False)):
            ctx = _rule_context(
                "Earthling", enemy=_seen(0, 3000), battery=battery,
                enemy_objects=[_seen(0, 260, group="enemy_a1", closing=40, crew_effect=-1)],
            )
            ctx.me.velocity_forward = speed
            STRATEGIES["Earthling"](ctx)
            self.assertTrue(ctx.plan.a2)
            self.assertEqual(bool(ctx.plan.a1), fires)

    def test_defence_reserve_on_final_cooldown_tick(self):
        for timer in (1, 2):
            sim = _duel("Earthling", "Supox")
            ship, enemy = sim.player1, sim.player2
            ship.perception_delay_frames = 0
            ship.current_energy = 9
            ship.action2_timer = timer
            enemy.position = [2000, 7000]
            incoming = create_ability("SupoxA1", enemy)
            incoming.position = [2000, 1740]
            incoming.velocity = [0, 120]
            sim.world.add(incoming)
            sim._update_tracking_lists()
            ctx = BaselineContext(
                ship_name="Earthling", view=ObservationView(_observation(sim)), memory=BaselineMemory()
            )
            STRATEGIES["Earthling"](ctx)
            self.assertTrue(ctx.plan.a2)
            self.assertEqual(bool(ctx.plan.a1), timer == 2)
            sim.step(actions={1: TrainingAction.from_mask(24 if ctx.plan.a1 else 16)})
            self.assertEqual(ship.current_energy, 5 if timer == 1 else 0)
