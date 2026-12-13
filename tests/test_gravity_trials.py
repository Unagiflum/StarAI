"""Observation boundaries and paired reporting for gravity experiments."""

from dataclasses import replace
import math
from types import SimpleNamespace
import unittest

from src.training.baseline import arena, deployment
from src.training.baseline.observation_view import ObservedObject
from src.training.baseline.ship_specs import ship_spec
from tests.test_baseline_strategy import _rule_context, _seen
from work.ppo import gravity, gravity_trials


def incoming(**changes):
    return replace(ObservedObject(
        "enemy_non_a1", 800, 0, 800, 0, -32, 0, 32, 0, 0, 0, 1, False, 0,
        unit_attack_seconds=0,
    ), **changes)


def encounter(name, *objects):
    return SimpleNamespace(
        enemy_name=name, view=SimpleNamespace(objects=lambda group: objects),
        spec=ship_spec("Earthling"), me=SimpleNamespace(velocity_forward=0, velocity_right=0),
        planet=SimpleNamespace(forward=400, right=0),
    )


class GravityProjectionTests(unittest.TestCase):
    def test_disabling_the_assist_never_disables_collision_avoidance(self):
        ctx = _rule_context("Mycon", enemy_name="Yehat", enemy=_seen(180, 3400),
                            planet=_seen(0, 1600, group="planet"))
        gravity.Trial("off", "Yehat").steer(ctx)
        self.assertFalse(ctx.gravity_whip())
        self.assertFalse(ctx.plan.steering_claimed)
        ctx.view.planet = _seen(0, 345, closing=25, group="planet")
        self.assertTrue(ctx.avoid_planet())
        self.assertFalse(ctx.seeking_planet)

    def test_rejects_both_fast_exits_when_the_pursuer_intercepts_across_the_wrap(self):
        ctx = _rule_context("Mycon", enemy_name="Yehat", enemy=_seen(180, 3400),
                            planet=_seen(0, 1600, group="planet"))
        ctx.view.enemy_block.max_thrust = 30
        direct, *flanks = gravity.courses(ctx, 0)
        self.assertIsNone(direct)  # Straight through the planet.
        self.assertEqual({r.side for r in flanks}, {-1, 1})
        self.assertTrue(all(r.speed > ctx.spec.max_thrust and r.closest < 200 for r in flanks))
        self.assertIsNone(gravity.attack_route(ctx))

    def test_wrap_in_a_rotated_ship_frame(self):
        a = math.radians(35)
        axes = math.sin(a), math.cos(a)
        x, y = gravity.wrap(4200 * axes[0], 4200 * axes[1], *axes)
        self.assertAlmostEqual(x, -3800 * axes[0])
        self.assertAlmostEqual(y, -3800 * axes[1])

    def test_ignore_invisible_returning_inactive_and_unrelated_units(self):
        self.assertEqual(gravity.units(encounter("Vux")), ())
        fighter = incoming()
        self.assertEqual(gravity.units(encounter(
            "KzerZa", fighter, incoming(heading_home=True), incoming(unit_attack_seconds=math.inf)
        )), (fighter,))
        dogi = incoming(battery_effect=-10, unit_attack_seconds=math.inf)
        self.assertEqual(gravity.units(encounter("Chenjesu", fighter, dogi)), (dogi,))
        limpet = incoming(unit_attack_seconds=math.inf)
        self.assertEqual(gravity.units(encounter("Vux", limpet)), (limpet,))

    def test_same_ship_path_with_and_without_obstruction(self):
        path = [(i, 0, 0) for i in range(4, 41, 4)]
        for name in gravity.PURSUERS:
            ctx = encounter(name)
            hit, _, blocked = gravity.chase(ctx, incoming(), path, (0, 1), obstacle=False)
            self.assertFalse(blocked)
            self.assertTrue(math.isfinite(hit))
            delayed, _, blocked = gravity.chase(ctx, incoming(), path, (0, 1), obstacle=True)
            self.assertTrue(blocked)
            self.assertGreater(delayed, hit)

    def test_fighter_cannot_attack_during_cooldown(self):
        contact, _, _ = gravity.chase(
            encounter("KzerZa"), incoming(unit_attack_seconds=2),
            [(i, 0, 0) for i in range(4, 41, 4)], (0, 1), obstacle=False,
        )
        self.assertTrue(math.isinf(contact))


class GravityMeasurementTests(unittest.TestCase):
    def test_original_trials_isolate_the_crossing_and_keep_the_old_limpet_pursuit(self):
        from src.training.baseline.behaviours import ship_behaviour

        for policy in ("control", "pair", "pair_pass"):
            probe = gravity_trials.Probe("Mycon", policy, "Yehat")
            rules = ship_behaviour("Mycon", "Yehat", probe.entry).specials
            self.assertEqual("mycon_crossing" in rules, policy != "control")
            self.assertNotIn("mycon_follow_up", rules)
        entry = gravity_trials.reference_entry("Vux")
        self.assertEqual(ship_behaviour("Vux", "Spathi", entry).specials, ("vux_rules",))
        self.assertIn("vux_intercept", ship_behaviour("Vux", "Spathi").specials)

    def test_rotating_profiles_count_each_geometry_once(self):
        rows = [
            dict(result=dict(ship="Mycon", opponent="Yehat", seed=seed,
                             deployment_harm=0 if policy == "control" else seed),
                 policy=policy, roster=roster, profile=profile)
            for seed in (1, 3) for policy in ("control", "pair")
            for roster in ("user", "coded") for profile in ("full", "finish")
        ]
        gain = gravity_trials.rotating_gains(rows)[1]["output"]
        self.assertEqual(gain["count"], 2)
        self.assertEqual(gain["mean"], 2)
        with self.assertRaises(ValueError):
            gravity_trials.rotating_gains(rows[:-1])

    def test_instrumentation_preserves_control_and_does_not_reuse_ledger(self):
        match = arena.ArenaMatch("Mycon", "Yehat", 58010)
        tracker = deployment.Deployment()
        expected = deployment.measure(replace(match, entry=gravity_trials.reference_entry("Mycon")),
                                      full=False, frames=100, tracker=tracker)
        with self.assertRaises(ValueError):
            deployment.measure(match, frames=1, tracker=tracker)
        job = (match, "control", 100, None, "coded", {"Yehat": "coded"}, None)
        sample = gravity_trials.fly(job)
        for key in ("deployment_harm", "harm_taken", "frames", "longest_gap", "pressure_frames"):
            self.assertEqual(sample["result"][key], getattr(expected, key))
        self.assertEqual(sample["decisions"], 100)
        self.assertFalse(sample["routes"])

    def test_identical_chenjesu_control_and_off_and_no_pass_starts_count(self):
        match = arena.ArenaMatch("Chenjesu", "Spathi", 58030)
        rows = [gravity_trials.fly((match, policy, 30, None, "coded", {"Spathi": "coded"}, None))
                for policy in ("control", "off")]
        self.assertEqual(rows[0]["result"], rows[1]["result"])
        summary = gravity_trials.summarize(rows)[1]
        self.assertEqual(summary["stats"]["deployments"], 1)
        self.assertEqual(summary["comparison"]["pooled"]["mean"], 0)
        self.assertEqual(summary["decision"], "diagnostic")
        self.assertIsNone(summary["mean_exit_speed"])
