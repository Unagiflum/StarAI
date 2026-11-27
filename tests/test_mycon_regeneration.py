"""Mycon regeneration: saving the battery for it, and regenerating with no
opponent in view."""

from dataclasses import replace
import unittest

from src.training.baseline import deployment_screen as screen
from src.training.baseline.strategies import SPECIAL_RULES, idle
from tests.test_baseline_strategy import _rule_context, _seen


def _mycon(*, crew, battery, distance=6000.0, enemy=True):
    context = _rule_context(
        "Mycon",
        enemy=_seen(0.0, distance) if enemy else None,
        battery=battery,
        battery_fraction=battery / 40.0,
        max_battery=40.0,
    )
    context.view.me.crew = crew
    context.view.me.max_crew = 20.0
    return context


class SaveToRegenerateTests(unittest.TestCase):
    def run_rule(self, name, **kwargs):
        context = _mycon(**kwargs)
        SPECIAL_RULES[name](context)
        return context.plan

    def test_regenerates_with_a_full_battery_and_holds_the_plasmoid(self):
        for name in ("mycon_save_regenerate", "mycon_save_regenerate_8", "mycon_save_regenerate_out_of_reach"):
            plan = self.run_rule(name, crew=16.0, battery=40.0)
            self.assertTrue(plan.a2, name)
            self.assertFalse(plan.a1, name)

    def test_holds_fire_while_the_battery_fills(self):
        plan = self.run_rule("mycon_save_regenerate", crew=16.0, battery=25.0)
        self.assertFalse(plan.a1)
        self.assertIsNone(plan.a2)

    def test_fires_freely_with_less_crew_lost(self):
        self.assertIsNone(self.run_rule("mycon_save_regenerate", crew=17.0, battery=25.0).a1)
        self.assertIsNone(self.run_rule("mycon_save_regenerate_8", crew=13.0, battery=25.0).a1)
        self.assertFalse(self.run_rule("mycon_save_regenerate_8", crew=12.0, battery=25.0).a1)

    def test_the_reach_variant_still_fires_within_reach(self):
        name = "mycon_save_regenerate_out_of_reach"
        self.assertIsNone(self.run_rule(name, crew=10.0, battery=25.0, distance=1000.0).a1)
        self.assertFalse(self.run_rule(name, crew=10.0, battery=25.0, distance=6000.0).a1)

    def test_a_full_regeneration_must_fit(self):
        self.assertIsNone(self.run_rule("mycon_save_regenerate", crew=17.0, battery=40.0).a2)


class RetreatToRegenerateTests(unittest.TestCase):
    def run_rule(self, name="mycon_retreat_regenerate", **kwargs):
        context = _mycon(**kwargs)
        SPECIAL_RULES[name](context)
        return context

    def test_breaks_off_holding_fire_while_a_regeneration_fits(self):
        context = self.run_rule(crew=16.0, battery=25.0)
        self.assertTrue(context.movement_taken)
        self.assertFalse(context.plan.a1)
        self.assertIsNone(context.plan.a2)
        context = self.run_rule(crew=16.0, battery=40.0)
        self.assertTrue(context.plan.a2)
        self.assertFalse(context.plan.a1)

    def test_back_to_the_fight_once_none_fits(self):
        context = self.run_rule(crew=17.0, battery=25.0)
        self.assertFalse(context.movement_taken)
        self.assertIsNone(context.plan.a1)

    def test_runs_from_an_opponent_closing_within_its_reach(self):
        context = _mycon(crew=10.0, battery=10.0, distance=600.0)
        context.view.enemy = replace(context.view.enemy, closing_speed=20.0)
        SPECIAL_RULES["mycon_retreat_regenerate"](context)
        self.assertTrue(context.memory.values.get("regenerate_running"))

    def test_the_firing_variant_still_fires_within_reach(self):
        context = self.run_rule("mycon_retreat_regenerate_firing", crew=10.0, battery=25.0, distance=1000.0)
        self.assertTrue(context.movement_taken)
        self.assertIsNone(context.plan.a1)


class CrewLevelTests(unittest.TestCase):
    def run_rule(self, name, **kwargs):
        context = _mycon(**kwargs)
        SPECIAL_RULES[name](context)
        return context

    def test_retreats_only_below_the_level(self):
        for name, level in (
            ("mycon_retreat_regenerate_below_8", 8.0),
            ("mycon_retreat_regenerate_firing_below_8", 8.0),
            ("mycon_retreat_regenerate_firing_below_12", 12.0),
        ):
            below = self.run_rule(name, crew=level - 1.0, battery=25.0)
            self.assertTrue(below.movement_taken, name)
            at = self.run_rule(name, crew=level, battery=25.0)
            self.assertFalse(at.movement_taken, name)
            self.assertIsNone(at.plan.a1, name)
            self.assertIsNone(at.plan.a2, name)

    def test_the_held_variant_holds_fire_below_the_level(self):
        context = self.run_rule("mycon_retreat_regenerate_below_8", crew=5.0, battery=25.0, distance=1000.0)
        self.assertFalse(context.plan.a1)
        context = self.run_rule("mycon_retreat_regenerate_firing_below_8", crew=5.0, battery=25.0, distance=1000.0)
        self.assertIsNone(context.plan.a1)

    def test_regenerates_below_the_level_with_a_full_battery(self):
        context = self.run_rule("mycon_retreat_regenerate_firing_below_8", crew=5.0, battery=40.0)
        self.assertTrue(context.plan.a2)
        self.assertFalse(context.plan.a1)

    def test_saving_holds_fire_only_below_the_level(self):
        name = "mycon_save_regenerate_out_of_reach_below_12"
        self.assertFalse(self.run_rule(name, crew=11.0, battery=25.0).plan.a1)
        self.assertIsNone(self.run_rule(name, crew=12.0, battery=25.0).plan.a1)
        self.assertIsNone(self.run_rule(name, crew=11.0, battery=25.0, distance=1000.0).plan.a1)
        self.assertIsNone(self.run_rule("mycon_save_regenerate_out_of_reach_below_8", crew=8.0, battery=25.0).plan.a1)

    def test_saving_still_regenerates_above_the_level(self):
        plan = self.run_rule("mycon_save_regenerate_out_of_reach_below_8", crew=14.0, battery=40.0).plan
        self.assertTrue(plan.a2)
        self.assertFalse(plan.a1)


class IdleRegenerationTests(unittest.TestCase):
    def test_with_no_opponent_any_crew_lost_is_regenerated(self):
        context = _mycon(crew=19.0, battery=40.0, enemy=False)
        idle(context)
        self.assertTrue(context.plan.a2)

    def test_not_at_full_crew_or_without_the_battery(self):
        for crew, battery in ((20.0, 40.0), (10.0, 39.0)):
            context = _mycon(crew=crew, battery=battery, enemy=False)
            idle(context)
            self.assertIsNone(context.plan.a2)

    def test_other_ships_do_nothing_idle(self):
        context = _rule_context("Spathi", enemy=None)
        idle(context)
        self.assertIsNone(context.plan.a2)
        self.assertIsNone(context.plan.a1)


class ScreenCandidateTests(unittest.TestCase):
    # Against the Shofixti the Mycon still flies the table's regeneration
    # rule (pair settling promoted others against the Spathi and five more).
    def test_the_mycon_is_offered_the_saving_rules(self):
        group = screen.candidates("Mycon", "Shofixti")
        for name, special in screen.SPECIAL_CHALLENGERS["mycon_regenerate"].items():
            entry, change = group[name]
            self.assertIn(special, entry.specials)
            self.assertNotIn("mycon_regenerate", entry.specials)
            self.assertEqual(change, {"specials": entry.specials})

    def test_no_saving_rule_once_one_is_flown(self):
        current = replace(screen.candidates("Mycon", "Shofixti")["save_regenerate"][0])
        group = screen.candidates("Mycon", "Shofixti", current)
        self.assertNotIn("save_regenerate_8", group)

    def test_the_crew_level_rules_are_offered_against_a_promoted_rule(self):
        current = screen.candidates("Mycon", "Shofixti")["retreat_regenerate_firing"][0]
        group = screen.candidates("Mycon", "Shofixti", current)
        for name, special in screen.MYCON_LEVEL_CHALLENGERS.items():
            self.assertIn(special, group[name][0].specials)
            self.assertNotIn("mycon_retreat_regenerate_firing", group[name][0].specials)
        self.assertNotIn("retreat_regenerate", group)

    def test_nothing_further_once_a_crew_level_rule_is_flown(self):
        current = screen.candidates("Mycon", "Shofixti")["retreat_regenerate_firing_below_8"][0]
        group = screen.candidates("Mycon", "Shofixti", current)
        self.assertFalse(set(group) & set(screen.MYCON_LEVEL_CHALLENGERS))
        self.assertFalse(set(group) & set(screen.MYCON_LOSS_CHALLENGERS))


if __name__ == "__main__":
    unittest.main()
