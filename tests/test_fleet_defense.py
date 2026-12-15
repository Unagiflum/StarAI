"""Stage 15 deployment pairing, cache isolation and decision fixtures."""

from contextlib import closing
from dataclasses import replace
import sqlite3
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src import const
from src.training import event_ledger as events
from src.training.baseline import arena, deployment
from src.training.baseline.controller import BaselineController
from src.training.baseline.observation_view import wrap_degrees
from src.training.contracts import (
    OMITTED_ATTACK_INDEX, READINESS_FIELDS, READINESS_INDEX, STATUS_INPUTS_INDEX,
    TrainingAction, action_for_index,
)
from src.training.ppo.rollout import observe
from tests.test_shield_timing import battle, step
from tests.test_utwig_decisions import cannon, command
from work.ppo import coordination as joint, defense_trials, fleet_defense, fleet_review, limpet_coordination


class PanelTests(unittest.TestCase):
    def test_recheck_includes_cell_regressions_with_positive_total(self):
        old, new = [], []
        for cell in deployment.CELL_ORDER:
            for seed in range(2):
                row = deployment.DeploymentResult("Supox", "Supox", "control", seed, cell,
                                                  0, 0, 1, 1, 100, 99, 90, 9, True)
                old.append(row)
                new.append(replace(row, variant="joint", deployment_harm=.8 if cell == "WS" else 2.))

        def summary(rows):
            from collections import Counter

            stats = defense_trials.panel_row([(r, Counter()) for r in rows], old)
            return dict(stats, reference="control", seeds=2, schema=15, harm_version=4, seconds=50)

        pair = fleet_review.Pair(summary(old), summary(new))
        pair.check()
        self.assertEqual(pair.joint["gate"], "review")
        self.assertEqual(list(pair.flags()), ["gain", "WS"])
        self.assertEqual(fleet_review.repeat({("Supox", "Supox", "coded"): pair}), [("Supox", "Supox")])
        pair.joint["WS_dealt"] = 1
        with self.assertRaises(ValueError):
            pair.check()

    def test_control_and_candidate_share_starts_but_never_results(self):
        args = SimpleNamespace(profile="low")
        keys = set()
        for mine, theirs in arena.CELLS:
            control, candidate = [
                defense_trials.match_for(args, "Supox", "Supox", 123, rule, mine, theirs)
                for rule in ("control", "joint")
            ]
            self.assertEqual(control, replace(candidate, variant="control"))
            self.assertEqual(arena._battle_key(control), arena._battle_key(candidate))
            for match in (control, candidate):
                keys.add(fleet_defense.cache_key(match, {}))
        self.assertEqual(len(keys), 8)

    def test_resume_uses_only_identical_completed_measurements(self):
        match = arena.ArenaMatch("Supox", "Supox", 1, "control", *arena.CELLS[0])
        result = deployment.DeploymentResult("Supox", "Supox", "control", 1, "SS",
                                             0, 0, 1, 1, 100, 99, 90, 9, True)
        identity = dict(game="game", trial="code", pilot="weights", roster="user",
                        seconds=50, profile="standard", delay=5, schema=15, harm_version=4)
        key = fleet_defense.cache_key(match, identity)
        for field in identity:
            changed = dict(identity, **{field: "changed"})
            self.assertNotEqual(key, fleet_defense.cache_key(match, changed))
        with closing(sqlite3.connect(":memory:")) as db, patch.object(fleet_defense, "ProcessPoolExecutor") as pool:
            jobs = {key: match}
            worker = pool.return_value.__enter__.return_value
            worker.map.return_value = [(result, {"A1": 1})]
            first = fleet_defense.run_jobs(db, jobs, 1, 5)
            worker.map.return_value = []
            self.assertEqual(first, fleet_defense.run_jobs(db, jobs, 1, 5))
            self.assertFalse(list(worker.map.call_args.args[1]))


def approach(name, player=1, *, across=0, behind=350, delay=0):
    sim, me, enemy, ledger = battle(name, player=player, delay=delay)
    me.planet.position = [6000., 6000.]
    enemy.position = [3000., 2550.]
    cannon(sim, enemy)
    shot = sim.world.objects[-1]
    shot.position = [3000. + across, 3000. + behind]
    shot.previous_position = shot.position.copy()
    shot.velocity = [0., -80. if behind > 0 else 80.]
    return sim, me, ledger


def actions(ledger, me):
    return [e.action for e in ledger.events if e.target is me and e.event_type == events.EVENT_ACTION_USED]


class CoordinationTests(unittest.TestCase):
    def test_predicted_moves_and_simultaneous_commits_in_both_slots(self):
        for name, mask, used in (
            ("Supox", 26, ["A1"]), ("Supox", 29, ["A1"]),
            ("Umgah", 24, ["A1", "A2"]), ("Thraddash", 29, ["A1", "A2"]),
            ("Druuge", 13, ["A1"]), ("Slylandro", 5, []),
            ("Yehat", 29, ["A1", "A2"]), ("Utwig", 17, ["A2"]),
            ("Earthling", 25, ["A1", "A2"]),
        ):
            for player in (1, 2):
                with self.subTest(ship=name, player=player, mask=mask):
                    sim, me, ledger = approach(name, player)
                    pilot = joint.Coordinated(name)
                    command(pilot, sim, player)
                    action = TrainingAction.from_mask(mask)
                    special = joint.DEFENSE.get(name) if action.a2 else None
                    path = joint.project(pilot.context, action, special, action.a1)
                    step(sim, mask, player)
                    self.assertAlmostEqual(wrap_degrees(path.noses[1] - me.rotation), 0, places=4)
                    self.assertAlmostEqual(path.xs[1], 3000 - me.position[1], places=4)
                    self.assertAlmostEqual(path.ys[1], me.position[0] - 3000, places=4)
                    self.assertEqual(actions(ledger, me), used)

    def test_selected_escape_and_shield_really_commit(self):
        for name, across, behind, expected, used in (
            ("Umgah", -20, -150, "zip", ["A2"]),
            ("Thraddash", -40, 150, "burn", ["A1", "A2"]),
            ("Yehat", -40, 250, "shield", ["A1", "A2"]),
        ):
            for player in (1, 2):
                with self.subTest(name=name, player=player):
                    sim, me, ledger = approach(name, player, across=across, behind=behind)
                    pilot = joint.Coordinated(name)
                    selected = command(pilot, sim, player)
                    self.assertEqual(pilot.choice, expected)
                    self.assertNotEqual(selected.mask, pilot.context.plan.mask())
                    step(sim, selected.mask, player)
                    self.assertEqual(actions(ledger, me), used)
                    if name == "Umgah":
                        self.assertAlmostEqual(me.position[1] - 3000, joint.UMGAH_HOP_DISTANCE)
                    elif name == "Yehat":
                        self.assertTrue(me.damage_shield_is_active())

    def test_arilou_prefers_safe_turn_and_never_counts_fire_with_teleport(self):
        sim, me, ledger = approach("Arilou")
        pilot = joint.Coordinated(me.name)
        for i in range(9):
            selected = command(pilot, sim)
            if i == 0:
                self.assertTrue(selected.turn_left and selected.thrust)
                trial = joint.Comparison(pilot.context, selected, joint.hazards(pilot.context))
                self.assertEqual([a.mask for a, *_ in trial.options() if a.a2], [16])
            step(sim, selected.mask)
        self.assertNotIn("A2", actions(ledger, me))
        self.assertEqual(me.current_hp, me.max_hp)
        sim, me, ledger = approach("Arilou", behind=100)
        step(sim, command(joint.Coordinated(me.name), sim).mask)
        self.assertEqual(actions(ledger, me), ["A2"])
        self.assertTrue(me.teleport_frame)

    def test_unknown_geometry_and_planet_keep_incumbent(self):
        sim, me, _ = approach("Umgah", across=-20, behind=-150)
        obs = observe(sim)
        self.assertNotEqual(joint.Coordinated(me.name).decide(obs), BaselineController(me.name).decide(obs))
        for i in (OMITTED_ATTACK_INDEX, STATUS_INPUTS_INDEX, *(
                READINESS_INDEX + side * len(READINESS_FIELDS) + READINESS_FIELDS.index(field)
                for field in ("entry_time_left", "teleport_time_left") for side in (0, 1))):
            delayed = obs.copy()
            delayed[i] = 1 / const.FPS
            self.assertEqual(joint.Coordinated(me.name).decide(delayed),
                             BaselineController(me.name).decide(delayed))
        me.planet.position = [3000., 3300.]
        obs = observe(sim)
        self.assertEqual(joint.Coordinated(me.name).decide(obs), BaselineController(me.name).decide(obs))
        sim, me, _ = approach("Umgah", across=-20, behind=-150, delay=5)
        pilot = joint.Coordinated(me.name)
        command(pilot, sim)
        self.assertFalse(joint.hazards(pilot.context))

    def test_interception_and_shield_bypass(self):
        from src.Objects.Ships.registry import get_ability_class

        for name in ("Earthling", "Utwig", "Yehat"):
            sim, me, enemy, ledger = battle(name, opponent="Vux")
            me.planet.position = [6000., 6000.]
            limpet = get_ability_class("VuxA2")(enemy)
            limpet.position, limpet.velocity, limpet.rotation = [3000., 2770.], [0., 25.], 180.
            sim.world.add(limpet)
            sim._update_tracking_lists()
            pilot = joint.Coordinated(name)
            selected = command(pilot, sim)
            ctx = pilot.context
            trial = joint.Comparison(ctx, selected, joint.hazards(ctx))
            options = {a.mask: trial.evaluate(a, *args) for a, *args in trial.options()}
            if name == "Earthling":
                self.assertEqual(options[selected.mask].kind, "point")
            else:
                self.assertEqual(options[selected.mask].kind, "intercept")
                self.assertGreater(options[16].loss, 0)
            step(sim, selected.mask)
            self.assertEqual(actions(ledger, me), ["A2" if name == "Earthling" else "A1"])

    def test_parallel_guns_resolve_the_gap_and_verify_actual_interception(self):
        from src.Objects.Ships.registry import get_ability_class

        def run(pilot, player, offset):
            sim, me, enemy, ledger = battle(pilot.ship_name, player=player, opponent="Vux")
            me.planet.position = [6000., 6000.]
            limpet = get_ability_class("VuxA2")(enemy)
            limpet.position = [3000. + offset, 2770.]
            limpet.velocity, limpet.rotation = [0., 25.], 180.
            sim.world.add(limpet)
            sim._update_tracking_lists()
            masks = []
            for _ in range(10):
                masks.append(command(pilot, sim, player).mask)
                step(sim, masks[-1], player)
                if not limpet.currently_alive:
                    break
            self.assertFalse(limpet.currently_alive)
            self.assertIn("A1", actions(ledger, me))
            attached = any(e.event_type == events.EVENT_DEBUFF_APPLIED and e.target is me
                           for e in ledger.events)
            return masks, attached

        for name in ("Utwig", "Yehat"):
            for player in (1, 2):
                masks, attached = run(joint.Coordinated(name), player, 0)
                self.assertEqual(masks[0], 8)
                self.assertTrue(attached)
                for offset in (0, -16, 16, 24, 32):
                    with self.subTest(name=name, player=player, offset=offset):
                        pilot = limpet_coordination.Parallel(name)
                        masks, attached = run(pilot, player, offset)
                        self.assertFalse(attached)
                        if not offset and name == "Yehat":
                            self.assertFalse(masks[0] & 8)
                            self.assertTrue(masks[1] & 8)

    def test_held_weapons_and_conflicting_inputs(self):
        for name in ("Melnorme", "Chenjesu", "KohrAh", "Orz", "Utwig", "Yehat", "Umgah"):
            sim, me, _ = approach(name)
            if name in joint.HELD_WEAPON_SHIPS:
                step(sim, 8)
            elif name == "Yehat":
                me.current_energy = 3
            elif name == "Umgah":
                me.thrust_timer = 2
            pilot = joint.Coordinated(name)
            command(pilot, sim)
            ctx = pilot.context
            base = action_for_index(ctx.plan.action_index())
            options = joint.Comparison(ctx, base, joint.hazards(ctx)).options()
            for action, *_ in options:
                if name in joint.HELD_WEAPON_SHIPS:
                    self.assertEqual(action.a1, base.a1)
                elif name == "Umgah":
                    self.assertFalse(action.a2)
                else:
                    self.assertFalse(action.a1 and action.a2)
