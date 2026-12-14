"""Stage 15 deployment pairing, cache isolation and decision fixtures."""

from dataclasses import replace
import sqlite3
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.training.baseline import arena, deployment
from work.ppo import defense_trials, fleet_defense


class PanelTests(unittest.TestCase):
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
        with sqlite3.connect(":memory:") as db, patch.object(fleet_defense, "ProcessPoolExecutor") as pool:
            jobs = {key: match}
            worker = pool.return_value.__enter__.return_value
            worker.map.return_value = [(result, {"A1": 1})]
            first = fleet_defense.run_jobs(db, jobs, 1, 5)
            worker.map.return_value = []
            self.assertEqual(first, fleet_defense.run_jobs(db, jobs, 1, 5))
            self.assertFalse(list(worker.map.call_args.args[1]))
