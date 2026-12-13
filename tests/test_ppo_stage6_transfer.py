"""Source checks for the paired frozen-opponent experiment."""

from collections import Counter
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.persistence import atomic_write_json, read_json
from src.training.ppo import rollout, trainer
from test_pilot_network import random_pilot
from work.ppo import challenge, stage6, stage6_continue, stage6_transfer as transfer


class TransferTests(unittest.TestCase):
    def test_mixed_draw_is_reproducible_and_cannot_share_warmup_flights(self):
        ships = stage6.SHIP_TYPE_CATALOG_ORDER
        matches = rollout.training_matches("Yehat", ships, [320000, 320001, 320002])
        keys = {ship: [f"{ship}-{i}" for i in range(3)] for ship in ships}

        def draw(name):
            return tuple(transfer.opponents_for(name, matches, keys=keys, directory=Path("pool")))

        opponents = {name: draw(name) for name in transfer.BRANCHES}
        self.assertEqual(opponents["mixed"], draw("mixed"))
        self.assertEqual(opponents["control"], (rollout.BASELINE,) * 300)
        learned = Counter()
        for match, opp in zip(matches, opponents["mixed"], strict=True):
            if opp.pilot_path:
                self.assertFalse(opp.greedy)
                self.assertIn(Path(opp.pilot_path).stem, keys[match.opponent])
                learned[Path(opp.pilot_path).stem] += 1
        self.assertEqual(learned, {key: 2 for snapshots in keys.values() for key in snapshots})
        groups = stage6.batches("Yehat", dict.fromkeys(opponents, random_pilot()),
                                dict.fromkeys(opponents, stage6.DEFAULT_PACE), opponents)
        self.assertEqual(groups, [["control"], ["mixed"]])

    @patch.object(stage6, "SHIP_TYPE_CATALOG_ORDER", ("Umgah",))
    def test_resume_rejects_overlap_with_either_learned_roster(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshots = [random_pilot(i) for i in range(3)]
            keys = {"Umgah": [p.matchup_key("Umgah") for p in snapshots]}
            atomic_write_json(root / "pool" / "keys.json", keys)
            for pilot, key in zip(snapshots, keys["Umgah"]):
                pilot.save(root / "pool" / (key + ".npz"))
            held = {name: {"Umgah": name} for name in stage6_continue.ROSTERS}
            self.assertEqual(transfer.freeze_pool(root, held), keys)
            for name in ("user", "default"):
                with self.assertRaises(ValueError):
                    transfer.freeze_pool(root, {**held, name: {"Umgah": keys["Umgah"][1]}})

    @patch.object(trainer, "game_fingerprint", return_value="game")
    def test_training_prefix_and_fresh_panels(self, _fingerprint):
        with tempfile.TemporaryDirectory() as tmp, patch.object(transfer, "ROOT", Path(tmp)), \
                patch.object(transfer, "copy_path", return_value=Path(tmp) / "initial"):
            transfer.copy_path("Umgah").write_bytes(b"initial")
            first = transfer.manifest("Umgah", 60, {}, {})
            source = transfer.directory_for("Umgah", 60)
            source.mkdir()
            (source / "training.pth").write_bytes(b"trained")
            last = transfer.manifest("Umgah", 100, {}, {})
        self.assertEqual(first["training_seeds"], last["training_seeds"][:60])
        self.assertEqual(len(last["training_seeds"]), 100)
        self.assertEqual(first["trials"]["control"], last["trials"]["mixed"])
        blocks = [trainer.FINAL_SEEDS, trainer.EVALUATION_SEEDS, *last["training_seeds"],
                  first["held_out"], first["rotating"], last["held_out"], last["rotating"],
                  *(stage6.training_seeds(i) for i in range(100))]
        self.assertEqual(len(set().union(*blocks)), sum(map(len, blocks)))

    @patch.object(stage6, "SHIP_TYPE_CATALOG_ORDER", ("Umgah",))
    @patch.object(stage6, "log")
    @patch.object(trainer, "game_fingerprint", return_value="game")
    def test_final_check_flies_both_parents_and_reports_user_roster_separately(self, *_):
        def fly(function, jobs):
            if function is rollout.evaluate:
                for job in jobs:
                    m = job.match
                    cell = stage6.arena.CELL_CODES[m.ship_condition, m.opponent_condition]
                    yield rollout.Evaluation(m.opponent, m.seed, cell, 0., 0., 1, 0)
                return
            self.assertIs(function, stage6_continue.fly_start)
            for match, _, candidates, roster in jobs:
                self.assertEqual(set(candidates), {"coded", "installed", "control", "mixed",
                                                   "control60", "mixed60"})
                def result(name):
                    gain = float(name == "mixed" and roster["Umgah"] == "user")
                    row = stage6.deployment.DeploymentResult(
                        "Umgah", "Umgah", "default", match.seed, "SS", 0, 0, gain, 0, 1, 1, 0, 1,
                        False, frame_limit=challenge.FRAMES,
                    )
                    return challenge.Flight(row, ("Umgah",))
                yield {name: result(name) for name in candidates}

        with tempfile.TemporaryDirectory() as tmp, patch.object(transfer, "ROOT", Path(tmp)):
            root = Path(tmp)
            (root / "rosters").mkdir()
            random_pilot().save(root / "rosters" / "user.npz")
            rosters = {r: {"Umgah": r} for r in stage6_continue.ROSTERS}
            source = transfer.directory_for("Umgah", 60)
            source.mkdir()
            (source / "training.pth").write_bytes(b"trained")
            old = {"control60": random_pilot(1), "mixed60": random_pilot(2)}
            new = {"control": random_pilot(3), "mixed": random_pilot(4), "copy": random_pilot(5)}
            with patch.object(transfer, "QUEUE", [("Umgah", 100)]), \
                    patch.object(transfer, "initial_state"), \
                    patch.object(transfer, "copy_path", return_value=source / "training.pth"), \
                    patch.object(stage6_continue, "load_parent", return_value=({}, None, old)), \
                    patch.object(stage6, "train", return_value=new):
                transfer.run_queue(SimpleNamespace(map=fly), "cpu", rosters, {})
            job, = read_json(root / "queue.json")
            self.assertEqual(job["status"], "complete")
            self.assertEqual(job["mixed_vs_control"]["user"]["mean"], 1.)
            self.assertAlmostEqual(job["mixed_vs_control"]["rotating"]["mean"], 1 / 3)
