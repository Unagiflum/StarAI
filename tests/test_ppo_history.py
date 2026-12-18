"""Incremental PPO storage, recovery and migration from existing pilots."""

import json
import unittest
from unittest import mock

import numpy as np

from src.training import torch_backend
from src.training.harm import HARM_VERSION
from src.training.model_persistence import load_model_save_pair
from src.training.ppo import history, pilot_files, trainer
from src.training.ppo.schedule import read_progress
from test_pilot_network import random_pilot
from test_ppo_league import TrainerTestCase


def evaluation(iteration, score=1.0):
    return {
        "iteration": iteration, "harm": HARM_VERSION, "outputs": [score, score + 1],
        "seeds": list(trainer.EVALUATION_SEEDS), "nets": [0.1, 0.2],
        "dealt_difference": score, "dealt_half_width": 0.1,
        "panel_key": trainer.evaluation_fingerprint("Yehat"),
    }


@unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
class HistoryTests(TrainerTestCase):
    def pilot(self):
        training = self.training()
        pilot = random_pilot(width=16)
        training.state.update(
            iteration=2, stage=trainer.STAGE_PPO, copy=trainer.pilot_arrays(pilot),
            history=[{"iteration": 1}, {"iteration": 2}],
            evaluations=[evaluation(0), evaluation(2)],
            panels=[{"iteration": 2, "harm": HARM_VERSION, "pool_newer": 0.25}],
            last_snapshot=2,
        )
        self.assertTrue(training.consider_playable(evaluation(2), pilot))
        return training, pilot

    def test_migrate_once_preserving_original_records_and_backup(self):
        tr, pilot = self.pilot()
        tr.state["opponent_scores"] = {"Vux:main:0002:1": 0.75, "Vux:baseline": 0.5}
        trainer._write_state(tr.state_path, tr.state)
        original = tr.state_path.read_bytes()
        migrated = self.training()
        migrated._save(pilot, note="first save")
        backup = tr.state_path.with_suffix(".v4.pth")
        self.assertEqual(backup.read_bytes(), original)
        raw = torch_backend.require_torch().load(tr.state_path, weights_only=False)
        self.assertEqual(raw["version"], pilot_files.STORAGE_VERSION)
        for key in (*history.SERIES, "copy"):
            self.assertNotIn(key, raw)
        self.assertEqual(raw["opponent_scores"], {"Vux:baseline": 0.5})
        resumed = self.training()
        self.assertEqual(resumed.state["retired_scores"][0]["scores"], {"Vux:main:0002:1": 0.75})
        for key in ("history", "evaluations", "panels"):
            self.assertEqual(list(resumed.state[key]), tr.state[key])
        np.testing.assert_array_equal(resumed.state["copy"]["mean"], pilot.mean)
        resumed.state["iteration"] = 3
        resumed.state["history"].append({"iteration": 3})
        resumed._save(pilot, note="second save")
        self.assertEqual(backup.read_bytes(), original)
        self.assertEqual(len(self.training().state["history"]), 3)
        pilot_files.delete_pilot(self.repository.user_dir, "Yehat")
        self.assertFalse(list(self.repository.user_dir.glob("*Yehat-01.*")))

    def test_interrupted_checkpoint_ignores_uncommitted_tail_and_retry_replaces_it(self):
        tr, pilot = self.pilot()
        tr._save(pilot, note="initial")
        tr.state["iteration"] = 4
        tr.state["evaluations"].append(evaluation(4, 99.0))
        with mock.patch.object(trainer, "_write_state", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                tr._save(pilot, note="uncommitted")
        resumed = self.training()
        self.assertEqual(resumed.iteration, 2)
        self.assertEqual(len(resumed.state["evaluations"]), 2)
        self.assertEqual(read_progress("Yehat", self.repository.user_dir).checked_iteration, 2)
        resumed.state["iteration"] = 4
        resumed.state["evaluations"].append(evaluation(4, 0.5))
        resumed._save(pilot, note="retry")
        self.assertEqual(self.training().state["evaluations"][-1], evaluation(4, 0.5))
        progress = read_progress("Yehat", self.repository.user_dir)
        self.assertEqual(progress.check_history[-1], (4, 0.5, 0.1))
        self.assertEqual(len(progress.check_history), 3)

    def test_first_migration_can_be_retried_after_database_commit(self):
        tr, pilot = self.pilot()
        trainer._write_state(tr.state_path, tr.state)
        original = tr.state_path.read_bytes()
        interrupted = self.training()
        with mock.patch.object(trainer, "replace_file", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                interrupted._save(pilot, note="migration")
        self.assertTrue(history.database_path(tr.model_path).exists())
        self.assertEqual(tr.state_path.read_bytes(), original)
        retry = self.training()
        self.assertEqual(retry.state["evaluations"], tr.state["evaluations"])
        retry._save(pilot, note="retry")
        self.assertEqual(list(self.training().state["evaluations"]), tr.state["evaluations"])
        self.assertEqual(tr.state_path.with_suffix(".v4.pth").read_bytes(), original)

    def test_charts_refresh_only_on_publication_and_schedule_skips_them(self):
        tr, pilot = self.pilot()
        tr._save(pilot, note="initial")
        directory = self.repository.user_dir
        with mock.patch.object(history, "chart", wraps=history.chart) as chart:
            read_progress("Yehat", directory, include_history=False)
            chart.assert_not_called()
            for _ in range(2):
                self.assertEqual(read_progress("Yehat", directory).iteration, 2)
            self.assertEqual(chart.call_count, 1)
            tr.state["iteration"] = 3
            tr._save(pilot, note="next")
            self.assertEqual(read_progress("Yehat", directory).iteration, 3)
            self.assertEqual(chart.call_count, 2)

    def test_repair_interrupted_publication_before_reading_schedule(self):
        tr, pilot = self.pilot()
        tr._save(pilot, note="initial")
        better = random_pilot(width=16, seed=20)
        tr.state["iteration"] = 4
        tr.state["evaluations"].append(evaluation(4, 2.0))
        self.assertTrue(tr.consider_playable(evaluation(4, 2.0), better))
        with mock.patch.object(trainer, "atomic_write_json", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                tr._save(better, note="promoted")
        self.assertIsNone(load_model_save_pair(tr.model_path, tr.metadata_path))
        trainer.check_resume(["Yehat"], self.repository, self.pool, tr.runtime)
        self.assertIsNotNone(load_model_save_pair(tr.model_path, tr.metadata_path))
        self.assertEqual(read_progress("Yehat", self.repository.user_dir).playable_iteration, 4)
        self.assertEqual(self.training().iteration, 4)

    def test_missing_database_stops_resume_without_creating_an_empty_history(self):
        tr, pilot = self.pilot()
        tr._save(pilot, note="initial")
        path = history.database_path(tr.model_path)
        path.rename(path.with_suffix(".other"))
        with self.assertRaisesRegex(RuntimeError, "training history"):
            trainer.check_resume(["Yehat"], self.repository, self.pool, tr.runtime)
        self.assertFalse(path.exists())

    def test_history_growth_does_not_rewrite_weights_or_expand_checkpoint(self):
        tr, pilot = self.pilot()
        tr._save(pilot, note="initial")
        size = tr.state_path.stat().st_size
        tr.state["iteration"] = 1000
        for i in range(3, 1001):
            tr.state["history"].append({"iteration": i})
            tr.state["evaluations"].append(evaluation(i))
        with (mock.patch("src.training.checkpoint.save_training_checkpoint") as weights,
              mock.patch.object(trainer.PilotWeights, "save") as frozen):
            tr._save(pilot, note="later")
            weights.assert_not_called()
            frozen.assert_not_called()
        self.assertLess(tr.state_path.stat().st_size, size + 4096)
        self.assertIsNotNone(load_model_save_pair(tr.model_path, tr.metadata_path))
        self.assertEqual(read_progress("Yehat", self.repository.user_dir).iteration, 1000)
        self.assertEqual(len(self.training().state["evaluations"]), 1000)
        metadata = json.loads(tr.metadata_path.read_bytes())
        self.assertLessEqual(len(metadata["training"]["history"]["checks"]), 1)

    def test_ordinary_turn_does_not_save_twice_or_stage_a_panel(self):
        tr, pilot = self.pilot()
        tr.state["iteration"] = 4
        tr._save(pilot, note="last iteration")
        with (mock.patch.object(tr, "_save") as save,
              mock.patch.object(tr, "_pilot_file") as stage):
            self.assertIsNone(tr.end_turn(None))
            save.assert_not_called()
            stage.assert_not_called()
