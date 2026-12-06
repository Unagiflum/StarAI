"""Model files the game plays (src/training/checkpoint.py)."""

import tempfile
import unittest
from pathlib import Path

from src.training import torch_backend
from src.training.checkpoint import (
    TrainingCheckpointError,
    best_action_index,
    load_training_checkpoint,
    save_training_checkpoint,
    training_checkpoint_extra_state,
)
from src.training.contracts import ACTION_OUTPUT_SIZE, OBSERVATION_INPUT_SIZE


@unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
class CheckpointTests(unittest.TestCase):
    def setUp(self):
        from src.training.pilot_network import build_pilot_network, pilot_architecture_metadata

        self.torch = torch_backend.require_torch()
        self.torch.manual_seed(1234)
        self.network = lambda width=8: build_pilot_network(
            pilot_architecture_metadata(hidden_layer_width=width, hidden_layer_count=1)
        )
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "Earthling-01.pth"

    def test_a_pilot_plays_its_most_likely_action(self):
        model = self.network()
        with self.torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.layers[-1].bias.copy_(self.torch.arange(ACTION_OUTPUT_SIZE, dtype=self.torch.float32))

        self.assertEqual(best_action_index(model, [0.0] * OBSERVATION_INPUT_SIZE), ACTION_OUTPUT_SIZE - 1)

    def test_a_checkpoint_round_trips_weights_and_progress(self):
        model = self.network()
        observation = self.torch.full((1, OBSERVATION_INPUT_SIZE), 0.25)
        save_training_checkpoint(self.path, model, extra_state={"completed_batches": 2})

        restored = self.network()
        loaded = load_training_checkpoint(self.path, restored)

        with self.torch.no_grad():
            self.assertTrue(self.torch.allclose(model(observation), restored(observation)))
        self.assertEqual(loaded.extra_state, {"completed_batches": 2})
        self.assertEqual(training_checkpoint_extra_state(self.path), {"completed_batches": 2})
        self.assertEqual(list(self.path.parent.glob(".*.tmp")), [])

    def test_unreadable_or_foreign_files_are_refused(self):
        self.path.write_bytes(b"not a checkpoint")
        with self.assertRaises(TrainingCheckpointError):
            load_training_checkpoint(self.path, self.network())

        self.torch.save({"format_version": 1, "model_state_dict": {}}, self.path)
        with self.assertRaises(TrainingCheckpointError):
            training_checkpoint_extra_state(self.path)

        save_training_checkpoint(self.path, self.network())
        with self.assertRaises(TrainingCheckpointError):
            load_training_checkpoint(self.path, self.network(width=16))


if __name__ == "__main__":
    unittest.main()
