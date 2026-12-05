"""PPO pilots as game models (spec D2, D6)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.training import torch_backend
from src.training.contracts import (
    ACTION_OUTPUT_SIZE,
    LEGACY_OBSERVATION_INPUT_SIZE,
    OBSERVATION_INPUT_SIZE,
)
from src.training.model_loader import load_inference_model
from src.training.model_registry import (
    TrainingModelRepository,
    metadata_from_state,
    model_architecture_metadata,
    normalize_architecture_metadata,
)
from src.training.pilot_network import (
    INPUT_CLIP,
    PilotWeights,
    is_pilot_architecture,
    pilot_architecture_metadata,
)
from src.training.checkpoint import save_training_checkpoint
from src.training.value_network import ValueNetworkConfig, build_value_network


def random_pilot(seed=0, input_size=OBSERVATION_INPUT_SIZE, width=16, count=2):
    rng = np.random.default_rng(seed)
    sizes = [input_size] + [width] * count + [ACTION_OUTPUT_SIZE]
    layers = tuple(
        (
            rng.normal(0, 0.3, (sizes[i + 1], sizes[i])).astype(np.float32),
            rng.normal(0, 0.1, sizes[i + 1]).astype(np.float32),
        )
        for i in range(len(sizes) - 1)
    )
    return PilotWeights(
        mean=rng.normal(0, 1, input_size).astype(np.float32),
        scale=rng.uniform(0.5, 2.0, input_size).astype(np.float32),
        layers=layers,
    )


class PilotWeightsTests(unittest.TestCase):
    def test_inputs_are_rescaled_and_clipped(self):
        pilot = random_pilot()
        observation = pilot.mean + pilot.scale * 50.0

        standardized = pilot.standardize(observation)

        self.assertTrue(np.all(standardized == INPUT_CLIP))

    def test_greedy_choice_is_the_likeliest_action_and_sampling_varies(self):
        pilot = random_pilot()
        observation = np.random.default_rng(1).normal(0, 1, OBSERVATION_INPUT_SIZE)

        self.assertEqual(pilot.choose_action(observation), int(pilot.logits(observation).argmax()))
        rng = np.random.default_rng(2)
        drawn = {pilot.choose_action(observation, rng) for _ in range(200)}
        self.assertGreater(len(drawn), 1)

    def test_a_saved_pilot_loads_unchanged(self):
        pilot = random_pilot()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pilot.npz"
            pilot.save(path)
            loaded = PilotWeights.load(path)

        observation = np.random.default_rng(3).normal(0, 1, OBSERVATION_INPUT_SIZE)
        np.testing.assert_array_equal(loaded.logits(observation), pilot.logits(observation))

    def test_a_pilot_gains_an_input_without_changing_its_play(self):
        pilot = random_pilot(input_size=LEGACY_OBSERVATION_INPUT_SIZE)
        observation = np.random.default_rng(4).normal(0, 1, LEGACY_OBSERVATION_INPUT_SIZE)

        wider = pilot.with_input_size(OBSERVATION_INPUT_SIZE)

        self.assertEqual(wider.input_size, OBSERVATION_INPUT_SIZE)
        added = OBSERVATION_INPUT_SIZE - LEGACY_OBSERVATION_INPUT_SIZE
        for value in (0.0, 0.5, 1.0):
            np.testing.assert_allclose(
                wider.logits(np.append(observation, [value] * added)),
                pilot.logits(observation),
                rtol=1e-6,
            )
        with self.assertRaises(ValueError):
            wider.with_input_size(LEGACY_OBSERVATION_INPUT_SIZE)

    def test_architecture_metadata_survives_normalization(self):
        pilot = random_pilot(width=16, count=2)
        architecture = pilot.architecture()

        self.assertTrue(is_pilot_architecture(architecture))
        self.assertEqual(normalize_architecture_metadata(architecture), architecture)
        self.assertEqual(architecture["hidden_layer_width"], 16)
        self.assertEqual(architecture["input_size"], OBSERVATION_INPUT_SIZE)


@unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
class PilotNetworkTests(unittest.TestCase):
    def test_the_torch_network_matches_the_numpy_pilot(self):
        torch = torch_backend.get_torch()
        pilot = random_pilot()
        network = pilot.to_network()
        observations = np.random.default_rng(5).normal(0, 3, (4, OBSERVATION_INPUT_SIZE))

        with torch.no_grad():
            torch_logits = network(torch.tensor(observations, dtype=torch.float32)).numpy()

        np.testing.assert_allclose(torch_logits, pilot.logits(observations), rtol=1e-4, atol=1e-5)
        round_trip = PilotWeights.from_network(network)
        np.testing.assert_array_equal(round_trip.mean, pilot.mean)
        np.testing.assert_array_equal(round_trip.layers[-1][0], pilot.layers[-1][0])

    def test_the_game_loads_a_pilot_from_its_slot(self):
        torch = torch_backend.get_torch()
        pilot = random_pilot()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository = TrainingModelRepository(root / "bundled", root / "user")
            slot = repository.create_or_update_user_model(
                metadata_from_state(
                    ship="Yehat",
                    slot=1,
                    description="PPO",
                    architecture=pilot.architecture(),
                    training={},
                )
            )
            save_training_checkpoint(slot.pth_path, pilot.to_network())
            loaded = load_inference_model(repository.slot_for("Yehat", 1), device_choice="cpu")

        observation = np.random.default_rng(6).normal(0, 1, OBSERVATION_INPUT_SIZE)
        with torch.no_grad():
            logits = loaded.model(torch.tensor(observation[None], dtype=torch.float32))[0].numpy()
        np.testing.assert_allclose(logits, pilot.logits(observation), rtol=1e-4, atol=1e-5)

    def test_a_network_saved_before_the_delay_input_reads_the_first_inputs(self):
        torch = torch_backend.get_torch()
        architecture = model_architecture_metadata(
            8, 1, input_size=LEGACY_OBSERVATION_INPUT_SIZE
        )
        network = build_value_network(
            ValueNetworkConfig(8, 1, input_size=LEGACY_OBSERVATION_INPUT_SIZE, head=architecture["head"])
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository = TrainingModelRepository(root / "bundled", root / "user")
            metadata = metadata_from_state(
                ship="Spathi",
                slot=1,
                description="old",
                architecture=architecture,
                training={},
            )
            metadata["observation_schema_version"] = 7
            metadata["observation_input_size"] = LEGACY_OBSERVATION_INPUT_SIZE
            slot = repository.create_or_update_user_model(metadata)
            save_training_checkpoint(slot.pth_path, network)
            loaded = load_inference_model(repository.slot_for("Spathi", 1), device_choice="cpu")

        observation = torch.randn(1, OBSERVATION_INPUT_SIZE)
        with torch.no_grad():
            np.testing.assert_allclose(
                loaded.model(observation).numpy(),
                network(observation[:, :LEGACY_OBSERVATION_INPUT_SIZE]).numpy(),
                rtol=1e-6,
            )


if __name__ == "__main__":
    unittest.main()
