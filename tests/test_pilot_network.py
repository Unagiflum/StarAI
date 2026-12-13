"""PPO pilots as game models (spec D2, D6)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.training import torch_backend
from src.training.contracts import (
    ACTION_OUTPUT_SIZE,
    OBSERVATION_INPUT_SIZE,
    OBSERVATION_INPUT_SIZES,
)
from src.training.model_loader import load_inference_model
from src.persistence import atomic_write_json
from src.training.model_registry import (
    PilotRepository,
    metadata_from_state,
    model_paths,
)
from src.training.pilot_network import (
    INPUT_CLIP,
    PilotWeights,
    is_pilot_architecture,
    normalize_pilot_architecture,
    pilot_architecture_metadata,
)
from src.training.checkpoint import save_training_checkpoint

# A pilot saved before the last few inputs were appended.
FEWER_INPUTS = OBSERVATION_INPUT_SIZES[12]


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
    def test_fleet_key_changes_when_visible_history_can_affect_play(self):
        old = random_pilot(input_size=OBSERVATION_INPUT_SIZES[14])
        wider = old.with_input_size(OBSERVATION_INPUT_SIZE)
        self.assertEqual(old.matchup_key("Orz"), wider.matchup_key("Orz"))
        wider.layers[0][0][0, -1] = 0.1
        self.assertNotEqual(old.matchup_key("Orz"), wider.matchup_key("Orz"))

    def test_matchup_identity_depends_on_ship_weights_and_normalization(self):
        pilot = random_pilot(input_size=FEWER_INPUTS)
        key = pilot.matchup_key("Orz")
        self.assertEqual(key, pilot.with_input_size(OBSERVATION_INPUT_SIZE).matchup_key("Orz"))
        self.assertNotEqual(key, pilot.matchup_key("Pkunk"))
        pilot.mean[0] += 1.0
        self.assertNotEqual(key, pilot.matchup_key("Orz"))
        changed = pilot.matchup_key("Orz")
        pilot.layers[0][0][0, 0] += 1.0
        self.assertNotEqual(changed, pilot.matchup_key("Orz"))

    def test_inputs_are_rescaled_and_clipped(self):
        pilot = random_pilot()
        observation = pilot.mean + pilot.scale * 50.0

        standardized = pilot.standardize(observation)

        self.assertTrue(np.all(standardized == INPUT_CLIP))

    def test_greedy_choice_is_the_likeliest_action_and_sampling_varies(self):
        pilot = random_pilot()
        # Keep sampling meaningful regardless of input width and the random
        # hidden activations. Give one action twice each other's probability.
        weight, bias = pilot.layers[-1]
        weight.fill(0)
        bias.fill(0)
        bias[3] = np.log(2)
        observation = np.random.default_rng(1).normal(0, 1, OBSERVATION_INPUT_SIZE)

        self.assertEqual(pilot.choose_action(observation), 3)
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
        pilot = random_pilot(input_size=FEWER_INPUTS)
        observation = np.random.default_rng(4).normal(0, 1, FEWER_INPUTS)

        wider = pilot.with_input_size(OBSERVATION_INPUT_SIZE)

        self.assertEqual(wider.input_size, OBSERVATION_INPUT_SIZE)
        added = OBSERVATION_INPUT_SIZE - FEWER_INPUTS
        for value in (0.0, 0.5, 1.0):
            np.testing.assert_allclose(
                wider.logits(np.append(observation, [value] * added)),
                pilot.logits(observation),
                # Float32 sums over more columns round differently.
                rtol=1e-5,
                atol=1e-5,
            )
        with self.assertRaises(ValueError):
            wider.with_input_size(FEWER_INPUTS)

    def test_architecture_metadata_survives_normalization(self):
        pilot = random_pilot(width=16, count=2)
        architecture = pilot.architecture()

        self.assertTrue(is_pilot_architecture(architecture))
        self.assertEqual(normalize_pilot_architecture(architecture), architecture)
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

    def test_the_game_loads_the_players_pilot(self):
        torch = torch_backend.get_torch()
        pilot = random_pilot()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository = PilotRepository(root / "release", root / "user")
            pth_path, metadata_path = model_paths(repository.user_dir, "Yehat")
            save_training_checkpoint(pth_path, pilot.to_network())
            atomic_write_json(
                metadata_path,
                metadata_from_state(ship="Yehat", description="PPO", architecture=pilot.architecture(), training={}),
            )
            loaded = load_inference_model(repository.user_pilot("Yehat"), device_choice="cpu")

        observation = np.random.default_rng(6).normal(0, 1, OBSERVATION_INPUT_SIZE)
        with torch.no_grad():
            logits = loaded.model(torch.tensor(observation[None], dtype=torch.float32))[0].numpy()
        np.testing.assert_allclose(logits, pilot.logits(observation), rtol=1e-4, atol=1e-5)

    def test_a_pilot_saved_with_a_legacy_schema_reads_the_first_inputs(self):
        for schema, size in ((11, 627), (12, 633), (13, 655), (14, 680)):
            with self.subTest(schema=schema):
                self._check_legacy_pilot(schema, size)

    def _check_legacy_pilot(self, legacy, size):
        torch = torch_backend.get_torch()
        pilot = random_pilot(input_size=size)
        network = pilot.to_network()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository = PilotRepository(root / "release", root / "user")
            metadata = metadata_from_state(
                ship="Spathi",
                description="old",
                architecture=pilot.architecture(),
                training={},
            )
            metadata["observation_schema_version"] = legacy
            metadata["observation_input_size"] = size
            pth_path, metadata_path = model_paths(repository.default_dir, "Spathi")
            save_training_checkpoint(pth_path, network)
            atomic_write_json(metadata_path, metadata)
            loaded = load_inference_model(repository.default_pilot("Spathi"), device_choice="cpu")
            self.assertEqual(loaded.matchup_key, pilot.matchup_key("Spathi"))

        from src.Battle.battle_ai import TrainedModelController
        from src.training.observation import QUIET_CLOCK_ATTRIBUTE
        from tests.test_baseline_strategy import _simulation

        controller = TrainedModelController(1, loaded.model)
        sim = _simulation("Spathi", "Earthling")
        controller.actions_for_frame(sim)
        sim.step(actions={1: {}})
        controller.actions_for_frame(sim)
        self.assertEqual(getattr(sim.player1, QUIET_CLOCK_ATTRIBUTE), 1)
        observation = torch.randn(1, OBSERVATION_INPUT_SIZE)
        with torch.no_grad():
            np.testing.assert_allclose(
                loaded.model(observation).numpy(),
                network(observation[:, :size]).numpy(),
                rtol=1e-6,
            )


if __name__ == "__main__":
    unittest.main()
