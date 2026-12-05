import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from src.training.contracts import (
    VALUE_HEAD_DUELING,
    VALUE_HEAD_STANDARD,
    ACTION_INDEX_TABLE,
    ACTION_OUTPUT_SIZE,
    ACTION_SCHEMA_METADATA,
    OBSERVATION_INPUT_SIZE,
    SHIP_TYPE_CATALOG_ORDER,
)
from src.training.model_registry import (
    MODEL_METADATA_VERSION,
    SLOT_BUNDLED,
    SLOT_EMPTY,
    SLOT_USER,
    TrainingModelRepository,
    metadata_from_state,
    model_architecture_metadata,
    model_paths,
    normalize_architecture_metadata,
    previous_model_paths,
    replay_checkpoint_path,
    trained_model_counts_for_ships,
)
from src.training import torch_backend
from src.training.checkpoint import save_training_checkpoint
from src.training.value_network import (
    ValueNetworkConfig,
    build_value_network,
    is_dueling_value_network,
    predict_action_values,
)


class TrainingContractTests(unittest.TestCase):
    def test_action_table_has_exactly_24_unique_valid_actions(self):
        masks = [action.mask for action in ACTION_INDEX_TABLE]

        self.assertEqual(len(ACTION_INDEX_TABLE), ACTION_OUTPUT_SIZE)
        self.assertEqual(len(set(masks)), ACTION_OUTPUT_SIZE)
        self.assertEqual(masks, [entry["mask"] for entry in ACTION_SCHEMA_METADATA])
        for action in ACTION_INDEX_TABLE:
            with self.subTest(mask=action.mask):
                self.assertFalse(action.turn_left and action.turn_right)

    def test_action_table_uses_stable_bitmask_order(self):
        self.assertEqual(ACTION_INDEX_TABLE[0].held_controls, ())
        self.assertEqual(ACTION_INDEX_TABLE[1].held_controls, ("thrust",))
        self.assertEqual(ACTION_INDEX_TABLE[2].held_controls, ("turn_left",))
        self.assertEqual(ACTION_INDEX_TABLE[6].held_controls, ("a1",))
        self.assertEqual(
            ACTION_INDEX_TABLE[-1].held_controls,
            ("thrust", "turn_right", "a1", "a2"),
        )

    def test_ship_catalog_order_is_versioned_and_has_25_entries(self):
        self.assertEqual(len(SHIP_TYPE_CATALOG_ORDER), 25)
        self.assertEqual(SHIP_TYPE_CATALOG_ORDER[0], "Androsynth")


class ValueNetworkTests(unittest.TestCase):
    def setUp(self):
        if torch_backend.get_torch() is None:
            self.skipTest("PyTorch is not installed")

    def test_model_accepts_533_inputs_and_returns_24_raw_outputs(self):
        torch = torch_backend.require_torch()
        config = ValueNetworkConfig(
            hidden_layer_width=16,
            hidden_layer_count=2,
            head=VALUE_HEAD_STANDARD,
        )
        model = build_value_network(config)
        with torch.no_grad():
            final_layer = model[-1]
            final_layer.weight.zero_()
            final_layer.bias.fill_(-0.5)

        output = predict_action_values(model, torch.zeros((3, OBSERVATION_INPUT_SIZE)))

        self.assertEqual(tuple(output.shape), (3, ACTION_OUTPUT_SIZE))
        self.assertTrue(torch.all(output < 0))
        self.assertFalse(torch.allclose(output.sum(dim=1), torch.ones(3)))


    def test_model_construction_fails_clearly_without_torch(self):
        with mock.patch("src.training.torch_backend._torch", None):
            with self.assertRaises(torch_backend.TorchUnavailableError):
                build_value_network(ValueNetworkConfig(8, 1, head=VALUE_HEAD_STANDARD))


class TrainingModelRepositoryTests(unittest.TestCase):

    def test_empty_slot_is_available_without_bundled_or_user_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository = TrainingModelRepository(root / "bundled", root / "user")

            slot = repository.slot_for("Arilou", 1)

        self.assertEqual(slot.source, SLOT_EMPTY)
        self.assertFalse(slot.exists)

    def test_bundled_model_is_read_only_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundled_pth, bundled_json = model_paths(root / "bundled", "Arilou", 1)
            bundled_pth.parent.mkdir()
            bundled_pth.touch()
            bundled_json.write_text('{"description": "Optimized"}', encoding="utf-8")
            repository = TrainingModelRepository(root / "bundled", root / "user")

            slot = repository.slot_for("Arilou", 1)

        self.assertEqual(slot.source, SLOT_BUNDLED)
        self.assertEqual(slot.description, "Default")
        self.assertTrue(slot.is_bundled)
        self.assertEqual(slot.metadata, {"description": "Optimized"})

    def test_user_model_description_comes_from_sidecar_json(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository = TrainingModelRepository(root / "bundled", root / "user")
            metadata = metadata_from_state(
                ship="Mycon",
                slot=2,
                description="Aggressive",
                architecture=model_architecture_metadata(128, 2),
                training={"regimen": {"rounds_per_batch": 10}},
            )

            repository.create_or_update_user_model(metadata)
            slot = repository.slot_for("Mycon", 2)
            pth_path, metadata_path = model_paths(root / "user", "Mycon", 2)

            self.assertEqual(slot.source, SLOT_USER)
            self.assertEqual(slot.description, "Aggressive")
            self.assertEqual(pth_path.read_bytes(), b"")
            self.assertEqual(
                json.loads(metadata_path.read_text(encoding="utf-8")),
                metadata,
            )

    def test_new_user_model_requires_description(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository = TrainingModelRepository(root / "bundled", root / "user")
            metadata = metadata_from_state(
                ship="Mycon",
                slot=2,
                description="  ",
                architecture=model_architecture_metadata(128, 2),
                training={"regimen": {"rounds_per_batch": 10}},
            )

            with self.assertRaisesRegex(ValueError, "require a description"):
                repository.create_or_update_user_model(metadata)

    def test_delete_user_model_removes_replay_sidecar(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository = TrainingModelRepository(root / "bundled", root / "user")
            metadata = metadata_from_state(
                ship="Mycon",
                slot=2,
                description="Aggressive",
                architecture=model_architecture_metadata(128, 2),
                training={"regimen": {"rounds_per_batch": 10}},
            )
            repository.create_or_update_user_model(metadata)
            pth_path, metadata_path = model_paths(root / "user", "Mycon", 2)
            pth_path.write_bytes(b"checkpoint")
            replay_path = replay_checkpoint_path(pth_path)
            replay_path.write_bytes(b"replay")
            csv_path = pth_path.with_suffix(".csv")
            csv_path.write_text("Batch\n450\n", encoding="utf-8")
            previous_pth, previous_metadata = previous_model_paths(
                repository.user_dir,
                "Mycon",
                2,
            )
            previous_pth.write_bytes(b"previous checkpoint")
            previous_metadata.write_text("{}", encoding="utf-8")

            repository.delete_user_model("Mycon", 2)

        self.assertFalse(pth_path.exists())
        self.assertFalse(metadata_path.exists())
        self.assertFalse(replay_path.exists())
        self.assertFalse(csv_path.exists())
        self.assertFalse(previous_pth.exists())
        self.assertFalse(previous_metadata.exists())

    def test_pth_without_json_is_existing_model_with_empty_description(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pth_path, _ = model_paths(root / "user", "Earthling", 3)
            pth_path.parent.mkdir()
            pth_path.touch()
            repository = TrainingModelRepository(root / "bundled", root / "user")

            slot = repository.slot_for("Earthling", 3)

        self.assertEqual(slot.source, SLOT_USER)
        self.assertEqual(slot.description, "")

    def test_trained_model_counts_include_only_non_empty_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundled_pth, _ = model_paths(root / "bundled", "Earthling", 2)
            bundled_pth.parent.mkdir()
            bundled_pth.write_bytes(b"default checkpoint")
            user_pth, _ = model_paths(root / "user", "Earthling", 1)
            user_pth.parent.mkdir()
            user_pth.write_bytes(b"user checkpoint")
            empty_pth, _ = model_paths(root / "user", "Earthling", 3)
            empty_pth.touch()
            repository = TrainingModelRepository(root / "bundled", root / "user")

            counts = trained_model_counts_for_ships(
                repository,
                ("Earthling", "Mycon"),
            )

        self.assertEqual(counts["Earthling"], 2)
        self.assertEqual(counts["Mycon"], 0)

    def test_metadata_round_trips_training_schema_and_architecture_contracts(self):
        metadata = metadata_from_state(
            ship="Earthling",
            slot=1,
            description="Baseline",
            architecture={"hidden_layer_size": 64, "hidden_layer_count": 4},
            training={"regimen": {"learning_rate": 0.001}},
            game_settings={
                "ship_directions": 32,
                "asteroid_count": 7,
                "repeat_key_delay": 2,
                "fps": 24,
            },
            progress={"completed_batches": 12},
        )

        self.assertEqual(metadata["schema_version"], MODEL_METADATA_VERSION)
        self.assertEqual(metadata["observation_input_size"], OBSERVATION_INPUT_SIZE)
        self.assertEqual(metadata["action_ordering"], [dict(action) for action in ACTION_SCHEMA_METADATA])
        self.assertEqual(metadata["architecture"]["hidden_layer_width"], 64)
        self.assertEqual(metadata["architecture"]["hidden_layer_count"], 4)
        self.assertEqual(metadata["architecture"]["output_count"], ACTION_OUTPUT_SIZE)
        self.assertEqual(metadata["game_settings"]["ship_directions"], 32)
        self.assertEqual(metadata["progress"]["completed_batches"], 12)



class OldValueNetworkTests(unittest.TestCase):
    """Monte Carlo value networks no longer train, but their models still
    play."""

    def test_an_architecture_without_a_head_is_a_standard_model(self):
        normalized = normalize_architecture_metadata(
            {"hidden_layer_width": 8, "hidden_layer_count": 1, "loss": "huber"}
        )

        self.assertEqual(normalized["head"], VALUE_HEAD_STANDARD)
        self.assertEqual(normalized["loss"], "mse")
        self.assertEqual(model_architecture_metadata(8, 1)["head"], VALUE_HEAD_DUELING)

    @unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
    def test_dueling_and_standard_models_load_and_play(self):
        from src.training.model_loader import load_inference_model

        torch = torch_backend.require_torch()
        dueling = build_value_network(ValueNetworkConfig(16, 2))
        self.assertTrue(is_dueling_value_network(dueling))
        self.assertEqual(tuple(dueling(torch.zeros((3, OBSERVATION_INPUT_SIZE))).shape), (3, ACTION_OUTPUT_SIZE))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository = TrainingModelRepository(root / "bundled", root / "user")
            slot = repository.create_or_update_user_model(
                metadata_from_state(
                    ship="Earthling",
                    slot=1,
                    description="Legacy",
                    architecture={"hidden_layer_width": 8, "hidden_layer_count": 1},
                    training={},
                )
            )
            save_training_checkpoint(
                slot.pth_path, build_value_network(ValueNetworkConfig(8, 1, head=VALUE_HEAD_STANDARD))
            )
            loaded = load_inference_model(slot, device_choice="cpu")

        self.assertFalse(is_dueling_value_network(loaded.model))
        self.assertEqual(
            tuple(predict_action_values(loaded.model, [[0.0] * OBSERVATION_INPUT_SIZE]).shape),
            (1, ACTION_OUTPUT_SIZE),
        )


if __name__ == "__main__":
    unittest.main()
