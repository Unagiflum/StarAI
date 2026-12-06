import json
import tempfile
import unittest
from pathlib import Path

from src.persistence import atomic_write_json
from src.training.contracts import (
    ACTION_INDEX_TABLE,
    ACTION_OUTPUT_SIZE,
    ACTION_SCHEMA_METADATA,
    OBSERVATION_INPUT_SIZE,
    SHIP_TYPE_CATALOG_ORDER,
)
from src.training.model_loader import is_playable
from src.training.model_registry import (
    MODEL_METADATA_VERSION,
    SOURCE_DEFAULT,
    SOURCE_EMPTY,
    SOURCE_USER,
    PilotRepository,
    has_weights,
    metadata_from_state,
    model_paths,
    previous_model_paths,
)
from src.training.pilot_network import pilot_architecture_metadata


def write_pilot(directory, ship, *, description="PPO pilot", weights=b"checkpoint", **changes):
    pth_path, metadata_path = model_paths(directory, ship)
    pth_path.parent.mkdir(parents=True, exist_ok=True)
    pth_path.write_bytes(weights)
    metadata = metadata_from_state(
        ship=ship,
        description=description,
        architecture=pilot_architecture_metadata(hidden_layer_width=8, hidden_layer_count=1),
        training={},
    )
    metadata.update(changes)
    atomic_write_json(metadata_path, metadata)
    return metadata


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


class PilotRepositoryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.repository = PilotRepository(self.root / "release", self.root / "user")

    def test_a_ship_without_pilots_has_neither(self):
        for pilot in (self.repository.default_pilot("Arilou"), self.repository.user_pilot("Arilou")):
            self.assertEqual(pilot.source, SOURCE_EMPTY)
            self.assertFalse(pilot.exists)
            self.assertFalse(has_weights(pilot))

    def test_the_default_and_users_pilots_are_kept_apart(self):
        write_pilot(self.repository.default_dir, "Arilou", description="released")
        user_metadata = write_pilot(self.repository.user_dir, "Arilou", description="mine")

        default = self.repository.default_pilot("Arilou")
        user = self.repository.user_pilot("Arilou")

        self.assertEqual((default.source, default.description), (SOURCE_DEFAULT, "Default"))
        self.assertTrue(default.is_default)
        self.assertEqual(default.pth_path, model_paths(self.repository.default_dir, "Arilou")[0])
        self.assertEqual((user.source, user.description), (SOURCE_USER, "mine"))
        self.assertTrue(user.is_user)
        self.assertEqual(user.metadata, user_metadata)
        self.assertEqual(self.repository.pilot("Arilou", "default"), default)
        self.assertEqual(self.repository.pilot("Arilou", "user"), user)
        with self.assertRaises(ValueError):
            self.repository.pilot("Arilou", "coded")

    def test_the_users_previous_save_stands_in_for_missing_files(self):
        write_pilot(self.repository.user_dir, "Mycon")
        for current, previous in zip(
            model_paths(self.repository.user_dir, "Mycon"), previous_model_paths(self.repository.user_dir, "Mycon")
        ):
            current.rename(previous)

        pilot = self.repository.user_pilot("Mycon")

        self.assertTrue(pilot.is_user)
        self.assertEqual(pilot.pth_path, previous_model_paths(self.repository.user_dir, "Mycon")[0])

    def test_a_pth_without_json_is_a_pilot_with_no_description(self):
        pth_path, _ = model_paths(self.repository.user_dir, "Earthling")
        pth_path.parent.mkdir()
        pth_path.write_bytes(b"checkpoint")

        pilot = self.repository.user_pilot("Earthling")

        self.assertEqual((pilot.source, pilot.description), (SOURCE_USER, ""))
        self.assertFalse(is_playable(pilot))

    def test_only_pilots_with_weights_and_readable_schemas_are_playable(self):
        write_pilot(self.repository.user_dir, "Earthling")
        write_pilot(self.repository.user_dir, "Mycon", weights=b"")
        write_pilot(self.repository.user_dir, "Orz", observation_schema_version=4)
        write_pilot(self.repository.user_dir, "Spathi", architecture={"hidden_layer_width": 8})

        playable = {
            ship: is_playable(self.repository.user_pilot(ship)) for ship in ("Earthling", "Mycon", "Orz", "Spathi")
        }

        self.assertEqual(playable, {"Earthling": True, "Mycon": False, "Orz": False, "Spathi": False})

    def test_the_fleet_screen_offers_the_pilots_some_ship_can_fly(self):
        from src.Menus.pick_fleet import available_pilot_controllers, load_ship_pilot_sources

        write_pilot(self.repository.default_dir, "Earthling")
        write_pilot(self.repository.user_dir, "Earthling")
        write_pilot(self.repository.default_dir, "Mycon")

        sources = load_ship_pilot_sources(
            ("Earthling", "Mycon", "Orz"), self.repository, inference_available=True
        )

        self.assertEqual(
            sources,
            {"Earthling": {"default", "user"}, "Mycon": {"default"}, "Orz": frozenset()},
        )
        self.assertEqual(available_pilot_controllers(sources), {"default", "user"})
        self.assertEqual(available_pilot_controllers({"Orz": frozenset()}), frozenset())
        # Without PyTorch no pilot flies.
        self.assertEqual(
            load_ship_pilot_sources(("Earthling",), self.repository, inference_available=False),
            {"Earthling": frozenset()},
        )

    def test_metadata_round_trips_training_schema_and_architecture_contracts(self):
        metadata = metadata_from_state(
            ship="Earthling",
            description="PPO pilot",
            architecture=pilot_architecture_metadata(hidden_layer_width=64, hidden_layer_count=4),
            training={"method": "ppo"},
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
        self.assertNotIn("slot", metadata)
        json.dumps(metadata)


if __name__ == "__main__":
    unittest.main()
