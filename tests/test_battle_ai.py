import tempfile
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from src.Battle.battle import filter_ai_key_changes, reset_ai_player_inputs
from src.Battle.battle_ai import (
    BaselineBattleController,
    BattleAIManager,
    BattleControllerStatus,
    TrainedModelController,
    controls_for_action_index,
)
from src.persistence import atomic_write_json
from src.training.model_loader import (
    InferenceModelCache,
    InferenceModelLoadError,
    LoadedInferenceModel,
    InferenceModelKey,
    game_pilot_cache,
    is_playable,
    load_inference_model,
    validate_schema_metadata,
)
from src.training.contracts import (
    OBSERVATION_INPUT_SIZE,
    OBSERVATION_SCHEMA_VERSION,
    SHIP_TYPE_CATALOG_ORDER,
)
from src.training.model_registry import (
    PilotRepository,
    metadata_from_state,
    model_paths,
)
from src.training.pilot_network import pilot_architecture_metadata


class StaticInferenceModelCache:
    """Pilots that load, by (ship, source), and the errors of those that don't."""

    def __init__(self, entries=(), errors=None):
        self.entries = {(entry.key.ship, entry.key.source): entry for entry in entries}
        self.errors = dict(errors or {})

    def entry_for(self, ship, source):
        return self.entries.get((str(ship), source))

    def error_for(self, ship, source):
        return self.errors.get((str(ship), source))


def make_ship(name, player, position=(4000, 4000), rotation=0.0):
    return SimpleNamespace(
        name=name,
        player=player,
        position=list(position),
        rotation=rotation,
        currently_alive=True,
        current_hp=10,
    )


def write_pilot(directory, ship, *, architecture=None, description="PPO pilot"):
    """A stored pilot's two files, with placeholder weights."""

    pth_path, metadata_path = model_paths(directory, ship)
    pth_path.parent.mkdir(parents=True, exist_ok=True)
    pth_path.write_bytes(b"checkpoint")
    atomic_write_json(
        metadata_path,
        metadata_from_state(
            ship=ship,
            description=description,
            architecture=architecture or pilot_architecture_metadata(hidden_layer_width=8, hidden_layer_count=1),
            training={},
        ),
    )


def loaded_entry(pilot, model):
    return LoadedInferenceModel(
        key=InferenceModelKey(pilot.ship, pilot.source),
        model=model,
        pilot=pilot,
        description=pilot.description,
    )


def earthling_battle():
    return SimpleNamespace(
        player1=make_ship("Earthling", 1),
        player2=make_ship("Chenjesu", 2),
    )


class GamePilotCacheTests(unittest.TestCase):
    """The game loads its pilots once and then only those whose files change."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.repository = PilotRepository(root / "release", root / "user")
        self.loads = []
        self.on_load = None
        patcher = mock.patch(
            "src.training.model_loader.load_inference_model",
            side_effect=self.load,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def load(self, pilot):
        self.loads.append((pilot.ship, pilot.source))
        if self.on_load is not None:
            self.on_load(pilot)
        return loaded_entry(pilot, object())

    def refresh(self, cache, **kwargs):
        self.loads.clear()
        cache.refresh(self.repository, ships=("Earthling", "Chenjesu"), **kwargs)
        return list(self.loads)

    def test_the_game_keeps_one_cache_for_every_battle(self):
        self.assertIs(game_pilot_cache(), game_pilot_cache())
        self.assertIs(BattleAIManager({1: "user"}).model_cache, game_pilot_cache())

    def test_a_refresh_loads_each_stored_pilot_once(self):
        write_pilot(self.repository.default_dir, "Earthling")
        write_pilot(self.repository.user_dir, "Earthling")
        cache = InferenceModelCache()
        progress = []

        first = self.refresh(cache, progress_callback=lambda *step: progress.append(step))
        second = self.refresh(cache)

        self.assertEqual(sorted(first), [("Earthling", "default"), ("Earthling", "user")])
        self.assertEqual(progress, [(1, 2), (2, 2)])
        self.assertEqual(second, [])
        self.assertIsNotNone(cache.entry_for("Earthling", "user"))

    def test_a_refresh_reloads_only_the_pilots_whose_files_changed(self):
        write_pilot(self.repository.default_dir, "Earthling")
        write_pilot(self.repository.user_dir, "Earthling")
        cache = InferenceModelCache()
        self.refresh(cache)
        before = cache.entry_for("Earthling", "user")

        model_paths(self.repository.user_dir, "Earthling")[0].write_bytes(b"checkpoint, saved again")

        self.assertEqual(self.refresh(cache), [("Earthling", "user")])
        self.assertIsNot(cache.entry_for("Earthling", "user"), before)

    def test_a_save_landing_while_a_pilot_loads_is_loaded_at_the_next_refresh(self):
        write_pilot(self.repository.user_dir, "Earthling")
        cache = InferenceModelCache()

        def save_again(pilot):
            self.on_load = None
            write_pilot(self.repository.user_dir, "Earthling", description="Saved meanwhile")

        self.on_load = save_again
        self.refresh(cache)

        self.assertEqual(self.refresh(cache), [("Earthling", "user")])

    def test_a_pilot_that_fails_is_tried_again_only_once_its_files_change(self):
        write_pilot(self.repository.user_dir, "Earthling")
        cache = InferenceModelCache()

        def fail(pilot):
            raise InferenceModelLoadError("bad checkpoint")

        self.on_load = fail
        self.refresh(cache)
        self.assertEqual(cache.error_for("Earthling", "user"), "bad checkpoint")
        self.assertEqual(self.refresh(cache), [])

        self.on_load = None
        model_paths(self.repository.user_dir, "Earthling")[0].write_bytes(b"checkpoint, fixed")

        self.assertEqual(self.refresh(cache), [("Earthling", "user")])
        self.assertIsNone(cache.error_for("Earthling", "user"))

    def test_a_deleted_pilot_is_forgotten(self):
        write_pilot(self.repository.user_dir, "Earthling")
        cache = InferenceModelCache()
        self.refresh(cache)

        for path in model_paths(self.repository.user_dir, "Earthling"):
            path.unlink()
        self.refresh(cache)

        self.assertIsNone(cache.entry_for("Earthling", "user"))

    def test_a_battle_flies_the_pilots_its_start_found_however_training_saves(self):
        write_pilot(self.repository.user_dir, "Earthling")
        cache = InferenceModelCache()
        self.refresh(cache)
        manager = BattleAIManager({1: "user"}, repository=self.repository, model_cache=cache)
        manager.bind_round(earthling_battle())
        model = manager._controllers[1].model
        self.loads.clear()

        # Training saves the pilot again, and a new one for the next ship.
        model_paths(self.repository.user_dir, "Earthling")[0].write_bytes(b"checkpoint, saved again")
        write_pilot(self.repository.user_dir, "Chenjesu")
        manager.bind_round(earthling_battle())
        chenjesu = SimpleNamespace(player1=make_ship("Chenjesu", 1), player2=make_ship("Earthling", 2))
        manager.bind_round(chenjesu)

        self.assertEqual(self.loads, [])
        self.assertEqual(manager.status_for_player(1), BattleControllerStatus("coded"))
        manager.bind_round(earthling_battle())
        self.assertIs(manager._controllers[1].model, model)


class BattleAIModelResolutionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.repository = PilotRepository(root / "release", root / "user")

    def manager(self, controller, cache):
        return BattleAIManager({1: controller}, repository=self.repository, model_cache=cache)

    def test_coded_ai_manager_does_not_require_training_dependencies(self):
        script = """
import builtins
from types import SimpleNamespace

real_import = builtins.__import__

def import_without_training_dependencies(name, *args, **kwargs):
    if name in {"numpy", "torch"} or name.startswith(("numpy.", "torch.")):
        raise ModuleNotFoundError(
            f"{name} is excluded from the lightweight build"
        )
    return real_import(name, *args, **kwargs)

builtins.__import__ = import_without_training_dependencies
from src.Battle.battle import prepare_battle_ai
from src.Battle.fleet_selection import choose_ship
from src.menu_state import ShipSelectionState
import random

manager = prepare_battle_ai(
    {1: "human", 2: "user"},
    model_inference_available=False,
)
simulation = SimpleNamespace(
    player1=SimpleNamespace(
        name="Earthling",
        player=1,
        position=[4000, 4000],
        rotation=0.0,
        currently_alive=True,
        current_hp=10,
    ),
    player2=SimpleNamespace(
        name="Spathi",
        player=2,
        position=[4000, 5000],
        rotation=0.0,
        currently_alive=True,
        current_hp=10,
    ),
)
state = ShipSelectionState(
    {1: [simulation.player1], 2: [simulation.player2]},
    {1: ["Earthling"], 2: ["Spathi"]},
    preselected={1: simulation.player1},
)
assert choose_ship(state, 2, random.Random(4), manager) == 0
manager.bind_round(simulation)
assert manager.status_for_player(2).kind == "coded"
actions = manager.actions_for_frame(simulation)[2]
assert set(actions) == {"forward", "left", "right", "action1", "action2"}
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=os.path.dirname(os.path.dirname(__file__)),
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)

    def test_inference_loader_refuses_pilots_from_before_the_alphabetical_ship_order(self):
        current = {
            "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
            "observation_input_size": OBSERVATION_INPUT_SIZE,
            "ship_type_catalog_order": list(SHIP_TYPE_CATALOG_ORDER),
        }
        validate_schema_metadata(current)

        # Schema 10 had the inputs schema 11 has, with Mmrnmrhm before Melnorme.
        old_order = list(SHIP_TYPE_CATALOG_ORDER)
        melnorme, mmrnmrhm = old_order.index("Melnorme"), old_order.index("Mmrnmrhm")
        old_order[melnorme], old_order[mmrnmrhm] = "Mmrnmrhm", "Melnorme"
        for changed in (
            {"observation_schema_version": 10},
            {"ship_type_catalog_order": old_order},
            {"observation_input_size": OBSERVATION_INPUT_SIZE - 1},
        ):
            with self.subTest(changed=changed), self.assertRaises(InferenceModelLoadError):
                validate_schema_metadata({**current, **changed})

    def test_model_loading_uses_preferred_device_for_inference(self):
        write_pilot(self.repository.user_dir, "Earthling")
        pilot = self.repository.user_pilot("Earthling")
        model = mock.Mock()

        with (
            mock.patch(
                "src.training.model_loader.torch_backend.get_torch",
                return_value=object(),
            ),
            mock.patch(
                "src.training.model_loader.torch_backend.preferred_device",
                return_value="cuda",
            ),
            mock.patch(
                "src.training.model_loader.build_pilot_network",
                return_value=model,
            ) as build_network,
            mock.patch(
                "src.training.model_loader.load_training_checkpoint"
            ) as load_checkpoint,
        ):
            loaded = load_inference_model(pilot)

        self.assertIs(loaded.model, model)
        build_network.assert_called_once()
        self.assertEqual(build_network.call_args.kwargs["device"], "cuda")
        load_checkpoint.assert_called_once_with(
            pilot.pth_path,
            model,
            map_location="cuda",
        )
        model.eval.assert_called_once_with()

    def test_only_pilots_load(self):
        write_pilot(
            self.repository.user_dir,
            "Earthling",
            architecture={"input_size": OBSERVATION_INPUT_SIZE, "hidden_layer_width": 8, "hidden_layer_count": 1},
        )
        pilot = self.repository.user_pilot("Earthling")

        self.assertFalse(is_playable(pilot))
        with mock.patch("src.training.model_loader.torch_backend.get_torch", return_value=object()):
            with self.assertRaisesRegex(InferenceModelLoadError, "not a pilot"):
                load_inference_model(pilot)

    def test_user_trained_flies_the_players_pilot(self):
        write_pilot(self.repository.default_dir, "Earthling")
        write_pilot(self.repository.user_dir, "Earthling")
        user, default = self.repository.user_pilot("Earthling"), self.repository.default_pilot("Earthling")
        model = object()
        manager = self.manager(
            "user",
            StaticInferenceModelCache((loaded_entry(user, model), loaded_entry(default, object()))),
        )

        manager.bind_round(earthling_battle())

        self.assertEqual(manager.status_for_player(1), BattleControllerStatus("user"))
        self.assertEqual(manager.label_for_player(1), "User-Trained")
        self.assertIs(manager._controllers[1].model, model)

    def test_user_trained_falls_back_to_the_default_pilot_ship_by_ship(self):
        write_pilot(self.repository.default_dir, "Earthling")
        default = self.repository.default_pilot("Earthling")
        manager = self.manager("user", StaticInferenceModelCache((loaded_entry(default, object()),)))

        manager.bind_round(earthling_battle())

        self.assertEqual(manager.status_for_player(1), BattleControllerStatus("default"))
        self.assertEqual(manager.label_for_player(1), "Default")
        self.assertEqual(manager.load_failures[1], ())

    def test_default_flies_the_default_pilot_even_with_a_players_pilot(self):
        write_pilot(self.repository.default_dir, "Earthling")
        write_pilot(self.repository.user_dir, "Earthling")
        user, default = self.repository.user_pilot("Earthling"), self.repository.default_pilot("Earthling")
        model = object()
        manager = self.manager(
            "default",
            StaticInferenceModelCache((loaded_entry(user, object()), loaded_entry(default, model))),
        )

        manager.bind_round(earthling_battle())

        self.assertEqual(manager.status_for_player(1), BattleControllerStatus("default"))
        self.assertIs(manager._controllers[1].model, model)

    def test_a_pilot_that_fails_to_load_falls_back_and_is_reported(self):
        write_pilot(self.repository.default_dir, "Earthling")
        write_pilot(self.repository.user_dir, "Earthling")
        default = self.repository.default_pilot("Earthling")
        manager = self.manager(
            "user",
            StaticInferenceModelCache(
                (loaded_entry(default, object()),),
                errors={("Earthling", "user"): "bad checkpoint"},
            ),
        )

        manager.bind_round(earthling_battle())

        self.assertEqual(manager.status_for_player(1), BattleControllerStatus("default"))
        self.assertIn("bad checkpoint", manager.load_failures[1][0])

    def test_a_ship_without_pilots_flies_the_coded_ai(self):
        manager = self.manager("user", StaticInferenceModelCache())
        simulation = earthling_battle()

        manager.bind_round(simulation)

        self.assertEqual(manager.status_for_player(1), BattleControllerStatus("coded"))
        self.assertEqual(manager.label_for_player(1), "Coded")
        self.assertEqual(
            set(manager.actions_for_frame(simulation)[1]),
            {"forward", "left", "right", "action1", "action2"},
        )

    def test_pytorch_unavailable_results_in_coded_ai_without_crashing(self):
        write_pilot(self.repository.user_dir, "Earthling")
        model_cache = InferenceModelCache()

        with mock.patch("src.training.torch_backend._torch", None):
            model_cache.refresh(self.repository)
            manager = BattleAIManager({1: "user"}, repository=self.repository, model_cache=model_cache)
            manager.bind_round(earthling_battle())

        self.assertEqual(manager.label_for_player(1), "Coded")
        self.assertIn("PyTorch unavailable", manager.load_failures[1][0])

    def test_human_player_has_no_label(self):
        manager = BattleAIManager({1: "human", 2: "user"}, model_inference_available=False)

        self.assertIsNone(manager.label_for_player(1))
        self.assertEqual(
            manager.status_for_player(1),
            BattleControllerStatus("human"),
        )

    def test_the_battle_loads_only_the_pilots_its_controllers_can_fly(self):
        for controllers, sources in (
            ({1: "user", 2: "coded"}, ("default", "user")),
            ({1: "default", 2: "human"}, ("default",)),
            ({1: "coded", 2: "human"}, ()),
        ):
            with self.subTest(controllers=controllers):
                manager = BattleAIManager(controllers, model_inference_available=False)
                self.assertEqual(manager.pilot_sources(), sources)

    def test_a_pilot_that_fails_mid_battle_hands_the_ship_to_the_coded_ai(self):
        manager = BattleAIManager({1: "user"}, model_inference_available=False)
        simulation = earthling_battle()
        manager._controllers[1] = TrainedModelController(1, mock.Mock())
        manager._statuses[1] = BattleControllerStatus("user")

        with (
            mock.patch.object(TrainedModelController, "actions_for_frame", side_effect=RuntimeError("bad")),
            mock.patch.object(
                BaselineBattleController, "actions_for_frame", return_value=controls_for_action_index(1)
            ),
        ):
            actions = manager.actions_for_frame(simulation)

        self.assertIsInstance(manager._controllers[1], BaselineBattleController)
        self.assertEqual(manager.status_for_player(1), BattleControllerStatus("coded"))
        self.assertTrue(actions[1]["forward"])

    def test_coded_ai_that_fails_idles_a_frame_and_starts_afresh(self):
        manager = BattleAIManager({1: "coded"}, model_inference_available=False)
        simulation = earthling_battle()
        manager.bind_round(simulation)
        failing = manager._controllers[1]

        with mock.patch.object(BaselineBattleController, "actions_for_frame", side_effect=RuntimeError("bad")):
            actions = manager.actions_for_frame(simulation)

        self.assertFalse(any(actions[1].values()))
        self.assertIsNot(manager._controllers[1], failing)
        self.assertEqual(manager.status_for_player(1), BattleControllerStatus("coded"))


class PilotPressureTests(unittest.TestCase):
    def test_a_battle_without_a_ledger_gets_one_and_keeps_no_read_events(self):
        from src.Battle.battle_ai import PilotPressure
        from src.training.observation import QUIET_CLOCK_ATTRIBUTE

        def ship(position):
            return SimpleNamespace(name="Spathi", position=position, velocity=(0.0, 0.0), size=(20, 20),
                                   currently_alive=True, current_hp=10, limpets_attached=0)

        bound = []
        world = SimpleNamespace(objects=[], set_training_event_ledger=bound.append)
        sim = SimpleNamespace(player1=ship((100.0, 100.0)), player2=ship((5000.0, 5000.0)), world=world,
                              training_event_ledger=None, entry=None, frame_id=0)
        pressure = PilotPressure.of(sim)
        self.assertIs(PilotPressure.of(sim), pressure)
        self.assertIsNotNone(sim.training_event_ledger)
        self.assertEqual(bound, [sim.training_event_ledger])

        for frame in range(1, 6):
            pressure.update(sim, 2)
            pressure.update(sim, 2)  # Twice in a frame: judged once.
            sim.training_event_ledger.append("test")
            sim.frame_id = frame
        pressure.update(sim, 2)
        self.assertEqual(getattr(sim.player2, QUIET_CLOCK_ATTRIBUTE), 5)
        self.assertEqual(sim.training_event_ledger.events, [])
        self.assertEqual(list(pressure.watches), [2])

    def test_a_battle_ledger_it_did_not_make_keeps_its_events(self):
        from src.Battle.battle_ai import PilotPressure
        from src.training.event_ledger import BattleEventLedger

        ledger = BattleEventLedger()
        ship = SimpleNamespace(name="Spathi", position=(0.0, 0.0), velocity=(0.0, 0.0), size=(20, 20),
                               currently_alive=True, current_hp=10, limpets_attached=0)
        sim = SimpleNamespace(player1=ship, player2=ship, world=SimpleNamespace(objects=[]),
                              training_event_ledger=ledger, entry=None, frame_id=0)
        pressure = PilotPressure.of(sim)
        pressure.update(sim, 1)
        ledger.append("test")
        sim.frame_id = 1
        pressure.update(sim, 1)
        self.assertEqual(len(ledger.events), 1)


class BattleAIControlsTests(unittest.TestCase):
    def test_training_action_index_maps_to_battle_controls(self):
        self.assertEqual(
            controls_for_action_index(15),
            {
                "forward": True,
                "left": True,
                "right": False,
                "action1": False,
                "action2": True,
            },
        )


class BattleAIInputIntegrationTests(unittest.TestCase):
    def test_filter_removes_ai_player_action_keys_only(self):
        simulation = SimpleNamespace(
            settings={
                "Player 1: Forward": 10,
                "Player 1: Left": 11,
                "Player 1: Right": 12,
                "Player 1: Action 1": 13,
                "Player 1: Action 2": 14,
                "Player 2: Forward": 20,
                "Player 2: Left": 21,
                "Player 2: Right": 22,
                "Player 2: Action 1": 23,
                "Player 2: Action 2": 24,
            },
        )

        def binding_for_key(key):
            for player in (1, 2):
                for control in ("Forward", "Left", "Right", "Action 1", "Action 2"):
                    if key == simulation.settings[f"Player {player}: {control}"]:
                        return player, control
            return None

        simulation._binding_for_key = binding_for_key
        manager = BattleAIManager({1: True, 2: False})

        filtered = filter_ai_key_changes(
            simulation,
            [(10, True), (20, True), (999, True), (13, False), (24, False)],
            manager,
        )

        self.assertEqual(filtered, [(20, True), (999, True), (24, False)])

    def test_reset_ai_player_inputs_clears_stale_ai_ship_controls(self):
        player1 = mock.Mock()
        player2 = mock.Mock()
        simulation = SimpleNamespace(
            player1=player1,
            player2=player2,
            settings={
                "Player 1: Forward": 10,
                "Player 1: Left": 11,
                "Player 1: Right": 12,
                "Player 1: Action 1": 13,
                "Player 1: Action 2": 14,
                "Player 2: Forward": 20,
                "Player 2: Left": 21,
                "Player 2: Right": 22,
                "Player 2: Action 1": 23,
                "Player 2: Action 2": 24,
            },
            key_states={
                10: True,
                11: True,
                12: True,
                13: True,
                14: True,
                20: True,
                21: True,
                22: True,
                23: True,
                24: True,
            },
        )
        manager = BattleAIManager({1: True, 2: False})

        reset_ai_player_inputs(simulation, manager)

        self.assertEqual(
            {key: simulation.key_states[key] for key in (10, 11, 12, 13, 14)},
            {10: False, 11: False, 12: False, 13: False, 14: False},
        )
        self.assertEqual(
            {key: simulation.key_states[key] for key in (20, 21, 22, 23, 24)},
            {20: True, 21: True, 22: True, 23: True, 24: True},
        )
        player1.reset_controls.assert_called_once_with()
        player2.reset_controls.assert_not_called()


if __name__ == "__main__":
    unittest.main()
