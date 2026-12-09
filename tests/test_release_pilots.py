"""Releasing the user's checked pilots as the Default pilots (spec D12)."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from src.training import torch_backend
from src.training.model_registry import model_paths

from test_pilot_network import random_pilot


def write_pilot(directory, ship, *, iteration=30, checked=True, seed=0, harm=None):
    """A pilot pair as training leaves it; ``checked`` gives it the playable
    record a check writes, scored under ``harm`` (default: the current one)."""

    from src.persistence import atomic_write_json
    from src.training.checkpoint import save_training_checkpoint
    from src.training.model_registry import metadata_from_state

    pilot = random_pilot(seed=seed, width=8)
    pth_path, metadata_path = model_paths(directory, ship)
    save_training_checkpoint(
        pth_path, pilot.to_network(), extra_state={"completed_batches": iteration}
    )
    from src.training.harm import HARM_VERSION

    training = {"method": "ppo", "harm": HARM_VERSION if harm is None else harm}
    if checked:
        training["playable"] = {
            "iteration": iteration,
            "net_difference": 0.25,
            "net_half_width": 0.05,
        }
    atomic_write_json(
        metadata_path,
        metadata_from_state(
            ship=ship,
            description="PPO pilot",
            architecture=pilot.architecture(),
            training=training,
            progress={"completed_batches": iteration, "stage": "ppo"},
        ),
    )
    return pth_path, metadata_path


@unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
class ReleasePilotsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.user_dir = root / "user"
        self.release_dir = root / "pilots" / "release"
        self.user_dir.mkdir()
        self.lines = []

    def tearDown(self):
        self.temp.cleanup()

    def release(self, **kwargs):
        from src.training.release_pilots import release_pilots

        return release_pilots(
            self.user_dir, self.release_dir, log=self.lines.append, **kwargs
        )

    def released_names(self):
        return sorted(path.name for path in self.release_dir.iterdir())

    def test_checked_user_pilots_are_released_with_a_manifest(self):
        pth_path, _metadata_path = write_pilot(self.user_dir, "Yehat", iteration=42)

        released = self.release()

        self.assertEqual([pilot.ship for pilot in released], ["Yehat"])
        self.assertEqual(released[0].origin, "user")
        self.assertEqual(released[0].iteration, 42)
        self.assertEqual(released[0].playable_iteration, 42)
        self.assertEqual(
            self.released_names(), ["Yehat-01.json", "Yehat-01.pth", "manifest.json"]
        )
        self.assertEqual(
            (self.release_dir / "Yehat-01.pth").read_bytes(), pth_path.read_bytes()
        )
        manifest = json.loads((self.release_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["pilots"][0]["ship"], "Yehat")
        self.assertEqual(manifest["pilots"][0]["sha256"], released[0].sha256)
        self.assertEqual(len(released[0].sha256), 64)
        self.assertFalse(self.release_dir.with_name("release.new").exists())

    def test_a_margin_scored_under_another_harm_is_released_blank(self):
        write_pilot(self.user_dir, "Yehat")
        write_pilot(self.user_dir, "Vux", harm=1)

        released = {pilot.ship: pilot for pilot in self.release()}

        self.assertEqual(released["Yehat"].net_difference, 0.25)
        self.assertIsNone(released["Vux"].net_difference)
        self.assertIsNone(released["Vux"].net_half_width)
        self.assertEqual(released["Vux"].playable_iteration, 30)

    def test_released_pilots_load_as_default_pilots(self):
        from src.training.model_loader import load_inference_model
        from src.training.model_registry import PilotRepository

        write_pilot(self.user_dir, "Yehat")
        self.release()

        pilot = PilotRepository(self.release_dir, self.user_dir).default_pilot("Yehat")
        loaded = load_inference_model(pilot, device_choice="cpu")
        self.assertEqual(loaded.pilot.source, "default")

    def test_unchecked_user_pilots_stay_out(self):
        write_pilot(self.user_dir, "Yehat", checked=False)

        released = self.release()

        self.assertEqual(released, [])
        self.assertEqual(self.released_names(), ["manifest.json"])
        self.assertTrue(any("Yehat" in line and "no check" in line for line in self.lines))

    def test_ships_without_a_qualifying_user_pilot_keep_their_default(self):
        write_pilot(self.release_dir, "Arilou", iteration=10, seed=1)
        write_pilot(self.release_dir, "Yehat", iteration=10, seed=2)
        write_pilot(self.user_dir, "Yehat", iteration=50, seed=3)
        write_pilot(self.user_dir, "Arilou", iteration=60, checked=False, seed=4)

        released = {pilot.ship: pilot for pilot in self.release()}

        self.assertEqual(released["Arilou"].origin, "kept")
        self.assertEqual(released["Arilou"].iteration, 10)
        self.assertEqual(released["Yehat"].origin, "user")
        self.assertEqual(released["Yehat"].iteration, 50)

    def test_a_bad_kept_pilot_stops_the_release_and_leaves_the_folder(self):
        from src.training.release_pilots import ReleaseError

        pth_path, metadata_path = write_pilot(self.release_dir, "Arilou", iteration=10)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        del metadata["training"]["playable"]
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        before = {path.name: path.read_bytes() for path in self.release_dir.iterdir()}
        write_pilot(self.user_dir, "Yehat")

        with self.assertRaises(ReleaseError) as caught:
            self.release()

        self.assertIn("Arilou", str(caught.exception))
        after = {path.name: path.read_bytes() for path in self.release_dir.iterdir()}
        self.assertEqual(after, before)
        self.assertFalse(self.release_dir.with_name("release.new").exists())

    def test_a_split_pair_is_not_released(self):
        from src.training.release_pilots import ReleaseError

        _pth_path, metadata_path = write_pilot(self.user_dir, "Yehat", iteration=30)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["progress"]["completed_batches"] = 31
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

        with (
            mock.patch("src.training.release_pilots.COPY_RETRY_SECONDS", 0),
            self.assertRaises(ReleaseError) as caught,
        ):
            self.release()

        self.assertIn("Yehat-01", str(caught.exception))
        self.assertFalse(self.release_dir.exists())

    def test_keep_only_checks_what_is_released(self):
        write_pilot(self.release_dir, "Arilou", iteration=10)
        write_pilot(self.user_dir, "Yehat")
        before = self.released_names()

        released = self.release(keep=True)

        self.assertEqual([(pilot.ship, pilot.origin) for pilot in released], [("Arilou", "kept")])
        self.assertEqual(self.released_names(), before)
        self.assertFalse(self.release_dir.with_name("release.new").exists())

    def test_named_ships_are_released_and_every_other_default_is_kept(self):
        write_pilot(self.release_dir, "Arilou", iteration=10, seed=1)
        write_pilot(self.release_dir, "Yehat", iteration=10, seed=2)
        write_pilot(self.user_dir, "Yehat", iteration=50, seed=3)
        write_pilot(self.user_dir, "Arilou", iteration=60, seed=4)
        write_pilot(self.user_dir, "Vux", iteration=70, seed=5)

        released = {pilot.ship: pilot for pilot in self.release(ships=["yehat"])}

        self.assertEqual(set(released), {"Arilou", "Yehat"})
        self.assertEqual((released["Yehat"].origin, released["Yehat"].iteration), ("user", 50))
        self.assertEqual((released["Arilou"].origin, released["Arilou"].iteration), ("kept", 10))

    def test_a_named_ship_that_cannot_be_released_stops_the_release(self):
        from src.training.release_pilots import ReleaseError

        write_pilot(self.release_dir, "Yehat", iteration=10)
        write_pilot(self.user_dir, "Vux", checked=False)
        before = {path.name: path.read_bytes() for path in self.release_dir.iterdir()}

        for ships, named in ((["Vux"], "no check"), (["Arilou"], "no pilot of your own")):
            with self.assertRaises(ReleaseError) as caught:
                self.release(ships=ships)
            self.assertIn(named, str(caught.exception))
        with self.assertRaises(ReleaseError) as caught:
            self.release(ships=["Enterprise"])
        self.assertIn("Not a ship: Enterprise", str(caught.exception))

        after = {path.name: path.read_bytes() for path in self.release_dir.iterdir()}
        self.assertEqual(after, before)
        self.assertFalse(self.release_dir.with_name("release.previous").exists())

    def test_a_release_keeps_the_defaults_it_replaced_and_undo_swaps_them_back(self):
        from src.training.release_pilots import ReleaseError, undo_release

        old_pth, _ = write_pilot(self.release_dir, "Yehat", iteration=10, seed=1)
        old = old_pth.read_bytes()
        new_pth, _ = write_pilot(self.user_dir, "Yehat", iteration=50, seed=2)
        new = new_pth.read_bytes()
        previous = self.release_dir.with_name("release.previous")

        self.release()
        self.assertEqual((self.release_dir / "Yehat-01.pth").read_bytes(), new)
        self.assertEqual((previous / "Yehat-01.pth").read_bytes(), old)

        undo_release(self.release_dir)
        self.assertEqual((self.release_dir / "Yehat-01.pth").read_bytes(), old)
        # Undone again, the release is back.
        undo_release(self.release_dir)
        self.assertEqual((self.release_dir / "Yehat-01.pth").read_bytes(), new)
        self.assertFalse(self.release_dir.with_name("release.swap").exists())

        # Only the last release's are kept.
        write_pilot(self.user_dir, "Yehat", iteration=60, seed=3)
        self.release()
        self.assertEqual((previous / "Yehat-01.pth").read_bytes(), new)

        import shutil
        shutil.rmtree(previous)
        with self.assertRaises(ReleaseError):
            undo_release(self.release_dir)

    def test_main_releases_named_ships_and_undoes(self):
        from src.training.release_pilots import main

        folders = ["--source", str(self.user_dir), "--target", str(self.release_dir)]

        with mock.patch("builtins.print"):
            write_pilot(self.user_dir, "Yehat", iteration=10, seed=1)
            self.assertEqual(main(folders), 0)
            write_pilot(self.user_dir, "Yehat", iteration=50, seed=2)
            self.assertEqual(main(["Yehat", *folders]), 0)
            manifest = json.loads((self.release_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["pilots"][0]["iteration"], 50)
            self.assertEqual(main(["--undo", *folders]), 0)
            manifest = json.loads((self.release_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["pilots"][0]["iteration"], 10)
            with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                main(["Yehat", "--keep", *folders])

    def test_main_reports_a_failed_release(self):
        from src.training.release_pilots import main

        write_pilot(self.release_dir, "Arilou").__getitem__(0).write_bytes(b"")

        with mock.patch("src.training.release_pilots.COPY_RETRY_SECONDS", 0):
            with mock.patch("sys.stderr"), mock.patch("builtins.print"):
                result = main([
                    "--keep",
                    "--source", str(self.user_dir),
                    "--target", str(self.release_dir),
                ])

        self.assertEqual(result, 1)


class ReleaseTasksTests(unittest.TestCase):
    def test_the_editors_release_task_offers_every_ship(self):
        from src.training.contracts import SHIP_TYPE_CATALOG_ORDER

        path = Path(__file__).resolve().parents[1] / ".vscode" / "tasks.json"
        # The editor's JSON allows whole-line comments.
        text = "\n".join(
            line for line in path.read_text(encoding="utf-8").splitlines() if not line.strip().startswith("//")
        )
        tasks = json.loads(text)
        (ship,) = [item for item in tasks["inputs"] if item["id"] == "ship"]
        self.assertEqual(tuple(ship["options"]), tuple(SHIP_TYPE_CATALOG_ORDER))
        commands = [task["args"] for task in tasks["tasks"]]
        self.assertIn(["-m", "src.training.release_pilots", "${input:ship}"], commands)
        self.assertIn(["-m", "src.training.release_pilots", "--undo"], commands)


if __name__ == "__main__":
    unittest.main()
