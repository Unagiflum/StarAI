"""Choosing the Default pilots for an AI build (spec D12)."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from src.training import torch_backend
from src.training.model_registry import model_paths

from test_pilot_network import random_pilot


def write_pilot(
    directory, ship, *, iteration=30, checked=True, seed=0, harm=None, difference=0.25, half_width=0.05
):
    """A pilot pair as training leaves it; ``checked`` gives it the playable
    record a check writes, scored under ``harm`` (default: the current one)
    with a harm dealt ``difference`` from the baseline ± ``half_width``."""

    from src.persistence import atomic_write_json
    from src.training.checkpoint import save_training_checkpoint
    from src.training.harm import HARM_VERSION
    from src.training.model_registry import metadata_from_state

    pilot = random_pilot(seed=seed, width=8)
    pth_path, metadata_path = model_paths(directory, ship)
    save_training_checkpoint(
        pth_path, pilot.to_network(), extra_state={"completed_batches": iteration}
    )
    training = {"method": "ppo", "harm": HARM_VERSION if harm is None else harm}
    if checked:
        training["playable"] = {
            "iteration": iteration,
            "dealt_difference": difference,
            "dealt_half_width": half_width,
            "net_difference": -difference,
            "net_half_width": half_width,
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

    def release(self):
        from src.training.release_pilots import release_pilots

        return release_pilots(self.user_dir, self.release_dir, log=self.lines.append)

    def released_names(self):
        return sorted(path.name for path in self.release_dir.iterdir())

    def test_net_only_or_invalid_output_margins_cannot_qualify_a_pilot(self):
        from src.training.release_pilots import unreleasable

        _, path = write_pilot(self.user_dir, "Yehat")
        metadata = json.loads(path.read_text(encoding="utf-8"))
        playable = metadata["training"]["playable"]
        playable["net_difference"] = 2.0
        del playable["dealt_half_width"]
        self.assertIsNotNone(unreleasable(metadata))
        for width in (-1, float("nan"), float("inf")):
            playable["dealt_half_width"] = width
            self.assertIsNotNone(unreleasable(metadata))
        playable["dealt_half_width"] = 0.0
        del playable["dealt_difference"]
        self.assertIsNotNone(unreleasable(metadata))

    def manifest(self):
        return json.loads((self.release_dir / "manifest.json").read_text(encoding="utf-8"))

    def test_a_pilot_that_clearly_beat_the_baseline_is_released_with_a_manifest(self):
        from src.training.contracts import SHIP_TYPE_CATALOG_ORDER

        pth_path, _metadata_path = write_pilot(self.user_dir, "Yehat", iteration=42)

        release = self.release()

        self.assertEqual([pilot.ship for pilot in release.pilots], ["Yehat"])
        pilot = release.pilots[0]
        self.assertEqual((pilot.iteration, pilot.playable_iteration), (42, 42))
        self.assertEqual((pilot.dealt_difference, pilot.dealt_half_width), (0.25, 0.05))
        self.assertEqual(
            self.released_names(), ["Yehat-01.json", "Yehat-01.pth", "manifest.json"]
        )
        self.assertEqual(
            (self.release_dir / "Yehat-01.pth").read_bytes(), pth_path.read_bytes()
        )
        manifest = self.manifest()
        self.assertEqual(manifest["pilots"][0]["ship"], "Yehat")
        self.assertEqual(manifest["pilots"][0]["dealt_difference"], 0.25)
        self.assertEqual(manifest["pilots"][0]["sha256"], pilot.sha256)
        self.assertEqual(len(pilot.sha256), 64)
        # Every other ship flies Coded.
        self.assertEqual(list(manifest["coded"]), [ship for ship in SHIP_TYPE_CATALOG_ORDER if ship != "Yehat"])
        self.assertEqual(manifest["coded"]["Vux"], "there is no pilot of your own")
        self.assertFalse(self.release_dir.with_name("release.new").exists())

    def test_a_pilot_that_did_not_clearly_beat_the_baseline_leaves_its_ship_coded(self):
        write_pilot(self.user_dir, "Arilou", difference=0.03, half_width=0.05)
        write_pilot(self.user_dir, "Chmmr", difference=-0.2, half_width=0.05)
        write_pilot(self.user_dir, "Mycon", difference=0.05, half_width=0.05)
        write_pilot(self.user_dir, "Orz", checked=False)
        write_pilot(self.user_dir, "Vux", harm=1)
        write_pilot(self.user_dir, "Yehat", difference=0.06, half_width=0.05)

        release = self.release()

        self.assertEqual([pilot.ship for pilot in release.pilots], ["Yehat"])
        self.assertEqual(self.released_names(), ["Yehat-01.json", "Yehat-01.pth", "manifest.json"])
        for ship, reason in (
            ("Arilou", "didn't clearly beat the baseline (+0.030 ±0.050)"),
            ("Chmmr", "didn't clearly beat the baseline (-0.200 ±0.050)"),
            ("Mycon", "didn't clearly beat the baseline"),
            ("Orz", "no check has chosen it yet"),
            ("Vux", "an earlier harm"),
        ):
            self.assertIn(reason, release.coded[ship])
            self.assertTrue(any(line.startswith(f"{ship} flies Coded: ") for line in self.lines), ship)
        self.assertEqual(self.manifest()["coded"]["Arilou"], release.coded["Arilou"])

    def test_selection_ignores_old_or_missing_build_fingerprints(self):
        from src.training.ppo import identity

        # An earlier packaged pilot, a new pilot with no build identifier,
        # and a pilot with a real score that falls short of the threshold.
        _, path = write_pilot(self.user_dir, "Yehat")
        metadata = json.loads(path.read_bytes())
        metadata["training"]["game"] = "old-executable"
        metadata["training"]["playable"]["fingerprint"] = "old-evaluation"
        path.write_text(json.dumps(metadata), encoding="utf-8")
        write_pilot(self.user_dir, "Orz")
        write_pilot(self.user_dir, "Vux", difference=0.05, half_width=0.05)

        with mock.patch.object(identity, "loaded", side_effect=AssertionError("Unexpected source scan")):
            release = self.release()
        self.assertEqual({pilot.ship for pilot in release.pilots}, {"Orz", "Yehat"})
        self.assertIn("didn't clearly beat the baseline", release.coded["Vux"])
        self.assertEqual((self.release_dir / path.name).read_bytes(), path.read_bytes())
        self.assertEqual(set(self.manifest()), {"created", "pilots", "coded"})

    def test_evaluation_includes_the_ordered_panel_and_decision_mode(self):
        from src.training.ppo import trainer

        normal = trainer.evaluation_fingerprint("Yehat")
        self.assertNotEqual(normal, trainer.evaluation_fingerprint("Yehat", (1, 2)))
        self.assertNotEqual(normal, trainer.evaluation_fingerprint("Yehat", greedy=False))
        self.assertNotEqual(normal, trainer.evaluation_fingerprint("Orz"))

    def test_a_pilot_from_before_the_alphabetical_ship_order_is_not_released(self):
        _pth_path, metadata_path = write_pilot(self.user_dir, "Yehat")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["observation_schema_version"] = 10
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

        release = self.release()

        self.assertEqual(release.pilots, [])
        self.assertIn("the game can't fly it", release.coded["Yehat"])

    def test_released_pilots_load_as_default_pilots(self):
        from src.training.model_loader import load_inference_model
        from src.training.model_registry import PilotRepository

        write_pilot(self.user_dir, "Yehat")
        self.release()

        pilot = PilotRepository(self.release_dir, self.user_dir).default_pilot("Yehat")
        loaded = load_inference_model(pilot, device_choice="cpu")
        self.assertEqual(loaded.pilot.source, "default")

    def test_the_default_pilots_are_chosen_afresh(self):
        write_pilot(self.release_dir, "Arilou", iteration=10, seed=1)
        write_pilot(self.release_dir, "Yehat", iteration=10, seed=2)
        new_pth, _ = write_pilot(self.user_dir, "Yehat", iteration=50, seed=3)
        write_pilot(self.user_dir, "Vux", difference=0.0)

        release = self.release()

        self.assertEqual([(pilot.ship, pilot.iteration) for pilot in release.pilots], [("Yehat", 50)])
        self.assertEqual(self.released_names(), ["Yehat-01.json", "Yehat-01.pth", "manifest.json"])
        self.assertEqual((self.release_dir / "Yehat-01.pth").read_bytes(), new_pth.read_bytes())
        self.assertFalse(self.release_dir.with_name("release.old").exists())

    def test_a_split_pair_stops_the_build_and_leaves_the_folder(self):
        from src.training.release_pilots import ReleaseError

        write_pilot(self.release_dir, "Arilou", iteration=10)
        before = {path.name: path.read_bytes() for path in self.release_dir.iterdir()}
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
        after = {path.name: path.read_bytes() for path in self.release_dir.iterdir()}
        self.assertEqual(after, before)
        self.assertFalse(self.release_dir.with_name("release.new").exists())

    def test_main_chooses_the_default_pilots_and_reports_a_failure(self):
        from src.training.release_pilots import main

        folders = ["--source", str(self.user_dir), "--target", str(self.release_dir)]
        write_pilot(self.user_dir, "Yehat", iteration=50)

        with mock.patch("builtins.print"):
            self.assertEqual(main(folders), 0)
        self.assertEqual(self.manifest()["pilots"][0]["iteration"], 50)

        write_pilot(self.user_dir, "Vux").__getitem__(0).write_bytes(b"")
        with (
            mock.patch("src.training.release_pilots.COPY_RETRY_SECONDS", 0),
            mock.patch("sys.stderr"),
            mock.patch("builtins.print"),
        ):
            self.assertEqual(main(folders), 1)


if __name__ == "__main__":
    unittest.main()
