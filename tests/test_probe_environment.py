"""Offline checks only. Real interpreter and compiler probes are manual."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from work.ppo import probe_environment as probe


class ProbeEnvironmentTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.output = Path(root).resolve() / "performance"
        self.enterContext(patch.object(probe, "OUTPUT", self.output))

    def test_paths_are_private_and_never_overwritten(self):
        for name in ("", ".", "..", "../escape", r"folder\nested", "C:drive"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                probe.new_run(name)
        self.assertFalse(self.output.exists())
        self.assertEqual(probe.new_run("cpu-1"), self.output / "cpu-1")
        with self.assertRaises(FileExistsError):
            probe.new_run("cpu-1")

    def test_process_settings_are_restored_after_a_failed_probe(self):
        def fail(run, device, native):
            self.assertEqual((run, device, native), (self.output / "original", "cpu", False))
            self.assertEqual(Path(os.environ["STARAI_DATA_DIR"]), run / "data")
            self.assertTrue((run / "data").is_dir())
            for key in ("TEMP", "TMP"):
                self.assertEqual(Path(os.environ[key]), run)
            for key in ("SDL_VIDEODRIVER", "SDL_AUDIODRIVER"):
                self.assertEqual(os.environ[key], "dummy")
            raise RuntimeError("simulated import failure")

        before = os.environ.copy()
        args = ["probe_environment", "--run-id", "original", "--device", "cpu"]
        with patch.object(sys, "argv", args), patch.object(probe, "inventory", fail):
            with self.assertRaisesRegex(RuntimeError, "simulated import failure"):
                probe.main()
        self.assertEqual(os.environ.copy(), before)

    def test_native_tools_are_exact_pins_and_opt_in(self):
        native = probe.ROOT / "requirements-native.txt"
        lines = [line for line in native.read_text(encoding="utf-8").splitlines()
                 if line and not line.startswith("#")]
        self.assertCountEqual([line.split("==")[0] for line in lines], ["Cython", "setuptools", "wheel"])
        for line in lines:
            self.assertRegex(line, r"^\w+==\d+\.\d+\.\d+$")
        for name in ("requirements.txt", "requirements-cpuai.txt",
                     "requirements-build.txt", "requirements-build-tools.txt"):
            with self.subTest(name=name):
                text = (probe.ROOT / name).read_text(encoding="utf-8").lower()
                self.assertNotIn(native.name, text)
                self.assertNotIn("cython", text)
