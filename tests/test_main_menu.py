import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from src import main


class MainMenuItemsTests(unittest.TestCase):
    def test_lightweight_smoke_does_not_require_training_dependencies(self):
        script = """
import builtins

real_import = builtins.__import__

def import_without_training_dependencies(name, *args, **kwargs):
    if name in {"numpy", "torch"} or name.startswith(("numpy.", "torch.")):
        raise ModuleNotFoundError(
            f"{name} is excluded from the lightweight build"
        )
    return real_import(name, *args, **kwargs)

builtins.__import__ = import_without_training_dependencies
from src import main
main.TORCH_AVAILABLE = False
assert "Train AI" not in [
    label for label, _callback in main.main_menu_items(training_available=False)
]
raise SystemExit(main.package_smoke_test())
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            environment = os.environ.copy()
            environment["SDL_VIDEODRIVER"] = "dummy"
            environment["SDL_AUDIODRIVER"] = "dummy"
            environment["STARAI_DATA_DIR"] = temp_dir
            result = subprocess.run(
                [sys.executable, "-c", script],
                cwd=os.path.dirname(os.path.dirname(__file__)),
                env=environment,
                capture_output=True,
                text=True,
                check=False,
            )

        self.assertEqual(result.returncode, 0, result.stderr)

    def test_train_ai_is_hidden_when_training_is_unavailable(self):
        labels = [label for label, _ in main.main_menu_items(training_available=False)]

        self.assertNotIn("Train AI", labels)
        self.assertIn("Play Game", labels)

    def test_train_ai_is_shown_when_training_is_available(self):
        labels = [label for label, _ in main.main_menu_items(training_available=True)]

        self.assertIn("Train AI", labels)


class StartupPilotTests(unittest.TestCase):
    def test_startup_loads_every_stored_pilot_after_importing_pytorch(self):
        cache = mock.Mock()
        with (
            mock.patch.object(main, "TORCH_AVAILABLE", True),
            mock.patch.object(main, "wait_with_progress", return_value=object()) as wait,
            mock.patch("src.training.model_loader.game_pilot_cache", return_value=cache),
        ):
            main.preload_pilots(screen=None)

        from src.training import torch_backend

        self.assertIs(wait.call_args.args[1], torch_backend.get_torch)
        cache.refresh.assert_called_once()
        self.assertNotIn("sources", cache.refresh.call_args.kwargs)

    def test_startup_loads_no_pilots_without_pytorch(self):
        cache = mock.Mock()
        for available, torch in ((False, object()), (True, None)):
            with (
                self.subTest(available=available),
                mock.patch.object(main, "TORCH_AVAILABLE", available),
                mock.patch.object(main, "wait_with_progress", return_value=torch),
                mock.patch("src.training.model_loader.game_pilot_cache", return_value=cache),
            ):
                main.preload_pilots(screen=None)

        cache.refresh.assert_not_called()

    def test_a_startup_pilot_failure_leaves_the_game_running(self):
        with (
            mock.patch.object(main, "TORCH_AVAILABLE", True),
            mock.patch.object(main, "wait_with_progress", side_effect=RuntimeError("broken torch")),
            mock.patch("traceback.print_exc"),
        ):
            main.preload_pilots(screen=None)


if __name__ == "__main__":
    unittest.main()
