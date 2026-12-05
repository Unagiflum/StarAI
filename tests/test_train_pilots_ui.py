"""The pilot-training screen (spec D7) without starting training."""

import os
import queue
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

import src.const as const
from src.Menus import train_pilots
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER
from src.training.ppo import service
from src.training.ppo.schedule import Schedule, load_schedule, save_schedule


class FakeProcess:
    def __init__(self):
        self.messages = []
        self.alive = True
        self.stop_requested = False

    @property
    def running(self):
        return self.alive

    @property
    def pausing(self):
        return self.stop_requested and self.alive

    def pause(self):
        self.stop_requested = True

    def poll(self):
        found, self.messages = self.messages, []
        return found

    def join(self, timeout=None):
        pass


class TrainingScreenTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        for name, value in (("USER_DATA_ROOT", root), ("MODELS_PATH", root / "models")):
            patcher = mock.patch.object(const, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        # Other test modules set pygame up when imported: leave it running.
        pygame.init()
        self.surface = pygame.display.set_mode((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))

    def click(self, screen, position):
        screen.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=position))

    def test_ticking_and_ordering_ships_is_saved_on_leaving(self):
        save_schedule(Schedule(ships=("Vux",), turn_minutes=5.0))
        screen = train_pilots.TrainingScreen(self.surface)
        self.assertEqual(screen.order[0], "Vux")
        self.assertEqual(len(screen.order), len(SHIP_TYPE_CATALOG_ORDER))
        screen.draw()

        yehat = screen.order.index("Yehat")
        self.click(screen, screen._check_rect(yehat).center)
        self.click(screen, screen._move_rects(yehat)[0].center)
        screen._back()

        self.assertTrue(screen.finished)
        saved = load_schedule()
        self.assertGreater(yehat, 1)
        self.assertEqual(saved.ships, ("Vux", "Yehat"))
        self.assertEqual(screen.order[yehat - 1], "Yehat")
        self.assertEqual(saved.turn_minutes, 5.0)

    def test_clicking_the_ship_header_sorts_the_turn_order_by_name_ticked_ships_first(self):
        save_schedule(Schedule(ships=("Vux", "Arilou", "Yehat")))
        screen = train_pilots.TrainingScreen(self.surface)
        unticked = [ship for ship in SHIP_TYPE_CATALOG_ORDER if ship not in ("Vux", "Arilou", "Yehat")]
        header = screen._header_rect("ship").center

        self.click(screen, header)
        self.assertEqual(screen.order, ["Arilou", "Vux", "Yehat", *sorted(unticked, key=str.lower)])
        self.assertLess(screen.order.index("Melnorme"), screen.order.index("Mmrnmrhm"))

        self.click(screen, header)
        self.assertEqual(screen.order, ["Yehat", "Vux", "Arilou", *sorted(unticked, key=str.lower, reverse=True)])

        # Not while training runs, like the arrows.
        screen.process = FakeProcess()
        self.click(screen, header)
        self.assertEqual(screen.order[0], "Yehat")
        screen.process = None

        screen._back()
        self.assertEqual(load_schedule().ships, ("Yehat", "Vux", "Arilou"))

    def test_a_long_path_in_the_log_is_split_to_fit(self):
        font = pygame.font.SysFont(None, 20)

        def measure(text):
            return font.size(text)[0]

        width = measure("x" * 30)
        path = r"C:\Users\Someone\AppData\Local\StarAI\models_backup\Yehat-01_20261205-021337"
        lines = train_pilots.wrap_line(f"21:00 Moved the old Yehat-01 to {path}", width, measure)

        self.assertTrue(all(measure(line) <= width for line in lines))
        start = next(index for index, line in enumerate(lines) if line.startswith("C:"))
        self.assertEqual("".join(lines[start:]), path)
        self.assertTrue(all(line.endswith("\\") for line in lines[start:-1]))
        # No slash to split at: it fills each line.
        lines = train_pilots.wrap_line("y" * 100, width, measure)
        self.assertEqual("".join(lines), "y" * 100)
        self.assertTrue(all(measure(line) <= width for line in lines))
        self.assertEqual(train_pilots.wrap_line("short words wrap as before", width, measure), ["short words wrap as before"])
        self.assertEqual(train_pilots.wrap_line("", width, measure), [""])

    def test_nothing_starts_without_ships(self):
        screen = train_pilots.TrainingScreen(self.surface)
        with mock.patch.object(service, "TrainingProcess") as process:
            screen._start_or_pause()

        process.assert_not_called()
        self.assertIn("Tick the ships", screen.log_lines[-1])

    def test_leaving_while_training_pauses_first_and_leaves_once_stopped(self):
        screen = train_pilots.TrainingScreen(self.surface)
        process = screen.process = FakeProcess()
        process.messages = [
            {"kind": "turn", "ship": "Yehat", "role": "main"},
            {"kind": "log", "text": "21:00 Yehat's turn: copy, iteration 0"},
        ]
        screen._poll()
        self.assertEqual(screen._state_label("Yehat")[0], "Copying")
        screen.draw()

        screen._back()
        self.assertTrue(process.stop_requested)
        self.assertFalse(screen.finished)
        self.assertEqual(screen._state_label("Yehat")[0], "Copying...")

        process.messages = [{"kind": "stopped", "error": None}]
        process.alive = False
        screen._poll()

        self.assertTrue(screen.finished)
        self.assertIsNone(screen.process)
        self.assertIn("Training paused.", screen.log_lines)


    def test_pace_shows_pilot_and_baseline_and_turns_red_only_when_fleeing(self):
        from src.UI import ui
        from src.training.ppo.schedule import ShipProgress

        screen = train_pilots.TrainingScreen(self.surface)

        def label(pilot, baseline, limit=15.0):
            return screen._pace_label(
                ShipProgress("Vux", "ppo", 10, pace_p90=pilot, baseline_pace_p90=baseline, pace_limit=limit)
            )

        self.assertEqual(label(7.9, 6.2), ("7.9s (6.2)", ui.WHITE))
        self.assertEqual(label(18.4, 11.0), ("18.4s (11.0)", ui.RED))
        # Over the limit but no quieter than the baseline: the ship is slow.
        self.assertEqual(label(18.0, 19.0)[1], ui.WHITE)
        self.assertIsNone(screen._pace_label(ShipProgress("Vux", "ppo", 10)))
        screen.progress["Vux"] = ShipProgress("Vux", "ppo", 10, pace_p90=18.4, baseline_pace_p90=11.0, pace_limit=15.0)
        with mock.patch("pygame.mouse.get_pos", return_value=screen._header_rect("pace").center):
            screen.draw()


class ServiceTests(unittest.TestCase):
    def test_an_empty_schedule_reports_and_stops(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        schedule_file = root / "pilot_training.json"
        save_schedule(Schedule(), schedule_file)
        messages = queue.Queue()

        with mock.patch("src.training.windows_qos.request_current_process_below_normal_priority"):
            service.run_schedule(str(schedule_file), str(root / "bundled"), str(root / "models"), messages, None, 1)

        found = []
        while not messages.empty():
            found.append(messages.get())
        self.assertIn("No ships are scheduled.", found[0]["text"])
        self.assertEqual(found[-1], {"kind": "stopped", "error": None})


if __name__ == "__main__":
    unittest.main()
