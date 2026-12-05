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

    def drag(self, screen, start, end):
        screen.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=start))
        screen.handle_event(pygame.event.Event(pygame.MOUSEMOTION, pos=end, rel=(0, 0), buttons=(1, 0, 0)))
        screen.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=end))

    def test_ticking_and_ordering_ships_is_saved_on_leaving(self):
        save_schedule(Schedule(ships=("Vux",), turn_iterations=5))
        screen = train_pilots.TrainingScreen(self.surface)
        self.assertEqual(screen.order[0], "Vux")
        self.assertEqual(len(screen.order), len(SHIP_TYPE_CATALOG_ORDER))
        screen.draw()

        yehat = screen.order.index("Yehat")
        self.click(screen, screen._check_rect(yehat).center)
        # Dragged by its handle to the top.
        self.drag(screen, screen._handle_rect(yehat).center, screen._row_rect(0).center)
        self.assertIsNone(screen.dragging)
        screen._back()

        self.assertTrue(screen.finished)
        saved = load_schedule()
        self.assertGreater(yehat, 1)
        self.assertEqual(saved.ships, ("Yehat", "Vux"))
        self.assertEqual(screen.order[:2], ["Yehat", "Vux"])
        self.assertEqual(saved.turn_iterations, 5)

    def test_a_drag_moves_a_ship_to_the_row_under_the_mouse_and_not_while_training(self):
        screen = train_pilots.TrainingScreen(self.surface)
        first = screen.order[0]
        self.drag(screen, screen._handle_rect(0).center, screen._row_rect(3).center)
        self.assertEqual(screen.order.index(first), 3)
        # Past the last row it goes last.
        self.drag(screen, screen._handle_rect(3).center, (10, 10_000))
        self.assertEqual(screen.order[-1], first)
        self.assertEqual(sorted(screen.order), sorted(SHIP_TYPE_CATALOG_ORDER))

        screen.process = FakeProcess()
        before = list(screen.order)
        self.drag(screen, screen._handle_rect(0).center, screen._row_rect(5).center)
        self.assertEqual(screen.order, before)
        screen.process = None

    def test_the_box_above_the_ticks_ticks_every_ship_or_none(self):
        save_schedule(Schedule(ships=("Vux",)))
        screen = train_pilots.TrainingScreen(self.surface)
        self.click(screen, screen._check_all_rect().center)
        self.assertTrue(all(screen.included.values()))
        screen.draw()
        self.click(screen, screen._check_all_rect().center)
        self.assertFalse(any(screen.included.values()))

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

    def test_the_status_line_fits_the_latest_log_line_to_its_width(self):
        font = pygame.font.SysFont(None, 20)

        def measure(text):
            return font.size(text)[0]

        width = measure("x" * 30)
        self.assertEqual(train_pilots.fit_text("short", width, measure), "short")
        cut = train_pilots.fit_text("y" * 100, width, measure)
        self.assertTrue(cut.endswith("..."))
        self.assertLessEqual(measure(cut), width)
        self.assertGreater(len(cut), 10)

    def test_durations_read_in_the_largest_sensible_units(self):
        self.assertEqual(train_pilots.format_duration(45), "45s")
        self.assertEqual(train_pilots.format_duration(12 * 60 + 5), "12m")
        self.assertEqual(train_pilots.format_duration(3 * 3600 + 5 * 60), "3h 05m")
        self.assertEqual(train_pilots.format_duration(2 * 86400 + 4 * 3600 + 59), "2d 4h")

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

    def test_the_state_shows_the_step_and_its_progress(self):
        screen = train_pilots.TrainingScreen(self.surface)
        process = screen.process = FakeProcess()
        process.messages = [
            {"kind": "turn", "ship": "Yehat", "role": "main"},
            {"kind": "status", "ship": "Yehat", "text": "Panel", "done": 340, "total": 1200},
        ]
        screen._poll()
        self.assertEqual(screen._state_label("Yehat")[0], "Panel 340/1,200")
        process.messages = [{"kind": "status", "ship": "Yehat", "text": "Copying", "done": 2, "total": 4}]
        screen._poll()
        self.assertEqual(screen._state_label("Yehat")[0], "Copying 2/4")
        # A new turn forgets the last one's status.
        process.messages = [{"kind": "turn", "ship": "Vux", "role": "exploiter"}]
        screen._poll()
        self.assertEqual(screen._state_label("Vux")[0], "Exploiter")
        screen.draw()
        screen.process = None

    def test_the_totals_count_ticked_ships_and_the_whole_runs_time(self):
        from src.training.ppo.schedule import ShipProgress

        save_schedule(Schedule(ships=("Yehat", "Vux"), target_iterations=100, elapsed_seconds=3 * 3600))
        screen = train_pilots.TrainingScreen(self.surface)
        screen.exploiter_box.is_checked = False
        screen.progress["Yehat"] = ShipProgress("Yehat", "ppo", 40, seconds=40 * 60 + 600, copy_seconds=600)
        screen.progress["Vux"] = ShipProgress("Vux", "copy", 0)
        screen.progress["Spathi"] = ShipProgress("Spathi", "ppo", 30, seconds=1800, copy_seconds=0)
        screen.draw()

        totals = screen._totals()
        self.assertEqual(totals["iterations"], "40/200")
        self.assertEqual(totals["time"], "3h 00m")
        # Yehat: 60 iterations at its 60 s; Vux: a copy at Yehat's 600 s
        # and 100 iterations at the average 60 s.
        self.assertEqual(totals["remaining"], train_pilots.format_duration(60 * 60 + 600 + 100 * 60))
        self.assertEqual(screen._iterations_label("Yehat"), "40/100")
        self.assertEqual(screen._iterations_label("Vux"), "0/100")

    def test_hovering_a_pace_names_the_opponents_it_is_quiet_against(self):
        from src.training.ppo.schedule import ShipProgress

        progress = ShipProgress(
            "Vux", "ppo", 10, pace_p90=18.4, baseline_pace_p90=11.0, pace_limit=15.0,
            pace_longest=(("Arilou", 19.0, 9.5),), pace_quieter=(("Arilou", 3, 1, 8),),
        )
        details = train_pilots.pace_details(progress)
        self.assertIn("Arilou 19.0s (9.5)", details)
        self.assertIn("Arilou 3/8 (1)", details)
        self.assertEqual(train_pilots.pace_details(ShipProgress("Vux")), "")
        screen = train_pilots.TrainingScreen(self.surface)
        screen.progress["Vux"] = progress
        cell = screen._cell_rect(screen.order.index("Vux"), "pace")
        with mock.patch("pygame.mouse.get_pos", return_value=cell.center):
            screen.draw()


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
        # The log is also a file, and the time spent adds up in the schedule.
        from src.training.ppo.schedule import log_path

        self.assertIn("No ships are scheduled.", log_path(schedule_file).read_text(encoding="utf-8"))
        self.assertGreater(load_schedule(schedule_file).elapsed_seconds, 0.0)


if __name__ == "__main__":
    unittest.main()
