"""The pilot-training screen (spec D7) without starting training."""

import os
import queue
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

import src.const as const
from src.Menus import pilot_pacing, train_pilots
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER
from src.training.ppo import service
from src.training.ppo import session as training_session
from src.training.ppo.damage_rewards import DamageRewards
from src.training.ppo.schedule import ExploiterSettings, Schedule, ShipProgress, load_schedule, save_schedule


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
        # No Default pilots (spec D12): the real ones, in the git-ignored
        # pilots/release, are whatever this machine last released.
        for name, value in (
            ("USER_DATA_ROOT", root), ("MODELS_PATH", root / "models"), ("DEFAULT_PILOTS_PATH", root / "release"),
        ):
            patcher = mock.patch.object(const, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        # Each test has the game's training session to itself.
        patcher = mock.patch.object(training_session, "_session", training_session.TrainingSession())
        patcher.start()
        self.addCleanup(patcher.stop)
        # Starting with a fake process mustn't leave an exit hook waiting on it.
        patcher = mock.patch.object(training_session.atexit, "register")
        patcher.start()
        self.addCleanup(patcher.stop)
        # Other test modules set pygame up when imported: leave it running.
        pygame.init()
        self.surface = pygame.display.set_mode((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))

    def click(self, screen, position):
        screen.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=position))

    def confirm(self, screen):
        dialog = screen.dialog
        self.assertEqual(dialog.focus.focus, "cancel")
        self.click(screen, dialog.confirm_button.rect.center)
        self.assertIs(screen.dialog, dialog)
        self.assertEqual(dialog.focus.focus, "confirm")
        self.click(screen, dialog.confirm_button.rect.center)

    def drag(self, screen, start, end):
        screen.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=start))
        screen.handle_event(pygame.event.Event(pygame.MOUSEMOTION, pos=end, rel=(0, 0), buttons=(1, 0, 0)))
        screen.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=end))

    def test_tab_traverses_active_controls_and_follows_a_ship_through_sorting(self):
        screen = train_pilots.TrainingScreen(self.surface)
        def press(key, mod=0):
            screen.handle_event(pygame.event.Event(pygame.KEYDOWN, key=key, mod=mod))
        with mock.patch("pygame.mouse.set_pos") as warp, mock.patch("pygame.mouse.set_visible") as visible:
            press(pygame.K_TAB, pygame.KMOD_SHIFT)
            self.assertIs(screen.focus.target, screen.back_button)
            press(pygame.K_TAB)
            self.assertEqual(screen.focus.target, "check all")
            press(pygame.K_RETURN)
            self.assertTrue(all(screen.included.values()))
            for _ in range(len(screen._control_rects())):
                press(pygame.K_TAB)
                if screen.focus.target == ("check", screen.order[0]):
                    break
            ship = screen.order[0]
            self.assertEqual(screen.focus.target, ("check", ship))
            screen._sort_by("ship")
            self.assertNotEqual(ship, screen.order[0])
            screen.draw()
            press(pygame.K_RETURN)
            self.assertFalse(screen.included[ship])
            self.assertTrue(screen.included[screen.order[0]])
            warp.assert_not_called()
            visible.assert_not_called()

    def test_slider_keys_local_wheel_and_disabled_controls(self):
        screen = train_pilots.TrainingScreen(self.surface)
        slider = screen.turn_slider
        screen._update_enabled()
        self.click(screen, slider.get_handle_rect().center)
        screen.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=slider.rect.center))
        start = slider.value
        screen.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT))
        self.assertEqual(slider.value, start + 1)
        screen.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, y=-1, pos=slider.rect.center))
        self.assertEqual(slider.value, start)
        screen.handle_event(pygame.event.Event(pygame.MOUSEMOTION, pos=slider.rect.center))
        screen.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=4, pos=screen.start_button.rect.center))
        self.assertEqual(slider.value, start)
        self.click(screen, screen.pace_off_rect.center)
        screen._update_enabled()
        self.assertNotIn(screen.pace_slider, screen._control_rects())
        self.assertNotIn(screen.cost_slider, screen._control_rects())

    def test_losing_window_focus_releases_both_kinds_of_drag(self):
        screen = train_pilots.TrainingScreen(self.surface)
        slider = screen.turn_slider
        for rect in (slider.get_handle_rect(), screen._handle_rect(0)):
            self.click(screen, rect.center)
            self.assertTrue(slider.dragging or screen.dragging is not None)
            screen.handle_event(pygame.event.Event(pygame.WINDOWFOCUSLOST))
            self.assertFalse(slider.dragging)
            self.assertIsNone(screen.dragging)

    def test_modern_and_legacy_events_for_one_wheel_notch_advance_only_once(self):
        screen = train_pilots.TrainingScreen(self.surface)
        slider = screen.turn_slider
        start = slider.value
        events = [
            pygame.event.Event(pygame.MOUSEWHEEL, y=1, pos=slider.rect.center),
            pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=4, pos=slider.rect.center),
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE),
        ]
        with mock.patch("pygame.event.get", side_effect=[events]):
            screen.run()
        self.assertEqual(slider.value, start + 1)

    def test_only_left_click_activates_training_buttons_and_right_click_dismisses_dialogs(self):
        screen = train_pilots.TrainingScreen(self.surface)
        screen.included[screen.order[0]] = True
        screen._update_enabled()
        with mock.patch.object(screen.start_button, "callback") as start:
            for button in (2, 3, 4, 5):
                for control in (screen.start_button, screen.back_button):
                    screen.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=button, pos=control.rect.center))
            start.assert_not_called()
            self.assertFalse(screen.finished)
            self.click(screen, screen.start_button.rect.center)
            start.assert_called_once()
        for rect in (screen._ship_button_rect(0), screen._exploiter_button_rect(), screen.clear_button.rect):
            self.click(screen, rect.center)
            self.assertIsNotNone(screen.dialog)
            screen.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=rect.center))
            self.assertIsNone(screen.dialog)
        self.assertTrue(screen.included[screen.order[0]])

    def test_ticking_and_ordering_ships_is_saved_on_leaving(self):
        save_schedule(Schedule(ships=("Vux",), turn_iterations=5))
        screen = train_pilots.TrainingScreen(self.surface)
        alphabetical = sorted(SHIP_TYPE_CATALOG_ORDER, key=str.lower)
        self.assertEqual(screen.order, alphabetical)
        screen.draw()

        yehat = screen.order.index("Yehat")
        self.click(screen, screen._check_rect(yehat).center)
        self.assertEqual(screen.order, alphabetical)
        # Dragged by its handle to the top.
        self.drag(screen, screen._handle_rect(yehat).center, screen._row_rect(0).center)
        self.assertIsNone(screen.dragging)
        screen._back()

        self.assertTrue(screen.finished)
        saved = load_schedule()
        self.assertGreater(yehat, 1)
        self.assertEqual(saved.ships, ("Yehat", "Vux"))
        self.assertEqual(screen.order[0], "Yehat")
        self.assertEqual(saved.turn_iterations, 5)
        again = train_pilots.TrainingScreen(self.surface)
        self.assertEqual(again.order, alphabetical)
        self.assertEqual(again._plan().ships, ("Vux", "Yehat"))

    def test_a_drag_moves_a_ship_to_the_row_under_the_mouse_and_not_while_training(self):
        screen = train_pilots.TrainingScreen(self.surface)
        first = screen.order[0]
        self.drag(screen, screen._handle_rect(0).center, screen._row_rect(3).center)
        self.assertEqual(screen.order.index(first), 3)
        # Past the last row it goes last.
        self.drag(screen, screen._handle_rect(3).center, (10, 10_000))
        self.assertEqual(screen.order[-1], first)
        self.assertEqual(sorted(screen.order), sorted(SHIP_TYPE_CATALOG_ORDER))

        screen.session.process = FakeProcess()
        before = list(screen.order)
        self.drag(screen, screen._handle_rect(0).center, screen._row_rect(5).center)
        self.assertEqual(screen.order, before)
        screen.session.process = None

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

        # Entering without a run shows A-Z with ticks mixed in. A click
        # reverses that visible order and brings checked ships to the top.
        self.click(screen, header)
        self.assertEqual(screen.order, ["Yehat", "Vux", "Arilou", *sorted(unticked, key=str.lower, reverse=True)])
        self.click(screen, header)
        self.assertEqual(screen.order, ["Arilou", "Vux", "Yehat", *sorted(unticked, key=str.lower)])
        self.assertLess(screen.order.index("Melnorme"), screen.order.index("Mmrnmrhm"))

        self.click(screen, header)
        self.assertEqual(screen.order, ["Yehat", "Vux", "Arilou", *sorted(unticked, key=str.lower, reverse=True)])

        screen._back()
        self.assertEqual(load_schedule().ships, ("Yehat", "Vux", "Arilou"))

    def test_numeric_headers_sort_each_group_by_the_displayed_measure(self):
        from src.training.ppo.schedule import ShipProgress

        ships = ("Vux", "Arilou", "Yehat")
        run = Schedule(ships=ships).start_run({})
        save_schedule(replace(run, seconds=dict(zip(ships, (100, 200, 20)))))
        screen = train_pilots.TrainingScreen(self.surface)
        for ship, mean, gain, pool, pace, seconds in (
            ("Vux", 3, -1, 0, 2, 200),
            ("Arilou", 1, 1, 2, 3, 100),
            ("Yehat", 2, 0, -2, 1, 300),
            ("Spathi", 0, 2, 1, 4, 200),
            ("Orz", 4, None, 3, 5, 300),
        ):
            screen.progress[ship] = ShipProgress(
                ship, "ppo", 10, dealt_mean=mean, dealt_difference=gain, panel={"pool_newer": pool},
                pace_p90=pace, baseline_pace_p90=10 - pace, seconds=seconds,
            )
        for column, expected in (
            ("dealt", ["Arilou", "Yehat", "Vux"]),
            ("difference", ["Vux", "Yehat", "Arilou"]),
            ("panel", ["Yehat", "Vux", "Arilou"]),
            ("pace", ["Yehat", "Vux", "Arilou"]),
            ("time", ["Yehat", "Vux", "Arilou"]),
            ("remaining", ["Arilou", "Vux", "Yehat"]),
        ):
            with self.subTest(column=column):
                self.click(screen, screen._clock_rect().center)
                button = screen._sort_button_rect(column)
                self.click(screen, button.center)
                self.assertEqual(screen.order[:3], expected)
                _, keys = screen._table_data(screen._plan())
                self.assertEqual(screen._sorting(keys[column]), 1)
                if column == "dealt":
                    self.assertEqual(screen.order[3:5], ["Spathi", "Orz"])
                self.click(screen, button.center)
                self.assertEqual(screen.order[:3], expected[::-1])
                self.assertEqual(screen._sorting(keys[column]), -1)
                if column == "dealt":
                    self.assertEqual(screen.order[3:5], ["Orz", "Spathi"])
                self.assertEqual(screen._plan().ships, ships)

    def test_sort_uses_visible_precision_and_keeps_blanks_last_as_results_change(self):
        save_schedule(Schedule(ships=("Vux", "Yehat", "Orz", "Arilou")).start_run({}))
        screen = train_pilots.TrainingScreen(self.surface)
        for ship, value in (("Vux", 1.504), ("Yehat", 1.501), ("Arilou", 0.0)):
            screen.progress[ship] = replace(screen.progress[ship], dealt_mean=value)
        button = screen._sort_button_rect("dealt")
        self.click(screen, button.center)
        self.assertEqual(screen.order[:4], ["Arilou", "Vux", "Yehat", "Orz"])
        self.click(screen, button.center)
        self.assertEqual(screen.order[:4], ["Vux", "Yehat", "Arilou", "Orz"])
        screen.progress["Yehat"] = replace(screen.progress["Yehat"], dealt_mean=4.0)
        screen.draw()
        self.assertEqual(screen.order[:4], ["Vux", "Yehat", "Arilou", "Orz"])
        _, keys = screen._table_data(screen._plan())
        for column in ("dealt", "difference", "time"):
            self.assertEqual(screen._sorting(keys[column]), 0)

    def test_signed_zero_sorts_by_sign_and_keeps_equal_displayed_scores_stable(self):
        ships = ("Vux", "Orz", "Yehat", "Arilou")
        save_schedule(Schedule(ships=ships).start_run({}))
        screen = train_pilots.TrainingScreen(self.surface)
        for ship, value in zip(ships, (0.004, -0.001, 0.0, -0.004)):
            screen.progress[ship] = replace(
                screen.progress[ship], dealt_mean=1.0, dealt_difference=value, panel={"pool_newer": value},
            )
        for column in ("difference", "panel"):
            with self.subTest(column=column):
                self.click(screen, screen._clock_rect().center)
                button = screen._sort_button_rect(column)
                _, keys = screen._table_data(screen._plan())
                self.assertEqual(screen._sorting(keys[column]), 0)
                self.click(screen, button.center)
                self.assertEqual(screen.order[:4], ["Orz", "Arilou", "Vux", "Yehat"])
                self.assertEqual(screen._sorting(keys[column]), 1)
                self.click(screen, button.center)
                self.assertEqual(screen.order[:4], ["Vux", "Yehat", "Orz", "Arilou"])
                self.assertEqual(screen._sorting(keys[column]), -1)

    def test_sort_triangles_are_smooth_centred_and_mirrored(self):
        screen = train_pilots.TrainingScreen(self.surface)
        button = screen._sort_button_rect("ship")
        width, gap = screen._sort_arrow_size()
        left = screen._header_rect("ship").right + gap
        background = train_pilots.SORT_BUTTON_COLORS[0]

        def indicator(direction):
            values = {ship: i * direction for i, ship in enumerate(screen.order)}
            screen._draw_sort_button("ship", values, (-1, -1))
            rows = []
            for y in range(button.top + 1, button.bottom - 1):
                row = [self.surface.get_at((x, y))[:3] for x in range(left, left + width)]
                self.assertEqual(row, row[::-1])
                self.assertEqual(self.surface.get_at((left + width, y))[:3], background)
                if any(pixel != background for pixel in row):
                    rows.append(row)
            # The antialiased edges have shades between the fill and background.
            self.assertGreater(len({pixel for row in rows for pixel in row}), 2)
            return rows

        up = indicator(1)
        self.assertEqual(indicator(-1), up[::-1])
        self.assertGreater(up[0].count(background), up[-1].count(background))
        pair = indicator(0)
        self.assertEqual(pair, pair[::-1])
        self.assertGreater(pair[0].count(background), pair[len(pair) // 2].count(background))
        for x in range(left, left + width):
            self.assertEqual(self.surface.get_at((x, button.centery))[:3], background)

    def test_schedule_button_is_disabled_only_when_the_whole_list_matches(self):
        save_schedule(Schedule(ships=("Vux",)).start_run({}))
        sounds = mock.Mock()
        screen = train_pilots.TrainingScreen(self.surface, menu_sound_manager=sounds)
        clock = screen._clock_rect()
        ship = screen._sort_button_rect("ship")
        self.assertEqual(clock.left, screen._check_rect(0).left)
        self.assertEqual(clock.right + 4, ship.left)
        self.assertEqual((clock.top, clock.bottom), (ship.top, ship.bottom))

        def draw(mouse):
            screen._draw_clock(mouse)
            return pygame.image.tobytes(self.surface.subsurface(clock), "RGB")

        original = list(screen.order)
        disabled = draw((-1, -1))
        self.assertEqual(draw(clock.center), disabled)
        self.click(screen, clock.center)
        sounds.play_sound.assert_not_called()

        # With just one scheduled ship, only the unticked rows move.
        self.click(screen, ship.center)
        self.assertEqual(screen.order, ["Vux", *reversed(original[1:])])
        self.assertNotEqual(draw((-1, -1)), draw(clock.center))
        sounds.reset_mock()
        self.click(screen, clock.center)
        self.assertEqual(screen.order, original)
        self.assertEqual(draw(clock.center), disabled)
        self.click(screen, clock.center)
        sounds.play_sound.assert_called_once_with(train_pilots.ui.SUCCESS_SOUND)

    def test_clock_and_reentry_restore_run_order_and_sorting_preserves_numbers(self):
        ships = ("Vux", "Yehat", "Arilou")
        save_schedule(Schedule(ships=ships).start_run({}))
        screen = train_pilots.TrainingScreen(self.surface)
        screen.session.process = FakeProcess()
        original = list(screen.order)
        self.assertEqual(original[:3], list(ships))
        self.assertEqual(original[3:], sorted(original[3:], key=str.lower))
        self.assertTrue(screen._clock_rect().contains(screen._check_all_rect()))
        for _ in range(2):
            self.click(screen, screen._sort_button_rect("ship").center)
            with mock.patch.object(screen, "_text", wraps=screen._text) as draw:
                screen.draw()
            labels = [call.args[0] for call in draw.call_args_list if call.args[1] == "ship"]
            self.assertEqual(labels[:3], [" 3. Arilou", " 1. Vux", " 2. Yehat"])
            self.assertEqual(labels[-2:], ["    Exploiter", "Total"])
            self.assertEqual(screen._plan().ships, ships)
            self.assertEqual(train_pilots.TrainingScreen(self.surface).order, original)
            for _ in range(2):
                self.click(screen, screen._clock_rect().center)
                self.assertEqual(screen.order, original)
        screen.session.process = None
        self.click(screen, screen._sort_button_rect("ship").center)
        screen._back()
        self.assertEqual(load_schedule().ships, ships)
        self.assertEqual(train_pilots.TrainingScreen(self.surface).order, original)
        screen._clear()
        self.assertEqual(screen.order, sorted(SHIP_TYPE_CATALOG_ORDER, key=str.lower))

    def test_run_control_reuses_one_button_from_selection_through_completion(self):
        screen = train_pilots.TrainingScreen(self.surface)
        button = screen.start_button
        rect = button.rect.copy()

        def check(text, enabled=True):
            screen.draw()
            self.assertEqual((button.text, button.enabled, button.rect), (text, enabled, rect))
            if enabled:
                expected = train_pilots.PAUSE_COLORS[0] if text == "Pause" else train_pilots.ui.OK_GREEN
                self.assertEqual(button.bg_color, expected)

        check("Start", False)
        original = list(screen.order)
        for ship in ("Yehat", "Vux", "Vux", "Arilou"):
            self.click(screen, screen._check_rect(original.index(ship)).center)
            self.assertEqual(screen.order, original)
        check("Start")
        with mock.patch.object(service, "TrainingProcess", return_value=FakeProcess()):
            self.click(screen, rect.center)
        self.assertEqual(screen.order[:2], ["Arilou", "Yehat"])
        self.assertEqual(screen._plan().ships, ("Arilou", "Yehat"))
        check("Pause")
        self.click(screen, screen._sort_button_rect("ship").center)
        self.click(screen, rect.center)
        check("Pausing...", False)
        screen.session.process.alive = False
        screen._poll()
        check("Resume")
        with mock.patch.object(service, "TrainingProcess", return_value=FakeProcess()):
            self.click(screen, rect.center)
        check("Pause")
        self.assertEqual(screen.order[:2], ["Yehat", "Arilou"])
        self.assertEqual(screen._plan().ships, ("Arilou", "Yehat"))
        save_schedule(replace(load_schedule(), finished=True))
        screen.session.process.alive = False
        screen._poll()
        check("Start")
        self.assertEqual(screen._plan().ships, ("Arilou", "Yehat"))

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

    def test_time_left_counts_down_but_waits_for_the_next_save(self):
        from src.training.ppo.schedule import Estimate

        estimate = Estimate(remaining=600.0, step=60.0)
        self.assertEqual(train_pilots.counted_down(estimate, 0), 600.0)
        self.assertEqual(train_pilots.counted_down(estimate, 45), 555.0)
        # A step that runs over its estimate holds at what follows it.
        self.assertEqual(train_pilots.counted_down(estimate, 90), 540.0)
        self.assertEqual(train_pilots.counted_down(Estimate(0.0, 0.0), 10), 0.0)

    def test_nothing_starts_without_ships(self):
        screen = train_pilots.TrainingScreen(self.surface)
        with mock.patch.object(service, "TrainingProcess") as process:
            screen._start_or_pause()

        process.assert_not_called()
        self.assertIn("Check the ships", screen.log_lines[-1])

    def test_leaving_while_training_leaves_it_running_and_coming_back_finds_it(self):
        save_schedule(Schedule(ships=("Yehat",)).start_run({"Yehat": 0}))
        screen = train_pilots.TrainingScreen(self.surface)
        process = screen.session.process = FakeProcess()
        process.messages = [
            {"kind": "turn", "ship": "Yehat", "role": "main"},
            {"kind": "log", "text": "21:00 Yehat's turn: copy, iteration 0"},
        ]
        screen._poll()
        self.assertEqual(screen._state_label("Yehat")[0], "Copying")
        with (
            mock.patch.object(screen.session, "poll") as poll,
            mock.patch.object(train_pilots, "draw_training_cue", wraps=train_pilots.draw_training_cue) as draw_cue,
        ):
            screen.draw()
        draw_cue.assert_called_once_with(self.surface, session=screen.session)
        poll.assert_not_called()

        with mock.patch.object(train_pilots, "save_schedule") as saved:
            screen._back()
        # It leaves at once, training on; the training saves the schedule.
        self.assertTrue(screen.finished)
        self.assertFalse(process.stop_requested)
        saved.assert_not_called()
        session = training_session.current()
        self.assertEqual(session.cue(), ("Training:", "Yehat"))

        # Back on the screen, it shows the turn under way and the log so far.
        again = train_pilots.TrainingScreen(self.surface)
        self.assertTrue(again.running)
        self.assertEqual(again._state_label("Yehat")[0], "Copying")
        self.assertIn("21:00 Yehat's turn: copy, iteration 0", again.log_lines)
        again._start_or_pause()
        self.assertTrue(process.stop_requested)
        self.assertEqual(again._state_label("Yehat")[0], "Copying")

        process.messages = [{"kind": "stopped", "error": None}]
        process.alive = False
        again._poll()
        self.assertFalse(again.finished)
        self.assertIsNone(session.process)
        self.assertIn("Training paused.", again.log_lines)
        self.assertIsNone(session.cue())

    def test_backend_readout_tracks_actual_coverage_device_and_fallback(self):
        from src.training.ppo import identity, native_manifest

        screen = train_pilots.TrainingScreen(self.surface)
        process = screen.session.process = FakeProcess()
        messages = queue.Queue()
        lines = []
        pool = mock.Mock()

        def poll():
            while not messages.empty():
                process.messages.append(messages.get())
            screen._poll()

        with mock.patch.object(identity, "loaded") as loaded:
            loaded.return_value.simulation = {"dependencies": {native_manifest.DLL: "fixture-hash"}}
            service.report_backend(pool, "cuda", lines.append, messages)
            poll()
            self.assertEqual(screen.session.device, "CUDA")
            self.assertIn(f"ABI {native_manifest.ABI}", lines[-1])
            self.assertIn("fixture-hash", lines[-1])
            self.assertEqual(screen._simulation_label(), ("C++ ready", train_pilots.ui.WHITE))
            pool.on_coverage(native=200, scripted=0, python=0)
            poll()
            self.assertEqual(screen._simulation_label(), ("C++ (100% native)", train_pilots.ui.BRIGHT_GREEN))
            pool.on_coverage(native=282, scripted=6, python=12)
            poll()
            self.assertEqual(screen._simulation_label(), ("Hybrid (94% native)", train_pilots.HEADING_COLOR))
            screen.draw()
            mouse = (screen.table_left + 1, screen.table_top // 2 - 2)
            self.assertIn("6 C++ with Python decisions", screen._draw_backends(mouse)[0])
            pool.on_coverage(native=0, scripted=0, python=10)
            poll()
            self.assertEqual(screen._simulation_label(), ("Python (0% native)", train_pilots.HEADING_COLOR))
            pool.accelerator = None
            loaded.return_value.fallback = "accelerator DLL missing"
            service.report_backend(pool, "cpu", lines.append, messages)
            poll()
            self.assertIn("WARNING", lines[-1])
            self.assertIn("accelerator DLL missing", lines[-1])
            self.assertEqual(screen._simulation_label(), ("Python (fallback)", train_pilots.ui.RED))
            self.assertEqual(screen.session.device, "CPU")
            self.assertEqual(screen._draw_backends(mouse)[0], "accelerator DLL missing")
            self.assertEqual(screen.session.coverage, (0, 0, 0))

    def test_backend_labels_align_colons_and_color_only_the_values(self):
        screen = train_pilots.TrainingScreen(self.surface)
        screen.session.process = FakeProcess()
        screen.session.coverage = (10, 0, 0)
        white, green = train_pilots.ui.WHITE, train_pilots.ui.BRIGHT_GREEN
        for device, color in (("CUDA", green), ("CPU", white)):
            with self.subTest(device=device):
                screen.session.device = device
                font = mock.Mock(wraps=screen.font)
                target = mock.Mock(wraps=self.surface)
                with mock.patch.object(screen, "font", font), mock.patch.object(screen, "screen", target):
                    screen._draw_backends((-1, -1))
                self.assertEqual([call.args for call in font.render.call_args_list], [
                    ("Simulation:", True, white), ("C++ (100% native)", True, green),
                    ("Learning:", True, white), (device, True, color),
                ])
                blits = [call.args for call in target.blit.call_args_list]
                simulation, value, learning, learner = [surface.get_rect(topleft=pos) for surface, pos in blits]
                self.assertEqual(simulation.right, learning.right)
                self.assertEqual(value.left, learner.left)
                self.assertGreater(value.left, simulation.right)
                self.assertIn("10 C++ fights", screen._draw_backends(value.center)[0])

    def test_the_state_shows_the_step_and_its_progress(self):
        # A run of 200 in turns of 10 has exploiter phases after 20 and 130.
        # 2 phases x 2 ships x 14 iterations. The Vux's is the phase's second.
        schedule = Schedule(ships=("Yehat", "Vux"), turn_iterations=10, run_iterations=200)
        schedule = replace(schedule.start_run({"Yehat": 0, "Vux": 0}), phase=True, exploiter_index=1)
        save_schedule(schedule)
        screen = train_pilots.TrainingScreen(self.surface)
        process = screen.session.process = FakeProcess()
        process.messages = [
            {"kind": "turn", "ship": "Yehat", "role": "main"},
            {"kind": "status", "ship": "Yehat", "text": "Panel", "done": 340, "total": 1200},
        ]
        screen._poll()
        self.assertEqual(screen._state_label("Yehat")[0], "Panel 340/1200")
        process.messages = [{"kind": "status", "ship": "Yehat", "text": "Copying", "done": 2, "total": 4}]
        screen._poll()
        self.assertEqual(screen._state_label("Yehat")[0], "Copying 2/4")
        # An exploiter trains on the exploiters' row, not its ship's.
        process.messages = [
            {"kind": "turn", "ship": "Vux", "role": "exploiter", "seconds": 0.0},
            {"kind": "status", "ship": "Vux", "text": "Simulating", "iteration": 4, "done": 30, "total": 300},
        ]
        screen._poll()
        self.assertEqual(screen._state_label("Vux")[0], "Waiting")
        (name, color), (state, _state_color), iterations = screen._exploiter_labels()
        # State names the ship and the iteration under way; Run Iterations
        # count the Yehat's 14 and the Vux's 4 done, of 56.
        self.assertEqual((name, state, iterations), ("Exploiter", "Vux 5/14 Simulating", "18/56"))
        self.assertEqual(color, train_pilots.ui.WHITE)
        screen.draw()
        # The exploiters' row, training, is outlined; the Yehat's isn't.
        exploiter_row = screen._exploiter_rect()
        yehat_row = screen._row_rect(screen.order.index("Yehat"))
        self.assertEqual(self.surface.get_at(exploiter_row.midtop)[:3], train_pilots.ACTIVE_BORDER)
        self.assertNotEqual(self.surface.get_at(yehat_row.midtop)[:3], train_pilots.ACTIVE_BORDER)
        for x in screen.column_boundaries.values():
            self.assertEqual(self.surface.get_at((x, exploiter_row.top))[:3], train_pilots.ACTIVE_BORDER)
        process.messages = [{"kind": "status", "ship": "Vux", "text": "Checking", "done": 2, "total": 8}]
        screen._poll()
        self.assertEqual(screen._exploiter_counts(schedule), (28, 56))
        screen.session.process = None
        self.assertEqual(screen._exploiter_labels()[0][0], "Exploiter")

    def test_a_bar_beside_the_state_heading_shows_the_step_under_way(self):
        save_schedule(Schedule(ships=("Yehat", "Vux"), turn_iterations=10, run_iterations=200).start_run(
            {"Yehat": 0, "Vux": 0}
        ))
        screen = train_pilots.TrainingScreen(self.surface)
        bar = screen._step_bar_rect()
        # It sits just past the heading, short of the column's end, inside
        # the heading row.
        self.assertGreater(bar.left, screen._header_rect("state").right)
        self.assertLess(bar.right, screen.right_edges["state"])
        self.assertTrue(screen._row_rect(-1).contains(bar))
        self.assertGreater(bar.width, 4 * bar.height)

        def filled(at):
            x = bar.left + train_pilots.STEP_BAR_INSET + round(at * (bar.width - 2 * train_pilots.STEP_BAR_INSET))
            return self.surface.get_at((x, bar.centery))[:3] == train_pilots.STEP_BAR_FILL

        # Not training: no bar.
        screen.draw()
        self.assertIsNone(screen.step_fraction())
        self.assertNotEqual(self.surface.get_at(bar.midtop)[:3], train_pilots.STEP_BAR_BORDER)

        process = screen.session.process = FakeProcess()
        process.messages = [
            {"kind": "turn", "ship": "Yehat", "role": "main"},
            {"kind": "status", "ship": "Yehat", "text": "Simulating", "done": 75, "total": 300},
        ]
        screen._poll()
        self.assertEqual(screen.step_fraction(), 0.25)
        screen.draw()
        # Edged in white like the loading bar, its corners rounded.
        self.assertEqual(self.surface.get_at(bar.midtop)[:3], train_pilots.STEP_BAR_BORDER)
        self.assertNotEqual(self.surface.get_at(bar.topleft)[:3], train_pilots.STEP_BAR_BORDER)
        self.assertTrue(filled(0.2))
        self.assertFalse(filled(0.3))
        self.assertEqual(screen._state_label("Yehat")[0], "Simulating 75/300")
        process.messages = [{"kind": "status", "ship": "Yehat", "text": "Learning", "done": 0, "total": None}]
        screen._poll()
        self.assertEqual(screen._state_label("Yehat")[0], "Learning")
        self.assertIsNone(screen.step_fraction())
        process.messages = [{"kind": "status", "ship": "Yehat", "text": "Learning", "done": 400, "total": 800}]
        screen._poll()
        self.assertEqual(screen._state_label("Yehat")[0], "Learning 400/800")
        self.assertEqual(screen.step_fraction(), 0.5)

        # An exploiter's state counts its iterations; its bar, the fights of
        # the one under way. A new turn starts the bar afresh.
        process.messages = [{"kind": "turn", "ship": "Vux", "role": "exploiter", "seconds": 0.0}]
        screen._poll()
        self.assertIsNone(screen.step_fraction())
        process.messages = [
            {"kind": "status", "ship": "Vux", "text": "Simulating", "iteration": 4, "done": 240, "total": 320},
        ]
        screen._poll()
        self.assertEqual(screen._exploiter_labels()[1][0], "Vux 5/14 Simulating")
        self.assertEqual(screen.step_fraction(), 0.75)
        screen.draw()
        self.assertTrue(filled(0.7))
        self.assertFalse(filled(0.8))
        process.messages = [
            {"kind": "status", "ship": "Vux", "text": "Learning", "iteration": 4, "done": 16, "total": 128},
        ]
        screen._poll()
        self.assertEqual(screen._exploiter_labels()[1][0], "Vux 5/14 Learning")
        self.assertEqual(screen._exploiter_done(), 4)
        self.assertEqual(screen.step_fraction(), 0.125)
        screen.draw()
        self.assertTrue(filled(0.08))
        self.assertFalse(filled(0.2))

        # Training stopped, the bar goes.
        process.alive = False
        process.messages = [{"kind": "stopped", "error": None}]
        screen._poll()
        self.assertIsNone(screen.step_fraction())

    def test_time_remaining_tracks_a_live_turn_through_the_last_panel(self):
        plan = Schedule(ships=("Vux",), run_iterations=10, exploiters=False).start_run({})
        plan = replace(plan, round=1, current="Vux")
        for name, duration in (("Simulating", 10), ("Learning", 20), ("Checking", 5), ("Panel", 9)):
            plan = plan.with_timing("Vux", "main", name, duration)
        save_schedule(plan)
        screen = train_pilots.TrainingScreen(self.surface)
        screen.progress["Vux"] = ShipProgress("Vux", "ppo", 9, seconds=900)
        process = screen.session.process = FakeProcess()
        process.messages = [{"kind": "turn", "ship": "Vux", "role": "main"}]
        messages = queue.Queue()
        turn = service._TurnProgress(plan, messages, "Vux", "main", 100)
        turn.iteration = 9

        def at(now, name, done, remaining):
            with mock.patch.object(service.time, "time", return_value=now):
                turn.status(name, done, 100)
                while not messages.empty():
                    process.messages.append(messages.get())
                screen._poll()
                self.assertEqual(screen._totals()["remaining"], train_pilots.format_clock(remaining))

        at(100, "Simulating", 0, 10 + 20 + 5 + 9)
        at(106, "Simulating", 75, 4 + 20 + 5 + 9)
        at(114, "Learning", 0, 20 + 5 + 9)
        self.assertEqual(screen.session.timings["main:Simulating"][-1][-1], 14)
        at(126, "Learning", 50, 8 + 5 + 9)
        turn.trained(10)
        at(132, "Checking", 0, 5 + 9)
        self.assertEqual(screen._run_label("Vux"), "10/10")
        at(135, "Checking", 60, 2 + 9)
        screen.progress["Vux"] = ShipProgress("Vux", "ppo", 10)
        at(137, "Panel", 0, 9)
        at(142, "Panel", 50, 4)
        committed = turn.commit(plan, 146)
        self.assertEqual(committed.timings["main:Learning"][-1][-1], 18)
        self.assertEqual(committed.timings["main:Panel"][-1][-1], 9)

    def test_check_shows_the_trained_iteration_before_it_is_saved(self):
        from src.training.ppo.schedule import ShipProgress

        plan = Schedule(ships=("Yehat",), turn_iterations=10, run_iterations=10, exploiters=False)
        save_schedule(plan.start_run({"Yehat": 20}))
        screen = train_pilots.TrainingScreen(self.surface)
        screen.progress["Yehat"] = ShipProgress("Yehat", "ppo", 29)
        process = screen.session.process = FakeProcess()
        process.messages = [
            {"kind": "turn", "ship": "Yehat", "role": "main"},
            {"kind": "trained", "ship": "Yehat", "iteration": 30},
            {"kind": "status", "ship": "Yehat", "text": "Checking", "done": 5, "total": 100},
        ]
        screen._poll()
        self.assertEqual(screen._state_label("Yehat")[0], "Checking 5/100")
        self.assertEqual(screen._run_label("Yehat"), "10/10")
        self.assertEqual(screen._iterations_label("Yehat"), "30/30")
        totals = screen._totals()
        self.assertEqual((totals["run"], totals["iterations"]), ("10/10", "30/30"))

        # A pause during checking drops the unsaved update.
        process.alive = False
        with mock.patch.object(screen, "_refresh_progress"):
            screen._poll()
        self.assertEqual(screen._run_label("Yehat"), "9/10")

    def test_the_totals_add_the_run_ships_and_exploiters_times_and_time_left(self):
        from src.training.ppo.schedule import ShipProgress

        schedule = Schedule(ships=("Yehat", "Vux"), turn_iterations=10, run_iterations=100, exploiters=False)
        schedule = schedule.start_run({"Yehat": 40, "Vux": 0}).add_seconds("Yehat", 3600).add_seconds("Vux", 5)
        save_schedule(schedule.add_exploiter_seconds(60, 2))
        screen = train_pilots.TrainingScreen(self.surface)
        screen.progress["Yehat"] = ShipProgress("Yehat", "ppo", 40, seconds=40 * 60 + 600, copy_seconds=600)
        screen.progress["Vux"] = ShipProgress("Vux", "copy", 0)
        screen.progress["Spathi"] = ShipProgress("Spathi", "ppo", 30, seconds=1800, copy_seconds=0)
        screen.draw()

        totals = screen._totals()
        self.assertEqual(totals["iterations"], "40/240")
        # The run's count: each ship's 100 from its start, none trained yet.
        self.assertEqual(totals["run"], "0/200")
        self.assertEqual(screen._run_label("Yehat"), "0/100")
        self.assertIsNone(screen._run_label("Spathi"))
        self.assertEqual(totals["time"], "01:01:05")
        # Yehat: 100 iterations at its 60 s; Vux: a copy at Yehat's 600 s
        # and 100 iterations at the average 60 s.
        self.assertEqual(totals["remaining"], train_pilots.format_clock(100 * 60 + 600 + 100 * 60))
        self.assertEqual(screen._iterations_label("Yehat"), "40/140")
        self.assertEqual(screen._iterations_label("Vux"), "0/100")
        # A ship with a pilot but not in the run shows its iterations alone, and no time.
        self.assertEqual(screen._iterations_label("Spathi"), "30")
        self.assertIsNone(screen.ship_time("Spathi"))
        self.assertEqual(screen.ship_time("Yehat"), 3600.0)

    def test_run_counts_include_the_opening_partial_turn_from_each_ships_actual_start(self):
        from src.training.ppo.schedule import ShipProgress

        schedule = Schedule(ships=("Yehat", "Vux"), turn_iterations=10, run_iterations=100, exploiters=False)
        save_schedule(schedule.start_run({"Yehat": 47, "Vux": 0}))
        screen = train_pilots.TrainingScreen(self.surface)
        self.assertEqual(screen.run_slider.value, 100)
        for yehat, vux in ((47, 0), (48, 0), (50, 0), (73, 20), (150, 100)):
            with self.subTest(yehat=yehat, vux=vux):
                screen.progress["Yehat"] = ShipProgress("Yehat", "ppo", yehat)
                screen.progress["Vux"] = ShipProgress("Vux", "ppo", vux)
                self.assertEqual(screen._run_label("Yehat"), f"{yehat - 47}/103")
                self.assertEqual(screen._iterations_label("Yehat"), f"{yehat}/150")
                self.assertEqual(screen._run_label("Vux"), f"{vux}/100")
                self.assertEqual(screen._totals()["run"], f"{yehat - 47 + vux}/203")
        screen.draw()

    def test_run_preview_includes_alignment_in_the_total_and_exploiter_share(self):
        save_schedule(Schedule(ships=("Yehat", "Vux"), turn_iterations=10, run_iterations=100))
        screen = train_pilots.TrainingScreen(self.surface)
        screen.progress["Yehat"] = ShipProgress("Yehat", "ppo", 47)
        # 103 + 100 main iterations and one phase of 14 per ship.
        self.assertEqual(screen._run_label("Yehat"), "0/103")
        self.assertEqual(screen._totals()["run"], "0/231")
        self.click(screen, screen._exploiter_button_rect().center)
        shares, counts, phases = screen.dialog._preview_lines()
        self.assertIn("12.1% of iterations", shares)
        self.assertIn("100–103 main + 14 exploiter", counts)
        self.assertEqual(phases, "1 phase at 20")

    def test_a_turn_under_way_counts_its_ships_time_every_second(self):
        schedule = Schedule(ships=("Yehat",)).start_run({"Yehat": 0}).add_seconds("Yehat", 100)
        save_schedule(schedule)
        screen = train_pilots.TrainingScreen(self.surface)
        process = screen.session.process = FakeProcess()
        process.messages = [{"kind": "turn", "ship": "Yehat", "role": "main", "seconds": 100.0}]
        with mock.patch.object(train_pilots.time, "time", return_value=1000.0):
            screen._poll()
        with mock.patch.object(train_pilots.time, "time", return_value=1007.0):
            self.assertEqual(screen.ship_time("Yehat"), 107.0)
            # The run has started, so the exploiters' row shows its time, none yet.
            self.assertEqual(screen.exploiter_time(), 0.0)
            screen.draw()
        screen.session.process = None
        # Not running, it shows the saved time.
        self.assertEqual(screen.ship_time("Yehat"), 100.0)

    def test_start_begins_a_run_from_where_each_ship_stands(self):
        save_schedule(Schedule(ships=("Yehat", "Vux"), turn_iterations=10, run_iterations=50))
        screen = train_pilots.TrainingScreen(self.surface)
        self.assertFalse(screen.locked)
        with mock.patch.object(service, "TrainingProcess") as process:
            screen._start_or_pause()

        process.assert_called_once()
        saved = load_schedule()
        self.assertTrue(saved.in_run)
        self.assertEqual(saved.starts, {"Yehat": 0, "Vux": 0})
        self.assertEqual(saved.run_iterations, 50)

    def test_start_refuses_a_legacy_paused_run_before_writing(self):
        path = train_pilots.schedule_path()
        save_schedule(replace(Schedule(ships=("Yehat",)).start_run({"Yehat": 0}), version=2), path)
        original = path.read_bytes()
        screen = train_pilots.TrainingScreen(self.surface)
        with mock.patch.object(service, "TrainingProcess") as process:
            screen._start_or_pause()
        process.assert_not_called()
        self.assertIn("Incompatible paused", screen.log_lines[-1])
        self.assertEqual(path.read_bytes(), original)
        self.assertTrue(load_schedule(path).in_run)

    def test_start_checks_every_ships_metadata_before_starting_a_new_run(self):
        path = train_pilots.schedule_path()
        save_schedule(Schedule(ships=("Yehat", "Vux")), path)
        self.make_trained("Vux").with_suffix(".json").write_text('{"training":{"method":"ppo"}}')
        original = path.read_bytes()
        screen = train_pilots.TrainingScreen(self.surface)
        with mock.patch.object(service, "TrainingProcess") as process:
            screen._start_or_pause()
        process.assert_not_called()
        self.assertIn("Incompatible PPO save for Vux", screen.log_lines[-1])
        self.assertEqual(path.read_bytes(), original)

    def test_a_run_fixes_its_ships_and_settings_until_it_is_cleared(self):
        save_schedule(Schedule(ships=("Yehat",), exploiters=True).start_run({"Yehat": 0}))
        screen = train_pilots.TrainingScreen(self.surface)
        self.assertTrue(screen.locked)
        vux = screen.order.index("Vux")
        self.click(screen, screen._check_rect(vux).center)
        self.click(screen, screen._exploiter_check_rect().center)
        self.click(screen, screen._check_all_rect().center)
        screen.draw()
        self.assertFalse(screen.included["Vux"])
        self.assertTrue(screen.exploiters)
        self.assertFalse(screen.turn_slider.enabled)
        self.assertTrue(screen.clear_button.enabled)
        with mock.patch("pygame.mouse.get_pos", return_value=screen.turn_slider.rect.center):
            screen.draw()

        self.click(screen, screen.clear_button.rect.center)
        self.assertIsNotNone(screen.dialog)
        self.confirm(screen)

        self.assertIsNone(screen.dialog)
        self.assertFalse(screen.locked)
        self.assertFalse(any(screen.included.values()))
        self.assertEqual(load_schedule().starts, {})
        self.click(screen, screen._exploiter_check_rect().center)
        self.assertFalse(screen.exploiters)

    def test_a_runs_length_can_change_while_it_is_under_way_but_not_end_before_the_next_round(self):
        from src.training.ppo.schedule import log_path, schedule_path

        schedule = Schedule(ships=("Yehat", "Vux"), turn_iterations=10, run_iterations=200, exploiters=False)
        save_schedule(replace(schedule.start_run({"Yehat": 0, "Vux": 0}), round=7, next_index=1))
        screen = train_pilots.TrainingScreen(self.surface)
        screen.draw()
        slider = screen.run_slider
        self.assertTrue(slider.enabled)
        self.assertFalse(screen.turn_slider.enabled)
        self.assertEqual((slider.value, slider.step, slider.floor), (200, 10, 80))
        text, _rect, _width = screen._strip_tooltip(slider.rect.center)
        self.assertIn("80 iterations", text)

        # Dragging shows the run it would be, and changes it when let go.
        handle = slider.get_handle_rect().center
        to = (slider.value_to_position(120), handle[1])
        screen.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=handle))
        screen.handle_event(pygame.event.Event(pygame.MOUSEMOTION, pos=to, rel=(0, 0), buttons=(1, 0, 0)))
        self.assertEqual(screen._plan().target("Vux"), 120)
        self.assertEqual(load_schedule().run_length, 200)
        screen.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=to))
        self.assertEqual(load_schedule().run_length, 120)

        # The far left of the track goes no lower than the round after this one.
        self.click(screen, (slider.line_rect.x + 1, slider.line_rect.centery))
        self.assertEqual((load_schedule().run_length, slider.value), (80, 80))
        self.assertIn("Run changed to 80 iterations a ship (was 120).", screen.log_lines)
        self.assertIn("Run changed to 80 iterations a ship (was 120).",
                      log_path(schedule_path()).read_text(encoding="utf-8"))
        # The table's Run Iterations column counts to the same length.
        self.assertEqual(screen._run_label("Vux"), "0/80")
        screen.draw()

    def test_the_run_sliders_top_stop_is_a_run_without_an_end(self):
        save_schedule(Schedule(ships=("Vux",), turn_iterations=10, run_iterations=200))
        screen = train_pilots.TrainingScreen(self.surface)
        slider = screen.run_slider

        self.drag(screen, slider.get_handle_rect().center, (slider.rect.right, slider.line_rect.centery))

        self.assertEqual((slider.value, slider.max_val, slider.format_value()), (1010, 1010, "Endless"))
        self.assertTrue(screen._plan().endless)
        # Its counts have no end, and there is no time left to show.
        self.assertEqual((screen._run_label("Vux"), screen._iterations_label("Vux")), ("0", "0"))
        self.assertEqual(screen._totals()["remaining"], "-")
        screen.draw()
        # A stop below it is a length again: the one asked for is kept.
        screen.handle_event(pygame.event.Event(pygame.MOUSEMOTION, pos=slider.rect.center, rel=(0, 0), buttons=(0, 0, 0)))
        screen.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=5, pos=slider.rect.center))
        self.assertEqual((screen.endless, slider.value, screen.run_wanted), (False, 1000, 1000))
        self.drag(screen, slider.get_handle_rect().center, (slider.rect.right, slider.line_rect.centery))
        screen._back()
        saved = load_schedule()
        self.assertEqual((saved.endless, saved.run_iterations), (True, 1000))

    def test_an_endless_run_counts_without_an_end_and_can_be_given_one(self):
        from src.training.ppo.schedule import ShipProgress

        schedule = Schedule(ships=("Yehat", "Vux"), turn_iterations=10, run_iterations=200, endless=True)
        save_schedule(replace(schedule.start_run({"Yehat": 7, "Vux": 0}), round=7, next_index=1, phases=1))
        screen = train_pilots.TrainingScreen(self.surface)
        screen.progress["Yehat"] = ShipProgress("Yehat", "ppo", 80)
        screen.progress["Vux"] = ShipProgress("Vux", "ppo", 60)
        screen.draw()
        slider = screen.run_slider
        self.assertEqual((slider.value, slider.max_val, slider.floor), (1010, 1010, 80))
        self.assertEqual((screen._run_label("Yehat"), screen._iterations_label("Vux")), ("73", "60"))
        self.assertEqual(screen._state_label("Yehat")[0], "Paused")
        self.assertEqual(screen._exploiter_labels()[2], "28")
        # The run's count takes in the exploiters'; the ships' own doesn't.
        self.assertEqual(screen._totals(), {"run": "161", "iterations": "140", "time": "00:00:00", "remaining": "-"})

        # A stop below the top gives it that end (a stop is a few pixels).
        self.click(screen, (slider.value_to_position(120), slider.line_rect.centery))
        saved = load_schedule()
        length = saved.run_length
        self.assertFalse(saved.endless)
        self.assertLess(abs(length - 120), 20)
        self.assertEqual((slider.value, screen._run_label("Yehat")), (length, f"73/{length + 3}"))
        self.assertIn(f"Run changed to {length} iterations a ship (was endless).", screen.log_lines)
        # And the top makes it endless again.
        self.drag(screen, slider.get_handle_rect().center, (slider.rect.right, slider.line_rect.centery))
        self.assertTrue(load_schedule().endless)
        self.assertIn(f"Run changed to endless (was {length}).", screen.log_lines)
        screen.draw()

    def test_wheeling_a_runs_length_changes_it_once_the_wheel_is_still(self):
        save_schedule(Schedule(ships=("Vux",), turn_iterations=10, run_iterations=200).start_run({"Vux": 0}))
        screen = train_pilots.TrainingScreen(self.surface)
        slider = screen.run_slider
        screen.handle_event(pygame.event.Event(pygame.MOUSEMOTION, pos=slider.rect.center, rel=(0, 0), buttons=(0, 0, 0)))
        with mock.patch.object(train_pilots.time, "monotonic", return_value=100.0):
            for _ in range(3):
                screen.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=4, pos=slider.rect.center))
            screen.draw()
            # It shows the length wheeled to, but the run waits.
            self.assertEqual((slider.value, screen._plan().target("Vux")), (230, 230))
            self.assertEqual(load_schedule().run_length, 200)
        with mock.patch.object(train_pilots.time, "monotonic", return_value=100.0 + train_pilots.RUN_WHEEL_SECONDS):
            screen._change_run()

        self.assertEqual(load_schedule().run_length, 230)
        self.assertEqual([line for line in screen.log_lines if line.startswith("Run changed")],
                         ["Run changed to 230 iterations a ship (was 200)."])

    def test_the_two_rows_of_controls_align_with_the_table_and_each_other(self):
        screen = train_pilots.TrainingScreen(self.surface)
        upper = [s.rect for s in (screen.taken_slider, screen.exponent_slider, screen.pace_slider, screen.cost_slider)]
        lower = [s.rect for s in (screen.fight_slider, screen.turn_slider, screen.run_slider,
                                  screen.clear_button, screen.delete_all_button, screen.start_button, screen.back_button)]
        for row in (upper, lower):
            self.assertEqual({r.y for r in row}, {row[0].y})
            self.assertEqual((row[0].left, row[-1].right), (screen.table_left, screen.table_right))
            for left, right in zip(row, row[1:]):
                self.assertLess(left.right, right.left)
        self.assertEqual(screen.table_top, 78)
        self.assertEqual(upper[0].top - screen.status_rect.bottom, 12)
        self.assertEqual(lower[0].top - upper[0].bottom, 8)
        self.assertEqual(const.SCREEN_HEIGHT - lower[0].bottom, 24)
        self.assertEqual((upper[1].right, upper[2].left), (lower[2].right, lower[3].left))
        self.assertEqual(upper[1].right - upper[0].left, upper[-1].right - upper[2].left)
        self.assertEqual({r.height for r in upper + lower}, {42})
        self.assertGreater(lower[5].left - lower[4].right, lower[6].left - lower[5].right)
        self.assertGreater(screen.back_button.bg_color[2], screen.back_button.bg_color[0])
        self.assertTrue(screen.pace_slider.rect.contains(screen.pace_off_rect))
        # Every label fits its box, at the widest values.
        for slider, value in ((screen.taken_slider, 2), (screen.exponent_slider, 1),
                              (screen.fight_slider, 300), (screen.pace_slider, 30), (screen.cost_slider, 1.0),
                              (screen.turn_slider, 50), (screen.run_slider, 1000),
                              (screen.run_slider, screen.run_slider.max_val)):
            slider.value = value
            label = screen.font.size(f"{slider.label}: {slider.format_value()}")[0]
            room = (screen.pace_off_box.left if slider is screen.pace_slider else slider.rect.right) - slider.line_rect.x
            self.assertLess(label, room, slider.label)

    def test_fleet_and_ship_sliders_explain_the_same_training_rules(self):
        screen = train_pilots.TrainingScreen(self.surface)
        self.click(screen, screen._ship_button_rect(0).center)
        dialog = screen.dialog
        for name, details in (
            ("taken_slider", ("damage dealt", "damage taken", "multiplier", "Lower values")),
            ("exponent_slider", ("damaged ship", "0.00", "1.00")),
            ("pace_slider", ("pressure", "Quiet Cost")),
            ("cost_slider", ("training reward", "damage per 10 s")),
        ):
            with self.subTest(name=name):
                text = screen._strip_tooltip(getattr(screen, name).rect.center)[0]
                for detail in details:
                    self.assertIn(detail, text)
                pos = getattr(dialog, name).rect.center
                with mock.patch.object(pygame.mouse, "get_pos", return_value=pos), \
                        mock.patch.object(train_pilots.ui, "draw_tooltip") as draw:
                    dialog.draw(self.surface)
                self.assertEqual(draw.call_args.args[2], text)

    def test_damage_sliders_set_hundredths_and_one_override_controls_both(self):
        screen = train_pilots.TrainingScreen(self.surface)
        ship = screen.order[0]
        button = screen._ship_button_rect(0)
        self.assertEqual(screen._plan().damage_rewards, DamageRewards())
        for per_ship in (False, True):
            if per_ship:
                self.click(screen, button.center)
                dialog = screen.dialog
                self.assertFalse(dialog.taken_slider.enabled or dialog.exponent_slider.enabled)
                self.assertEqual(dialog._damage(), screen._plan().damage_rewards)
                self.click(screen, dialog.damage_rect.center)
                self.assertTrue(dialog.taken_slider.enabled and dialog.exponent_slider.enabled)
            owner = screen.dialog if per_ship else screen
            for slider, maximum in ((owner.taken_slider, 200), (owner.exponent_slider, 100)):
                line = slider.line_rect
                for i in range(maximum + 1):
                    x = line.left + round(i * (line.width - 1) / maximum)
                    self.drag(screen, slider.get_handle_rect().center, (x, line.centery))
                    self.assertEqual(slider.value, i / 100)
                screen.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=5, pos=line.center))
                self.assertEqual(slider.value, (maximum - 1) / 100)
                if per_ship:
                    self.click(screen, line.midleft)
        self.click(screen, dialog.damage_rect.center)
        self.assertEqual(dialog._damage(), DamageRewards(1.99, 0.99))
        self.click(screen, dialog.damage_rect.center)
        self.assertEqual(dialog._damage(), DamageRewards(0, 0))
        self.click(screen, dialog.confirm_button.rect.center)
        self.assertEqual(load_schedule().damage_overrides, {ship: DamageRewards(0, 0)})
        self.assertEqual(load_schedule().pace_overrides, {})
        screen.taken_slider.value = 0.75
        self.click(screen, button.center)
        self.click(screen, screen.dialog.damage_rect.center)
        self.click(screen, screen.dialog.cancel_button.rect.center)
        self.assertEqual(screen._plan().damage_for(ship), DamageRewards(0, 0))
        self.click(screen, button.center)
        self.click(screen, screen.dialog.damage_rect.center)
        self.click(screen, screen.dialog.override_rect.center)
        self.click(screen, screen.dialog.confirm_button.rect.center)
        self.assertEqual(load_schedule().damage_overrides, {})
        self.assertEqual(load_schedule().damage_for(ship), DamageRewards(0.75, 0.99))
        self.assertIn(ship, load_schedule().pace_overrides)

    def test_both_badges_and_effective_rewards_remain_visible_when_locked(self):
        from src.training.ppo.pace import PaceRule

        ship = "Androsynth"
        rewards = DamageRewards(1.25, 0.3)
        plan = Schedule(ships=(ship,), damage_rewards=rewards, damage_overrides={ship: rewards},
                        pace_overrides={ship: PaceRule(on=False)})
        save_schedule(plan.start_run({}))
        screen = train_pilots.TrainingScreen(self.surface)
        button = screen._ship_button_rect(0)
        with mock.patch("pygame.mouse.get_pos", return_value=button.center), \
                mock.patch.object(train_pilots.ui, "draw_tooltip") as draw:
            screen.draw()
        self.assertIn(rewards.describe(), draw.call_args.args[2])
        self.assertIn("pace limit off", draw.call_args.args[2])
        self.assertFalse(screen.taken_slider.enabled or screen.exponent_slider.enabled)
        self.assertEqual(self.surface.get_at((button.right - 5, button.top + 4))[:3], train_pilots.ui.BRIGHT_GREEN)
        self.assertEqual(self.surface.get_at((button.right - 5, button.bottom - 5))[:3], train_pilots.DAMAGE_MARKER)
        self.assertNotEqual(self.surface.get_at((button.right - 1, button.bottom - 1))[:3], train_pilots.DAMAGE_MARKER)
        self.click(screen, button.center)
        self.assertIsNone(screen.dialog)
        screen._clear()
        self.assertEqual(load_schedule().damage_overrides, plan.damage_overrides)

    def test_the_pace_rule_is_set_on_the_screen_and_saved_on_leaving(self):
        from src.training.ppo.pace import PaceRule

        save_schedule(Schedule(ships=("Vux",)))
        screen = train_pilots.TrainingScreen(self.surface)
        self.assertEqual(screen._pace_rule(), PaceRule())
        screen.pace_slider.value = 12
        screen.cost_slider.value = 0.30000000000000004  # as the slider's steps leave it
        screen.draw()
        self.assertTrue(screen.cost_slider.enabled)

        self.click(screen, screen.pace_off_rect.center)
        screen.draw()
        self.assertTrue(screen.pace_off)
        self.assertFalse(screen.pace_slider.enabled)
        self.assertFalse(screen.cost_slider.enabled)
        screen._back()
        self.assertEqual(load_schedule().pace, PaceRule(limit_seconds=12, on=False, cost_per_10_seconds=0.3))

        screen = train_pilots.TrainingScreen(self.surface)
        self.assertTrue(screen.pace_off)
        self.assertEqual((screen.pace_slider.value, screen.cost_slider.value), (12, 0.3))
        self.click(screen, screen.pace_off_rect.center)
        self.assertEqual(screen._plan().pace, PaceRule(limit_seconds=12, cost_per_10_seconds=0.3))

    def test_quiet_cost_wheel_and_drag_reach_every_hundredth_on_both_sliders(self):
        screen = train_pilots.TrainingScreen(self.surface)
        ship = screen.order[0]
        for per_ship in (False, True):
            if per_ship:
                self.click(screen, screen._ship_button_rect(0).center)
                self.click(screen, screen.dialog.override_rect.center)
            slider = (screen.dialog if per_ship else screen).cost_slider
            line = slider.line_rect
            for i in range(68):
                x = line.left + round(i * (line.width - 1) / 67)
                self.drag(screen, slider.get_handle_rect().center, (x, line.centery))
                self.assertEqual(slider.format_value(), f"{i / 100:.2f} / 10 s")
            self.assertEqual(slider.value, 1.0)
            for button, stops in ((5, range(66, -1, -1)), (4, range(1, 18))):
                for i in stops:
                    screen.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=button, pos=line.center))
                    self.assertEqual(slider.format_value(), f"{i / 100:.2f} / 10 s")
            self.assertEqual(slider.value, 0.25)
            self.drag(screen, slider.get_handle_rect().center, (line.left + round((line.width - 1) / 67), line.centery))
            if per_ship:
                self.click(screen, screen.dialog.confirm_button.rect.center)
        plan = load_schedule()
        self.assertEqual(plan.pace.cost_per_10_seconds, 0.015)
        self.assertEqual(plan.pace_overrides[ship].cost_per_10_seconds, 0.015)

    def test_saved_quiet_costs_keep_their_exact_harm_when_switching_override(self):
        from src.training.ppo.pace import PaceRule

        default = PaceRule(cost_per_10_seconds=0.05)
        override = PaceRule(cost_per_10_seconds=0.0467)
        save_schedule(Schedule(pace=default, pace_overrides={"Vux": override}))
        screen = train_pilots.TrainingScreen(self.surface)
        self.click(screen, screen._ship_button_rect(screen.order.index("Vux")).center)
        dialog = screen.dialog
        self.click(screen, dialog.override_rect.center)
        self.assertEqual(dialog._rule(), default)
        self.click(screen, dialog.override_rect.center)
        self.click(screen, dialog.confirm_button.rect.center)
        plan = load_schedule()
        self.assertEqual(plan.pace, default)
        self.assertEqual(plan.pace_for("Vux"), override)

    def test_longest_fight_and_single_iteration_turn_and_run_survive_reopening(self):
        screen = train_pilots.TrainingScreen(self.surface)
        self.click(screen, (screen.fight_slider.line_rect.right - 1, screen.fight_slider.line_rect.centery))
        for slider in (screen.turn_slider, screen.run_slider):
            self.click(screen, slider.line_rect.midleft)
            screen.draw()
        screen._back()
        screen = train_pilots.TrainingScreen(self.surface)
        plan = screen._plan()
        self.assertEqual((plan.fight_seconds, plan.turn_iterations, plan.run_iterations), (300, 1, 1))
        self.assertEqual((screen.run_slider.min_val, screen.run_slider.step, screen.run_slider.max_val), (1, 1, 1001))

    def test_the_fight_length_is_set_on_the_screen_and_fixed_by_a_run(self):
        save_schedule(Schedule(ships=("Vux",)))
        screen = train_pilots.TrainingScreen(self.surface)
        self.assertEqual(screen._plan().fight_seconds, 50)
        self.assertEqual(screen.fight_slider.max_val, 300)
        screen.fight_slider.value = 150.00000000000003  # as the slider's steps may leave it
        screen._back()
        self.assertEqual(load_schedule().fight_seconds, 150)

        screen = train_pilots.TrainingScreen(self.surface)
        self.assertEqual(screen.fight_slider.value, 150)
        with mock.patch("pygame.mouse.get_pos", return_value=screen.fight_slider.rect.center),                 mock.patch.object(train_pilots.ui, "draw_tooltip") as draw:
            screen.draw()
        self.assertEqual([call.args[2] for call in draw.call_args_list], [train_pilots.FIGHT_LENGTH_TOOLTIP])
        # A lower slider's tooltip clears both rows.
        real, drawn = train_pilots.ui.draw_tooltip, []
        with mock.patch("pygame.mouse.get_pos", return_value=screen.fight_slider.rect.center),                 mock.patch.object(train_pilots.ui, "draw_tooltip",
                                  side_effect=lambda *a, **k: drawn.append(real(*a, **k))):
            screen.draw()
        (rect,) = drawn
        self.assertLessEqual(rect.bottom, screen.taken_slider.rect.top)

        save_schedule(Schedule(ships=("Yehat",), fight_seconds=80).start_run({"Yehat": 0}))
        screen = train_pilots.TrainingScreen(self.surface)
        screen.draw()
        self.assertFalse(screen.fight_slider.enabled)
        self.assertEqual(screen._plan().fight_seconds, 80)

    def test_ship_pacing_follows_live_defaults_until_overridden_and_can_revert(self):
        from src.training.ppo.pace import PaceRule

        screen = train_pilots.TrainingScreen(self.surface)
        screen.pace_slider.value, screen.cost_slider.value = 18, 0.15
        ship = "Slylandro"
        button = screen._ship_button_rect(screen.order.index(ship))
        self.click(screen, button.center)
        dialog = screen.dialog
        self.assertFalse(dialog.override)
        self.assertFalse(dialog.pace_slider.enabled or dialog.cost_slider.enabled)
        self.click(screen, dialog.pace_slider.line_rect.midleft)
        self.click(screen, dialog.pace_off_rect.center)
        self.assertEqual(dialog._rule(), screen._pace_rule())
        self.click(screen, dialog.override_rect.center)
        self.assertTrue(dialog.pace_slider.enabled and dialog.cost_slider.enabled)
        for slider, value in ((dialog.pace_slider, 10), (dialog.cost_slider, 0.30)):
            self.drag(screen, slider.get_handle_rect().center, (slider.value_to_position(value), slider.line_rect.centery))
        rule = PaceRule(limit_seconds=10, cost_per_10_seconds=0.30)
        self.assertEqual(dialog._rule(), rule)
        self.assertEqual(dialog.cost_slider.format_value(), "0.20 / 10 s")
        self.click(screen, dialog.override_rect.center)
        self.assertEqual(dialog._rule(), screen._pace_rule())
        self.click(screen, dialog.override_rect.center)
        screen.draw()
        self.click(screen, dialog.confirm_button.rect.center)
        self.assertIsNone(screen.dialog)
        self.assertFalse(screen.included[ship])
        self.assertEqual(load_schedule().pace_overrides, {ship: rule})
        screen.pace_slider.value = 22
        self.assertEqual(screen._plan().pace_for(ship), rule)
        self.assertEqual(screen._plan().pace_for("Ilwrath").limit_seconds, 22)
        screen._back()

        screen = train_pilots.TrainingScreen(self.surface)
        screen.draw()
        self.click(screen, button.center)
        self.assertEqual(screen.dialog._rule(), rule)
        self.click(screen, screen.dialog.override_rect.center)
        self.assertEqual(screen.dialog.pace_slider.value, 22)
        self.click(screen, screen.dialog.confirm_button.rect.center)
        self.assertEqual(load_schedule().pace_overrides, {})
        self.assertEqual(screen._plan().pace_for(ship), screen._pace_rule())

    def test_override_triangle_marks_unchecked_and_locked_ships_and_clears_on_revert(self):
        from src.training.ppo.pace import PaceRule

        ship = "Androsynth"
        save_schedule(Schedule(pace_overrides={ship: PaceRule()}))
        screen = train_pilots.TrainingScreen(self.surface)

        def check_marker(expected):
            screen.draw()
            button = screen._ship_button_rect(screen.order.index(ship))
            green = train_pilots.ui.BRIGHT_GREEN
            self.assertNotEqual(self.surface.get_at(button.midtop)[:3], green)
            self.assertNotEqual(self.surface.get_at((button.right - 1, button.top))[:3], green)
            for point in ((button.right - 5, button.top + 4), (button.right - 7, button.top),
                          (button.right - 1, button.top + 6)):
                self.assertEqual(self.surface.get_at(point)[:3] == green, expected, point)

        self.assertFalse(screen.included[ship])
        check_marker(True)
        self.click(screen, screen._ship_button_rect(screen.order.index(ship)).center)
        self.click(screen, screen.dialog.override_rect.center)
        self.click(screen, screen.dialog.confirm_button.rect.center)
        check_marker(False)
        save_schedule(Schedule(ships=(ship,), pace_overrides={ship: PaceRule(on=False)}).start_run({}))
        screen = train_pilots.TrainingScreen(self.surface)
        self.assertTrue(screen.locked)
        check_marker(True)

    def test_ship_pacing_off_cancel_and_locked_schedule(self):
        screen = train_pilots.TrainingScreen(self.surface)
        ship = screen.order[0]
        button = screen._ship_button_rect(0)
        self.click(screen, button.center)
        self.click(screen, screen.dialog.override_rect.center)
        self.click(screen, screen.dialog.pace_off_rect.center)
        self.assertFalse(screen.dialog.pace_slider.enabled or screen.dialog.cost_slider.enabled)
        screen.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB))
        self.assertIs(screen.dialog.focus.target, screen.dialog.confirm_button)
        screen.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN))
        self.assertFalse(load_schedule().pace_for(ship).on)
        self.assertTrue(screen._pace_rule().on)
        for escape in (False, True):
            self.click(screen, button.center)
            self.click(screen, screen.dialog.pace_off_rect.center)
            self.assertTrue(screen.dialog.pace_slider.enabled)
            if escape:
                screen.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
            else:
                self.click(screen, screen.dialog.cancel_button.rect.center)
            self.assertIsNone(screen.dialog)
            self.assertFalse(screen.finished)
            self.assertFalse(screen._plan().pace_for(ship).on)
        save_schedule(screen._plan().with_ships([ship]).start_run({}))
        screen = train_pilots.TrainingScreen(self.surface)
        self.click(screen, button.center)
        self.assertIsNone(screen.dialog)
        screen._clear()
        self.assertFalse(load_schedule().pace_for(ship).on)

    def test_ship_can_enable_pacing_when_the_default_is_off(self):
        from src.training.ppo.pace import PaceRule

        default = PaceRule(on=False, limit_seconds=20)
        save_schedule(Schedule(ships=("Ilwrath", "Slylandro"), pace=default, fight_seconds=20))
        screen = train_pilots.TrainingScreen(self.surface)
        self.click(screen, screen._ship_button_rect(screen.order.index("Slylandro")).center)
        dialog = screen.dialog
        self.click(screen, dialog.override_rect.center)
        self.assertTrue(dialog.pace_off)
        self.click(screen, dialog.pace_off_rect.center)
        screen.draw()
        self.assertEqual(dialog.pace_slider.label_color, train_pilots.ui.RED)
        self.click(screen, dialog.confirm_button.rect.center)
        self.click(screen, screen._sort_button_rect("ship").center)
        self.assertEqual(screen._plan().pace_for("Slylandro"), replace(default, on=True))
        self.assertEqual(screen._plan().pace_for("Ilwrath"), default)

    def test_a_run_fixes_its_pace_rule(self):
        from src.training.ppo.pace import PaceRule

        rule = PaceRule(limit_seconds=18, cost_per_10_seconds=0.4)
        save_schedule(Schedule(ships=("Yehat",), pace=rule).start_run({"Yehat": 0}))
        screen = train_pilots.TrainingScreen(self.surface)
        self.click(screen, screen.pace_off_rect.center)
        screen.draw()

        self.assertFalse(screen.pace_off)
        self.assertFalse(screen.pace_slider.enabled)
        self.assertFalse(screen.cost_slider.enabled)
        self.assertEqual(screen._plan().pace, rule)
        with mock.patch("pygame.mouse.get_pos", return_value=screen.cost_slider.rect.center), \
                mock.patch.object(train_pilots.ui, "draw_tooltip") as draw:
            screen.draw()
        [text] = [call.args[2] for call in draw.call_args_list]
        self.assertIn("0.27 damage", text)
        self.assertIn(train_pilots.LOCKED_TOOLTIP, text)

    def test_the_quiet_costs_tooltip_says_what_it_is_worth_in_crew(self):
        screen = train_pilots.TrainingScreen(self.surface)
        with mock.patch("pygame.mouse.get_pos", return_value=screen.cost_slider.rect.center), \
                mock.patch.object(train_pilots.ui, "draw_tooltip") as draw:
            screen.draw()

        (text,) = [call.args[2] for call in draw.call_args_list]
        # 0.25 is half a full crew's worth to the dearest ships, whose crew
        # alone is worth 0.5; the Shofixti's whole crew is worth less.
        self.assertIn("0.17 damage", text)
        self.assertIn(train_pilots.DAMAGE_UNIT, text)
        self.assertEqual(screen.cost_slider.format_value(), "0.17 / 10 s")
        self.assertEqual(screen._plan().pace.cost_per_10_seconds, 0.25)
        self.assertIn("50% (KohrAh)", text)
        self.assertIn("(Shofixti)", text)

    def test_a_finished_run_unlocks_but_keeps_its_times_until_start(self):
        schedule = Schedule(ships=("Yehat",)).start_run({"Yehat": 0}).add_seconds("Yehat", 42)
        save_schedule(replace(schedule, finished=True))
        screen = train_pilots.TrainingScreen(self.surface)

        self.assertFalse(screen.locked)
        self.click(screen, screen._check_rect(screen.order.index("Vux")).center)
        self.assertTrue(screen.included["Vux"])
        self.assertEqual(screen.ship_time("Yehat"), 42.0)
        self.assertIsNone(screen.ship_time("Vux"))
        screen.draw()
        with mock.patch.object(service, "TrainingProcess"):
            screen._start_or_pause()
        self.assertEqual(load_schedule().seconds, {})
        self.assertEqual(set(load_schedule().starts), {"Yehat", "Vux"})

    def make_trained(self, ship):
        from src.training.model_registry import model_paths, pilot_training_state_path

        model, metadata = model_paths(const.MODELS_PATH, ship)
        model.parent.mkdir(parents=True, exist_ok=True)
        for path in (model, metadata, pilot_training_state_path(model)):
            path.write_text("x", encoding="utf-8")
        return model

    def make_history(self, ship, count=143, score=1.5):
        from src.persistence import atomic_write_json
        from src.training.harm import HARM_VERSION
        from src.training.pilot_network import pilot_architecture_metadata

        model = self.make_trained(ship)
        metadata = model.with_suffix(".json")
        atomic_write_json(metadata, {
            "architecture": pilot_architecture_metadata(),
            "progress": {"completed_batches": count, "stage": "ppo", "seconds": 200},
            "training": {
                "harm": HARM_VERSION, "state_version": train_pilots.pilot_files.STATE_VERSION,
                "playable": {"iteration": 120, "dealt_mean": score},
                "latest_evaluation": {"iteration": 140, "dealt_mean": 1.2},
            },
        })
        return model

    def test_clear_history_is_separate_from_deletion_and_starts_the_next_turn_at_zero(self):
        model = self.make_history("Yehat")
        schedule = Schedule(ships=("Yehat", "Vux"), turn_iterations=10, run_iterations=50)
        finished = schedule.start_run({}).add_seconds("Yehat", 20).add_seconds("Vux", 30)
        save_schedule(replace(finished, finished=True))
        screen = train_pilots.TrainingScreen(self.surface)
        index = screen.order.index("Yehat")
        screen.draw()
        rect = screen.history_buttons["Yehat"]
        self.assertLessEqual(rect.right, screen.right_edges["iterations"])
        self.assertFalse(rect.colliderect(screen._result_rect(index, "dealt")))
        self.assertNotIn("Vux", screen.history_buttons)
        self.click(screen, rect.center)
        self.assertIn("143", screen.dialog.message)
        self.click(screen, screen.dialog.cancel_button.rect.center)
        self.assertEqual(screen._iterations_label("Yehat"), "143/200")

        screen.included["Yehat"] = False
        screen.draw()
        self.assertLess(screen.history_buttons["Yehat"].left, rect.left)
        self.click(screen, screen.history_buttons["Yehat"].center)
        self.confirm(screen)
        self.assertTrue(model.exists())
        self.assertEqual(screen._iterations_label("Yehat"), "0")
        self.assertEqual(load_schedule().seconds, {"Vux": 30})
        screen.draw()
        self.assertNotIn("Yehat", screen.history_buttons)
        self.click(screen, screen._result_rect(index, "dealt").center)
        self.assertEqual(screen.chart.points, ((0, 1.0),))
        self.assertEqual((screen.chart.playable, screen.chart.iteration), (0, 0))
        screen.draw()

        reopened = train_pilots.TrainingScreen(self.surface)
        self.assertEqual(reopened._iterations_label("Yehat"), "0/50")
        self.assertEqual(reopened._totals()["iterations"], "0/100")
        reopened.included["Vux"] = False
        with mock.patch.object(service, "TrainingProcess"):
            reopened._start_or_pause()
        plan = load_schedule()
        self.assertEqual(plan.starts["Yehat"], 0)
        step, _ = plan.next_step(reopened._iterations())
        self.assertEqual((step.ship, step.end), ("Yehat", 10))

    def test_heading_x_confirms_once_and_clears_checked_and_unchecked_histories(self):
        models = [self.make_history("Yehat"), self.make_history("Vux", count=182, score=2.0)]
        schedule = Schedule(ships=("Yehat",)).start_run({}).add_seconds("Yehat", 9)
        save_schedule(replace(schedule, finished=True))
        screen = train_pilots.TrainingScreen(self.surface)
        screen.draw()
        heading = screen._clear_all_histories_rect()
        self.assertFalse(heading.colliderect(screen._header_rect("iterations")))
        self.assertFalse(heading.colliderect(screen._sort_button_rect("dealt")))
        self.assertFalse(screen.included["Vux"])
        self.click(screen, heading.center)
        self.assertIn("unchecked", screen.dialog.message)
        self.click(screen, screen.dialog.cancel_button.rect.center)
        self.assertEqual(load_schedule().seconds, {"Yehat": 9})
        self.assertEqual([screen.progress[ship].iteration for ship in ("Yehat", "Vux")], [143, 182])
        self.click(screen, heading.center)
        self.confirm(screen)
        self.assertIsNone(screen.dialog)
        self.assertEqual(load_schedule().seconds, {})
        self.assertEqual(load_schedule().ships, ("Yehat",))
        self.assertTrue(all(model.exists() for model in models))
        for ship, score in (("Yehat", 1.5), ("Vux", 2.0)):
            self.assertEqual(screen.progress[ship].iteration, 0)
            self.assertEqual(screen.progress[ship].dealt_history, ((0, score),))
        screen.draw()
        self.assertFalse(screen.history_buttons)
        self.click(screen, heading.center)
        self.assertIsNone(screen.dialog)

    def test_clear_all_histories_keeps_the_time_of_a_ship_that_could_not_be_saved(self):
        self.make_history("Vux")
        self.make_history("Yehat")
        schedule = Schedule(ships=("Vux", "Yehat")).start_run({}).add_seconds("Vux", 9).add_seconds("Yehat", 20)
        save_schedule(replace(schedule, finished=True))
        screen = train_pilots.TrainingScreen(self.surface)
        screen.draw()
        self.click(screen, screen._clear_all_histories_rect().center)
        clear = train_pilots.pilot_files.clear_history

        def fail_vux(directory, ship):
            if ship == "Vux":
                raise OSError("write failed")
            clear(directory, ship)

        with mock.patch.object(train_pilots.pilot_files, "clear_history", fail_vux):
            self.confirm(screen)
        self.assertEqual(screen.progress["Vux"].iteration, 143)
        self.assertEqual(screen.progress["Yehat"].iteration, 0)
        self.assertEqual(load_schedule().seconds, {"Vux": 9})
        self.assertIn("Vux", screen.log_lines[-1])

    def test_history_and_delete_are_locked_for_running_and_paused_schedules(self):
        from src.training.ppo.schedule import ShipProgress

        screen = train_pilots.TrainingScreen(self.surface)
        screen.trained["Yehat"] = True
        screen.progress["Yehat"] = ShipProgress("Yehat", "ppo", 143)
        screen.draw()
        clear = screen.history_buttons["Yehat"].center
        clear_all = screen._clear_all_histories_rect().center
        delete = screen._delete_rect(screen.order.index("Yehat")).center
        screen.schedule = Schedule(ships=("Vux",)).start_run({})
        for process in (FakeProcess(), None):
            screen.session.process = process
            self.click(screen, clear)
            self.click(screen, clear_all)
            self.click(screen, delete)
            self.assertIsNone(screen.dialog)
            screen.draw()
            self.assertFalse(screen.history_buttons)

    def test_the_red_x_deletes_a_pilot_after_asking(self):
        model = self.make_trained("Yehat")
        screen = train_pilots.TrainingScreen(self.surface)
        yehat = screen.order.index("Yehat")
        self.assertTrue(screen.trained["Yehat"])
        self.assertFalse(screen.trained["Vux"])
        screen.draw()

        self.click(screen, screen._delete_rect(yehat).center)
        self.assertIn("Yehat", screen.dialog.message)
        screen.draw()
        self.click(screen, screen.dialog.cancel_button.rect.center)
        self.assertIsNone(screen.dialog)
        self.assertTrue(model.exists())

        self.click(screen, screen._delete_rect(yehat).center)
        self.confirm(screen)
        self.assertFalse(model.exists())
        self.assertFalse(screen.trained["Yehat"])
        # No x for a ship without training, nor while a run is under way.
        self.click(screen, screen._delete_rect(screen.order.index("Vux")).center)
        self.assertIsNone(screen.dialog)

    def test_delete_all_wants_yes_typed(self):
        models = [self.make_trained(ship) for ship in ("Yehat", "Vux")]
        save_schedule(Schedule(ships=("Yehat",)))
        screen = train_pilots.TrainingScreen(self.surface)
        screen.draw()
        self.assertTrue(screen.delete_all_button.enabled)

        self.click(screen, screen.delete_all_button.rect.center)
        dialog = screen.dialog
        self.click(screen, dialog.confirm_button.rect.center)
        self.assertEqual(dialog.focus.focus, "cancel")
        self.assertTrue(all(model.exists() for model in models))
        screen.handle_event(pygame.event.Event(pygame.TEXTINPUT, text="yes"))
        screen.draw()
        self.assertEqual(dialog.focus.focus, "cancel")
        screen.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB))
        self.assertEqual(dialog.focus.focus, "confirm")
        screen.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r"))

        self.assertIsNone(screen.dialog)
        self.assertFalse(any(model.exists() for model in models))
        self.assertEqual(load_schedule().ships, ())
        self.assertFalse(any(screen.trained.values()))
        screen.draw()
        self.assertFalse(screen.delete_all_button.enabled)

    def test_bands_touch_and_text_sits_in_their_middle(self):
        screen = train_pilots.TrainingScreen(self.surface)
        for index in range(-1, len(SHIP_TYPE_CATALOG_ORDER) + 1):
            self.assertEqual(screen._row_rect(index).bottom, screen._row_rect(index + 1).top)
        row = screen._row_rect(3)
        font = screen.table_font
        top = screen._text_top(font, row)
        cap = font.metrics("H")[0][3]
        middle = top + font.get_ascent() - cap / 2
        self.assertLessEqual(abs(middle - row.centery), 1)

    def test_the_table_is_monospaced_and_fits_its_widest_entries(self):
        from src.training.ppo.schedule import format_clock

        screen = train_pilots.TrainingScreen(self.surface)
        font = screen.table_font
        # No taller than the screen's other text, and every character as wide.
        self.assertLessEqual(font.metrics("H")[0][3], screen.font.metrics("H")[0][3])
        advance = train_pilots._advance(font, "0")
        for text in ("00:01:11", "00:00:20", "+0.12 ±0.03", "Exploiter (Androsynth)"):
            self.assertEqual(train_pilots._advance(font, text), len(text) * advance)
        # Each column holds its widest entries, in order, without touching.
        names = [column for column, _text in train_pilots.HEADERS]
        for column, texts in train_pilots.WIDEST_ENTRIES.items():
            for text in texts:
                width = train_pilots._advance(font, text.format(ship="Androsynth"))
                self.assertLessEqual(width, screen.right_edges[column] - screen.columns[column], text)
        for left, right in zip(names, names[1:]):
            self.assertLess(screen.right_edges[left], screen.columns[right])
        found = train_pilots.WIDEST_FOUND.format(ship="Androsynth")
        self.assertLessEqual(train_pilots._advance(font, found), screen.right_edges["pace"] - screen.columns["dealt"])
        self.assertEqual(screen._result_rect(0, "dealt").width, screen._result_rect(0, "panel").width)
        for key in train_pilots.CHARTED:
            self.assertEqual(screen._header_rect(key).centerx, screen._result_rect(0, key).centerx)
        self.assertLessEqual(screen.right_edges["remaining"], screen.delete_left)
        # Times keep their right edge as the seconds go by.
        blits = []
        screen.screen = mock.Mock(blit=lambda surface, place: blits.append((surface.get_width(), place[0])))
        for seconds in range(60, 80):
            screen._text(format_clock(seconds), "time", screen._row_rect(0))
        self.assertEqual(len({left for _width, left in blits}), 1)

    def test_column_separators_run_from_headings_through_totals_except_inside_exploiter_results(self):
        names = [column for column, _ in train_pilots.HEADERS]
        for width, height in ((800, 500), (1280, 800), (1536, 960)):
            with self.subTest(width=width), mock.patch.multiple(const, SCREEN_WIDTH=width, SCREEN_HEIGHT=height):
                surface = pygame.Surface((width, height))
                screen = train_pilots.TrainingScreen(surface)
                with mock.patch("pygame.mouse.get_pos", return_value=(-1, -1)):
                    screen.draw()
                top = screen._row_rect(-1).top
                bottom = screen._totals_rect().bottom
                exploiter = screen._exploiter_rect()
                for left, right in zip(names, names[1:]):
                    x = (screen.right_edges[left] + screen.columns[right]) // 2
                    for y in range(top, bottom):
                        shared = left in ("dealt", "panel") and exploiter.top <= y < exploiter.bottom
                        self.assertEqual(surface.get_at((x, y))[:3] == train_pilots.COLUMN_SEPARATOR, not shared, (left, y))
                    for point in ((x, top - 1), (x, bottom), (x - 1, top), (x + 1, top)):
                        self.assertNotEqual(surface.get_at(point)[:3], train_pilots.COLUMN_SEPARATOR)

    def test_exploiter_state_keeps_the_table_font_and_does_not_change_while_pausing(self):
        for width, height in ((800, 500), (1024, 640), (1280, 800), (1536, 960), (1920, 1200)):
            with self.subTest(width=width), mock.patch.multiple(const, SCREEN_WIDTH=width, SCREEN_HEIGHT=height):
                screen = train_pilots.TrainingScreen(pygame.Surface((width, height)))
                screen.session.process = FakeProcess()
                screen.schedule = replace(screen.schedule, exploiter_settings=ExploiterSettings(iterations=30))
                screen.session._read({"kind": "turn", "ship": "Androsynth", "role": "exploiter"})
                screen.session._read({"kind": "status", "ship": "Androsynth", "text": "Simulating", "iteration": 28})
                state = screen._exploiter_labels()[1][0]
                name = "Androsy." if width == 1280 else "Androsynth"
                self.assertEqual(state, f"{name} 29/30 Simulating")
                screen.session.process.pause()
                self.assertEqual(screen._exploiter_labels()[1][0], state)
                with mock.patch.object(screen, "_blit") as draw:
                    screen._text(state, "state", screen._exploiter_rect())
                font, text, x, *_ = draw.call_args.args
                self.assertIs(font, screen.table_font)
                self.assertLessEqual(x + train_pilots._advance(font, text), screen.right_edges["state"])
                self.assertLess(screen.right_edges["state"], screen.columns["run"])
                if width == 1536:
                    self.assertEqual(screen.right_edges["state"] - x, 27 * train_pilots._advance(font, "0"))
                    self.assertEqual(screen.columns["run"] - screen.right_edges["state"], 18)

    def test_exploiter_state_abbreviates_only_the_ship_for_larger_counts(self):
        screen = train_pilots.TrainingScreen(self.surface)
        screen.session.process = FakeProcess()
        screen.schedule = replace(screen.schedule, exploiter_settings=ExploiterSettings(iterations=120))
        screen.session._read({"kind": "turn", "ship": "Androsynth", "role": "exploiter"})
        screen.session._read({"kind": "status", "ship": "Androsynth", "text": "Simulating", "iteration": 100})
        self.assertEqual(screen._exploiter_labels()[1][0], "Androsy. 101/120 Simulating")
        screen.session._read({"kind": "status", "ship": "Androsynth", "text": "Learning", "iteration": 100})
        self.assertEqual(screen._exploiter_labels()[1][0], "Androsynth 101/120 Learning")

    def test_iteration_counts_share_padding_spacing_and_font_with_the_totals(self):
        screen = train_pilots.TrainingScreen(self.surface)
        drawn = []
        screen._blit = lambda font, text, left, row, color: drawn.append((font, text, left))

        def render(column, entries):
            drawn.clear()
            screen._fit_numbers(column, entries)
            for index, text in enumerate(entries):
                screen._text(text, column, screen._row_rect(index))
            self.assertEqual(len({font.get_height() for font, _text, _x in drawn}), 1)
            for font, text, left in drawn:
                self.assertGreaterEqual(left, screen.columns[column])
                self.assertLessEqual(left + train_pilots._advance(font, text), screen.right_edges[column])
            return [text for _font, text, _left in drawn]

        for column in ("run", "iterations"):
            self.assertEqual(render(column, ["9/20", "121/200", "30"]), ["  9 /  20", "121 / 200", " 30"])
            self.assertEqual(render(column, ["9/20", "99999/99999"]), ["    9 /    20", "99999 / 99999"])
            self.assertEqual(drawn[0][0].get_height(), screen.table_font.get_height())
            # Drop the spaces when necessary before making the entire column smaller.
            self.assertEqual(render(column, ["1/2", "1234567/123456"]), ["      1/     2", "1234567/123456"])
            self.assertEqual(drawn[0][0].get_height(), screen.table_font.get_height())
            render(column, ["1/2", "123456789/987654321"])
            self.assertLess(drawn[0][0].get_height(), screen.table_font.get_height())
            self.assertEqual(render(column, ["1", "22"]), [" 1", "22"])
        self.assertEqual(render("dealt", ["0.21", "12.00"]), [" 0.21", "12.00"])
        self.assertEqual(render("dealt", ["0.95 | -0.56", "12.00 | +11.22", "0.50"]),
                         [" 0.95 |   -0.56", "12.00 |  +11.22", " 0.50"])
        self.assertEqual(render("panel", ["+0.21", "-12.00"]), [" +0.21", "-12.00"])

    def test_waiting_exploiters_count_the_iterations_before_their_phase(self):
        from src.training.ppo.schedule import ShipProgress

        save_schedule(Schedule(ships=("Yehat", "Vux"), turn_iterations=10, run_iterations=100))
        screen = train_pilots.TrainingScreen(self.surface)
        screen.progress["Yehat"] = ShipProgress("Yehat", "ppo", 4)
        screen.progress["Vux"] = ShipProgress("Vux", "ppo", 20)
        # The first phase follows 20 iterations per ship, after Yehat reaches 10.
        self.assertEqual(screen._exploiter_labels()[1][0], "Waiting (46)")

    def test_the_exploiters_row_shows_the_newest_exploiters_find_in_one_line(self):
        from src.UI import ui

        check = {"net_difference": 0.42, "net_half_width": 0.2, "by_opponent": {"Spathi": [1.1, 0.4], "Vux": [-0.2, 0.3]}}
        before, result, clear, after = train_pilots.exploiter_found("Orz", check, 1.68)
        self.assertEqual(before + result + after, "Orz: +0.28 ±0.13, best vs Spathi +0.73")
        self.assertEqual(clear, (176, 255, 139))
        unclear = {"net_difference": 0.05, "net_half_width": 0.2}
        self.assertEqual(train_pilots.exploiter_found("Orz", unclear, 0.05), ("Orz: ", "+0.03 ±0.13", None, ""))
        self.assertEqual(train_pilots.exploiter_found("Orz", {}, 0), ("Orz: ", "-", None, ""))
        # Drawn from Damage, one piece after another, only the result shaded green.
        screen = train_pilots.TrainingScreen(self.surface)
        screen.exploiter_check = ("Orz", check, 1.68)
        drawn = []
        screen._blit = lambda font, text, left, row, color: drawn.append((font, text, left, color))
        with mock.patch("pygame.mouse.get_pos", return_value=screen._exploiter_rect().midleft):
            screen.draw()
        pieces = {text: (font, left, color) for font, text, left, color in drawn}
        orz, result, best = pieces["Orz: "], pieces["+0.28 ±0.13"], pieces[", best vs Spathi +0.73"]
        self.assertEqual(orz[1], screen.columns["dealt"])
        self.assertEqual(result[1], orz[1] + train_pilots._advance(orz[0], "Orz: "))
        self.assertEqual(best[1], result[1] + train_pilots._advance(orz[0], "+0.28 ±0.13"))
        self.assertEqual((orz[2], result[2], best[2]), (ui.WHITE, clear, ui.WHITE))

    def test_ship_scores_scale_independently_to_current_absolute_maxima(self):
        from src.training.ppo.schedule import ShipProgress
        from src.UI import ui

        screen = train_pilots.TrainingScreen(self.surface)
        for ship, mean, net in (("Yehat", 4.5, -6.0), ("Vux", 18.0, 1.5)):
            screen.progress[ship] = ShipProgress(
                ship, "ppo", 10, dealt_mean=mean, dealt_history=((10, mean),),
                panel={"pool_newer": net}, panel_history=((10, net),),
            )
        rows = self.drawn_texts(screen)
        yehat = rows[screen._row_rect(screen.order.index("Yehat")).top]
        vux = rows[screen._row_rect(screen.order.index("Vux")).top]
        self.assertEqual((yehat["dealt"][1], vux["dealt"][1]), ((202, 255, 178), ui.BRIGHT_GREEN))
        self.assertEqual((yehat["panel"][1], vux["panel"][1]), (ui.RED, (202, 255, 178)))
        screen.progress["Vux"] = replace(screen.progress["Vux"], dealt_mean=0)
        rows = self.drawn_texts(screen)
        self.assertEqual(rows[screen._row_rect(screen.order.index("Yehat")).top]["dealt"][1], ui.BRIGHT_GREEN)
        self.assertEqual(train_pilots.score_color(0.004, 0), ui.WHITE)

    def test_exploiter_results_shade_from_white_to_green_or_red_by_size_unless_unclear(self):
        from src.UI import ui

        full = 2.0

        def color(value, half=None):
            return train_pilots.result_color(value, half, full=full)

        # Unclear (the margin reaches past zero) or zero: the row's colour.
        self.assertIsNone(color(0.15, 0.2))
        self.assertIsNone(color(-0.2, 0.2))
        self.assertIsNone(color(0.0))
        # Fully green or red at the full size and beyond.
        self.assertEqual(color(full), ui.BRIGHT_GREEN)
        self.assertEqual(color(3 * full, 0.2), ui.BRIGHT_GREEN)
        self.assertEqual(color(-full), ui.RED)
        # Without a margin (vs Pool), halfway at a quarter of it (a square-root curve).
        self.assertEqual(color(full / 4), (202, 255, 178))
        self.assertEqual(color(-full / 4), (255, 128, 128))
        # With one, clearing zero jumps halfway at once and the curve shades
        # the other half: a quarter of the full size is three quarters of the way.
        self.assertEqual(color(-full / 4, 0.1), (255, 64, 64))
        self.assertEqual(color(full / 4, 0.1), (176, 255, 139))
        just_clear = color(0.0002, 0.0001)
        self.assertEqual(just_clear[1], 255)
        self.assertTrue(200 <= just_clear[0] < 203 and 176 <= just_clear[2] < 178, just_clear)
        # A margin of zero still marks a checked result: it jumps.
        self.assertEqual(color(full / 4, 0.0), color(full / 4, 0.1))
        # Clear results with a margin are never fainter than without one.
        for value in (0.05, 0.25, 0.5, 1.0, 2.0):
            self.assertLessEqual(color(value, 0.01)[2], color(value)[2], value)
        magnitudes = (0.05, 0.25, 0.5, 0.75, 1.0, full)
        greens = [color(value, 0.01) for value in magnitudes]
        self.assertEqual(greens, sorted(greens, key=lambda shade: -shade[2]))
        self.assertEqual(len(set(greens)), len(greens))
        # Bigger results are further from white.
        greens = [color(value) for value in magnitudes]
        reds = [color(-value) for value in magnitudes]
        self.assertEqual(greens, sorted(greens, key=lambda shade: -shade[2]))
        self.assertEqual(len(set(greens)), len(greens))
        self.assertEqual(reds, sorted(reds, key=lambda shade: -shade[1]))
        self.assertEqual(len(set(reds)), len(reds))
        self.assertTrue(all(shade[0] == 255 for shade in reds))

    def test_hovering_a_pace_names_the_opponents_it_is_quiet_against(self):
        from src.training.ppo.schedule import ShipProgress

        progress = ShipProgress(
            "Vux", "ppo", 10, pace_p90=18.4, baseline_pace_p90=11.0, pace_limit=15.0,
            pace_longest=(("Arilou", 19.0, 9.5),), pace_quieter=(("Arilou", 3, 1, 8),),
        )
        details = train_pilots.pace_details(progress)
        self.assertIn("Arilou 19.0s (9.5)", details)
        self.assertIn("Arilou 3/8 (1)", details)
        # Without an opponent over the limit, only the longest spells.
        calm = replace(progress, pace_quieter=())
        self.assertEqual(train_pilots.pace_details(calm).splitlines()[1:], ["  Arilou 19.0s (9.5)"])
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

        # Both paces keep their decimal points in place, row to row.
        self.assertEqual(label(7.9, 6.2), (" 7.9s", "  (6.2)", None))
        self.assertEqual(label(18.4, 11.0), ("18.4s", " (11.0)", ui.RED))
        lines = ["".join(label(*paces)[:2]) for paces in ((7.9, 6.2), (18.4, 11.0), (9.0, 10.5))]
        self.assertEqual({line.index(".") for line in lines}, {2})
        self.assertEqual({line.rindex(".") for line in lines}, {9})
        # Over the limit but no quieter than the baseline: the ship is slow.
        self.assertIsNone(label(18.0, 19.0)[2])
        self.assertIsNone(screen._pace_label(ShipProgress("Vux", "ppo", 10)))
        screen.progress["Vux"] = ShipProgress("Vux", "ppo", 10, pace_p90=18.4, baseline_pace_p90=11.0, pace_limit=15.0)
        with mock.patch("pygame.mouse.get_pos", return_value=screen._header_rect("pace").center):
            screen.draw()

    def drawn_texts(self, screen):
        """What ``draw`` writes in the table: (text, colour) by column, by
        row top. A line drawn in pieces keeps its first under its column and
        the rest as "column:1" and on."""

        found = {}

        def text(value, column, row, color=train_pilots.ui.WHITE, *, through=None):
            found.setdefault(row.top, {})[column] = (value, color)

        def pieces(parts, column, through, row):
            for index, (value, color) in enumerate(parts):
                found.setdefault(row.top, {})[f"{column}:{index}" if index else column] = (value, color)

        screen._text = text
        screen._pieces = pieces
        screen.draw()
        return found

    def test_the_row_training_is_outlined_ticked_rows_white_and_unticked_rows_grey(self):
        from src.UI import ui
        from src.training.ppo.schedule import ShipProgress

        grey = train_pilots.INACTIVE_COLOR
        save_schedule(Schedule(ships=("Yehat", "Vux", "Arilou")).start_run({"Yehat": 0, "Vux": 0, "Arilou": 0}))
        screen = train_pilots.TrainingScreen(self.surface)
        fleeing = {"pace_p90": 18.4, "baseline_pace_p90": 11.0, "pace_limit": 15.0}
        screen.progress["Yehat"] = ShipProgress(
            "Yehat", "ppo", 10, dealt_mean=0.5, panel={"pool_newer": 0.3}, **fleeing
        )
        screen.progress["Vux"] = ShipProgress("Vux", "ppo", 10, dealt_mean=0.05)
        screen.progress["Arilou"] = ShipProgress("Arilou", "ppo", 10, panel={"pool_newer": -0.5})
        screen.progress["Spathi"] = ShipProgress(
            "Spathi", "ppo", 30, dealt_mean=0.5, panel={"pool_newer": 0.3}, **fleeing
        )
        process = screen.session.process = FakeProcess()
        process.messages = [{"kind": "turn", "ship": "Yehat", "role": "main", "seconds": 0.0}]
        screen._poll()

        rows = self.drawn_texts(screen)

        def row(ship):
            return rows[screen._row_rect(screen.order.index(ship)).top]

        # Training: white like any ticked row, a clear result and vs Pool
        # shaded green by their size and a fleeing pace red. A yellow border marks it.
        yehat = row("Yehat")
        for column in ("ship", "state", "iterations", "time", "remaining"):
            self.assertEqual(yehat[column][1], ui.WHITE, column)
        for ship, outlined in (("Yehat", True), ("Vux", False)):
            rect = screen._row_rect(screen.order.index(ship))
            edge = self.surface.get_at((rect.centerx, rect.bottom - 1))
            self.assertEqual(tuple(edge[:3]) == train_pilots.ACTIVE_BORDER, outlined, ship)
            for x in screen.column_boundaries.values():
                edge = self.surface.get_at((x, rect.bottom - 1))
                self.assertEqual(edge[:3] == train_pilots.ACTIVE_BORDER, outlined, ship)
        shaded = train_pilots.score_color
        self.assertEqual(
            (yehat["dealt"][1], yehat["panel"][1], yehat["pace"][1]),
            (ui.BRIGHT_GREEN, shaded(0.20, 0.33), ui.RED),
        )
        # Only the pilot's pace is red: the baseline's, in parentheses, is not a verdict.
        self.assertEqual(yehat["pace:1"], (" (11.0)", ui.WHITE))
        # Absolute output and negative pool scores use separate scales.
        vux, arilou = row("Vux"), row("Arilou")
        self.assertEqual(vux["dealt"][1], shaded(0.03, 0.33))
        self.assertEqual(arilou["panel"][1], ui.RED)
        # An unticked row is grey throughout, its results kept but not coloured.
        spathi = row("Spathi")
        self.assertEqual(spathi["dealt"][0], "0.33")
        self.assertEqual({color for _text, color in spathi.values()}, {grey})
        # The exploiters' row is white while ticked, like the ships'.
        exploiters = rows[screen._exploiter_rect().top]
        self.assertEqual(exploiters["ship"], ("    Exploiter", ui.WHITE))
        # Turn numbers are right-aligned and unticked ships keep their room,
        # so every name starts in the same place.
        names = [row(ship)["ship"][0] for ship in screen.order]
        self.assertEqual(names[:3], [" 1. Yehat", " 2. Vux", " 3. Arilou"])
        self.assertEqual(row("Spathi")["ship"][0], "    Spathi")
        self.assertEqual({len(name) - len(ship) for name, ship in zip(names, screen.order)}, {4})
        screen.session.process = None

    def test_unticked_exploiters_are_grey_and_counted_nowhere(self):
        save_schedule(Schedule(ships=("Yehat",), turn_iterations=10, run_iterations=200, exploiters=False))
        screen = train_pilots.TrainingScreen(self.surface)
        exploiters = self.drawn_texts(screen)[screen._exploiter_rect().top]
        self.assertEqual({color for _text, color in exploiters.values()}, {train_pilots.INACTIVE_COLOR})
        self.assertNotIn("iterations", exploiters)
        self.assertNotIn("run", exploiters)
        self.assertEqual((screen._totals()["run"], screen._totals()["iterations"]), ("0/200", "0/200"))

    def test_the_exploiters_row_and_the_run_total_count_the_runs_exploiter_iterations(self):
        # Two exploiter phases (after 20 and 130) of 2 ships x 14 iterations.
        save_schedule(Schedule(ships=("Yehat", "Vux"), turn_iterations=10, run_iterations=200))
        screen = train_pilots.TrainingScreen(self.surface)
        self.assertEqual(screen._exploiter_labels()[2], "0/56")
        # They are the run's iterations, not a pilot's: under Run Iterations,
        # and in its total only.
        exploiters = self.drawn_texts(screen)[screen._exploiter_rect().top]
        self.assertEqual(exploiters["run"][0], "0/56")
        self.assertNotIn("iterations", exploiters)
        self.assertEqual((screen._totals()["run"], screen._totals()["iterations"]), ("0/456", "0/400"))
        # Past the first phase, a paused run counts it done, and the second's
        # first exploiter's iterations.
        schedule = Schedule(ships=("Yehat", "Vux"), turn_iterations=10, run_iterations=200)
        save_schedule(replace(schedule.start_run({"Yehat": 0, "Vux": 0}), phases=1, phase=True, exploiter_iteration=7))
        screen = train_pilots.TrainingScreen(self.surface)
        self.assertEqual(screen._exploiter_labels()[2], "35/56")

    def test_log_footer_attaches_to_totals_shows_the_latest_line_and_opens_the_log(self):
        from src.training.ppo.schedule import log_path, schedule_path

        log_path(schedule_path()).write_text("first line\n2026-12-06 11:53 Utwig panel " + "x" * 500 + "\n\n",
                                             encoding="utf-8")
        screen = train_pilots.TrainingScreen(self.surface)
        box = screen.status_rect
        self.assertEqual(box.top, screen._totals_rect().bottom)
        self.assertEqual(box.size, screen._totals_rect().size)
        self.assertEqual(box.left, screen.table_left)
        screen._draw_status((-1, -1))
        self.assertEqual(self.surface.get_at(box.topleft)[:3], train_pilots.ui.GREY)
        self.assertNotEqual(self.surface.get_at((box.left, box.bottom - 1))[:3], train_pilots.ui.GREY)
        # The log's latest line, from before the screen opened, cut to fit.
        self.assertTrue(screen._status_line().startswith("2026-12-06 11:53 Utwig panel"))
        drawn = []
        screen._blit = lambda font, text, left, row, color: drawn.append((font, text, left))
        screen._draw_status((-1, -1))
        font, text, left = drawn[-1]
        self.assertIs(font, screen.status_font)
        self.assertLess(font.get_height(), screen.table_font.get_height())
        self.assertTrue(text.endswith("..."))
        self.assertGreater(left, box.left)
        self.assertLessEqual(left + train_pilots._advance(font, text), box.right)
        # Its tooltip gives the whole line only when the box cuts it.
        self.assertEqual(screen.status_tooltip(), f"{screen._status_line()}\n\n{log_path(schedule_path())}")
        with mock.patch.object(screen, "_status_line", return_value="Schedule cleared."):
            self.assertEqual(screen.status_tooltip(), str(log_path(schedule_path())))
        with mock.patch.object(screen, "_open_log") as opened:
            self.click(screen, box.center)
        opened.assert_called_once()
        self.assertIsNone(train_pilots.latest_log_line(Path(const.USER_DATA_ROOT) / "missing.log"))

    def test_unchecked_and_locked_buttons_show_the_row_through_the_outline(self):
        for locked in (False, True):
            plan = Schedule(ships=("Vux",), exploiters=locked)
            save_schedule(plan.start_run({}) if locked else plan)
            screen = train_pilots.TrainingScreen(self.surface)
            screen.background = None
            with mock.patch("pygame.mouse.get_pos", return_value=(-1, -1)):
                screen.draw()
            ship = screen._ship_button_rect(screen.order.index("Vux" if locked else "Yehat"))
            for button in (ship, screen._exploiter_button_rect()):
                self.assertEqual(self.surface.get_at(button.midtop)[:3], train_pilots.INACTIVE_COLOR)
                # Compare the interior above the lettering with the adjacent row band.
                x = button.centerx
                self.assertEqual(self.surface.get_at((x, button.top + 2)), self.surface.get_at((x, button.top - 1)))

    def test_locked_name_buttons_line_up_and_frame_both_override_markers(self):
        from src.training.ppo.pace import PaceRule

        plan = Schedule(ships=("Vux",), pace_overrides={"Vux": PaceRule()},
                        damage_overrides={"Vux": DamageRewards()})
        save_schedule(plan.start_run({}))
        screen = train_pilots.TrainingScreen(self.surface)
        ship = screen._ship_button_rect(0)
        exploiter = screen._exploiter_button_rect()
        self.assertEqual((exploiter.left, exploiter.size), (ship.left, ship.size))
        with mock.patch("pygame.mouse.get_pos", return_value=(-1, -1)):
            screen.draw()
        for button in (ship, screen._ship_button_rect(1), exploiter):
            for point in (button.midleft, button.midtop, (button.centerx, button.bottom - 1)):
                self.assertEqual(self.surface.get_at(point)[:3], train_pilots.INACTIVE_COLOR)
        self.assertEqual(self.surface.get_at((ship.right - 7, ship.top))[:3], train_pilots.ui.BRIGHT_GREEN)
        self.assertEqual(self.surface.get_at((ship.right - 7, ship.bottom - 1))[:3], train_pilots.DAMAGE_MARKER)

    def test_exploiter_dialog_previews_draft_and_saves_only_on_ok(self):
        save_schedule(Schedule(ships=("Yehat",), turn_iterations=2, run_iterations=750))
        screen = train_pilots.TrainingScreen(self.surface)
        button = screen._exploiter_button_rect()
        self.click(screen, button.center)
        dialog = screen.dialog
        self.assertTrue(screen.exploiters)
        self.assertIn("11.6%", dialog._preview_lines()[0])
        self.assertIn("7 phases at 20, 130, 240, 350, 460, 570, 680", dialog._preview_lines())
        slider = dialog.sliders["iterations"]
        with mock.patch.object(pygame.mouse, "get_pos", return_value=slider.rect.center), \
                mock.patch.object(train_pilots.ui, "draw_tooltip") as tooltip:
            screen.draw()
        self.assertIn("first 3 iterations train only the critic", tooltip.call_args.args[2])
        half_life = dialog.sliders["half_life"]
        for value, interval in ((7, "every 7 iterations"), (1, "every iteration")):
            half_life.value = value
            with mock.patch.object(pygame.mouse, "get_pos", return_value=half_life.rect.center), \
                    mock.patch.object(train_pilots.ui, "draw_tooltip") as tooltip:
                screen.draw()
            self.assertIn(f"halves {interval}", tooltip.call_args.args[2])
            self.assertIn("coded pilot", tooltip.call_args.args[2])
        self.drag(screen, slider.get_handle_rect().center, slider.line_rect.bottomright)
        self.assertIn("21.9%", dialog._preview_lines()[0])
        self.assertEqual(load_schedule().exploiter_settings.iterations, 14)
        self.click(screen, dialog.buttons[2].rect.center)
        self.assertIsNone(screen.dialog)
        self.click(screen, button.center)
        dialog = screen.dialog
        self.assertEqual(dialog._settings(), ExploiterSettings())
        custom = ExploiterSettings(30, 80, 12, 5)
        for key, value in vars(custom).items():
            dialog.sliders[key].value = value
        self.click(screen, dialog.buttons[1].rect.center)
        self.assertEqual(load_schedule().exploiter_settings, custom)
        self.assertEqual(screen._exploiter_counts(screen._plan()), (0, 108))
        self.assertIn("then every 80", screen._draw_exploiter_row(screen._plan(), button.center, True)[0])
        self.click(screen, screen._exploiter_check_rect().center)
        self.click(screen, button.center)
        self.assertIn("Exploiters off", screen.dialog._preview_lines())
        self.click(screen, screen.dialog.buttons[0].rect.center)
        self.assertEqual(screen.dialog._settings(), ExploiterSettings())
        self.assertEqual(load_schedule().exploiter_settings, custom)
        self.click(screen, screen.dialog.buttons[1].rect.center)
        self.assertFalse(load_schedule().exploiters)
        self.assertEqual(load_schedule().exploiter_settings, ExploiterSettings())

    def test_exploiter_dialog_locked_while_paused_or_running_and_uses_whole_run_time(self):
        plan = Schedule(ships=("Vux",), run_iterations=200).start_run({})
        plan = replace(plan.add_seconds("Vux", 900).add_exploiter_seconds(70, 14), phases=1, round=11)
        save_schedule(plan)
        screen = train_pilots.TrainingScreen(self.surface)
        screen.progress["Vux"] = ShipProgress("Vux", "ppo", 100, seconds=1000)
        # 900 s spent + 1000 s left for the ship, 70 + 70 for exploiters.
        self.assertAlmostEqual(screen._exploiter_time_share(plan), 140 / 2040)
        for process in (None, FakeProcess()):
            screen.session.process = process
            self.click(screen, screen._exploiter_button_rect().center)
            dialog = screen.dialog
            screen.draw()
            self.assertIn("6.9% of estimated time", dialog._preview_lines()[0])
            self.assertEqual([button.text for button in dialog.buttons], ["Close"])
            for slider in dialog.sliders.values():
                self.assertFalse(slider.enabled)
                self.drag(screen, slider.get_handle_rect().center, slider.line_rect.bottomright)
            self.assertEqual(dialog._settings(), plan.exploiter_settings)
            with mock.patch.object(train_pilots, "save_schedule") as save:
                screen.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN))
                save.assert_not_called()
            self.assertIsNone(screen.dialog)
        screen.session.process = None

    def test_endless_exploiter_estimates_use_selected_ship_rates_and_one_phase_per_round(self):
        plan = Schedule(ships=("Yehat", "Vux"), endless=True, turn_iterations=10,
                        exploiter_settings=ExploiterSettings(13, 3, 5, 7)).start_run({})
        save_schedule(plan.add_exploiter_seconds(50, 5))
        screen = train_pilots.TrainingScreen(self.surface)
        screen.progress["Yehat"] = ShipProgress("Yehat", "ppo", 10, seconds=200, copy_seconds=100)
        screen.progress["Vux"] = ShipProgress("Vux", "ppo", 10, seconds=300)
        self.click(screen, screen._exploiter_button_rect().center)
        shares, counts, phases = screen.dialog._preview_lines()
        self.assertIn("33.3% of iterations", shares)
        self.assertIn("20.0% of estimated time", shares)
        self.assertIn("10 main + 5 exploiter", counts)
        self.assertIn("20, 30, 40", phases)
        self.assertTrue(phases.endswith("..."))

    def test_the_exploiters_check_explains_itself_apart_from_the_row(self):
        screen = train_pilots.TrainingScreen(self.surface)
        stats = screen._exploiter_stats_rect()
        self.assertLess(stats.left, screen.columns["dealt"])
        self.assertGreater(stats.left, screen.right_edges["iterations"])
        self.assertGreater(stats.right, screen.right_edges["pace"])
        self.assertLess(stats.right, screen.columns["time"])
        plan = screen._plan()
        for point, expected in (
            (stats.center, train_pilots.FOUND_TOOLTIP),
            (screen._cell_rect(len(SHIP_TYPE_CATALOG_ORDER), "state").center, train_pilots.EXPLOITER_TOOLTIP),
        ):
            self.assertEqual(screen._draw_exploiter_row(plan, point, True)[0], expected)

    def test_the_ship_heading_sorts_before_and_during_a_run(self):
        save_schedule(Schedule(ships=("Vux", "Arilou")))
        screen = train_pilots.TrainingScreen(self.surface)
        button, word = screen._sort_button_rect("ship"), screen._header_rect("ship")
        self.assertEqual(button.left, screen.columns["ship"])
        self.assertLess(button.right, screen.columns["state"])
        self.assertTrue(screen._row_rect(-1).contains(button))
        self.assertTrue(button.contains(word))
        # The word is centred with its arrows, so it sits left of the middle.
        self.assertLess(word.centerx, button.centerx)
        self.assertGreater(word.left, button.left)

        # Anywhere on the button sorts, A to Z, then Z to A.
        names = {ship: ship.lower() for ship in screen.order}
        self.assertEqual(screen._sorting(names), 1)
        self.drag(screen, screen._handle_rect(0).center, screen._row_rect(4).center)
        self.assertEqual(screen._sorting(names), 0)
        with mock.patch("pygame.mouse.get_pos", return_value=(button.left + 2, button.centery)):
            screen.draw()
        self.click(screen, (button.left + 2, button.centery))
        self.assertEqual((screen._sorting(names), screen.order[:2]), (1, ["Arilou", "Vux"]))
        self.click(screen, (button.right - 2, button.centery))
        self.assertEqual((screen._sorting(names), screen.order[:2]), (-1, ["Vux", "Arilou"]))
        screen.draw()

        # The same button now only changes the listing.
        save_schedule(Schedule(ships=("Vux", "Arilou")).start_run({"Vux": 0, "Arilou": 0}))
        screen = train_pilots.TrainingScreen(self.surface)
        screen.draw()
        self.assertEqual(screen._header_rect("ship"), word)
        self.click(screen, (button.left + 2, button.centery))
        self.assertEqual(screen.order[:2], ["Arilou", "Vux"])
        self.assertEqual(screen._plan().ships, ("Vux", "Arilou"))
        self.click(screen, screen._clock_rect().center)
        self.assertEqual(screen.order[:2], ["Vux", "Arilou"])

    def test_short_fights_match_checks_and_warn_only_if_the_pace_limit_never_applies(self):
        from src.training.ppo.pace import PaceRule

        red = train_pilots.ui.RED

        def warnings(screen):
            screen.draw()
            return screen.fight_slider.label_color, screen.pace_slider.label_color

        def tooltip(screen, slider):
            return screen._strip_tooltip(slider.rect.center)[0]

        save_schedule(Schedule(ships=("Vux",), fight_seconds=50, pace=PaceRule(limit_seconds=30)))
        screen = train_pilots.TrainingScreen(self.surface)
        self.assertEqual(warnings(screen), (None, None))
        self.assertEqual(tooltip(screen, screen.fight_slider), train_pilots.FIGHT_LENGTH_TOOLTIP)
        self.assertEqual(tooltip(screen, screen.pace_slider), pilot_pacing.PACE_LIMIT_TOOLTIP)

        screen.fight_slider.value = 35
        self.assertEqual(warnings(screen), (None, None))
        self.assertEqual(tooltip(screen, screen.fight_slider), train_pilots.FIGHT_LENGTH_TOOLTIP)
        screen.fight_slider.value = 30
        self.assertEqual(warnings(screen), (None, red))
        self.assertEqual(
            tooltip(screen, screen.pace_slider),
            f"{pilot_pacing.PACE_LIMIT_TOOLTIP}\n{train_pilots.PACE_PAST_FIGHT_WARNING}",
        )
        # Off, the limit never applies anyway.
        self.click(screen, screen.pace_off_rect.center)
        self.assertEqual(warnings(screen), (None, None))

        # A run's fixed controls keep their warnings, their red halfway to grey.
        rule = PaceRule(limit_seconds=25)
        save_schedule(Schedule(ships=("Vux",), fight_seconds=25, pace=rule).start_run({"Vux": 0}))
        screen = train_pilots.TrainingScreen(self.surface)
        self.assertEqual(warnings(screen), (None, red))
        self.assertFalse(screen.pace_slider.enabled)
        self.assertEqual(screen.pace_slider._label_color(), (177, 50, 50))
        self.assertEqual(
            tooltip(screen, screen.pace_slider),
            f"{pilot_pacing.PACE_LIMIT_TOOLTIP}\n{train_pilots.PACE_PAST_FIGHT_WARNING}\n{train_pilots.LOCKED_TOOLTIP}",
        )

    def test_run_iterations_move_in_whole_turns_and_keep_the_length_asked_for(self):
        save_schedule(Schedule(ships=("Vux",), turn_iterations=10, run_iterations=200))
        screen = train_pilots.TrainingScreen(self.surface)
        slider = screen.run_slider
        self.assertEqual((slider.value, slider.step, slider.min_val, slider.max_val), (200, 10, 10, 1010))

        # Another turn length shows the length asked for in its whole turns,
        # and going back finds it unchanged.
        screen.turn_slider.value = 15
        screen.draw()
        self.assertEqual((slider.value, slider.step, slider.min_val, slider.max_val), (210, 15, 15, 1005))
        self.assertEqual(screen._plan().run_length, 210)
        screen.turn_slider.value = 10
        screen.draw()
        self.assertEqual(slider.value, 200)

        # The far left is a single turn, and a length set is the one asked for.
        self.click(screen, (slider.line_rect.x, slider.line_rect.centery))
        self.assertEqual((slider.value, screen.run_wanted), (10, 10))
        screen.turn_slider.value = 5
        screen.draw()
        self.assertEqual(slider.value, 10)
        screen._back()
        self.assertEqual(load_schedule().run_iterations, 10)

    def test_headings_explain_training_results_without_control_instructions(self):
        def shown(screen, column):
            rect = screen._sort_button_rect(column) if column in train_pilots.SORTABLE else screen._header_rect(column)
            with mock.patch("pygame.mouse.get_pos", return_value=rect.center), \
                    mock.patch.object(train_pilots.ui, "draw_tooltip") as draw:
                screen.draw()
            return [call.args[2] for call in draw.call_args_list]

        screen = train_pilots.TrainingScreen(self.surface)
        for column in ("state", "time", "remaining"):
            self.assertEqual(shown(screen, column), [], column)
        self.assertIn("this run", shown(screen, "run")[0])
        self.assertIn("Clear History", shown(screen, "iterations")[0])
        [dealt] = shown(screen, "dealt")
        for detail in ("highest mean damage dealt per deployment", "User-Trained", "same random seeds",
                       train_pilots.DAMAGE_UNIT):
            self.assertIn(detail, dealt)
        [difference] = shown(screen, "difference")
        for detail in ("latest version", "minus the coded pilot", train_pilots.DAMAGE_UNIT):
            self.assertIn(detail, difference)
        self.assertIn("damage dealt minus damage taken", shown(screen, "panel")[0])
        self.assertIn(train_pilots.DAMAGE_UNIT, shown(screen, "panel")[0])
        self.assertIn(train_pilots.DAMAGE_UNIT, train_pilots.FOUND_TOOLTIP)
        self.assertIn("90th percentile", shown(screen, "pace")[0])
        turn = screen._strip_tooltip(screen.turn_slider.rect.center)[0]
        for detail in ("per ship", "evaluating", "next ship"):
            self.assertIn(detail, turn)
        self.assertIn("Endless", screen._strip_tooltip(screen.run_slider.rect.center)[0])
        for tooltip in train_pilots.HEADER_TOOLTIPS.values():
            self.assertNotRegex(tooltip.lower(), r"\b(click|hover|drag|red|green)\b")
        self.assertEqual(shown(screen, "ship"), [train_pilots.HEADER_TOOLTIPS["ship"]])
        save_schedule(Schedule(ships=("Vux",)).start_run({"Vux": 0}))
        screen = train_pilots.TrainingScreen(self.surface)
        self.assertTrue(screen.locked)
        self.assertEqual(shown(screen, "ship"), [train_pilots.SHIP_LOCKED_TOOLTIP])

    def test_vs_pools_heading_says_how_often_the_panel_flies_at_the_turn_length_set(self):
        def shown(screen):
            with mock.patch("pygame.mouse.get_pos", return_value=screen._header_rect("panel").center), \
                    mock.patch.object(train_pilots.ui, "draw_tooltip") as draw:
                screen.draw()
            return [call.args[2] for call in draw.call_args_list]

        for turn, every in ((10, 30), (20, 40), (7, 35)):
            save_schedule(Schedule(ships=("Vux",), turn_iterations=turn))
            screen = train_pilots.TrainingScreen(self.surface)
            [text] = shown(screen)
            self.assertIn(f"every {every} iterations", text)
            self.assertIn("first turn", text)
            self.assertIn("last turn of a run", text)
        # It follows the slider before a run starts.
        screen.turn_slider.value = 25
        self.assertIn("every 50 iterations", shown(screen)[0])

    def test_damage_cell_aligns_both_numbers_and_colors_only_their_own_values(self):
        from src.training.ppo.schedule import ShipProgress

        screen = train_pilots.TrainingScreen(self.surface)
        samples = (("Yehat", 0.95, -0.56), ("Vux", 11.29, 10.04), ("Arilou", 1.0, 0.0))
        for ship, mean, gain in samples:
            screen.progress[ship] = ShipProgress(
                ship, "ppo", 10, dealt_mean=1.5 * mean, dealt_difference=1.5 * gain, dealt_half_width=1.0,
                dealt_history=((10, 1.5 * mean, 0.1),),
            )
        screen.progress["Orz"] = ShipProgress("Orz", "ppo", 10, dealt_mean=1.23)
        drawn = {}

        def capture(font, text, left, row, color):
            if screen.columns["dealt"] <= left < screen.right_edges["dealt"]:
                drawn.setdefault(row.top, []).append((font, text, left, color))

        screen._blit = capture
        screen.draw()
        [(title_font, title, title_x, _)] = drawn[screen._row_rect(-1).top]
        bar_x = title_x + train_pilots._advance(title_font, title.split("|")[0])
        positions = set()
        for ship, mean, gain in samples:
            row = drawn[screen._row_rect(screen.order.index(ship)).top]
            (font, first, x1, first_ink), (_, separator, x2, ink), (_, last, x3, last_ink) = row
            self.assertEqual((first.strip(), separator, last.strip()), (f"{mean:.2f}", " | ", f"{gain:+.2f}"))
            self.assertEqual(first_ink, train_pilots.score_color(mean, 11.29))
            self.assertEqual(ink, train_pilots.ui.WHITE)
            self.assertEqual(last_ink, train_pilots.result_color(gain, full=10.04) or train_pilots.ui.WHITE)
            digit = train_pilots._advance(font, "0")
            self.assertEqual(x2 + digit, bar_x)
            self.assertEqual(font.get_height(), title_font.get_height())
            self.assertGreaterEqual(x1, screen.columns["dealt"])
            positions.add((font.get_height(), x1 + first.index(".") * digit, x2, x3 + last.index(".") * digit))
            self.assertLessEqual(x3 + train_pilots._advance(font, last), screen.right_edges["dealt"])
        self.assertEqual(len(positions), 1)
        [(font, mean, left, _)] = drawn[screen._row_rect(screen.order.index("Orz")).top]
        self.assertEqual(mean.strip(), "0.82")
        self.assertEqual(left + train_pilots._advance(font, mean + " "), bar_x)

    def test_coded_comparisons_share_the_largest_displayed_magnitude_even_for_small_gains(self):
        from src.training.ppo.schedule import ShipProgress
        from src.UI import ui

        save_schedule(Schedule(ships=("Yehat",)))
        screen = train_pilots.TrainingScreen(self.surface)
        for ship, gain in (("Yehat", 0.054), ("Vux", -0.196), ("Orz", -0.004)):
            screen.progress[ship] = ShipProgress(
                ship, "ppo", 10, dealt_mean=1.7, dealt_difference=gain, dealt_half_width=0.5,
                dealt_history=((10, 1.7, 0.1),), panel={"pool_newer": -0.35}, panel_history=((10, -0.35),),
            )
        # Without a mean, this difference isn't on the table.
        screen.progress["Arilou"] = ShipProgress("Arilou", "ppo", 10, dealt_difference=3.0)

        def results():
            rows = self.drawn_texts(screen)
            return {ship: rows[screen._row_rect(screen.order.index(ship)).top] for ship in ("Yehat", "Vux", "Orz")}

        # Unticked Vux sets the scale for both signs, even with a wide margin.
        self.assertFalse(screen.included["Vux"])
        first = results()
        self.assertEqual(first["Vux"]["dealt:2"][1], ui.RED)
        self.assertEqual(first["Yehat"]["dealt:2"][1], train_pilots.result_color(0.04, full=0.13))
        self.assertEqual(first["Orz"]["dealt:2"][1], ui.WHITE)

        screen.progress["Vux"] = replace(screen.progress["Vux"], dealt_difference=None)
        second = results()
        self.assertNotIn("dealt:2", second["Vux"])
        self.assertEqual(second["Yehat"]["dealt:2"][1], ui.BRIGHT_GREEN)
        for key in ("dealt", "dealt:1", "panel"):
            self.assertEqual(first["Yehat"][key], second["Yehat"][key])

        screen.progress["Vux"] = replace(screen.progress["Vux"], dealt_difference=0.20)
        self.assertEqual(results()["Vux"]["dealt:2"][1], ui.BRIGHT_GREEN)

    def test_damage_button_pairs_latest_mean_and_gain_and_opens_one_absolute_chart(self):
        from src.training.ppo.schedule import ShipProgress
        from src.UI.history_chart import REFERENCE_COLOR

        screen = train_pilots.TrainingScreen(self.surface)
        self.assertEqual([dict(train_pilots.HEADERS)[c] for c in train_pilots.CHARTED],
                         ["Damage | vs. Coded", "Net vs. Pool"])
        self.assertNotIn("Dealt vs. Coded", dict(train_pilots.HEADERS).values())
        progress = ShipProgress(
            "Yehat", "ppo", 33, checked_iteration=30, dealt_mean=1.12, coded_mean=1.05,
            playable_iteration=20, playable_mean=1.24, dealt_difference=0.07, dealt_half_width=0.12,
            dealt_history=((10, 0.9, 0.11), (20, 1.24, 0.16), (30, 1.12, 0.14)),
            check_history=((30, 0.07, 0.12),), panel={"pool_newer": -0.34}, panel_history=((30, -0.34),),
        )
        screen.progress["Yehat"] = progress
        index = screen.order.index("Yehat")
        target = screen._result_rect(index, "dealt").center
        with mock.patch("pygame.mouse.get_pos", return_value=target), \
                mock.patch.object(train_pilots.ui, "draw_tooltip") as tooltip:
            row = self.drawn_texts(screen)[screen._row_rect(index).top]
        self.assertEqual(row["dealt"], ("0.75", train_pilots.ui.BRIGHT_GREEN))
        self.assertEqual(row["dealt:1"], (" | ", train_pilots.ui.WHITE))
        self.assertEqual(row["dealt:2"], ("  +0.05", train_pilots.ui.BRIGHT_GREEN))
        self.assertNotIn("harm", row)
        self.assertEqual(row["panel"], ("-0.23", train_pilots.ui.RED))
        message = tooltip.call_args.args[2]
        for detail in ("Latest 0.75 (iteration 30)", "+0.05 vs. coded", "Selected 0.83 (iteration 20)", "Coded 0.70"):
            self.assertIn(detail, message)
        selected = replace(progress, playable_iteration=30, playable_mean=1.12)
        details = train_pilots.dealt_details(selected).splitlines()
        self.assertEqual(details[:2], ["Latest and selected 0.75 (iteration 30)  |  +0.05 vs. coded", "Coded 0.70"])
        self.assertIn("deployment ends", details[2])
        self.assertEqual(details[-1], train_pilots.DAMAGE_UNIT)
        self.click(screen, target)
        screen.draw()
        chart = screen.chart
        expected = tuple((i, mean / 1.5, half / 1.5) for i, mean, half in progress.dealt_history)
        self.assertEqual(chart.points, expected)
        self.assertIn(train_pilots.DAMAGE_UNIT, chart.point_text(chart.points[0]))
        self.assertEqual(chart.playable, 20)
        self.assertEqual(chart.color(chart.points[-1]), train_pilots.score_color(0.75, 0.83))
        self.assertEqual(chart.color(chart.points[1]), train_pilots.ui.BRIGHT_GREEN)
        self.assertIn("Latest 0.75 ±0.09", chart.summary())
        self.assertIn("iteration 20 (0.83)", chart.summary())
        self.assertEqual(chart.reference, 1.05 / 1.5)
        self.assertIn("0.83 ±0.11", chart.point_text(chart.points[1]))
        # A changing coded reference can sit outside the trainee's range.
        for mean in (1.05, 3.9):
            screen.progress["Yehat"] = replace(progress, coded_mean=mean)
            screen.draw()
            _, (_, high, y_at) = chart._scales()
            self.assertGreater(high, mean / 1.5)
            self.assertEqual(self.surface.get_at((chart.plot.left + 4, round(y_at(mean / 1.5))))[:3], REFERENCE_COLOR)

    def test_a_ships_results_open_a_chart_of_their_history_that_follows_training(self):
        from src.training.ppo.schedule import ShipProgress

        screen = train_pilots.TrainingScreen(self.surface)
        screen.progress["Yehat"] = ShipProgress(
            "Yehat", "ppo", 30, dealt_mean=0.4,
            panel={"pool_newer": 0.1},
            dealt_history=((10, 1.5), (20, 0.3, 0.2), (30, 0.4, 0.2)),
            panel_history=((10, 0.2), (30, 0.1)),
            older_checks=2, playable_iteration=20,
        )
        screen.progress["Vux"] = ShipProgress("Vux", "ppo", 10, dealt_mean=0.1)
        yehat, vux = screen.order.index("Yehat"), screen.order.index("Vux")
        # On an unchecked row a result on its button keeps its colour; one
        # without a history greys with its row.
        self.assertFalse(screen.included["Yehat"])
        clear = train_pilots.score_color(0.4, 1.0)
        grey = train_pilots.INACTIVE_COLOR
        self.assertEqual(screen._result_ink("Yehat", "dealt", clear, grey, False), clear)
        self.assertEqual(screen._result_ink("Yehat", "dealt", None, grey, False), train_pilots.ui.WHITE)
        self.assertEqual(screen._result_ink("Vux", "dealt", clear, grey, False), grey)
        # A result without a history isn't a button.
        self.click(screen, screen._result_rect(vux, "dealt").center)
        self.assertIsNone(screen.chart)

        # Open while a run is under way too.
        screen.session.process = FakeProcess()
        self.click(screen, screen._result_rect(yehat, "dealt").center)
        self.assertEqual(screen.charted, ("Yehat", "dealt"))
        screen.draw()
        # Older means have no margin. Convert those too, without manufacturing a bar.
        first, middle, latest = screen.chart.points
        self.assertEqual(first, (10, 1.0))
        self.assertIn("Iteration 10: 1.00\n", screen.chart.point_text(first))
        self.assertEqual(middle, (20, 0.3 / 1.5, 0.2 / 1.5))
        self.assertEqual(latest, (30, 0.4 / 1.5, 0.2 / 1.5))
        self.assertEqual(screen.chart.playable, 20)
        # Its iterations run to the ship's current one.
        self.assertEqual(screen.chart.iteration, 30)
        # Only the chart's central values determine its scale.
        self.assertEqual(screen.chart.color(latest), train_pilots.score_color(0.27, 1.0))
        self.assertEqual(screen.chart.color(first), train_pilots.ui.BRIGHT_GREEN)
        self.assertEqual(screen.chart.color(first), screen.chart.color((*first, 0.01)))
        self.assertIn("2 earlier checks", screen.chart.note)
        # It follows the ship's progress as training saves.
        screen.progress["Yehat"] = replace(
            screen.progress["Yehat"], dealt_history=screen.progress["Yehat"].dealt_history + ((40, 6.0, 0.2),)
        )
        screen.draw()
        self.assertEqual(len(screen.chart.points), 4)
        self.assertEqual(screen.chart.points[-1], (40, 4.0, 0.2 / 1.5))
        self.assertEqual(screen.chart.color(first), (202, 255, 178))
        self.assertEqual(screen.progress["Yehat"].dealt_history[0], (10, 1.5))
        # A click on the chart is the chart's, not the table's beneath it.
        included = dict(screen.included)
        self.click(screen, screen.chart.plot.center)
        self.assertIsNotNone(screen.chart)
        self.assertEqual(screen.included, included)
        # Escape closes the chart, not the screen.
        screen.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
        self.assertIsNone(screen.chart)
        self.assertFalse(screen.finished)
        screen.session.process = None

        self.click(screen, screen._result_rect(yehat, "panel").center)
        screen.draw()
        self.assertEqual(screen.chart.points, ((10, 0.2 / 1.5), (30, 0.1 / 1.5)))
        self.assertIn(train_pilots.DAMAGE_UNIT, screen.chart.point_text(screen.chart.points[-1]))
        self.assertEqual(screen.chart.color(screen.chart.points[-1]), train_pilots.score_color(0.07, 0.13))
        self.assertIsNone(screen.chart.playable)
        self.assertIsNone(screen.chart.reference)
        self.assertNotIn("earlier", screen.chart.note)
        # A click outside the chart closes it.
        self.click(screen, (1, 1))
        self.assertIsNone(screen.chart)


class ServiceTests(unittest.TestCase):
    def test_pausing_preserves_complete_samples_and_a_changed_run_length(self):
        plan = Schedule(ships=("Vux",), run_iterations=100).start_run({})
        turn = service._TurnProgress(plan, None, "Vux", "exploiter", 100.0)
        turn.status("Simulating", 0, 300)
        with mock.patch.object(service.time, "time", side_effect=[110.0, 130.0]):
            turn.status("Learning", 0, None)
            turn.status("Learning", 10, 20)
            turn.trained(1)
            turn.status("Simulating", 0, 300)
        # The previous save was just before the next simulation started.
        kept = turn.commit(plan.with_run_length(200), 129.0)
        self.assertEqual(kept.run_iterations, 200)
        self.assertEqual(kept.timings, {
            "exploiter:Simulating": (("Vux", plan.fight_seconds, 10.0),),
            "exploiter:Learning": (("Vux", plan.fight_seconds, 20.0),),
        })

    def test_exploiter_turn_passes_saved_length_and_penalty_to_trainer(self):
        from src.training.ppo import trainer

        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "schedule.json"
        settings = ExploiterSettings(iterations=9, half_life=3)
        plan = Schedule(ships=("Yehat",), exploiter_settings=settings).start_run({})
        save_schedule(replace(plan, phase=True), path)
        with mock.patch.object(trainer, "ShipTraining") as start:
            training = start.return_value
            training.iteration = 4
            training.done.return_value = True
            service._exploiter_turn("Yehat", path, None, None, None, lambda _: None, None, lambda: False)
        self.assertEqual(start.call_args.kwargs["exploiter_settings"], settings)
        self.assertEqual(training.run.call_args.kwargs["target_iterations"], 9)

    def test_exploiter_identity_survives_a_failed_start_without_skipping_the_ship(self):
        from src.training.ppo import trainer

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "schedule.json"
        plan = Schedule(ships=("Yehat",)).start_run({"Yehat": 37})
        save_schedule(replace(plan, phase=True, phases=2), path)
        original = path.read_bytes()
        with mock.patch.object(trainer, "ShipTraining", side_effect=RuntimeError("bad save")) as start:
            with self.assertRaisesRegex(RuntimeError, "bad save"):
                service._exploiter_turn("Yehat", path, None, None, None, print, None, lambda: False)
        self.assertEqual(start.call_args.kwargs["exploiter_run"], (37, 2))
        self.assertEqual(path.read_bytes(), original)
        with mock.patch.object(trainer, "ShipTraining", side_effect=trainer.MissingCopyError("no copy")):
            service._exploiter_turn("Yehat", path, None, None, None, lambda _: None, None, lambda: False)
        self.assertEqual(load_schedule(path).exploiter_index, 1)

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

    def test_a_paused_turn_counts_its_time_up_to_the_last_save(self):
        from types import SimpleNamespace

        lines = []
        with mock.patch.object(service.time, "time", return_value=1100.0):
            self.assertEqual(service.useful_seconds(1000.0, SimpleNamespace(saved_at=1030.0), "Yehat's", lines.append), 30.0)
            # No save this turn: none of it counts.
            self.assertEqual(service.useful_seconds(1000.0, None, "the Vux exploiter's", lines.append), 0.0)
        self.assertEqual(lines, [
            "Dropped Yehat's unfinished step (00:01:10 not counted)",
            "Dropped the Vux exploiter's unfinished step (00:01:40 not counted)",
        ])

    def test_a_turn_a_pause_cuts_short_keeps_only_its_saved_work(self):
        from src.training.ppo import trainer
        from src.training.ppo.schedule import MAIN, Step

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        schedule_file = Path(directory.name) / "pilot_training.json"
        save_schedule(Schedule(ships=("Yehat",)).start_run({"Yehat": 0}).add_seconds("Yehat", 5), schedule_file)

        class Training:
            stage, iteration, saved_at = "ppo", 3, None

            def __init__(self, *args, **options):
                pass

            def run(self, pool, **options):
                self.saved_at = 1040.0  # an iteration saved, then the pause
                raise trainer.Paused()

            def close(self):
                pass

        clock = iter([1000.0])
        lines = []
        with mock.patch.object(trainer, "ShipTraining", Training), \
                mock.patch.object(service.time, "time", side_effect=lambda: next(clock, 1100.0)):
            service._ship_turn(Step(MAIN, "Yehat", 10), schedule_file, None, None, None, lines.append,
                               None, lambda: True)

        saved = load_schedule(schedule_file)
        self.assertEqual(saved.seconds["Yehat"], 45.0)
        # The turn isn't over: it continues when the run does.
        self.assertEqual((saved.current, saved.next_index), (None, 0))
        self.assertIn("Dropped Yehat's unfinished step (00:01:00 not counted)", lines)

    def test_a_ships_last_turn_of_the_run_always_ends_with_a_panel(self):
        from src.training.ppo import trainer
        from src.training.ppo.schedule import MAIN, Step

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        schedule_file = Path(directory.name) / "pilot_training.json"
        schedule = Schedule(ships=("Yehat",), turn_iterations=10, run_iterations=200).start_run({"Yehat": 0})
        save_schedule(schedule, schedule_file)
        lasts = []

        class Training:
            stage, iteration, saved_at = "ppo", 0, None

            def __init__(self, *args, **options):
                pass

            def run(self, pool, **options):
                pass

            def end_turn(self, pool, *, last=False, every=None):
                lasts.append((last, every))

            def close(self):
                pass

        with mock.patch.object(trainer, "ShipTraining", Training):
            for end in (10, schedule.target("Yehat")):
                service._ship_turn(Step(MAIN, "Yehat", end), schedule_file, None, None, None, lambda _: None,
                                   None, lambda: False)

        # Turns of 10: a panel every 30 iterations.
        self.assertEqual(lasts, [(False, 30), (True, 30)])

        # An endless run has no last turn.
        save_schedule(replace(schedule, endless=True), schedule_file)
        lasts.clear()
        with mock.patch.object(trainer, "ShipTraining", Training):
            service._ship_turn(Step(MAIN, "Yehat", 1000), schedule_file, None, None, None, lambda _: None,
                               None, lambda: False)
        self.assertEqual(lasts, [(False, 30)])

    def test_a_turn_knows_whether_it_was_the_last_from_the_run_as_it_ends(self):
        from src.training.ppo import trainer
        from src.training.ppo.schedule import MAIN, Step, update_schedule

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        schedule_file = Path(directory.name) / "pilot_training.json"
        save_schedule(Schedule(ships=("Yehat",), turn_iterations=10, run_iterations=200).start_run({"Yehat": 0}),
                      schedule_file)
        lasts = []

        class Training:
            stage, iteration, saved_at = "ppo", 0, None

            def __init__(self, *args, **options):
                pass

            def run(self, pool, **options):
                # The screen shortens the run while the turn trains.
                update_schedule(lambda schedule: schedule.with_run_length(10), schedule_file)

            def end_turn(self, pool, *, last=False, every=None):
                lasts.append(last)

            def close(self):
                pass

        with mock.patch.object(trainer, "ShipTraining", Training):
            service._ship_turn(Step(MAIN, "Yehat", 10), schedule_file, None, None, None, lambda _: None,
                               None, lambda: False)

        self.assertEqual(lasts, [True])

    def test_a_turn_tells_the_screen_of_each_update_as_it_is_made(self):
        from src.training.ppo import trainer
        from src.training.ppo.schedule import MAIN, Step

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        schedule_file = Path(directory.name) / "pilot_training.json"
        save_schedule(Schedule(ships=("Yehat",), turn_iterations=10).start_run({"Yehat": 0}), schedule_file)

        class Training:
            stage, iteration, saved_at = "ppo", 0, None

            def __init__(self, *args, on_update=None, **options):
                self.on_update = on_update

            def run(self, pool, **options):
                # The turn's last update is reported before its check and save.
                for iteration in (1, 2):
                    self.iteration = iteration
                    self.on_update(iteration)

            def end_turn(self, pool, **options):
                pass

            def close(self):
                pass

        messages = queue.Queue()
        with mock.patch.object(trainer, "ShipTraining", Training):
            service._ship_turn(Step(MAIN, "Yehat", 2), schedule_file, None, None, None, lambda _: None,
                               messages, lambda: False)

        found = []
        while not messages.empty():
            found.append(messages.get())
        self.assertEqual([message["kind"] for message in found], ["turn", "trained", "trained", "progress", "progress"])
        self.assertEqual(found[1:3], [
            {"kind": "trained", "ship": "Yehat", "iteration": 1},
            {"kind": "trained", "ship": "Yehat", "iteration": 2},
        ])
        self.assertEqual(load_schedule(schedule_file).next_index, 1)

    def test_turns_and_exploiters_train_under_the_schedules_reward_and_pace_rules(self):
        from src.training.ppo import trainer
        from src.training.ppo.pace import PaceRule
        from src.training.ppo.schedule import MAIN, Step

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        schedule_file = Path(directory.name) / "pilot_training.json"
        rule = PaceRule(limit_seconds=11, cost_per_10_seconds=0.7)
        default = PaceRule(on=False)
        rewards, override = DamageRewards(1.5, 0.2), DamageRewards(0.5, 1)
        schedule = Schedule(ships=("Yehat", "Vux"), pace=default, pace_overrides={"Yehat": rule}, fight_seconds=90,
                            damage_rewards=rewards, damage_overrides={"Vux": override})
        save_schedule(schedule.start_run({}), schedule_file)
        paces = []
        damage = []
        lengths = []

        class Training:
            stage, iteration, saved_at = "ppo", 0, None

            def __init__(self, *args, **options):
                paces.append(options.get("pace"))
                damage.append(options.get("damage_rewards"))
                lengths.append(options.get("fight_frames"))

            def run(self, pool, **options):
                pass

            def end_turn(self, pool, *, last=False, every=None):
                pass

            def done(self):
                return True

            def close(self):
                pass

        lines = []
        with mock.patch.object(trainer, "ShipTraining", Training):
            service._ship_turn(Step(MAIN, "Yehat", 10), schedule_file, None, None, None, lines.append,
                               None, lambda: False)
            service._ship_turn(Step(MAIN, "Vux", 10), schedule_file, None, None, None, lines.append,
                               None, lambda: False)
            for ship in schedule.ships:
                service._exploiter_turn(ship, schedule_file, None, None, None, lines.append, None, lambda: False)

        self.assertEqual(paces, [rule, default, rule, default])
        self.assertEqual(damage, [rewards, override, rewards, override])
        self.assertIn(rewards.describe(), lines[0])
        self.assertTrue(any("Vux exploiter" in line and override.describe() in line for line in lines))
        self.assertEqual(lengths, [90 * const.FPS] * 4)
        self.assertIn("90 s fights, pace limit 11 s, quiet cost 0.47 damage per 10 s", lines[0])
        self.assertTrue(any("Yehat exploiter: iteration 0 to 14" in line and rule.describe() in line for line in lines))

    def test_a_finished_run_is_summed_up_in_the_log(self):
        schedule = Schedule(ships=("Yehat", "Vux")).start_run({"Yehat": 40, "Vux": 0})
        schedule = schedule.add_seconds("Yehat", 3600).add_seconds("Vux", 7200).add_exploiter_seconds(600, 30)

        line = service.run_summary(schedule, {"Yehat": 240, "Vux": 200})

        self.assertEqual(
            line,
            "Run finished: Yehat +200 in 01:00:00, Vux +200 in 02:00:00, exploiters 00:10:00; total 03:10:00",
        )


if __name__ == "__main__":
    unittest.main()
