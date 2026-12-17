"""Training in the background: the session behind every screen, the cue it
shows them, and quitting while it runs."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

import src.const as const
from src import persistence
from src.training import torch_backend
from src.training.ppo import service
from src.training.ppo import session as training_session
from src.UI import training_cue, ui


class FakeProcess:
    """A training process that ends ``polls_to_stop`` polls after a pause,
    posting its last message as it ends."""

    def __init__(self, polls_to_stop=2):
        self.messages = []
        self.alive = True
        self.stop_requested = False
        self.polls_to_stop = polls_to_stop
        self.joined = []

    @property
    def running(self):
        return self.alive

    @property
    def pausing(self):
        return self.stop_requested and self.alive

    def pause(self):
        self.stop_requested = True

    def poll(self):
        if self.stop_requested and self.alive:
            self.polls_to_stop -= 1
            if self.polls_to_stop <= 0:
                self.alive = False
                self.messages.append({"kind": "stopped", "error": None})
                # Its last message comes in after it has ended.
                return []
        found, self.messages = self.messages, []
        return found

    def join(self, timeout=None):
        self.joined.append(timeout)


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.session = training_session.TrainingSession()
        patcher = mock.patch.object(training_session, "_session", self.session)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_cue_identifies_the_ship_in_both_roles_and_shows_pausing(self):
        self.assertIsNone(self.session.cue())
        process = self.session.process = FakeProcess()
        self.assertEqual(self.session.cue(), ("Training Starting...", None))
        process.messages = [{"kind": "turn", "ship": "Orz", "role": "main", "seconds": 0.0}]
        self.session.poll()
        self.assertEqual(self.session.cue(), ("Training:", "Orz"))
        process.messages = [{"kind": "turn", "ship": "Vux", "role": "exploiter", "seconds": 0.0}]
        self.session.poll()
        self.assertEqual(self.session.cue(), ("Training:", "Vux"))
        self.assertTrue(self.session.pause())
        self.assertFalse(self.session.pause())
        self.assertEqual(self.session.cue(), ("Pausing Training...", None))

    def test_an_ended_process_is_read_to_its_last_message_and_let_go(self):
        process = self.session.process = FakeProcess(polls_to_stop=1)
        process.messages = [{"kind": "turn", "ship": "Orz", "role": "main", "seconds": 0.0}]
        self.session.poll()
        self.session.pause()
        self.session.poll()

        self.assertIsNone(self.session.process)
        self.assertEqual(process.joined, [0])
        self.assertIsNone(self.session.current)
        self.assertEqual(self.session.log_lines[-1], "Training paused.")
        self.assertIsNone(self.session.cue())

    def test_training_stopped_by_an_error_shows_until_the_training_screen_opens(self):
        process = self.session.process = FakeProcess()
        process.messages = [{"kind": "stopped", "error": "Traceback..."}]
        process.alive = False
        self.session.poll()
        self.assertEqual(self.session.cue(), ("Training Stopped", None))

        from src.Menus import train_pilots

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with mock.patch.object(const, "USER_DATA_ROOT", root), mock.patch.object(
                const, "MODELS_PATH", root / "models"
            ):
                pygame.init()
                surface = pygame.display.set_mode((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
                train_pilots.TrainingScreen(surface)
        self.assertIsNone(self.session.cue())

    def test_stop_and_wait_pauses_and_reads_messages_until_training_ends(self):
        process = self.session.process = FakeProcess(polls_to_stop=3)
        self.session.stop_and_wait()
        self.assertTrue(process.stop_requested)
        self.assertIsNone(self.session.process)
        self.assertEqual(self.session.log_lines[-1], "Training paused.")
        # Nothing to stop: it returns at once.
        self.session.stop_and_wait()

    def test_starting_registers_the_exit_hook_once(self):
        with mock.patch.object(service, "TrainingProcess") as process, mock.patch.object(
            training_session.atexit, "register"
        ) as register:
            self.session.start(Path("schedule.json"), Path("bundled"), Path("user"))
            self.session.start(Path("schedule.json"), Path("bundled"), Path("user"))
        self.assertEqual(process.call_count, 2)
        register.assert_called_once_with(self.session.stop_and_wait)


class CueAndQuitTests(unittest.TestCase):
    def setUp(self):
        self.session = training_session.TrainingSession()
        patcher = mock.patch.object(training_session, "_session", self.session)
        patcher.start()
        self.addCleanup(patcher.stop)
        pygame.init()
        self.surface = pygame.display.set_mode((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))

    def test_only_the_top_right_margin_shows_training_and_the_ship_changes_with_the_turn(self):
        for size in ((800, 500), (1536, 960)):
            screen = pygame.Surface(size, pygame.SRCALPHA)
            frame = pygame.Rect(0, 0, 4, 3).fit(screen.get_rect())
            training_cue.draw_training_cue(screen)
            self.assertFalse(screen.get_bounding_rect())

            process = self.session.process = FakeProcess()
            previous = None
            for ship, role in (("Earthling", "main"), ("Orz", "exploiter")):
                process.messages = [{"kind": "turn", "ship": ship, "role": role}]
                training_cue.draw_training_cue(screen)
                self.assertEqual(self.session.current, (ship, role))
                bounds = screen.get_bounding_rect()
                self.assertGreaterEqual(bounds.left, frame.right)
                self.assertLess(bounds.bottom, size[1] // 8)
                pixels = pygame.image.tobytes(screen.subsurface(bounds), "RGB")
                self.assertNotEqual(pixels, previous)
                previous = pixels
            process.alive = False
            screen.fill((0, 0, 0, 0))
            training_cue.draw_training_cue(screen)
            self.assertFalse(screen.get_bounding_rect())

    def test_training_supersamples_the_original_fleet_art(self):
        source = training_cue.default_assets().menu_ship_sprite("Earthling")
        for side in (20, 30):
            sprite = training_cue._cue_sprite("Earthling", side)
            expected = pygame.transform.smoothscale(source.premul_alpha(), (4 * side, 4 * side))
            self.assertEqual(pygame.image.tobytes(sprite, "RGBA"), pygame.image.tobytes(expected, "RGBA"))

    def test_training_centers_visible_art_and_outlines_it_on_a_clear_background(self):
        # Integer downscaling at both sizes keeps the outline samples pixel-aligned.
        sprite = pygame.Surface((240, 240), pygame.SRCALPHA)
        sprite.fill("red", (72, 24, 96, 96))  # Intentionally padded below the hull.
        sprite.set_at((105, 225), (0, 0, 0, 1))  # Ignore faint edge pixels when centering.
        with mock.patch.object(training_cue, "default_assets") as assets:
            assets.return_value.menu_ship_sprite.return_value = sprite
            for width, side in ((800, 20), (1536, 30)):
                size = ui.top_corner_rect(width, right=True).size
                image = training_cue._cue_image("Training:", "Test ship", size)
                self.assertEqual(image.size, size)
                mask = pygame.mask.from_threshold(image, pygame.Color("red"), (10, 1, 1, 1))
                red, = mask.get_bounding_rects()
                self.assertEqual(red.size, (side * 2 // 5, side * 2 // 5))
                label = image.subsurface((0, 0, red.left - 2, image.height))
                letters = [y for y in range(label.height)
                           if any(label.get_at((x, y)).b for x in range(label.width))]
                self.assertEqual(red.centery, image.height // 2)
                self.assertEqual((min(letters) + max(letters) + 1) // 2, red.centery)
                self.assertEqual(image.get_at((0, 0)).a, 0)
                for x in (red.left - 1, red.right):
                    self.assertEqual(image.get_at((x, red.centery)), pygame.Color("black"))
                pale = pygame.Color(208, 236, 255)
                for x in (red.left - 2, red.right + 1):
                    self.assertEqual(image.get_at((x, red.centery)), pale)
                self.assertFalse(pygame.mask.from_threshold(label, pale, (1, 1, 1, 1)).count())
                self.assertEqual(image.get_at((red.right + 2, red.centery)).a, 0)
                self.assertTrue(0 < image.get_at((red.right + 1, red.bottom + 1)).a < 255)
                self.assertTrue(any(image.get_at((x, y)) == pygame.Color("black")
                                    for x in range(image.width // 2) for y in range(image.height)))

    def test_training_falls_back_to_the_ship_name_without_art(self):
        for width in (800, 1536):
            size = ui.top_corner_rect(width, right=True).size
            image = training_cue._cue_image("Training:", "Unknown ship", size)
            expected = training_cue._cue_image("Training: Unknown ship", None, size)
            self.assertTrue(image.get_bounding_rect())
            self.assertEqual(pygame.image.tobytes(image, "RGBA"), pygame.image.tobytes(expected, "RGBA"))

    def events(self, *batches):
        """``pygame.event.get`` giving each batch in turn, then nothing."""

        batches = list(batches)
        return mock.patch.object(
            training_cue.pygame.event, "get", side_effect=lambda: batches.pop(0) if batches else []
        )

    @staticmethod
    def key(key):
        return pygame.event.Event(pygame.KEYDOWN, key=key, mod=0, unicode="")

    def test_quitting_without_training_quits_at_once(self):
        with mock.patch.object(training_cue.pygame, "quit") as quit_pygame, self.events():
            with self.assertRaises(SystemExit):
                training_cue.quit_game(self.surface)
        quit_pygame.assert_called_once()

    def test_cancelling_the_quit_leaves_training_running(self):
        process = self.session.process = FakeProcess()
        with mock.patch.object(training_cue.pygame, "quit") as quit_pygame, self.events(
            [], [self.key(pygame.K_ESCAPE)]
        ):
            training_cue.quit_game(self.surface)
        quit_pygame.assert_not_called()
        self.assertFalse(process.stop_requested)
        self.assertTrue(self.session.running)

    def test_confirming_the_quit_pauses_training_and_waits_for_it(self):
        process = self.session.process = FakeProcess(polls_to_stop=3)
        with mock.patch.object(training_cue.pygame, "quit") as quit_pygame, self.events(
            [self.key(pygame.K_LEFT), self.key(pygame.K_RETURN)]
        ):
            with self.assertRaises(SystemExit):
                training_cue.quit_game(self.surface)
        self.assertTrue(process.stop_requested)
        self.assertFalse(process.alive)
        self.assertIsNone(self.session.process)
        quit_pygame.assert_called_once()

    def test_closing_the_window_again_while_asking_quits(self):
        process = self.session.process = FakeProcess(polls_to_stop=1)
        with mock.patch.object(training_cue.pygame, "quit"), self.events(
            [pygame.event.Event(pygame.QUIT)]
        ):
            with self.assertRaises(SystemExit):
                training_cue.quit_game(self.surface)
        self.assertTrue(process.stop_requested)
        self.assertIsNone(self.session.process)


class ReplaceRetryTests(unittest.TestCase):
    def test_a_file_held_open_elsewhere_is_replaced_once_let_go(self):
        calls = []

        def held_twice(source, destination):
            calls.append((source, destination))
            if len(calls) <= 2:
                raise PermissionError("in use")

        with mock.patch.object(persistence.os, "replace", side_effect=held_twice), mock.patch.object(
            persistence, "REPLACE_RETRY_SECONDS", 0
        ):
            persistence.replace_file(Path("a"), Path("b"))
        self.assertEqual(len(calls), 3)

    def test_a_file_held_for_good_still_fails(self):
        with mock.patch.object(
            persistence.os, "replace", side_effect=PermissionError("in use")
        ) as replace, mock.patch.object(persistence, "REPLACE_RETRY_SECONDS", 0):
            with self.assertRaises(PermissionError):
                persistence.replace_file(Path("a"), Path("b"))
        self.assertEqual(replace.call_count, persistence.REPLACE_ATTEMPTS)


class SharingTheCpuTests(unittest.TestCase):
    def test_the_game_flies_its_pilots_on_one_thread_while_training_runs(self):
        threads = {"count": 8}
        torch = SimpleNamespace(
            get_num_threads=lambda: threads["count"],
            set_num_threads=lambda count: threads.__setitem__("count", count),
        )
        with mock.patch.object(torch_backend, "get_torch", return_value=torch), mock.patch.object(
            torch_backend, "_game_threads", None
        ):
            torch_backend.share_cpu_with_training(True)
            self.assertEqual(threads["count"], 1)
            torch_backend.share_cpu_with_training(False)
            self.assertEqual(threads["count"], 8)


if __name__ == "__main__":
    unittest.main()
