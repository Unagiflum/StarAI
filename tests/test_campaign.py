import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

from src import const, main
from src.Menus import campaign
from src.UI import battle_buttons
from src.campaign import commander, intro, naming, panel, state
from src.campaign.content import ContentError
from src.persistence import read_json, atomic_write_json


def defaults():
    return {key: values[0] for key, values in state.OPTIONS.items()}


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = patch.object(const, "USER_DATA_ROOT", Path(temp.name))
        root.start()
        self.addCleanup(root.stop)

    def test_initial_events_and_round_trip(self):
        settings = defaults()
        game = state.new_game(settings)
        settings["Enemy pilot"] = "Coded"
        self.assertEqual(game.settings["Enemy pilot"], "Original")
        self.assertEqual((game.location, game.day, game.ticks), ("Sol", "2155-02-17", 0))
        self.assertEqual([e["day"] for e in game.events],
                         ["2155-02-18", "2155-03-17", "2155-08-18", "2159-02-17"])
        self.assertEqual(game.slylandro_multiplier, 1)
        game.ticks = 25
        game.starbase_visited = True
        game.settings["Escort pilot"] = "User-Trained"
        game.events.pop(0)
        game.escorts[0]["crew"] = 16
        path = state.save_game(game)
        self.assertEqual(path.parent, const.USER_DATA_ROOT / "campaign")
        self.assertEqual(state.load_game(path), game)
        state.save_game(state.new_game(defaults()))
        self.assertEqual(len(state.checkpoints()), 2)
        self.assertEqual(state.load_game(path), game)

    def test_custom_names_round_trip_and_legacy_flight_keeps_defaults(self):
        game = state.new_game(defaults())
        game.flight.target = "Mars"
        game.flight.tick()
        game.captain_name, game.flagship_name = "Amin", "ORCA"
        path = state.save_game(game)
        self.assertEqual(state.load_game(path), game)
        data = read_json(path)
        del data["campaign"]["captain_name"], data["campaign"]["flagship_name"]
        atomic_write_json(path, data)
        with self.assertRaises(state.SaveError):
            state.load_game(path)
        data["version"] = 5
        atomic_write_json(path, data)
        game.captain_name, game.flagship_name = "Zelnick", "Vindicator"
        self.assertEqual(state.load_game(path), game)

    def test_naming_replaces_edits_and_accepts_defaults(self):
        game = state.new_game(defaults())

        def key(code, char=""):
            return pygame.event.Event(pygame.KEYDOWN, key=code, unicode=char)

        enter = key(pygame.K_RETURN)
        with (
            patch.object(naming, "CampaignFrame") as frame,
            patch.object(naming, "draw_training_cue"),
            patch.object(naming, "button_face"),
            patch.object(pygame.display, "flip"),
            patch.object(pygame.event, "get", side_effect=[
                [enter], [enter, enter],
                [*[key(ord(c), c) for c in "Ain"], key(pygame.K_LEFT), key(pygame.K_LEFT),
                 key(pygame.K_m, "m"), enter],
                [*[key(ord(c), c) for c in "ORCA"], enter, enter],
                [key(pygame.K_x, "x"), key(pygame.K_ESCAPE)],
            ]),
        ):
            frame.return_value.controls.events = lambda sounds: pygame.event.get()
            frame.return_value.mouse = (0, 0)
            self.assertTrue(naming.name_crew(None, None, None, game))
            self.assertEqual((game.captain_name, game.flagship_name), ("Zelnick", "Vindicator"))
            fields = frame.return_value.edit_text.call_args_list
            self.assertEqual([(c.args[0], c.args[4]) for c in fields], [("Zelnick", None), ("Vindicator", None)])
            self.assertTrue(naming.name_crew(None, None, None, game))
            self.assertFalse(naming.name_crew(None, None, None, game))
            self.assertEqual((game.captain_name, game.flagship_name), ("Amin", "ORCA"))

    def test_missing_and_incompatible_saves(self):
        self.assertFalse(state.checkpoints())
        path = state.save_game(state.new_game(defaults()))
        data = read_json(path)
        for bad in [None, [], {"version": 2}, {"version": 1, "campaign": {}}]:
            atomic_write_json(path, bad)
            with self.assertRaises(state.SaveError):
                state.load_game(path)
        for key, value in (("events", [{}]), ("day", "tomorrow"), ("settings", []),
                           ("crew", -1), ("escorts", [None])):
            atomic_write_json(path, {**data, "campaign": {**data["campaign"], key: value}})
            with self.assertRaises(state.SaveError):
                state.load_game(path)
        path.write_bytes(b"{")
        with self.assertRaises(state.SaveError):
            state.load_game(path)

    def test_new_game_enters_once_and_load_skips_intro(self):
        menu = object.__new__(campaign.CampaignMenu)
        menu.screen = menu.audio = menu.sounds = None
        menu.choose = Mock(side_effect=[(i, 1) for i in (0, 1, 0, 0, 3)])

        def play_sol(content, screen, sounds, audio, game):
            return Mock(run=lambda: state.save_game(game))

        with (
            patch.object(campaign, "open_content"),
            patch.object(campaign, "Adventure", side_effect=play_sol),
            patch.object(campaign, "play_intro") as play,
            patch.object(campaign, "name_crew", return_value=True) as name,
            patch.object(campaign, "new_game", wraps=state.new_game) as begin,
            patch.object(menu, "sol", wraps=menu.sol) as sol,
        ):
            menu.run()
        begin.assert_called_once()
        play.assert_called_once()
        name.assert_called_once()
        self.assertEqual(sol.call_count, 2)
        self.assertEqual(sol.call_args_list[0], sol.call_args_list[1])

    def test_campaign_exit_returns_to_campaign_menu_and_never_overwrites_checkpoint(self):
        menu = object.__new__(campaign.CampaignMenu)
        menu.choose = Mock(side_effect=[(1, 1), (3, 1)])
        path = state.save_game(state.new_game(defaults()))
        saved = path.read_bytes()
        menu.load = Mock(return_value=state.load_game(path))

        def abort(game):
            game.crew = 0
            self.assertTrue(menu.playing)
            raise campaign.CampaignExit

        menu.sol = abort
        with patch.object(panel, "save_game") as save:
            menu.run()
        save.assert_not_called()
        self.assertFalse(menu.playing)
        self.assertEqual(menu.choose.call_args.args[0], "Campaign")
        self.assertEqual(path.read_bytes(), saved)

    def test_named_slots_load_by_number_and_preserve_older_saves(self):
        game = state.new_game(defaults())
        legacy = state.save_game(game)
        original = legacy.read_bytes()
        for i in range(1, 6):
            game.advance(state.DAY_TICKS)
            state.save_game(game, slot=i, description=f"Day {i}")
        game.advance(state.DAY_TICKS)
        replacement = state.save_game(game, slot=3, description="Return / Sol")
        self.assertEqual(replacement, state.slot_path(3))
        self.assertEqual(len(state.checkpoints()), 6)
        self.assertEqual(legacy.read_bytes(), original)
        menu = object.__new__(campaign.CampaignMenu)
        menu.choose = Mock(side_effect=[(2, 1), (0, 1), (5, 1), (0, 1), (0, 1)])
        self.assertEqual(menu.load(), game)
        labels = menu.choose.call_args_list[0].args[1]
        self.assertIn("Return / Sol", labels[2])
        self.assertIn("Feb 23 2155", labels[2])
        self.assertIn("Day 4", labels[3])
        self.assertEqual(menu.load(), state.load_game(legacy))

    def test_damaged_slot_does_not_hide_the_other_slots(self):
        game = state.new_game(defaults())
        state.save_game(game, slot=1).write_text("broken")
        state.save_game(game, slot=2, description="Second")
        menu = object.__new__(campaign.CampaignMenu)
        menu.choose = Mock(side_effect=[(1, 1), (0, 1)])
        self.assertEqual(menu.load(), game)
        self.assertIn("Unreadable save", menu.choose.call_args_list[0].args[1][0])

    def test_delete_timestamped_save_requires_confirmation_and_refreshes_the_list(self):
        game = state.new_game(defaults())
        slot = state.save_game(game, slot=1, description="Before")
        old = state.save_game(game)
        menu = object.__new__(campaign.CampaignMenu)
        # More saves, legacy file, Delete, No, Back.
        menu.choose = Mock(side_effect=[(i, 1) for i in (1, 0, 1, 1, 2)])
        self.assertIsNone(menu.load())
        confirm = menu.choose.call_args_list[3]
        self.assertEqual(confirm.args[:2], ("Delete save?", ["Yes", "No"]))
        self.assertEqual(confirm.kwargs["first"], 1)
        self.assertTrue(old.exists())
        menu.choose = Mock(side_effect=[(i, 1) for i in (1, 0, 1, 0, 0, 0)])
        self.assertEqual(menu.load(), game)
        self.assertFalse(old.exists())
        self.assertEqual(state.checkpoints(), [slot])

    def test_in_game_load_restarts_the_session_with_the_selected_state(self):
        first = state.new_game(defaults())
        second = state.new_game(defaults())
        second.advance(state.DAY_TICKS)
        menu = object.__new__(campaign.CampaignMenu)
        menu.choose = Mock(side_effect=[(1, 1), (3, 1)])
        menu.load = Mock(return_value=first)
        menu.sol = Mock(side_effect=[panel.LoadCampaign(second), campaign.CampaignExit])
        menu.run()
        self.assertEqual([call.args[0] for call in menu.sol.call_args_list], [first, second])
        self.assertFalse(menu.playing)

    def test_delete_does_not_remove_unrelated_json(self):
        path = state.save_directory() / "notes.json"
        atomic_write_json(path, {"test": 1})
        with self.assertRaises(state.SaveError):
            state.delete_game(path)
        self.assertEqual(read_json(path), {"test": 1})

    def test_menu_stays_usable_without_content_or_saves(self):
        menu = object.__new__(campaign.CampaignMenu)
        menu.choose = Mock(side_effect=[(0, 1), (1, 1), (3, 1)])
        with patch.object(campaign, "open_content", side_effect=ContentError("No HD")):
            for training in (True, False):
                items = dict(main.main_menu_items(training))
                self.assertIs(items["Campaign"], campaign.run)
                self.assertIs(items["Super Melee"], main.pick_fleet.run)
            menu.run()
        self.assertIn("No HD", menu.choose.call_args_list[1].args[2][0])
        self.assertIn("No saved", menu.choose.call_args_list[2].args[2][0])

    def test_keyboard_settings_and_mouse_save_navigation(self):
        def key(code):
            return pygame.event.Event(pygame.KEYDOWN, key=code)

        def click(index):
            return pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, button=1, pos=(400, round(500 * (0.37 + index * 0.078)))
            )

        for ticks in range(4):
            game = state.new_game(defaults())
            game.ticks = ticks
            state.save_game(game)
        settings = defaults()
        with (
            patch.object(campaign.ui, "load_background", return_value=None),
            patch.object(campaign.ui, "uqm_font") as font,
            patch.object(campaign, "campaign_label"),
            patch.object(campaign.menu_keys, "load_bindings", return_value=const.DEFAULT_KEYS),
            patch.object(campaign, "draw_training_cue"),
            patch.object(pygame.display, "flip"),
            patch.object(pygame.mouse, "get_pos", return_value=(0, 0)),
            patch.object(pygame.event, "get", side_effect=[
                [key(pygame.K_DOWN), key(pygame.K_RIGHT)], [click(2), click(2)], [key(pygame.K_ESCAPE)],
                [pygame.event.Event(pygame.MOUSEWHEEL, y=-1)], [click(0)],
                [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(250, 380))],
            ]),
        ):
            font.return_value.render.return_value = pygame.Surface((20, 10))
            menu = campaign.CampaignMenu(pygame.Surface((800, 500)), None, None)
            menu.settings(settings)
            self.assertEqual(settings["Flagship pilot"], "Original")
            self.assertEqual(settings["Enemy pilot"], "Coded")
            self.assertEqual(menu.load().ticks, 0)

    def test_full_load_preserves_columns_row_and_back_when_showing_actions(self):
        game = state.new_game(defaults())
        state.save_game(game, slot=1, description="Sol")
        game.advance(state.DAY_TICKS)
        state.save_game(game, slot=5, description="Before Pluto")
        state.save_game(game)
        frames = []

        def events():
            slot = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(400, 224), button=1)
            back = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(0, 0), button=3)
            select = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN)
            load = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(250, 380), button=1)
            for batch in ([slot, slot], [slot, back], [select], [load]):
                frames.append({c.args[1]: c.args[2] for c in label.call_args_list})
                label.reset_mock()
                yield batch

        with (
            patch.object(campaign.ui, "load_background", return_value=None),
            patch.object(campaign.ui, "uqm_font") as font,
            patch.object(campaign, "campaign_label") as label,
            patch.object(campaign.menu_keys, "load_bindings", return_value=const.DEFAULT_KEYS),
            patch.object(campaign, "draw_training_cue"),
            patch.object(pygame.display, "flip"),
            patch.object(pygame.mouse, "get_pos", return_value=(0, 0)),
            patch.object(pygame.event, "get", side_effect=events()),
        ):
            font.return_value.render.return_value = pygame.Surface((20, 10))
            menu = campaign.CampaignMenu(pygame.Surface((800, 500)), None, None)
            self.assertEqual(menu.load(), game)
        listing, actions, restored, reopened = frames
        self.assertEqual((listing, actions), (restored, reopened))
        for a, b in (("1", "5"), ("Sol", "Before Pluto"), ("Feb 17 2155", "Feb 18 2155")):
            self.assertEqual(listing[a][0], listing[b][0])
            self.assertNotIn(a, actions)
            self.assertEqual(listing[b], actions[b])
        self.assertLess(listing["1"][0], listing["Sol"][0])
        self.assertLess(listing["Sol"][0], listing["Feb 17 2155"][0])
        self.assertEqual(actions["Back"], listing["Back"])
        self.assertEqual(actions["Load"][1], listing["More saves"][1])
        self.assertEqual(actions["Load"][1], actions["Delete"][1])
        self.assertLess(actions["Load"][0], actions["Delete"][0])


class CommanderTests(unittest.TestCase):
    def test_padded_ilwrath_punctuation_does_not_resize_letters(self):
        tx = object.__new__(commander.Transmission)
        tx.dialogue = Mock()
        capital = pygame.Surface((20, 44), pygame.SRCALPHA)
        capital.fill("white", (2, 1, 14, 32))
        comma = pygame.Surface((8, 60), pygame.SRCALPHA)
        comma.fill("white", (0, 44, 6, 11))
        tx.glyphs = {"test/00048.png": capital, "test/0002c.png": comma}
        plain = tx.label("H", "test", 200, 35)
        marked = tx.label("H,", "test", 200, 35)
        self.assertEqual(plain.get_bounding_rect(), marked.subsurface(plain.get_rect()).get_bounding_rect())

    def test_caption_sizing_for_fwiffo_and_hayes(self):
        tx = self.transmission([])
        tx.label = Mock(return_value=pygame.Surface((4, 4)))
        for speaker, height in (("spathi", 44), ("commander", 35), ("ilwrath", 35)):
            tx.portrait.speaker = speaker
            tx.subtitle("A line.")
            self.assertEqual(tx.label.call_args.args[-1], height)

    def test_dialogue_keeps_bottom_row_of_hd_letters_inside_each_line(self):
        tx = object.__new__(commander.Transmission)
        tx.dialogue = Mock()
        for height in (17, 33):
            glyph = pygame.Surface((10, height), pygame.SRCALPHA)
            glyph.fill("white", (0, height - 1, 10, 1))
            tx.glyphs = {f"test/{ord(ch):05x}.png": glyph for ch in "HgQ "}
            line = tx.label("gQ", "test", 100, height + 2)
            self.assertEqual(line.get_bounding_rect(), pygame.Rect(0, height, 21, 1))
            for size in (29, 31, 35):
                label = tx.label("gQ gQ", "test", 42, size)
                self.assertEqual(label.height, 2 * (size + 4))
                for y in (0, size + 4):
                    row = label.subsurface((0, y, label.width, size + 4))
                    self.assertGreater(row.get_bounding_rect().height, 0)
                    self.assertLess(row.get_bounding_rect().bottom, row.height)

    def transmission(self, events):
        self.enterContext(patch("src.campaign.frame.font_for")).return_value.size.return_value = (40, 20)
        self.enterContext(patch.object(commander, "Portrait"))
        dialogue = self.enterContext(patch.object(commander, "Dialogue")).return_value
        dialogue.speech.return_value = (["One", "Two", "Three"], [100, 200], b"voice")
        self.enterContext(patch.object(commander.menu_keys, "load_bindings", return_value={}))
        self.enterContext(patch.object(commander, "draw_training_cue"))
        self.enterContext(patch.object(pygame.display, "flip"))
        self.enterContext(patch.object(pygame.mouse, "get_pos", return_value=(0, 0)))
        self.enterContext(patch.object(pygame.event, "get", side_effect=events))
        screen = pygame.Surface((800, 500))
        tx = commander.Transmission(Mock(), screen, None)
        tx.view.begin = Mock()
        tx.view.text = Mock()
        tx.view.mouse = (-1, -1)
        tx.clock = Mock()
        def label(text, *args, **kwargs):
            image = pygame.Surface((10, 10))
            image.fill(({"One": 1, "Two": 2, "Three": 3}.get(text, 0), 0, 0))
            return image

        tx.label = label
        return tx

    def test_seek_taps_mouse_and_release_resume_on_the_selected_sample(self):
        def tap(key):
            return [pygame.event.Event(t, key=key) for t in (pygame.KEYDOWN, pygame.KEYUP)]

        click = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(400, 200))
        tx = self.transmission([tap(pygame.K_RIGHT), [click], tap(pygame.K_LEFT), [],
                                tap(pygame.K_SPACE), tap(pygame.K_RETURN)])
        ticks = iter([0, 20, 40, 160, 180, 200])
        time = 0
        frames = []

        def draw(now, recording, *_):
            nonlocal time
            if recording:
                frames.append((recording.caption, recording.elapsed))
            time = next(ticks)

        tx.draw = draw
        raw = bytes(range(250)) * 16
        with (
            patch.object(pygame.mixer, "get_init", return_value=(1000, -16, 2)),
            patch.object(pygame.mixer, "Sound") as sound,
            patch.object(pygame.time, "get_ticks", side_effect=lambda: time),
        ):
            voice = sound.return_value
            voice.get_raw.return_value = raw
            channel = voice.play.return_value
            channel.get_sound.return_value = voice
            self.assertEqual(tx.exchange("HELLO", ("first", "second"), True), "first")
            self.assertEqual([bytes(c.kwargs["buffer"]) for c in sound.call_args_list[1:]],
                             [raw[400:], raw[800:], raw[400:]])
            self.assertEqual(channel.stop.call_count, 4)
        self.assertEqual(frames, [(0, 0), (1, 100), (2, 200), (1, 100), (2, 220)])

    def test_hold_across_recordings_and_rewind_without_a_reply(self):
        def down(key):
            return pygame.event.Event(pygame.KEYDOWN, key=key)

        def up(key):
            return pygame.event.Event(pygame.KEYUP, key=key)

        tx = self.transmission([[down(pygame.K_RIGHT)], [], [], [up(pygame.K_RIGHT)],
                                [down(pygame.K_LEFT)], [], [up(pygame.K_LEFT)],
                                [down(pygame.K_SPACE)], [down(pygame.K_RETURN)]])
        tx.dialogue.speech.side_effect = lambda key: ([key+"1", key+"2", key+"3"], [100, 200], b"")
        frames = []
        tx.draw = lambda now, rec, *_: frames.append(rec.lines[rec.caption] if rec else "choices")
        with patch.object(pygame.time, "get_ticks", side_effect=[0, 350, 510, 670, 720, 1070, 1090, 1110, 1130]):
            self.assertIsNone(tx.exchange("A", (), False))
            self.assertEqual(tx.exchange("B", ("yes", "no"), False), "yes")
        self.assertEqual(frames, ["A1", "A2", "A3", "B1", "B1", "A3", "A2", "A2", "choices"])
        self.assertFalse(tx.group)

    def test_space_crosses_recordings_until_choices_then_arrows_select(self):
        def key(code):
            return pygame.event.Event(pygame.KEYDOWN, key=code)

        tx = self.transmission([[key(pygame.K_SPACE)], [key(pygame.K_DOWN), key(pygame.K_RETURN)]])
        self.assertIsNone(tx.exchange("ONE", (), False))
        self.assertIsNone(tx.exchange("TWO", (), False))
        self.assertEqual(tx.exchange("THREE", ("a", "b"), False), "b")
        self.assertFalse(tx.skip_to_choices)
        self.assertEqual(tx.portrait.draw.call_count, 2)
        calls = {c.args[0]: c for c in tx.view.text.call_args_list}
        for name, key in (("Previous", "←"), ("Next", "→"), ("Skip", "[spc]")):
            self.assertEqual(calls[name].kwargs["align"], "left")
            self.assertEqual(calls[key].kwargs["align"], "right")
            self.assertNotEqual(calls[name].args[3], calls[key].args[3])

    def test_reply_bullets_follow_first_line_and_controls_match_scope(self):
        tx = self.transmission([])
        tx.selection = 0
        tx.label = Mock(return_value=pygame.Surface((400, 3 * (commander.REPLY_HEIGHT + 4))))
        subtitle = (pygame.Surface((1, 1)), (0, 0))
        for count in (1, 5):  # Include the compressed layout for long lists.
            answers = tx.answers(tuple(range(count)))
            tx.draw(tx.start, None, subtitle, answers)
            for key, rect, image, _ in answers:
                y = rect.centery - image.height // 2 + image.height // 6
                color = commander.WHITE if key == 0 else commander.CYAN
                edge = tx.view.highlight if key == 0 else commander.BLUE
                self.assertEqual(tx.view.canvas.get_at(rect.topleft)[:3], edge)
                self.assertEqual(tx.view.canvas.get_at(rect.center)[:3], commander.BLUE)
                self.assertEqual(tx.view.canvas.get_at((rect.x + 22, y))[:3], color)
                self.assertNotEqual(tx.view.canvas.get_at((rect.x + 22, rect.centery))[:3], color)
        tx.draw(tx.start, Mock(), subtitle, [])
        for key in ("prev", "next", "skip", "replay", "history"):
            rect = tx.view.buttons[key]
            self.assertEqual((rect.left, rect.right), (commander.SCOPE.left - 4, commander.SCOPE.right + 4))

    def test_history_and_replay_preserve_wrapped_selection(self):
        def key(code):
            return [pygame.event.Event(pygame.KEYDOWN, key=code)]

        events = [key(pygame.K_SPACE), key(pygame.K_UP), key(pygame.K_SPACE)]
        tx = self.transmission(events)
        tx.view.begin.side_effect = lambda state: tx.view.buttons.clear()
        rect = tx.view.frame
        point = (rect.x + commander.PANEL.centerx * rect.w // tx.view.canvas.width,
                 rect.y + (commander.MENU_TOP + 58) * rect.h // tx.view.canvas.height)
        events.extend([[pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=point)] * 2,
                       key(pygame.K_ESCAPE), key(pygame.K_LEFT), key(pygame.K_SPACE), key(pygame.K_RETURN)])
        tx.exchange("ONE", (), False)
        tx.exchange("TWO", (), False)
        self.assertEqual(tx.exchange("THREE", ("a", "b"), False), "b")
        self.assertEqual([call.args[0] for call in tx.dialogue.speech.call_args_list],
                         ["ONE", "THREE", "ONE", "TWO", "THREE", "ONE", "THREE"])
        self.assertFalse(tx.group)

    def test_wheel_cycles_replies_without_committing_and_hover_does_not_move_focus(self):
        point = (400, 400)
        left = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=point)
        tx = self.transmission([
            [pygame.event.Event(pygame.MOUSEMOTION, pos=point)],
            [pygame.event.Event(pygame.MOUSEWHEEL, y=1)], [pygame.event.Event(pygame.MOUSEWHEEL, y=-1)],
            [left], [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN)],
        ])
        tx.selection = 0
        tx.hit = Mock(return_value="second")
        choices = ("first", "second")
        self.assertEqual(tx.input(0, False, choices), 0)
        self.assertEqual(tx.selection, 0)
        self.assertEqual(tx.input(1, False, choices), 0)
        self.assertEqual(tx.selection, 1)
        self.assertEqual(tx.input(2, False, choices), 0)
        self.assertEqual(tx.selection, 0)
        self.assertEqual(tx.input(3, False, choices), 0)
        self.assertEqual(tx.selection, 1)
        self.assertEqual(tx.input(4, False, choices), "second")

    def test_history_wheel_keeps_controls_stationary_and_stops_at_last_page(self):
        wheel = pygame.event.Event(pygame.MOUSEWHEEL, y=-1)
        tx = self.transmission([[wheel], [wheel], [wheel], [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)]])
        tx.group = ["LONG"]
        tx.label = Mock(return_value=pygame.Surface((20, 480), pygame.SRCALPHA))
        pages = []
        tx.view.begin.side_effect = lambda *_: tx.view.buttons.clear()
        tx.present = lambda: pages.append(tx.view.buttons.copy())
        tx.summary()
        self.assertEqual(len(pages), 4)
        self.assertEqual(pages[0]["next"], pages[1]["next"])
        self.assertEqual(pages[1]["prev"], pages[2]["prev"])
        self.assertNotIn("next", pages[2])
        self.assertEqual(pages[2], pages[3])
        self.assertTrue(all(page["back"] == pages[0]["back"] for page in pages))

    def test_history_requires_a_click_at_replies(self):
        back = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)
        tx = self.transmission([[back], [back]])
        tx.summary = Mock()
        self.assertEqual(tx.input(0, True, ("yes",)), "skip")
        self.assertEqual(tx.input(1, False, ("yes",)), 0)
        tx.summary.assert_not_called()

    def test_replay_cannot_reopen_an_answered_question(self):
        codes = (pygame.K_SPACE, pygame.K_DOWN, pygame.K_RETURN,
                 pygame.K_SPACE, pygame.K_LEFT, pygame.K_SPACE, pygame.K_RETURN)
        tx = self.transmission([[pygame.event.Event(pygame.KEYDOWN, key=k)] for k in codes])
        self.assertEqual(tx.exchange("PAST", ("accept", "decline"), False), "decline")
        tx.dialogue.speech.reset_mock()
        tx.dialogue.response.reset_mock()
        self.assertEqual(tx.exchange("CURRENT", ("first", "second"), False), "first")
        self.assertEqual([c.args[0] for c in tx.dialogue.speech.call_args_list], ["CURRENT", "CURRENT"])
        self.assertEqual([c.args[0] for c in tx.dialogue.response.call_args_list], ["first", "second"])

    def test_escape_cannot_leave_playback_or_bypass_a_reply(self):
        keys = (pygame.K_ESCAPE, pygame.K_SPACE, pygame.K_ESCAPE, pygame.K_SPACE, pygame.K_DOWN, pygame.K_RETURN)
        tx = self.transmission([[pygame.event.Event(pygame.KEYDOWN, key=key)] for key in keys])
        self.assertEqual(tx.exchange("ONE", ("yes", "no"), False), "no")

    def test_speech_and_response_data(self):
        content = Mock()
        content.lookup.return_value = "base/script:voice/:time"
        content.text.side_effect = {
            "base/script": (
                "#(HELLO) intro.ogg\nOne\nTwo\nThree\n\n"
                "#(no_but_well_help0)\nShip \n#(no_but_well_help1)\n, here."
            ),
            "time": "#(HELLO) 1200,700\n",
        }.__getitem__
        content.read.return_value = b"ogg"
        dialogue = commander.Dialogue(content)
        self.assertEqual(dialogue.response("no_but_well_help"), "Ship Vindicator, here.")
        self.assertEqual(dialogue.speech("HELLO"), (["One", "Two", "Three"], [1200, 1900], b"ogg"))
        content.read.assert_called_once_with("voice/intro.ogg")
        dialogue.timing["HELLO"] = "1200"
        with self.assertRaises(ContentError):
            dialogue.speech("HELLO")
        content.lookup.return_value = "base/script"
        with self.assertRaisesRegex(ContentError, "3dovoice"):
            commander.Dialogue(content)

    def test_custom_names_in_speech_and_player_text(self):
        game = state.new_game(defaults())
        game.captain_name, game.flagship_name = "Amin", "ORCA"
        content = Mock()
        content.lookup.return_value = "script:voice/:time"
        content.text.side_effect = [
            "#(we_are_vindicator0)\nI am Captain\n#(we_are_vindicator1)\nof the starship\n"
            "#(we_are_vindicator2)\n.\n#(NORMAL_HELLO_A0) hi.ogg\nCaptain\n"
            "#(NORMAL_HELLO_A1)\n!\n#(ABOUT_CREW0) crew.ogg\nAboard\n#(ABOUT_CREW1)\n.",
            "#(NORMAL_HELLO_A0)\n#(ABOUT_CREW0)\n",
        ]
        dialogue = commander.Dialogue(content, state=game)
        self.assertEqual(dialogue.response("we_are_vindicator"), "I am Captain Amin of the starship ORCA.")
        self.assertEqual(dialogue.speech("NORMAL_HELLO_A0")[0], ["Captain Amin!"])
        self.assertEqual(dialogue.speech("ABOUT_CREW0")[0], ["Aboard ORCA."])

    def test_request_mercury_hint_and_return_visit(self):
        game = state.new_game(defaults())
        with patch.object(commander, "Transmission") as transmission:
            exchange = transmission.return_value.exchange
            exchange.side_effect = [
                "yes_this_is_supply_ship", "plumb_out", "where_can_i_get_radios",
                "ok_i_will_get_radios", None, "well_go_get_them_now", None,
            ]
            commander.speak_to_commander(Mock(), None, None, None, game)
            self.assertTrue(game.starbase_visited)
            commander.speak_to_commander(Mock(), None, None, None, game)
            self.assertEqual([c.args[0] for c in exchange.call_args_list], [
                "ARE_YOU_SUPPLY_SHIP", "ABOUT_TIME", "WHAT_KIND_OF_IDIOT",
                "RADIOS_ON_MERCURY", "THANKS_FOR_HELPING", "DO_YOU_HAVE_RADIO_THIS_TIME",
                "GLAD_WHEN_YOU_COME_BACK",
            ])
            self.assertEqual(exchange.call_args_list[3].args[1], ("ok_i_will_get_radios",))

    def test_missing_first_voice_does_not_record_visit(self):
        game = state.new_game(defaults())
        with patch.object(commander, "Transmission") as transmission:
            transmission.return_value.exchange.side_effect = ContentError("missing voice")
            with self.assertRaises(ContentError):
                commander.speak_to_commander(Mock(), None, None, None, game)
        self.assertFalse(game.starbase_visited)


SCRIPT = """#(font)
FONT4X 0 addons/hires4x/fonts/player.fon
#(select)
FONT 0
#(ignore)
ANI2X missing
#(images)
ANI4X addons/hires4x/title.ani
#(first)
DRAW 0
#(fade)
FTC 200
#(music)
MUSIC base/intro.mod
#(sync)
RESYNC
#(wait)
WAIT 300
#(absolute)
SYNC 500
#(foreground)
TC FFFFFF
#(background)
TBC 000000
#(fade)
TFC 1018BC
#(caption)
TFI A
B
#(wait)
WAIT 100
#(out)
TFO
#(done)
FTB 250
"""


class IntroTests(unittest.TestCase):
    def setUp(self):
        self.content = Mock(scale=4)
        self.content.lookup.return_value = "base/intro.txt"
        self.content.text.side_effect = {
            "base/intro.txt": SCRIPT,
            "addons/hires4x/title.ani": "first.png -1 -1 0 0",
        }.__getitem__
        self.content.read.return_value = b"music"

    def test_script_anchors_multiline_and_transition_timing(self):
        cues, music = intro.timeline(self.content)
        self.assertEqual(music, (300, b"music"))
        text = next(c for c in cues if c.effect == "TFI")
        self.assertEqual(text.image, "addons/hires4x/first.png")
        self.assertEqual(text.caption.text, "A\nB")
        self.assertEqual(text.start, 800)
        self.assertAlmostEqual(cues[-1].end, 800 + 2 * intro.TEXT_MS + 100 + 350)
        self.assertEqual(cues[-1].effect, "black")

    def test_league_card_and_its_delay_are_omitted_before_music(self):
        script = SCRIPT.replace("MUSIC base/intro.mod", """FTB 2000
#(pause)
WAIT 500
#(music)
MUSIC base/intro.mod""").replace("WAIT 300", """DRAW 1
#(fade in)
FTC 200""")
        self.content.text.side_effect = [
            script, "title-001.png -1 -1 0 0\ntitle-002.png -1 -1 0 0",
        ]
        cues, music = intro.timeline(self.content)
        self.assertEqual(music, (0, b"music"))
        self.assertEqual((cues[0].start, cues[0].effect), (0, "FTC"))
        self.assertEqual({cue.image for cue in cues}, {"addons/hires4x/title-002.png"})
        credit = next(c for c in cues if c.effect == "TFI")
        self.assertEqual((credit.start, credit.caption.text), (500, "A\nB"))

    def test_black_persists_through_wait_and_music_sync_until_fade_in(self):
        script = SCRIPT.replace("WAIT 300", """FTB 100
#(wait after the first title)
WAIT 200""").replace("SYNC 500", """SYNC 500
#(next title)
DRAW 0
#(fade in)
FTC 100""")
        self.content.text.side_effect = [script, "first.png -1 -1 0 0"]
        cues, (music_at, _) = intro.timeline(self.content)
        self.assertEqual(music_at, 300)
        # The fade ends at 400 ms. The extra 100 ms, WAIT and SYNC all stay black.
        holds = [cue for cue in cues if 400 <= cue.start < 800]
        self.assertEqual([cue.effect for cue in holds], ["black"] * 3)
        self.assertEqual(next(cue.effect for cue in cues if cue.start == 800), "FTC")

    def test_caption_rows_have_clear_space_and_rounded_outlines(self):
        screen = pygame.Surface((240, 160))
        slides = intro.Slides(self.content, screen)
        cue = next(c for c in intro.timeline(self.content)[0] if c.effect == "TFI")
        glyph = pygame.Surface((24, 34), pygame.SRCALPHA)
        glyph.fill("white")
        image = Mock()
        image.get_rect.return_value = screen.get_rect()
        image.get_width.return_value = screen.get_width()
        image.convert.return_value = screen
        with (
            patch.object(intro, "load_png", return_value=image),
            patch("src.campaign.media.load_png", return_value=glyph),
        ):
            slides.draw(cue, cue.end)
        rows = pygame.mask.from_surface(slides.outline).get_bounding_rects()
        self.assertEqual(len(rows), 2)
        top, bottom = sorted(rows, key=lambda rect: rect.top)
        self.assertGreater(bottom.top - top.bottom, 0)
        # The rounded border covers diagonals without filling the square corner.
        self.assertEqual(slides.outline.get_at((top.left + 1, top.top + 1)).a, 255)
        self.assertEqual(slides.outline.get_at(top.topleft).a, 0)

    def test_image_fits_without_stretching(self):
        screen = pygame.Surface((800, 600))
        slides = intro.Slides(self.content, screen)
        image = Mock()
        image.get_rect.return_value = pygame.Rect(0, 0, 1280, 800)
        image.get_width.return_value = 1280
        image.convert.return_value = pygame.Surface((1280, 800))
        with patch.object(intro, "load_png", return_value=image):
            slides.draw(intro.timeline(self.content)[0][0], 100)
        self.assertEqual(slides.rect, pygame.Rect(0, 50, 800, 500))

    def test_steps_skip_waits_and_fades_without_losing_same_image_text(self):
        cues = [intro.Cue(i * 100, (i + 1) * 100, image, caption, effect)
                for i, (image, caption, effect) in enumerate([
                    ("a", None, "FTC"), ("a", None, ""), ("a", "one", "TFI"),
                    ("a", "one", ""), ("a", "one", "TFO"), ("a", None, ""),
                    ("a", "two", "TFI"), ("a", "two", ""), ("a", "two", "FTB"),
                    ("a", None, "black"), ("b", None, "FTC"), ("b", None, ""),
                ])]
        event = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT)
        with (
            patch.object(intro, "timeline", return_value=(cues, (0, b"music"))),
            patch.object(intro, "Slides") as slides,
            patch.object(intro.menu_keys, "menu_key_map", return_value={}),
            patch.object(intro.training_session, "current") as session,
            patch.object(pygame.display, "flip"),
            patch.object(pygame.time, "get_ticks", side_effect=[0, 0, 10, 20, 30, 40, 50]),
            patch.object(pygame.event, "get", side_effect=[[], [event], [], [event], [event], [event]]),
        ):
            screen = pygame.Surface((800, 500), pygame.SRCALPHA)
            session.return_value.cue.return_value = ("Training:", "Orz")
            intro.play_intro(self.content, screen, None, None)
        self.assertFalse(screen.get_bounding_rect())
        self.assertEqual(session.return_value.poll.call_count, slides.return_value.draw.call_count)
        self.assertEqual([c.args[1] for c in slides.return_value.draw.call_args_list],
                         [0, 300, 310, 700, 1100])

    def test_finish_skip_and_failure_release_audio(self):
        # Cinematic clicks skip even where a button would be during play.
        clicks = [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=rect.center)
                  for rect in battle_buttons.button_rects(800).values()]
        for event in (None, pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE), *clicks, "error"):
            with (
                self.subTest(event=event),
                patch.object(intro, "Slides") as slides,
                patch.object(intro.menu_keys, "menu_key_map", return_value={}),
                patch.object(intro.training_session, "current"),
                patch.object(intro.pygame, "mixer") as mixer,
                patch.object(intro.pygame.display, "flip"),
                patch.object(intro.pygame.time, "get_ticks", side_effect=[0, 301, 302, 1302]),
                patch.object(intro.pygame.event, "get", side_effect=[[], [event] if event else []]),
            ):
                mixer.music.get_pos.return_value = 3000
                screen = pygame.Surface((800, 500))
                if event == "error":
                    slides.return_value.draw.side_effect = ContentError("bad image")
                    with self.assertRaises(ContentError):
                        intro.play_intro(self.content, screen, None, Mock(enabled=True))
                else:
                    intro.play_intro(self.content, screen, None, Mock(enabled=True))
                mixer.music.play.assert_called_once_with(loops=-1)
                self.assertEqual(mixer.music.fadeout.called, event is None)
                mixer.music.stop.assert_called_once()
                mixer.music.unload.assert_called_once()
                self.assertEqual(slides.return_value.draw.call_count, 1)
