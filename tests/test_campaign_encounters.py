"""Opening Sol encounters with ordinary headless assets and no HD or pilot files."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import pygame

from src import const
from src.audio import NullAudioService
from src.Battle.battle import BattleSimulation, campaign_key_changes
from src.campaign import combat, commander, encounters, frame, lander, picker, starbase, state
from src.campaign.adventure import Adventure
from src.campaign.flagship import Flagship
from src.campaign.sol_view import SolView
from src.campaign.workshop import CREW_GAUGE, FUEL_FACE, Outfit, Shipyard, Workshop
from src.Objects.Ships.catalog import SHIP_DEFINITIONS
from src.persistence import atomic_write_json, read_json
from src.resources import HeadlessAssetManager


def dialogue(*answers):
    replies = iter(answers)

    def say(line, choices=()):
        if choices:
            answer = next(replies)
            if answer is not None and answer not in choices:
                raise AssertionError((answer, choices))
            return answer
    return Mock(side_effect=say)


class Isolated(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(const, "USER_DATA_ROOT", Path(root)))
        self.state = state.new_game({key: values[0] for key, values in state.OPTIONS.items()})

    def reload(self):
        saved = state.load_game(state.save_game(self.state))
        self.assertEqual(saved, self.state)
        self.state = saved
        return saved


class SolEncounterTests(Isolated):
    def setUp(self):
        super().setUp()
        self.enterContext(patch("src.campaign.frame.font_for")).return_value.size.return_value = (112, 24)

    def test_starbase_actions_are_grouped_and_game_returns_to_the_station(self):
        game = Mock()
        game.view.controls.ticks.return_value = 0
        game.content.text.return_value = "starbase.png 0 0 0 0"
        with (patch.object(starbase, "choose", side_effect=[4, 3]) as choose,
              patch.object(starbase, "game_menu") as game_menu):
            self.assertEqual(starbase.base_menu(game, pygame.Surface((100, 100))), 3)
        game_menu.assert_called_once_with(game)
        self.assertEqual(choose.call_args.args[2],
                         ("Starbase Commander", "Outfit Starship", "Shipyard", "Depart Starbase", "Game"))
        self.assertEqual(choose.call_args.kwargs["first"], 4)
        rects, _ = choose.call_args.kwargs["layout"]
        self.assertEqual(len(rects), 5)
        for a, b in zip(rects, rects[1:]):
            self.assertEqual((a.left, a.width), (b.left, b.width))
            self.assertLessEqual(a.bottom, b.top)

    def test_pluto_moon_survey_and_dust_do_not_trigger_fwiffo(self):
        s = self.state
        s.flight.arrive("Pluto")
        self.assertIsNone(s.flight.orbit)
        self.assertEqual(s.flight.destinations, ("Charon", "Pluto"))
        s.flight.arrive("Charon")
        deposit = [(i, d) for i, d in lander.remaining(s, "Charon") if d.element == "Charon Dust"]
        self.assertEqual(len(deposit), 5)
        index, node = deposit[0]
        trip = lander.Sortie(s, node.point, overlap=Mock(return_value=False))
        trip.point = node.point
        trip.collect()
        trip.point = lander.FWIFFO
        trip.collect()
        trip.takeoff()
        s = self.reload()
        self.assertEqual(s.cargo[7], node.amount)
        self.assertNotIn(index, dict(lander.remaining(s, "Charon")))
        self.assertFalse(s.pluto_found or s.stage or trip.report)
        s.flight.orbit = None
        self.assertTrue(self.contact_pluto().report)

    def test_legacy_pluto_orbit_resumes_in_pluto_system(self):
        path = state.save_game(self.state)
        record = read_json(path)
        record["version"] = 6
        old = record["campaign"]
        del old["destroyed_tractors"]
        old["flight"].update(orbit="Pluto", selected="Pluto", departed="Pluto")
        old.update(scans={"Pluto": 7}, stage="fwiffo", pluto_found=True)
        atomic_write_json(path, record)
        s = self.state = state.load_game(path)
        self.assertEqual((s.flight.system, s.flight.orbit, s.flight.selected), ("Pluto", "Pluto", "Pluto"))
        self.assertEqual((s.stage, s.scans, s.destroyed_tractors), ("fwiffo", {"Pluto": 7}, 0))
        self.reload()

    def test_resume_version_two_at_warning_and_cancel(self):
        path = state.save_game(self.state)
        data = read_json(path)["campaign"]
        for key in ("pluto_found", "equipment", "stage", "alliance", "established", "crew_bought", "mineral_loads"):
            del data[key]
        data["ilwrath_pending"] = True
        atomic_write_json(path, {"version": 2, "campaign": data})
        self.state = state.load_game(path)
        self.assertTrue(self.state.ilwrath_pending)
        encounters.challenge(self.state, dialogue(None))
        self.assertEqual(self.reload().stage, "ilwrath")
        for answer, reply in encounters.ILWRATH.items():
            s = state.load_game(path)
            say = dialogue(answer)
            encounters.challenge(s, say)
            self.assertEqual(s.stage, "defend")
            say.assert_called_with(reply)

    def contact_pluto(self):
        if self.state.flight.system == "Sol":
            self.state.flight.arrive("Pluto")
        self.state.flight.arrive("Pluto")
        trip = lander.Sortie(self.state, lander.FWIFFO, overlap=Mock(return_value=False))
        trip.point = lander.FWIFFO
        trip.tick()
        return trip

    def test_fatal_contact_preserves_signal(self):
        self.state.crew = 8
        trip = self.contact_pluto()
        self.assertTrue(trip.done)
        self.assertFalse(trip.report)
        self.assertFalse(self.reload().pluto_found)
        self.assertEqual((self.state.stage, self.state.crew, self.state.landers), ("", 0, 0))

    def test_pluto_report_and_transmission(self):
        s = self.state
        s.flight.arrive("Pluto")
        s.flight.arrive("Pluto")
        content = Mock()
        content.text.return_value = "#(SPAPLUTO 1)\nMayday"
        with patch("src.campaign.adventure.SolView"), patch("src.UI.menu_keys.load_bindings", return_value={}):
            game = Adventure(content, None, None, None, s)
        game.scan("Energy")
        self.assertEqual(game.message, "")
        self.assertEqual(s.scans["Pluto"], lander.ENERGY)
        game.orbit_action("Launch")
        game.sortie.point = lander.FWIFFO
        game.tick()
        self.assertEqual(game.report.text, "Mayday")
        content.lookup.assert_called_with("text.fwiffo", "STRTAB")
        enter = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN)
        game.handle(enter)
        self.assertTrue(game.report.complete)
        game.handle(enter)
        self.assertIsNone(game.report)
        self.assertEqual(game.handle(enter), "continue")
        self.assertEqual(game.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)), "game")
        game.tick()
        self.assertEqual((s.crew, s.ticks, s.stage), (42, 0, "fwiffo"))
        game.scan("Energy")
        self.assertEqual(game.message, "")

    def recruit(self):
        trip = self.contact_pluto()
        self.assertTrue(trip.report)
        self.assertEqual((trip.crew, self.state.crew), (4, 42))
        encounters.fwiffo(self.state, dialogue(None))
        self.assertEqual(self.reload().stage, "fwiffo")
        say = dialogue("identify", "youre_forgiven", "join_us", "join_us", "join_us",
                       *encounters.HISTORY, *encounters.MOON, *encounters.CREW, "join_us")
        encounters.fwiffo(self.state, say)
        say.assert_called_with("WILL_JOIN")
        phrases = [call.args[0] for call in say.call_args_list]
        self.assertEqual(phrases[3:6], ["WONT_JOIN_1", "WONT_JOIN_2", "WONT_JOIN_3"])
        return self.reload()

    def test_fwiffo_before_hayes_once_only(self):
        s = self.recruit()
        self.assertEqual(s.escorts[1], {"ship": "Spathi", "crew": 1, "captain": "Fwiffo", "bay": 1})
        self.assertFalse(s.starbase_visited)
        self.assertFalse(self.contact_pluto().report)
        encounters.fwiffo(s, dialogue())
        self.assertEqual(len(s.escorts), 2)

    def test_recruit_fills_first_vacancy_without_moving_cruiser(self):
        self.state.escorts[0]["bay"] = 7
        self.assertEqual(self.recruit().escort_formation, ((7, "Earthling"), (0, "Spathi")))

    def test_hostile_pluto(self):
        self.contact_pluto()
        say = dialogue("identify", "do_cultural", "begin_ritual", "what_are_coordinates", "tell_me_coordinates")
        encounters.fwiffo(self.state, say)
        self.assertEqual(self.reload().stage, "spathi")
        self.assertEqual([c.args[0] for c in say.call_args_list[-2:]], ["FAKE_COORDINATES", "OK_WE_FIGHT_AT_PLUTO"])

    def test_refit_processes_deadlines_and_grant_once(self):
        s = self.state
        s.advance(20 * state.DAY_TICKS + 303)
        s.stage = "alliance"
        s.moonbase_on_ship = True
        s.cargo[6] = 13
        encounters.alliance(s, dialogue("cook_their_butts", None))
        self.assertEqual(s.stage, "alliance")
        encounters.alliance(s, dialogue("annihilate_those_monsters", "name_4"))
        s = self.reload()
        self.assertEqual((s.day, s.ticks, s.alliance, s.stage), ("2155-03-23", 0, "name_4", "ready"))
        self.assertFalse(s.portal_open)
        self.assertEqual(s.events[1]["day"], "2155-04-17")
        encounters.alliance(s, dialogue())
        starbase.talk(s, dialogue("goodbye_commander"))
        self.assertEqual((s.established, s.resource_units, s.stage), (s.day, 2500, "docked"))
        self.assertFalse(s.moonbase_on_ship)
        s = self.reload()
        starbase.talk(s, dialogue("have_minerals", "goodbye_commander"))
        starbase.talk(s, dialogue(None))
        self.assertEqual((sum(s.cargo), s.resource_units), (0, 2604))

    def test_crew_and_module_limits_survive_reload(self):
        s = self.state
        s.resource_units = 2500
        starbase.change_crew(s, 0, 1)
        starbase.trade_module(s, 2, "")
        starbase.trade_module(s, 4, "Ion bolt gun")
        self.assertEqual((s.crew, s.resource_units), (50, 2500))
        starbase.trade_module(s, 4, "Crew pod")
        starbase.change_crew(s, 0, 1)
        starbase.trade_module(s, 4, "")
        s = self.reload()
        self.assertEqual((s.crew, s.resource_units, s.equipment.crew_capacity), (51, 497, 100))
        starbase.trade_module(s, 15, "")
        starbase.trade_module(s, 14, "Ion bolt gun")
        self.assertEqual(self.reload().equipment.arcs, (-4, 4))

    def test_split_recording_preserves_intervals(self):
        content = Mock()
        content.lookup.return_value = "base:voices/:timing"
        content.text.side_effect = [
            "#(STARBASE_IS_READY_A) ready.ogg\nOn\n#(STARBASE_IS_READY_B)\n, Captain.\nTo\n"
            "#(STARBASE_IS_READY_C)\n and beyond.",
            "#(STARBASE_IS_READY_A) 400",
        ]
        lines, boundaries, _ = commander.Dialogue(content).speech("STARBASE_IS_READY_A")
        self.assertEqual((lines, boundaries), (["On Vindicator, Captain.", "To Vindicator and beyond."], [400]))

    def test_ready_transition_fades_automatically_and_only_at_the_time_jump(self):
        game = Mock(state=self.state, audio=None)
        with patch.object(commander, "Transmission") as transmission:
            fade = transmission.return_value.time_passage
            self.state.stage = "alliance"
            with commander.contact(game, "commander"):
                self.state.stage = "ready"
            fade.assert_called_once_with(arriving=False)
            fade.reset_mock()
            with commander.contact(game, "starbase"):
                fade.assert_called_once_with(arriving=True)
                self.state.stage = "docked"
            fade.reset_mock()
            with commander.contact(game, "starbase"):
                fade.assert_not_called()

        talk = commander.Transmission.__new__(commander.Transmission)
        talk.view = view = Mock(canvas=pygame.Surface((1344, 1008)))
        talk.state = self.state
        talk.start = 0
        talk.sounds = None
        talk.portrait = Mock()
        talk.present = Mock()
        view.controls.events.return_value = []
        view.controls.ticks.side_effect = [0, 0, 800, 1600, 2600, 3600]
        talk.time_passage(arriving=True)
        self.assertEqual(view.text.call_args.args[0], "Two weeks later")
        view.command_button.assert_not_called()
        self.assertEqual(talk.present.call_count, 4)

    def test_build_cruiser_recrew_and_outfit(self):
        s = self.state
        s.resource_units = 2500
        s.escorts.clear()
        yard = Shipyard(s)
        for command in ("select", "down", "select", "select", "up", "select"):
            yard.handle(command)
        self.assertEqual(s.escorts, [{"ship": "Earthling", "crew": 2, "bay": 0}])
        self.assertEqual(s.resource_units, 1397)
        outfit = Outfit(s)
        for command in ("select", "up", "back", "down", "select", "up", "right", "select", "select",
                        "up", "select", "select"):
            outfit.handle(command)
        s = self.reload()
        self.assertEqual((s.resource_units, s.fuel, s.equipment.turn_wait), (377, 1100, 11))
        s.flight.tick(1, False, s.equipment)
        self.assertEqual(s.flight.heading, 1)
        for _ in range(11):
            s.flight.tick(1, False, s.equipment)
        self.assertEqual(s.flight.heading, 4)

    def check_action(self, editor, key, label):
        view = Mock()
        view.art.content.scale = 4
        editor.controls(view)
        actions = [c for c in view.button.call_args_list if c.args[0] == key]
        self.assertEqual(len(actions), 1)
        text = actions[0].args[1]
        if cost := actions[0].kwargs.get("value"):
            text += " " + cost
        self.assertEqual(text, label)
        return view

    def test_shipyard_keyboard_preview_cancel_and_build(self):
        s = self.state
        s.resource_units = 1100
        yard = Shipyard(s)
        yard.handle("select")
        yard.handle("down")
        yard.handle("right")
        self.check_action(yard, "Select", "Build...").picture.assert_not_called()
        yard.handle("select")
        self.assertEqual((yard.mode, len(s.escorts), s.resource_units), ("preview", 1, 1100))
        self.check_action(yard, "Build", "Build 1,100 RU").picture.assert_called_once()
        yard.handle("back")
        self.assertEqual((yard.mode, yard.slot, s.resource_units), ("slots", (0, 1), 1100))
        yard.handle("select")
        yard.handle("select")
        self.assertEqual((yard.mode, yard.index, s.resource_units), ("crew", 2, 0))
        self.assertEqual(s.escorts[1], {"ship": "Earthling", "crew": 1, "bay": 1})

    def test_bay_selection_build_and_cancel_scrap(self):
        s = self.state
        s.resource_units = 1100
        yard = Shipyard(s)
        yard.handle(None, (1, 5))
        self.assertIsNone(yard.index)
        self.assertEqual(len(s.escorts), 1)
        self.assertEqual(yard.mode, "preview")
        self.check_action(yard, "Build", "Build 1,100 RU")
        yard.handle(None, "Build")
        self.assertEqual((yard.mode, yard.index, s.resource_units), ("crew", 2, 0))
        yard.handle("down")
        self.assertEqual((yard.mode, len(s.escorts), s.resource_units), ("scrap", 2, 0))
        yard.handle("back")
        self.assertEqual(len(s.escorts), 2)
        yard.handle("select")
        yard.handle("down")
        yard.handle("select")
        self.assertEqual((len(s.escorts), s.resource_units, yard.index), (1, 1100, None))
        self.assertEqual(yard.note, "")
        yard.handle("right")
        yard.handle("up")
        self.assertEqual(yard.index, 1)

    def test_crew_batches_price_each_berth_and_stop_at_limits(self):
        s = self.state
        s.crew, s.crew_bought, s.resource_units = 45, 998, 18
        yard = Shipyard(s)
        yard.click((2, 0))
        self.assertEqual(yard.mode, "slots")
        yard.click((2, 0))
        yard.handle("right")
        self.assertEqual((s.crew, s.crew_bought, s.resource_units), (49, 1002, 2))
        yard.handle(None, "Sell bar")
        self.assertEqual((s.crew, s.crew_bought, s.resource_units), (39, 992, 36))
        yard.handle(None, "Buy bar")
        self.assertEqual((s.crew, s.crew_bought, s.resource_units), (49, 1002, 2))
        s.resource_units = 50
        yard.handle("right")
        self.assertEqual((s.crew, s.resource_units), (50, 45))
        yard.handle("back")
        for key in ("down", "left", "up", "up"):
            yard.handle(key)
        self.assertEqual(yard.slot, (1, 5))
        yard.click((0, 0))
        yard.handle("select")
        yard.handle("left")
        self.assertEqual(s.escorts[0]["crew"], 8)
        yard.handle("left")
        funds = s.resource_units
        for _ in range(3):
            yard.handle("left")
        self.assertEqual((yard.mode, yard.note, s.escorts[0]["crew"]), ("scrap", "", 1))
        yard.handle("up")
        self.assertEqual((yard.mode, s.resource_units), ("crew", funds))
        yard.handle(None, "Sell bar")
        yard.handle(None, "Buy")
        self.assertEqual((yard.mode, s.resource_units), ("crew", funds))
        yard.handle("down")
        yard.handle("select")
        self.assertEqual((s.escorts, s.resource_units), ([], funds + 1100))
        s.crew = 3
        yard.click((2, 0))
        yard.handle("select")
        yard.handle("left")
        self.assertEqual((yard.mode, s.crew), ("crew", 0))

    def test_bay_gaps_survive_scrap_shipyard_reentry_and_reload(self):
        s = self.state
        s.resource_units = 3300
        yard = Shipyard(s)
        for slot in ((1, 5), (0, 2)):
            yard.handle(None, slot)
            yard.handle(None, "Build")
        yard.click((1, 5))
        yard.handle("select")
        yard.handle("down")
        yard.handle("select")
        self.assertEqual(Shipyard(s).bays, [0, 2])
        yard = Shipyard(self.reload())
        yard.handle(None, (1, 5))
        self.assertEqual(yard.mode, "preview")
        yard.click((0, 2))
        self.assertEqual((yard.mode, yard.index), ("slots", 2))
        yard.click((0, 2))
        self.assertEqual((yard.mode, yard.index), ("crew", 2))
        yard.handle(None, (0, 1))
        yard.handle("select")
        self.assertEqual(Shipyard(self.reload()).bays, [0, 2, 1])

    def test_legacy_escort_order_and_invalid_saved_bays(self):
        self.state.escorts.append({"ship": "Earthling", "crew": 5, "bay": 9})
        path = state.save_game(self.state)
        record = read_json(path)
        entries = record["campaign"]["escorts"]
        for entry in entries:
            del entry["bay"]
        atomic_write_json(path, record)
        self.assertEqual(Shipyard(state.load_game(path)).bays, [0, 1])
        for bad in (0, 12, -1, True, "1"):
            with self.subTest(bay=bad):
                entries[1]["bay"] = bad
                atomic_write_json(path, record)
                with self.assertRaises(state.SaveError):
                    state.load_game(path)

    def test_future_ship_choices_cycle_before_purchase(self):
        s = self.state
        s.resource_units = 2000
        with patch.dict("src.campaign.workshop.BUILDABLE", {"Spathi": "Spathi Eluder"}):
            yard = Shipyard(s)
            yard.handle(None, (1, 0))
            yard.handle(None, "Next")
            self.assertEqual(yard.focus, 1)
            yard.handle("up")
            self.assertEqual((yard.focus, s.resource_units), (0, 2000))
            yard.handle("left")
            yard.handle(None, "Build")
            self.assertEqual((yard.mode, s.resource_units), ("crew", 200))
            self.assertEqual(s.escorts[-1], {"ship": "Spathi", "crew": 1, "bay": 6})

    def test_unaffordable_build_and_scrap_confirmation_for_unique_escort(self):
        s = self.state
        fwiffo = {"ship": "Spathi", "crew": 1, "captain": "Fwiffo", "bay": 0}
        s.escorts = [fwiffo]
        s.resource_units = 1099
        yard = Shipyard(s)
        yard.handle(None, (0, 1))
        yard.handle("select")
        self.assertEqual((yard.index, s.resource_units, yard.note), (None, 1099, "Insufficient RU."))
        self.assertEqual(yard.mode, "preview")
        yard.click((0, 0))
        yard.handle("select")
        yard.handle(None, "Sell")
        self.assertEqual((s.escorts, s.resource_units), ([fwiffo], 1099))
        self.check_action(yard, "Scrap", "Scrap +1,800 RU")
        yard.handle(None, "Back")
        self.assertEqual(s.escorts, [fwiffo])
        yard.handle(None, "Select")
        yard.handle(None, "Sell")
        yard.handle(None, "Scrap")
        self.assertEqual((s.escorts, s.resource_units), ([], 2899))

    def test_keyboard_empty_slots_preview_cancel_confirm_then_one_press_sale(self):
        s = self.state
        s.resource_units = 2000
        for slot, part, price in (((0, 0), "Thruster", 500), ((1, 1), "Turning jet", 500),
                                  ((3, 1), "Lander", 500), ((2, 0), "Crew pod", 2000)):
            with self.subTest(part=part):
                outfit = Outfit(s)
                outfit.handle("down")
                outfit.handle("select")
                outfit.slot = slot
                outfit.handle("select")
                self.assertEqual((outfit.mode, outfit.installed(), s.resource_units), ("preview", "", 2000))
                self.assertEqual(outfit.options()[outfit.focus], part)
                outfit.handle("back")
                self.assertEqual((outfit.mode, outfit.slot, s.resource_units), ("slots", slot, 2000))
                outfit.handle("select")
                outfit.handle("select")
                self.assertEqual((outfit.mode, outfit.installed(), s.resource_units), ("slots", part, 2000 - price))
                outfit.handle("select")
                self.assertEqual((outfit.mode, outfit.installed(), s.resource_units), ("slots", "", 2000))

    def test_mouse_single_option_preview_and_priced_action(self):
        s = self.state
        s.resource_units = 500
        outfit = Outfit(s)
        for slot, part in (((0, 0), "Thruster"), ((1, 1), "Turning jet"), ((3, 1), "Lander")):
            with self.subTest(part=part):
                outfit.handle(None, slot)
                self.assertEqual((outfit.mode, outfit.installed(), s.resource_units), ("preview", "", 500))
                self.check_action(outfit, part, f"{part.title()} 500RU")
                outfit.handle(None, part)
                self.assertEqual((outfit.mode, outfit.installed(), s.resource_units), ("slots", part, 0))
                self.check_action(outfit, "Sell", f"Sell {part.title()} +500RU")
                outfit.handle(None, "Sell")
                self.assertEqual((outfit.mode, outfit.installed(), s.resource_units), ("slots", "", 500))
        s.resource_units = 499
        outfit.handle("select")
        self.assertEqual((outfit.mode, outfit.note), ("preview", ""))
        outfit.handle("select")
        self.assertEqual(outfit.mode, "preview")
        self.assertEqual((outfit.note, s.landers, s.resource_units), ("Insufficient RU.", 1, 499))

    def test_highlighted_slot_click_buys_then_sells_the_displayed_equipment(self):
        s = self.state
        s.resource_units = 2500
        outfit = Outfit(s)
        outfit.handle(None, (3, 1))
        outfit.handle(None, (2, 14))
        outfit.handle(None, "Previous")
        self.assertEqual((outfit.mode, s.landers, s.resource_units), ("preview", 1, 2500))
        outfit.handle(None, (2, 14))
        self.assertEqual((outfit.installed(), s.resource_units), ("Ion bolt gun", 500))
        outfit.handle(None, (2, 14))
        self.assertEqual((outfit.mode, outfit.installed(), s.resource_units), ("slots", "", 2500))
        s.resource_units = 500
        outfit.handle(None, (3, 1))
        outfit.handle(None, (3, 1))
        self.assertEqual((s.landers, s.resource_units), (2, 0))
        outfit.handle(None, (3, 2))
        outfit.handle(None, (3, 2))
        self.assertEqual((outfit.mode, outfit.note, s.landers), ("preview", "Insufficient RU.", 2))

    def test_selected_equipment_click_matches_a1_for_all_parts(self):
        s = self.state
        s.resource_units = 2500
        parts = [((0, 0), "Thruster"), ((1, 1), "Turning jet"), ((3, 1), "Lander")]
        parts.extend(((2, 14), name) for name in starbase.PRICES)
        for slot, part in parts:
            with self.subTest(part=part):
                outfit = Outfit(s)
                outfit.handle(None, slot)
                if len(outfit.options()) > 1:
                    outfit.handle(None, "List")
                    outfit.handle(None, part)
                self.assertEqual((outfit.mode, outfit.installed(), s.resource_units), ("preview", "", 2500))
                outfit.handle(None, slot)
                self.assertEqual((outfit.installed(), s.resource_units), (part, 2500 - starbase.PRICES.get(part, 500)))
                outfit.handle(None, slot)
                self.assertEqual((outfit.mode, outfit.installed(), s.resource_units), ("slots", "", 2500))
                outfit.handle("select")
                for _ in range(outfit.options().index(part)):
                    outfit.handle("right")
                outfit.handle("select")
                self.assertEqual(outfit.installed(), part)
                outfit.handle("select")
                self.assertEqual((outfit.installed(), s.resource_units), ("", 2500))

    def test_different_slot_click_only_selects_and_sales_respect_capacity(self):
        s = self.state
        s.fuel = 1001
        s.cargo[0] = 1
        outfit = Outfit(s)
        for slot, part in (((2, 1), "Fuel tank"), ((2, 2), "Crew pod"), ((2, 8), "Storage bay")):
            with self.subTest(part=part):
                outfit.handle(None, slot)
                self.assertEqual((outfit.installed(), outfit.note), (part, ""))
                outfit.handle(None, slot)
                self.assertEqual((outfit.installed(), s.resource_units), (part, 0))
                self.assertEqual(outfit.note, "This module is still in use.")
        outfit.handle(None, (2, 15))
        self.assertEqual((outfit.installed(), s.resource_units), ("Ion bolt gun", 0))
        outfit.handle(None, "Back")
        outfit.handle(None, (2, 15))
        self.assertEqual((outfit.installed(), s.resource_units), ("Ion bolt gun", 0))
        outfit.handle(None, (2, 15))
        self.assertEqual((outfit.installed(), s.resource_units), ("", 2000))

    def test_second_bay_click_builds_and_repeated_clicks_never_scrap(self):
        s = self.state
        s.resource_units = 2200
        yard = Shipyard(s)
        yard.handle(None, (0, 1))
        yard.handle(None, (1, 3))
        self.assertEqual((yard.mode, yard.bays, s.resource_units), ("preview", [0], 2200))
        yard.handle(None, (1, 3))
        self.assertEqual((yard.mode, yard.bays, s.resource_units), ("crew", [0, 9], 1100))
        yard.handle("down")
        self.assertEqual(yard.mode, "scrap")
        yard.click((1, 3))
        self.assertEqual((yard.mode, yard.bays, s.resource_units), ("slots", [0, 9], 1100))
        self.assertEqual(s.escorts[-1]["crew"], 1)

    def test_repeating_dismiss_at_either_position_cannot_scrap(self):
        s = self.state
        s.escorts[0]["crew"] = 1
        yard = Shipyard(s)
        view = frame.CampaignFrame(Mock(), pygame.Surface((800, 500)))
        view.mouse = (0, 0)
        view.text = Mock()
        for action in ("Sell", "Sell bar"):
            if yard.mode == "menu":
                yard.click((0, 0))
            yard.click((0, 0))
            view.buttons.clear()
            yard.controls(view)
            positions = list(view.buttons.values())
            self.assertTrue(all(rect.bottom <= frame.PANEL.bottom - 88 for rect in positions))
            point = view.buttons[action].center
            yard.handle(None, yard.hit(point, view))
            self.assertEqual(yard.mode, "scrap")
            view.buttons.clear()
            yard.controls(view)
            self.assertEqual(view.buttons["Scrap"].collidelist(positions), -1)
            yard.handle(None, yard.hit(point, view))
            self.assertEqual((yard.mode, yard.bays, s.resource_units), ("scrap", [0], 0))
            yard.handle(None, "Back")
            self.assertEqual((yard.mode, s.escorts[0]["crew"]), ("slots", 1))
        yard.handle(None, (0, 0))
        yard.handle("down")
        yard.handle(None, yard.hit(view.buttons["Scrap"].center, view))
        self.assertEqual((yard.bays, s.resource_units), ([], 1100))

    def run_outfit_events(self, outfit, batches, buttons=None):
        game = Mock(keys={pygame.K_LEFT: (1, "left")})
        game.view.local.side_effect = lambda point: point
        game.view.buttons = buttons or {}
        game.view.controls.ticks.return_value = 0
        game.view.controls.events.side_effect = batches
        modes = []
        with (patch.object(outfit, "draw", side_effect=lambda *_: modes.append(outfit.mode)),
              patch("src.campaign.workshop.draw_training_cue"), patch.object(pygame.display, "flip"),
              patch.object(pygame.time, "Clock")):
            Workshop.run(outfit, game, None)
        return modes

    def test_quick_lander_clicks_and_right_click_back_through_workshop(self):
        self.state.resource_units = 500
        outfit = Outfit(self.state)
        outfit.targets = [((3, 1), pygame.Rect(10, 10, 30, 30))]
        left = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(20, 20), button=1)
        right = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(20, 20), button=3)
        # No refund before the new installation has been shown.
        modes = self.run_outfit_events(outfit, [[left, left, left], [right], [right]])
        self.assertEqual(modes, ["menu", "slots", "menu"])
        self.assertEqual((self.state.landers, self.state.resource_units), (2, 0))
        self.run_outfit_events(outfit, [[left, left], [right], [right]])
        self.assertEqual((self.state.landers, self.state.resource_units), (1, 500))

    def test_click_on_old_sell_button_cannot_sell_a_new_slot(self):
        s = self.state
        s.equipment.modules[14] = "Dynamo"
        rect = pygame.Rect(10, 10, 30, 30)
        sell = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=rect.center, button=1)
        back = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=rect.center, button=3)
        for move in (pygame.event.Event(pygame.KEYDOWN, key=pygame.K_LEFT),
                     pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(60, 60), button=1)):
            with self.subTest(move=move):
                outfit = Outfit(s)
                outfit.handle(None, (2, 15))
                outfit.targets = [((2, 14), pygame.Rect(50, 50, 30, 30))]
                self.run_outfit_events(outfit, [[move, sell], [back], [back]], {"Sell": rect})
                self.assertEqual(outfit.slot, (2, 14))
                self.assertEqual(s.equipment.modules[14:], ["Dynamo", "Ion bolt gun"])
                self.assertEqual(s.resource_units, 0)

    def test_trade_buttons_share_focus_with_a1_and_enable_unit_wheel_trades(self):
        s = self.state
        s.resource_units = 1000
        outfit = Outfit(s)
        outfit.click("Fuel")
        outfit.click("Buy bar")
        self.assertEqual((s.fuel, s.resource_units), (1000, 1000))
        outfit.handle("select")
        self.assertEqual((s.fuel, s.resource_units), (2000, 800))
        outfit.click("Sell")
        self.assertEqual((s.fuel, s.resource_units), (2000, 800))
        outfit.click("Sell")
        self.assertEqual((s.fuel, s.resource_units), (1900, 820))
        wheel = pygame.event.Event(pygame.MOUSEWHEEL, y=-1)
        right = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=(0, 0))
        self.run_outfit_events(outfit, [[wheel], [right], [wheel], [right]])
        self.assertEqual((outfit.focus, s.fuel, s.resource_units), (1, 1800, 840))

    def test_wheel_adjusts_fuel_on_entry_and_stops_while_unfocused(self):
        s = self.state
        s.resource_units = 1000
        outfit = Outfit(s)
        outfit.click("Fuel")
        outfit.scroll(3)
        self.assertEqual((outfit.button_focus, s.fuel, s.resource_units), (None, 700, 1060))
        outfit.handle("back")
        outfit.handle("select")
        outfit.scroll(-2)
        self.assertEqual((s.fuel, s.resource_units), (900, 1020))
        lost = pygame.event.Event(pygame.WINDOWFOCUSLOST)
        gained = pygame.event.Event(pygame.WINDOWFOCUSGAINED)
        wheel = pygame.event.Event(pygame.MOUSEWHEEL, y=-1)
        right = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=(0, 0))
        with patch.object(pygame.key, "get_focused", return_value=False):
            self.run_outfit_events(outfit, [[lost, wheel], [wheel], [gained, wheel], [right], [right]])
        self.assertEqual((s.fuel, s.resource_units), (800, 1040))

    def test_wheel_waits_for_new_editor_to_draw_then_works_without_a_direction_click(self):
        s = self.state
        s.resource_units = 2500
        button = pygame.Rect(10, 10, 30, 30)
        click = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=button.center, button=1)
        back = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=button.center, button=3)
        up = pygame.event.Event(pygame.MOUSEWHEEL, y=1)
        down = pygame.event.Event(pygame.MOUSEWHEEL, y=-1)
        self.run_outfit_events(Outfit(s), [[click, up, up], [up], [back, back]], {"Fuel": button})
        self.assertEqual((s.fuel, s.resource_units), (1100, 2480))
        yard = Shipyard(s)
        yard.click((0, 0))
        self.run_outfit_events(yard, [[click, down], [down], [back, back, back]], {"Select": button})
        self.assertEqual((s.escorts[0]["crew"], s.resource_units), (17, 2483))
        yard.click((0, 1))
        modes = self.run_outfit_events(yard, [[click, down], [up], [back, back, back]], {"Build": button})
        self.assertEqual(modes, ["preview", "crew", "crew"])
        self.assertEqual((s.escorts[1]["crew"], s.resource_units), (2, 1380))

    def test_wheel_works_on_flagship_after_keyboard_selection(self):
        yard = Shipyard(self.state)
        yard.handle("select")
        yard.handle("select")
        yard.scroll(2)
        self.assertEqual((yard.mode, self.state.crew, self.state.resource_units), ("crew", 48, 6))
        yard.scroll(-3)
        self.assertEqual((self.state.crew, self.state.resource_units), (50, 0))

    def test_wheel_can_reach_pending_scrap_but_never_sell_the_hull(self):
        s = self.state
        s.escorts[0]["crew"] = 3
        yard = Shipyard(s)
        yard.click((0, 0))
        yard.click((0, 0))
        yard.scroll(1)
        self.assertEqual((s.escorts[0]["crew"], s.resource_units), (2, 3))
        yard.scroll(10)
        yard.scroll(20)
        # The final dismissal and refund are pending while the bay reads SCRAP.
        self.assertEqual((yard.mode, s.escorts[0]["crew"], s.resource_units), ("scrap", 1, 6))
        yard.scroll(-1)
        self.assertEqual((yard.mode, s.escorts[0]["crew"], s.resource_units), ("crew", 1, 6))
        yard.scroll(2)
        yard.handle("back")
        self.assertEqual((yard.mode, s.escorts[0]["crew"], s.resource_units), ("slots", 1, 6))
        yard.handle("select")
        yard.click("Sell")
        yard.scroll(1)
        yard.handle("select")
        self.assertEqual((s.escorts, s.resource_units), ([], 1106))

    def test_wheel_cycles_every_slot_and_preview_without_trading(self):
        s = self.state
        s.resource_units = 5000
        for editor, count in ((Shipyard(s), 13), (Outfit(s), 45)):
            editor.handle(None, editor.editor)
            seen = set()
            for _ in range(count):
                editor.scroll(1)
                seen.add(editor.slot)
            self.assertEqual(len(seen), count)
            self.assertEqual(editor.mode, "slots")
        editor.click((2, 14))
        editor.scroll(1)
        self.assertEqual(editor.focus, 1)
        editor.handle("list")
        editor.scroll(-1)
        self.assertEqual((editor.mode, editor.focus, s.resource_units), ("list", 0, 5000))

    def test_wheel_then_stationary_click_previews_list_item_and_buys_displayed_choice(self):
        self.state.resource_units = 5000
        outfit = Outfit(self.state)
        outfit.click((2, 0))
        outfit.handle("list")
        screen = pygame.Surface((800, 500))
        view = frame.CampaignFrame(Mock(scale=2), screen)
        view.present = view.flagship_status = view.picture = Mock()
        view.text = Mock()
        game = SimpleNamespace(view=view, screen=screen, keys={}, sounds=None)
        outfit.diagram = lambda *_: outfit.targets.append(((2, 0), pygame.Rect(40, 40, 40, 40)))
        visible = True

        def show(value):
            nonlocal visible
            visible = value

        def events():
            wheel = pygame.event.Event(pygame.MOUSEWHEEL, y=-1)
            # The old coordinates are on Exit, outside the game panel.
            point = view.controls.buttons.rects[pygame.K_F10].center

            def click():
                return pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=point, button=1)

            yield [wheel, click()]
            self.assertFalse(visible)
            self.assertEqual((outfit.mode, outfit.focus), ("list", 1))
            yield [click()]
            self.assertEqual((outfit.mode, outfit.focus, self.state.resource_units), ("preview", 1, 5000))
            yield [wheel]
            self.assertFalse(visible)
            yield [click()]
            self.assertEqual((outfit.mode, outfit.installed(), self.state.resource_units), ("slots", "Fuel tank", 4500))
            self.assertIsNone(view.controls.buttons.pressed)
            yield [pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=point, button=3)] * 2

        with (patch.object(pygame.display, "get_surface", return_value=screen),
              patch.object(pygame.mouse, "get_focused", return_value=True),
              patch.object(pygame.key, "get_focused", return_value=True),
              patch.object(pygame.mouse, "get_pressed", return_value=(0, 0, 0)),
              patch.object(pygame.mouse, "get_visible", side_effect=lambda: visible),
              patch.object(pygame.mouse, "set_visible", side_effect=show),
              patch.object(pygame.mouse, "get_pos", return_value=(0, 0)),
              patch.object(pygame.mouse, "set_pos"),
              patch.object(pygame.event, "get", side_effect=events()),
              patch.object(pygame.display, "flip"), patch.object(pygame.time, "Clock"),
              patch("src.campaign.workshop.label"), patch("src.campaign.workshop.draw_training_cue")):
            outfit.run(game, None)

    def test_focusing_a_list_row_then_confirming_never_purchases_it(self):
        s = self.state
        s.resource_units = 10000
        outfit = Outfit(s)
        outfit.click("Modules")
        self.assertEqual((outfit.mode, outfit.focus), ("menu", 1))
        outfit.handle("select")
        outfit.click((2, 14))
        outfit.click("List")
        self.assertEqual(outfit.mode, "preview")
        outfit.click("List")
        self.assertEqual(outfit.mode, "list")
        part = outfit.options()[1]
        outfit.click(part)
        self.assertEqual((outfit.mode, outfit.focus), ("list", 1))
        outfit.handle("select")
        self.assertEqual((outfit.mode, outfit.focus), ("preview", 1))
        self.assertEqual(s.resource_units, 10000)
        outfit.click(part)
        self.assertEqual(outfit.installed(), part)

    def test_rapid_fuel_purchases_and_back_in_one_frame(self):
        s = self.state
        s.resource_units = 60
        outfit = Outfit(s)
        outfit.handle(None, "Fuel")
        rect = pygame.Rect(10, 10, 30, 30)
        buy = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=rect.center, button=1)
        back = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=rect.center, button=3)
        modes = self.run_outfit_events(outfit, [[buy, buy, buy, back, buy], [back]], {"Buy": rect})
        self.assertEqual(modes, ["fuel", "menu"])
        self.assertEqual((s.fuel, s.resource_units), (1200, 20))

    def test_ion_bolt_gun_fits_inside_both_panels_with_black_clearance(self):
        view = frame.CampaignFrame(Mock(), pygame.Surface((800, 500)))
        view.mouse = (0, 0)
        view.text = Mock()
        top = frame.MENU_TOP + 44
        for index in (14, 15):
            outfit = Outfit(self.state)
            outfit.handle(None, (2, index))
            if index == 14:
                outfit.handle("left")  # Select the gun on an empty mount.
            view.canvas.fill("red")
            outfit.controls(view)
            bottom = view.buttons["Ion bolt gun" if index == 14 else "Sell"].top
            area = pygame.Rect(frame.PANEL.x, top, frame.PANEL.w, bottom - top)
            picture = view.canvas.subsurface(area)
            mask = pygame.mask.from_threshold(picture, "black", (6, 6, 6, 255))
            mask.invert()
            boxes = mask.get_bounding_rects()
            ink = boxes[0].unionall(boxes)
            self.assertTrue(picture.get_rect().inflate(-6, -6).contains(ink))
            self.assertGreater(ink.height, picture.height * .9)
            self.assertLessEqual(abs(ink.centerx - picture.width // 2), 2)

    def test_module_preview_cycles_list_and_affordability(self):
        s = self.state
        s.resource_units = 500
        outfit = Outfit(s)
        outfit.handle(None, (2, 14))
        outfit.handle("left")
        self.assertEqual(outfit.options()[outfit.focus], "Ion bolt gun")
        outfit.handle("select")
        self.assertEqual((outfit.mode, outfit.focus, s.resource_units), ("preview", 4, 500))
        outfit.handle(None, "Next")
        self.assertEqual((outfit.focus, outfit.note), (0, ""))
        outfit.handle(None, "List")
        outfit.handle("right")
        outfit.handle("back")
        self.assertEqual((outfit.mode, outfit.focus), ("preview", 0))
        outfit.handle(None, "List")
        outfit.handle(None, "Fuel tank")
        self.assertEqual((outfit.mode, outfit.focus, s.resource_units), ("preview", 2, 500))
        outfit.handle(None, "Fuel tank")
        self.assertEqual((outfit.mode, outfit.installed(), s.resource_units), ("slots", "Fuel tank", 0))

    def test_equipment_art_and_price_stay_in_place_when_installed(self):
        # The longest refund constrains even the first purchase preview.
        def measure(text, size):
            width = size * len(text) // 2
            return Mock(size=Mock(return_value=(width, size)))

        frame.font_for.side_effect = measure
        expected_size = frame.value_size([("Sell Ion Bolt Gun", "+2,000RU")])
        outfit = Outfit(self.state)
        view = Mock()
        view.art.content.scale = 4
        outfit.handle(None, (2, 14))
        shapes = set()
        for i, part in enumerate(outfit.options()):
            outfit.focus = i
            pictures = []
            for selling in (False, True):
                view.reset_mock()
                self.state.equipment.modules[14] = part if selling else ""
                outfit.mode = "slots" if selling else "preview"
                size = outfit.controls(view)
                pictures.append((view.picture.call_args, view.file_picture.call_args))
                action = view.button.call_args
                self.assertNotIn("\n", action.args[1])
                self.assertNotIn("rect", action.kwargs)
                self.assertEqual(action.kwargs["value"].startswith("+"), selling)
                self.assertNotIn("width_scale", action.kwargs)
                self.assertEqual(size, expected_size)
                self.assertTrue(all(c.kwargs["size"] == size for c in view.button.call_args_list))
                shapes.add((action.args[2], size))
            self.assertEqual(pictures[0], pictures[1])
        self.assertEqual(shapes, {(frame.PANEL.bottom - 88, size)})
        view.reset_mock()
        outfit.mode = "list"
        self.assertEqual(outfit.controls(view), size)
        self.assertTrue(all(c.kwargs["size"] == size for c in view.button.call_args_list))
        outfit.focus = 0
        for group, index in ((0, self.state.equipment.drives[0]), (1, self.state.equipment.jets[0]), (3, 0)):
            outfit.slot = group, index
            for mode in ("preview", "slots"):
                outfit.mode = mode
                outfit.controls(view)
                self.assertEqual(view.picture.call_args.args[2].top, frame.MENU_TOP)
                self.assertEqual(view.button.call_args.args[2], frame.PANEL.bottom - 88)

    def test_module_list_pages_and_keyboard_choice_only_preview(self):
        outfit = Outfit(self.state)
        outfit.handle(None, (2, 14))
        outfit.handle("list")
        extra = {f"Upgrade {i}": 1000 for i in range(6)}
        with patch.dict(starbase.PRICES, extra):
            outfit.handle(None, "Next")
            self.assertEqual(outfit.focus, 5)
            outfit.handle(None, "Next")
            view = Mock()
            outfit.controls(view)
            self.assertEqual([call.args[0] for call in view.button.call_args_list],
                             ["Previous", "Next", "Preview", "Upgrade 1", "Upgrade 2", "Upgrade 3",
                              "Upgrade 4", "Upgrade 5"])
            outfit.handle("right")
            outfit.handle("select")
            self.assertEqual((outfit.mode, outfit.focus, outfit.installed()), ("preview", 0, ""))

    def test_module_list_key_toggles_preview_without_purchase(self):
        outfit = Outfit(self.state)
        outfit.handle(None, (2, 14))
        view = self.check_action(outfit, "Crew pod", "Crew Pod 2,000RU")
        self.assertEqual(next(c.kwargs["shortcut"] for c in view.button.call_args_list if c.args[0] == "List"), "[L]")
        outfit.handle("list")
        outfit.handle("down")
        outfit.handle("list")
        self.assertEqual((outfit.mode, outfit.focus, outfit.installed()), ("preview", 1, ""))
        outfit.list_key = False
        view.reset_mock()
        outfit.controls(view)
        self.assertIsNone(next(c.kwargs["shortcut"] for c in view.button.call_args_list if c.args[0] == "List"))

    def test_workshop_back_and_trade_feedback(self):
        s = self.state
        yard = Shipyard(s)
        self.assertEqual((yard.mode, yard.menu), ("menu", ("Crew & Ships", "Back")))
        yard.handle("select")
        self.assertEqual((yard.mode, yard.index), ("slots", 0))
        yard.handle("select")
        view = Mock()
        yard.controls(view)
        view.picture.assert_not_called()
        view.stamp.assert_not_called()
        view.menu_title.assert_called_once_with("Shipyard")
        self.assertEqual(view.text.call_args.args[:2], ("Crew: 3 RU", (frame.PANEL.centerx, frame.PANEL.bottom - 66)))
        self.assertEqual([(c.args[1], c.kwargs["shortcut"]) for c in view.button.call_args_list],
                         [("Hire 1", "↑"), ("Dismiss 1", "↓"), ("Hire 10", "→"), ("Dismiss 10", "←")])
        yard.handle("down")
        self.assertEqual((yard.note, s.crew), ("", 49))
        yard.handle("back")
        self.assertEqual(yard.mode, "slots")
        yard.handle("back")
        self.assertEqual((yard.mode, yard.focus), ("menu", 0))
        self.assertEqual(yard.handle("back"), "exit")
        self.assertNotIn("Game", Outfit.menu)

    def test_lander_trades_follow_the_bay_that_changed(self):
        s = self.state
        s.resource_units = 500
        outfit = Outfit(s)
        outfit.handle(None, (3, 9))
        self.assertEqual((s.resource_units, s.landers), (500, 1))
        outfit.handle(None, "Lander")
        self.assertEqual((outfit.slot, outfit.installed(), s.landers), ((3, 1), "Lander", 2))
        outfit.handle(None, (3, 0))
        outfit.handle(None, "Sell")
        self.assertEqual((outfit.slot, outfit.installed(), s.landers), ((3, 1), "", 1))

    def test_outfit_keeps_hundredths_through_entry_and_trades(self):
        s = self.state
        for fuel in (849, 850, 851):
            s.fuel, s.resource_units = fuel, 200
            with patch.object(Outfit, "run"):
                starbase.outfit(SimpleNamespace(state=s), None)
            self.assertEqual(s.fuel, fuel)
            self.assertFalse(starbase.change_fuel(s, 10))
            self.assertEqual((s.fuel, s.resource_units), (fuel + 1000, 0))
            self.assertFalse(starbase.change_fuel(s, -10))
            self.assertEqual((s.fuel, s.resource_units), (fuel, 200))

    def test_outfit_back_has_no_picture_and_returns_to_starbase(self):
        outfit = Outfit(self.state)
        view = Mock()
        outfit.handle("up")
        self.assertEqual(outfit.menu[outfit.focus], "Back")
        outfit.menu_panel(view)
        view.picture.assert_not_called()
        view.file_picture.assert_not_called()
        self.assertEqual(outfit.handle("select"), "exit")
        self.assertEqual(Outfit(self.state).handle(None, "Back"), "exit")

    def test_modules_lower_outline_clears_the_buttons_in_both_packs(self):
        outfit = Outfit(self.state)
        outfit.handle("down")
        for scale, size, edge in ((4, (167, 205), (114, 191, 40, 2)), (2, (112, 138), (77, 128, 26, 2))):
            with self.subTest(scale=scale):
                view = frame.CampaignFrame(Mock(scale=scale), pygame.Surface((800, 500)))
                view.text = Mock()
                # Only the bottom two rows of the original green outline.
                source = pygame.Surface(size)
                source.fill("green", edge)
                view.art.image = Mock(return_value=source)
                outfit.menu_panel(view)
                bottom = frame.PANEL.bottom - 3 * 44
                x = frame.PANEL.right - 50
                self.assertTrue(any(view.canvas.get_at((x, y)).g > 128 for y in range(bottom - 12, bottom)))
                self.assertEqual(view.canvas.get_at((x, bottom - 1)), pygame.Color("black"))

    def test_atomic_fuel_keeps_the_same_red_centre_and_black_margins_in_both_menus(self):
        outfit = Outfit(self.state)
        view = frame.CampaignFrame(Mock(), pygame.Surface((800, 500)))
        view.mouse = (0, 0)
        view.text = Mock()
        pictures = []
        for draw in (outfit.menu_panel, outfit.controls):
            if draw == outfit.controls:
                outfit.handle(None, "Fuel")
            view.canvas.fill("white")
            draw(view)
            area = pygame.Rect(frame.PANEL.x, frame.MENU_TOP, frame.PANEL.w,
                               frame.PANEL.bottom - 3 * 44 - frame.MENU_TOP)
            pictures.append(pygame.image.tobytes(view.canvas.subsurface(area), "RGB"))
            centre = view.canvas.get_at(area.center)
            self.assertGreater(centre.r, max(centre.g, centre.b) + 100)
            # The nucleus must stay separate from the connected orbit lines.
            ink = pygame.mask.from_threshold(view.canvas.subsurface(area), "black", (40, 40, 40, 255))
            ink.invert()
            rings, nucleus = sorted(ink.get_bounding_rects(), key=lambda r: -r.width)
            self.assertTrue(nucleus.collidepoint(area.w // 2, area.h // 2))
            self.assertLess(nucleus.width, rings.width // 3)
            for x in (area.left, area.right - 1):
                self.assertEqual(view.canvas.get_at((x, area.centery)), pygame.Color("black"))
        self.assertEqual(pictures[0], pictures[1])
        cells = [view.buttons[key] for key in ("Buy", "Sell", "Buy bar", "Sell bar")]
        self.assertEqual(cells[0].top, area.bottom)
        self.assertEqual(cells[-1].bottom, frame.PANEL.bottom - 44)
        for i, cell in enumerate(cells):
            self.assertEqual(cell.collidelist(cells[:i]), -1)
            self.assertEqual(cell.width, frame.PANEL.w // 2)
            self.assertTrue(frame.PANEL.contains(cell))

    def test_editor_focus_starts_on_the_gauge_and_moves_to_back_only_when_selected(self):
        view = frame.CampaignFrame(Mock(), pygame.Surface((1344, 1008)))
        view.flagship_status = view.present = view.file_picture = Mock()
        view.text = Mock()
        view.controls.ticks = Mock(return_value=0)
        game = SimpleNamespace(view=view)
        bay = pygame.Rect(50, 420, 150, 168)
        bay_gauge = pygame.Rect(bay.left, bay.bottom - 38, bay.width, 38)
        for editor, slot, gauge in ((Outfit(self.state), None, FUEL_FACE),
                                    (Shipyard(self.state), (2, 0), CREW_GAUGE),
                                    (Shipyard(self.state), (0, 0), bay_gauge)):
            view.text.reset_mock()
            editor.diagram = Mock()
            if slot:
                editor.diagram.side_effect = lambda *_: editor.targets.append((slot, bay))
                editor.click(slot)
            editor.handle("select")
            with patch("src.campaign.workshop.label"), patch.object(pygame.mouse, "get_pos", return_value=(0, 0)):
                editor.draw(game, None)
                back = view.buttons["Back"]
                self.assertEqual(view.controls.pointer.anchor, gauge.center)
                self.assertEqual(view.canvas.get_at(gauge.midtop)[:3], view.highlight)
                self.assertNotEqual(view.canvas.get_at(back.midtop)[:3], view.highlight)
                if slot:
                    price = frame.PANEL.centerx, back.top - 22
                    self.assertIsNone(editor.hit(price, view))
                    self.assertIn(("Crew: 3 RU", price), [call.args[:2] for call in view.text.call_args_list])
                editor.click("Back")
                editor.draw(game, None)
                self.assertEqual(view.controls.pointer.anchor, back.center)
                self.assertEqual(view.canvas.get_at(back.midtop)[:3], view.highlight)
                self.assertNotEqual(view.canvas.get_at(gauge.midtop)[:3], view.highlight)
                editor.click("Back")
                self.assertEqual(editor.mode, "slots" if slot else "menu")

    def test_outfit_fuel_button_keeps_its_target_and_shows_live_fuel(self):
        self.state.fuel = 5932
        self.state.resource_units = 14
        view = frame.CampaignFrame(Mock(), pygame.Surface((1344, 1008)))
        view.begin = view.present = view.text = view.menu_title = view.file_picture = Mock()
        view.mouse = (0, 0)
        view.controls.ticks = Mock(return_value=0)
        game = SimpleNamespace(view=view)
        outfit = Outfit(self.state)
        outfit.diagram = Mock()
        with patch("src.campaign.workshop.label") as label:
            outfit.draw(game, None)
            target = view.buttons["Fuel gauge"].copy()
            self.assertEqual(label.call_args.args[1], "FUEL  59.32")
            self.assertNotEqual(view.canvas.get_at(target.center), pygame.Color("black"))
            self.assertNotEqual(view.canvas.get_at(target.midtop), view.canvas.get_at(target.center))
            view.mouse = target.center
            outfit.draw(game, None)
            self.assertEqual(view.canvas.get_at(target.midtop)[:3], frame.WHITE)
            outfit.handle(None, outfit.hit(view.mouse, view))
            outfit.handle("up")
            outfit.draw(game, None)
            self.assertEqual(view.buttons["Fuel gauge"], target)
            self.assertEqual(view.canvas.get_at(target.midtop)[:3], frame.GOLD)
            self.assertEqual(label.call_args.args[1], "FUEL  60.00")

    def test_fuel_limit_trades_round_once_to_nearest_ru(self):
        s = self.state
        outfit = Outfit(s)
        outfit.handle(None, "Fuel")
        view = Mock()
        view.art.content.scale = 4
        outfit.controls(view)
        view.menu_title.assert_called_once_with("Fuel: 20 RU")
        self.assertEqual([(c.args[1], c.kwargs["shortcut"]) for c in view.button.call_args_list],
                         [("Buy 1", "↑"), ("Sell 1", "↓"), ("Buy 10", "→"), ("Sell 10", "←")])
        for fuel, command, price in ((5932, "up", 14), (5985, "up", 3), (5632, "right", 74),
                                     (5998, "up", 0), (5997, "page up", 1)):
            with self.subTest(fuel=fuel):
                s.fuel, s.resource_units = fuel, price
                outfit.handle(command)
                self.assertEqual((s.fuel, s.resource_units, outfit.note), (6000, 0, ""))
                s.fuel = 6000 - fuel
                outfit.handle("left")
                self.assertEqual((s.fuel, s.resource_units), (0, price))
        s.fuel, s.resource_units = 5932, 13
        outfit.handle(None, "Buy")
        self.assertEqual((s.fuel, s.resource_units, outfit.note), (5932, 13, "Insufficient RU."))

    def test_outfit_bar_limits_and_slot_trades(self):
        s = self.state
        s.resource_units = 71
        outfit = Outfit(s)
        outfit.handle(None, "Fuel")
        outfit.handle("page up")
        self.assertEqual((s.fuel, s.resource_units), (1300, 11))
        outfit.handle(None, "Sell bar")
        self.assertEqual((s.fuel, s.resource_units), (300, 211))
        outfit.handle("back")
        outfit.handle(None, "Fuel gauge")
        outfit.handle("right")
        self.assertEqual((s.fuel, s.resource_units), (1300, 11))
        outfit.handle("left")
        self.assertEqual((s.fuel, s.resource_units), (300, 211))
        outfit.handle(None, (2, 2))
        outfit.handle("select")
        self.assertEqual(s.equipment.modules[2], "Crew pod")
        self.assertEqual(outfit.note, "This module is still in use.")
        outfit.handle(None, (2, 15))
        self.check_action(outfit, "Sell", "Sell Ion Bolt Gun +2,000RU")
        outfit.handle("select")
        self.assertEqual((s.equipment.modules[15], s.resource_units), ("", 2211))
        outfit.handle(None, (2, 8))
        self.check_action(outfit, "Sell", "Sell Storage Bay +750RU")
        outfit.handle(None, (2, 9))
        self.assertEqual(outfit.mode, "preview")
        self.assertNotIn("Ion bolt gun", outfit.options())
        outfit.handle(None, (2, 14))
        outfit.handle(None, "Previous")
        outfit.handle(None, "Ion bolt gun")
        self.assertEqual((s.resource_units, self.reload().equipment.arcs), (211, (-4, 4)))

    def test_scaled_bay_and_equipment_hits(self):
        view = object.__new__(SolView)
        view.canvas = pygame.Surface((1344, 1008))
        view.text = Mock()
        view.buttons = {}
        for scale, size, hangar, ship in (
                (2, (800, 500), (500, 315), (499, 385)),
                (4, (1536, 960), (1076, 626), (1074, 820))):
            view.frame = view.canvas.get_rect().fit(pygame.Rect(0, 0, *size))
            def picture(key, i):
                if key == "graphics.blueprints" and i == 22:
                    return pygame.Surface((1062, 251) if scale == 4 else (499, 118))
                return pygame.Surface((5 * scale, 5 * scale))
            view.art = SimpleNamespace(content=SimpleNamespace(scale=scale), image=picture)
            for editor, dimensions, count in ((Outfit(self.state), ship, 45), (Shipyard(self.state), hangar, 13)):
                editor.diagram(view, pygame.Surface(dimensions))
                self.assertEqual(len({slot for slot, rect in editor.targets}), count)
                for slot, rect in editor.targets:
                    self.assertFalse(any(rect.colliderect(other) for key, other in editor.targets if key != slot))
                    point = (view.frame.x + round(rect.centerx * view.frame.w / 1344),
                             view.frame.y + round(rect.centery * view.frame.h / 1008))
                    self.assertEqual(editor.hit(view.local(point), view), slot)


class BattleTests(Isolated):
    def setUp(self):
        super().setUp()
        assets = HeadlessAssetManager()
        hull = assets.ship("Earthling")
        bolt = assets.ability("SpathiA1")
        assets.ship = Mock(return_value=hull)
        assets.ability = Mock(return_value=bolt)
        assets.launch = None
        self.enterContext(patch.object(combat, "FlagshipAssets", return_value=assets))
        self.game = SimpleNamespace(state=self.state, content=None, audio=NullAudioService())
        self.state.stage = "defend"

    def test_flagship_configuration_and_real_original_flight(self):
        self.state.settings["Flagship pilot"] = "Original"
        encounter = combat.Encounter(self.game)
        ship = encounter.flagship
        self.assertIsInstance(ship, Flagship)
        self.assertNotIn(ship.name, SHIP_DEFINITIONS)
        self.assertEqual((ship.max_hp, ship.current_hp, ship.max_energy), (51, 51, 42))
        self.assertEqual((ship.max_thrust, ship.turn_wait, ship.thrust_wait, ship.a1_cost), (16, 13, 5, 3))
        sim = BattleSimulation(None, ship, encounter.enemy, seed=4, audio_service=self.game.audio)
        pilot = encounter.manager(ship)
        pilot.bind_round(sim)
        self.assertEqual(encounter.enemy.current_hp, 7)
        bolts = ship.perform_action1()
        self.assertEqual((len(bolts), bolts[0].current_damage, ship.current_energy), (1, 2, 39))
        for _ in range(75):
            actions = pilot.actions_for_frame(sim)
            self.assertFalse(actions[2]["action2"])
            sim.step(actions)
        self.assertEqual([pilot.status_for_player(i).kind for i in (1, 2)], ["original", "original"])

    def test_manual_eluder_deployment(self):
        s = self.state
        s.escorts.append({"ship": "Spathi", "crew": 1, "captain": "Fwiffo", "bay": 1})
        s.settings["Escort pilot"] = "Original"
        encounter = combat.Encounter(self.game)
        with patch.object(combat, "pick_ship", return_value=encounter.escorts[1]) as deploy:
            ship = encounter.deploy()
        deploy.assert_called_once_with(self.game, encounter.flagship, encounter.escorts, set())
        self.assertEqual((ship.captain_name, ship.current_hp), ("Fwiffo", 1))
        encounter.enemy.current_hp = 0
        encounter.next_round()
        self.assertEqual(self.reload().escorts[1]["crew"], 1)

    def test_manual_picker_after_losses_and_flagship_victory(self):
        s = self.state
        encounter = combat.Encounter(self.game)
        encounter.escorts[0].current_hp = 0
        encounter.enemy.current_hp = 3
        with patch.object(combat, "pick_ship", return_value=encounter.flagship) as deploy:
            (ship, enemy), ai = encounter.next_round()
        deploy.assert_called_once()
        self.assertIs(ship, encounter.flagship)
        self.assertEqual(enemy.current_hp, 3)
        self.assertFalse(ai.is_ai_player(1))
        ship.current_hp, enemy.current_hp = 12, 0
        encounter.next_round()
        s = self.reload()
        self.assertEqual((s.stage, s.crew, s.escorts, s.resource_units), ("alliance", 11, [], 0))

    def test_flagship_loss_precedes_simultaneous_victory(self):
        encounter = combat.Encounter(self.game)
        encounter.flagship.current_hp = encounter.enemy.current_hp = 0
        encounter.next_round()
        self.assertEqual(self.state.stage, "lost")
        self.assertFalse(self.state.established)

    def test_automatic_deployment_and_no_escape_before_refit(self):
        s = self.state
        s.settings["Ship selection"] = "Automatic"
        encounter = combat.Encounter(self.game)
        self.assertIs(encounter.deploy(), encounter.escorts[0])
        sim = SimpleNamespace(player1=encounter.escorts[0], aftermath=None, entry=None)
        encounter.start_warp(sim)
        self.assertIsNone(encounter.warp_frame)
        sim.player1.current_hp = 4
        encounter.enemy.current_hp = 0
        encounter.next_round()
        s = self.reload()
        self.assertEqual((s.stage, s.escorts[0]["crew"], s.resource_units), ("alliance", 4, 0))

    def test_no_escort_first_deployment_and_failed_warp(self):
        self.state.escorts.clear()
        self.state.stage = "spathi"
        self.state.established = self.state.day
        encounter = combat.Encounter(self.game)
        with patch.object(combat, "pick_ship", return_value=encounter.flagship) as deploy:
            self.assertIs(encounter.deploy(), encounter.flagship)
        deploy.assert_called_once_with(self.game, encounter.flagship, [], set())
        sim = SimpleNamespace(player1=encounter.flagship, aftermath=None, entry=object())
        encounter.start_warp(sim)
        self.assertIsNone(encounter.warp_frame)
        sim.entry = None
        encounter.start_warp(sim)
        self.assertFalse(encounter.advance_warp(sim))
        sim.player1.current_hp = 0
        self.assertFalse(encounter.advance_warp(sim))
        self.assertFalse(encounter.escaped)
        self.assertIsNone(encounter.next_round())
        self.assertEqual((self.state.stage, self.state.fuel), ("lost", 1000))

    def test_escort_warp_preserves_losses_and_only_flagship_charges_fuel(self):
        s = self.state
        s.stage = "spathi"
        s.established = s.day
        s.settings["Ship selection"] = "Automatic"
        s.fuel = 140
        encounter = combat.Encounter(self.game)
        escort = encounter.deploy()
        sim = SimpleNamespace(player1=escort, aftermath=None, entry=None)
        escort.velocity = [14, 7]
        escort.set_control_state("thrust", True, 0)
        encounter.start_warp(sim)
        self.assertEqual(escort.velocity, [0, 0])
        self.assertFalse(escort.thrust_active)
        self.assertFalse(encounter.advance_warp(sim))
        encounter.start_warp(sim)
        self.assertEqual(encounter.warp_frame, 1)
        escort.current_hp -= 3
        for _ in range(130):
            withdrawn = encounter.advance_warp(sim)
        self.assertTrue(withdrawn)
        s.settings["Ship selection"] = "Manual"
        with patch.object(combat, "pick_ship", return_value=encounter.flagship) as deploy:
            (sim.player1, enemy), _ = encounter.next_round()
        deploy.assert_called_once_with(self.game, encounter.flagship, encounter.escorts, {escort})
        self.assertIs(enemy, encounter.enemy)
        self.assertIs(sim.player1, encounter.flagship)
        self.assertEqual(s.fuel, 140)
        encounter.start_warp(sim)
        for _ in range(131):
            encounter.advance_warp(sim)
        self.assertIsNone(encounter.next_round())
        self.assertEqual((s.stage, s.fuel, s.escorts[0]["crew"], s.resource_units), ("", 0, 15, 0))

    def test_battle_preserves_sparse_positions_through_loss_and_picker(self):
        self.state.escorts.append({"ship": "Spathi", "crew": 1, "bay": 11})
        encounter = combat.Encounter(self.game)
        encounter.escorts[0].current_hp = 0
        game = self.game
        game.screen = pygame.Surface((1344, 1008))
        game.view = view = Mock(canvas=game.screen)
        view.formation.return_value = pygame.Surface(combat.FORMATION.size)
        encounter.draw_formation(game.screen, combat.FORMATION)
        self.assertEqual(view.formation.call_args.args[1], ((11, "Spathi"),))
        game.sounds = None
        view.local.side_effect = lambda pos: pos
        pos = list(picker.slot_rects(game.screen.get_rect()))[12].center
        select = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos)
        view.controls.events.side_effect = [[select], [select]]
        with patch.object(picker, "draw_training_cue"), patch.object(pygame.display, "flip"):
            self.assertIs(encounter.deploy(), encounter.escorts[1])
        encounter.finish()
        self.assertEqual(Shipyard(self.reload()).bays, [11])

    def test_picker_uses_ship_positions_and_skips_unavailable_escorts(self):
        self.state.escorts = [dict(self.state.escorts[0], bay=i) for i in range(12)]
        encounter = combat.Encounter(self.game)
        encounter.escorts[2].current_hp = 0
        encounter.escaped.add(encounter.escorts[1])
        game = self.game
        game.view = view = Mock(canvas=pygame.Surface((1344, 1008)))
        game.screen = view.canvas
        game.sounds = None
        game.keys = {pygame.K_LEFT: (2, "left"), pygame.K_TAB: (1, "select")}
        view.local.side_effect = lambda pos: pos
        view.controls.events.return_value = [pygame.event.Event(pygame.KEYDOWN, key=k)
                                             for k in (pygame.K_LEFT, pygame.K_TAB)]
        with patch.object(picker, "draw_training_cue"), patch.object(pygame.display, "flip"):
            # The closest available slot to the left is on the lower row.
            self.assertIs(encounter.deploy(), encounter.escorts[8])
            self.assertNotIn(2, view.buttons)
            self.assertNotIn(3, view.buttons)
            view.controls.events.return_value = [pygame.event.Event(pygame.MOUSEWHEEL, y=-2),
                                                 pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB)]
            self.assertIs(encounter.deploy(), encounter.escorts[3])
            view.controls.events.return_value = [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1,
                                                                     pos=view.buttons[12].center)]
            self.assertIs(encounter.deploy(), encounter.escorts[11])
        self.assertEqual(view.text.call_count, 12)

    def test_either_set_of_bindings_controls_human_ship_without_steering_enemy(self):
        encounter = combat.Encounter(self.game)
        for ship in (encounter.flagship, encounter.escorts[0]):
            sim = BattleSimulation(None, ship, encounter.enemy, seed=4, audio_service=self.game.audio)
            held = set()
            controls = sim.settings
            left = controls["Player 1: Left"]
            other = controls["Player 2: Left"]
            fire = controls["Player 2: Action 1"]
            changes = campaign_key_changes(controls, held, [(other, True), (left, True), (other, False),
                                                            (fire, True), (fire, False)], {})
            self.assertEqual(changes, [(left, True), (controls["Player 1: Action 1"], True),
                                       (controls["Player 1: Action 1"], False)])
            for change in changes:
                sim.handle_key_change(*change)
            self.assertIn("turn_left", ship.newly_pressed_controls)
            self.assertIn("action1", ship.newly_pressed_controls)
            self.assertFalse(encounter.enemy.newly_pressed_controls)
            self.assertEqual(campaign_key_changes(controls, held, [(left, False)], {}), [(left, False)])
            self.assertEqual(campaign_key_changes(controls, held, [], {other: True}), [(left, True)])

    def test_encounter_chain_runs_without_intermediate_scenes(self):
        self.state.stage = "ilwrath"
        with patch("src.campaign.adventure.SolView"), patch("src.UI.menu_keys.load_bindings", return_value={}):
            game = Adventure(Mock(), None, None, None, self.state)
        answers = dialogue("surrender", "cook_their_butts", "name_1")
        def victory():
            self.assertEqual(self.state.stage, "defend")
            self.state.stage = "alliance"
        with (patch.object(commander, "contact") as contact, patch.object(combat.Encounter, "run", side_effect=victory),
              patch.object(starbase, "contact") as greeting, patch.object(starbase, "service", return_value=3)):
            contact.return_value.__enter__.return_value = answers
            greeting.return_value.__enter__.return_value = dialogue("goodbye_commander")
            game.advance_encounters()
        self.assertEqual(self.state.stage, "")
        greeting.assert_called_once_with(game, "starbase")
        self.assertEqual(self.state.resource_units, 2500)
        self.assertEqual([c.args[1] for c in contact.call_args_list], ["ilwrath", "commander"])
        game.view.draw.assert_not_called()

    def test_pluto_salvage_and_retreat_cost(self):
        s = self.state
        s.stage = "spathi"
        encounter = combat.Encounter(self.game)
        self.assertEqual(encounter.enemy.current_hp, 1)
        encounter.enemy.current_hp = 0
        encounter.next_round()
        encounter.finish()
        self.assertEqual(s.resource_units, 225)
        s.stage = "spathi"
        s.established = s.day
        encounter = combat.Encounter(self.game)
        sim = SimpleNamespace(player1=encounter.flagship, aftermath=None, entry=None)
        encounter.start_warp(sim)
        for _ in range(130):
            self.assertFalse(encounter.advance_warp(sim))
        self.assertTrue(encounter.advance_warp(sim))
        self.assertIsNone(encounter.next_round())
        self.assertEqual((s.fuel, s.stage, s.resource_units), (500, "", 225))
