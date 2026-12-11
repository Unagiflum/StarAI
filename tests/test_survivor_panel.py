import os
import unittest
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

pygame.init()
pygame.display.set_mode((1, 1))

import src.const as const
from src.audio import NullAudioService
from src.Objects.Ships.catalog import SHIP_DEFINITIONS
from src.Objects.Ships.registry import create_ship
from src.UI import survivor_panel, ui, ui_box
from src.UI.survivor_panel import draw_survivor_panel

RECT = pygame.Rect(20, 10, 420, 98)


def _ship(name, *, player=1):
    ship = create_ship(name, player, audio_service=NullAudioService())
    ship.initialize_in_battle([1000.0, 1000.0], 0)
    ship.captain_name = "Hzzrn"
    return ship


def _draw(ship, surface=None):
    surface = surface or pygame.Surface((480, 140))
    sprite = pygame.Surface((120, 140), pygame.SRCALPHA)
    sprite.fill((200, 200, 200))
    return surface, draw_survivor_panel(
        surface, RECT, ship, sprite, ui.uqm_font(24), const.P1_COLOR
    )


class SurvivorPanelLayoutTests(unittest.TestCase):
    def test_it_runs_from_pick_randoms_top_to_just_above_the_first_row(self):
        rect = survivor_panel.panel_rect(pygame.Rect(318, 84, 420, 54), 184)
        self.assertEqual((rect.left, rect.top, rect.width), (318, 84, 420))
        self.assertEqual(rect.bottom, 182)

    def test_room_is_kept_for_the_longest_bars_any_ship_has(self):
        longest = max(
            max(definition.max_hp, definition.max_energy)
            for definition in SHIP_DEFINITIONS.values()
        )
        self.assertEqual(longest, 42)
        self.assertEqual(
            survivor_panel.reserved_bar_length(), survivor_panel.bar_length(42)
        )

    def test_the_limpets_and_the_special_column_stand_still_whatever_the_ship(self):
        shofixti, kohrah = _ship("Shofixti"), _ship("KohrAh")
        for ship in (shofixti, kohrah):
            ship.limpets_attached = 3
        _surface, short = _draw(shofixti)
        _surface, long = _draw(kohrah)
        self.assertLess(short["crew"].width, long["crew"].width)
        self.assertEqual(short["limpets"], long["limpets"])
        self.assertEqual(short["special"], long["special"])
        # The longest bars end before the limpets begin.
        self.assertLess(long["crew"].right, long["limpets"].left)
        self.assertLess(long["battery"].right, long["limpets"].left)

    def test_everything_stays_inside_the_panel(self):
        chmmr = _ship("Chmmr")
        chmmr.spawn_satellites()
        chmmr.limpets_attached = 999
        _surface, parts = _draw(chmmr)
        inner = RECT.inflate(-2 * survivor_panel.PADDING, -2 * survivor_panel.PADDING)
        for name, rect in parts.items():
            self.assertTrue(inner.contains(rect), name)


class SurvivorPanelBarTests(unittest.TestCase):
    def test_a_bar_is_as_long_as_its_ships_most_and_lit_as_far_as_it_has(self):
        surface = pygame.Surface((300, 40))
        rect = survivor_panel.draw_bar(surface, 0, 0, 3, 8, (0, 255, 0))
        self.assertEqual(rect.width, survivor_panel.bar_length(8))
        inset = survivor_panel.BAR_BORDER + survivor_panel.DASH_GAP
        step = survivor_panel.DASH_LENGTH + survivor_panel.DASH_GAP
        bottom_row = rect.bottom - inset - 1
        top_row = rect.top + inset
        # Three dashes: the bottom row's first two, the top row's first.
        lit = lambda x, y: surface.get_at((x, y))[:3] == (0, 255, 0)
        self.assertTrue(lit(inset, bottom_row))
        self.assertTrue(lit(inset, top_row))
        self.assertTrue(lit(inset + step, bottom_row))
        self.assertFalse(lit(inset + step, top_row))
        self.assertFalse(lit(inset + 2 * step, bottom_row))

    def test_crew_and_battery_show_what_the_ship_has_left(self):
        ship = _ship("Earthling")
        ship.current_hp, ship.current_energy = 5, 7
        surface, parts = _draw(ship)
        for name, value, color in (
            ("crew", 5, const.HUD_HP_COLOR),
            ("battery", 7, const.HUD_ENERGY_COLOR),
        ):
            rect = parts[name]
            lit = sum(
                1
                for x in range(rect.left, rect.right)
                for y in range(rect.top, rect.bottom)
                if surface.get_at((x, y))[:3] == color
            )
            dash = survivor_panel.DASH_LENGTH * survivor_panel.DASH_THICKNESS
            self.assertEqual(lit, value * dash, name)


class SurvivorPanelStatusTests(unittest.TestCase):
    def test_the_chmmrs_satellites_left_are_stacked_under_their_health(self):
        chmmr = _ship("Chmmr")
        satellites = chmmr.spawn_satellites()
        self.assertEqual(len(satellites), 3)
        satellites[1].current_hp = 0
        satellites[2].current_hp = 1
        surface, parts = _draw(chmmr)
        stack = parts["satellites"]
        self.assertEqual(stack.height, survivor_panel.satellite_stack_height(2))
        self.assertTrue(parts["special"].contains(stack))
        self.assertNotIn("indicator", parts)
        # The damaged one's bar is lit only at its start.
        slot = (
            survivor_panel.SATELLITE_BAR_HEIGHT
            + survivor_panel.SATELLITE_BAR_GAP
            + survivor_panel.SATELLITE_SIZE
            + survivor_panel.SATELLITE_GAP
        )
        bar_y = stack.top + slot
        back = survivor_panel.HP_BAR_BACK_COLOR
        self.assertNotEqual(surface.get_at((stack.left, bar_y))[:3], back)
        self.assertEqual(surface.get_at((stack.right - 1, bar_y))[:3], back)

    def test_a_chmmr_without_satellites_shows_none(self):
        chmmr = _ship("Chmmr")
        for satellite in chmmr.spawn_satellites():
            satellite.current_hp = 0
        _surface, parts = _draw(chmmr)
        self.assertNotIn("satellites", parts)
        self.assertNotIn("indicator", parts)

    def test_the_shofixtis_arming_and_the_pkunks_rebirth_take_the_column(self):
        shofixti = _ship("Shofixti")
        shofixti.shofixti_arming_stage = shofixti.ARMED
        pkunk = _ship("Pkunk")
        for ship in (shofixti, pkunk):
            with mock.patch.object(
                survivor_panel.status_bar,
                "draw_special_indicator",
                wraps=survivor_panel.status_bar.draw_special_indicator,
            ) as indicator:
                _surface, parts = _draw(ship)
            indicator.assert_called_once()
            self.assertIs(indicator.call_args.args[1], ship)
            self.assertTrue(parts["special"].contains(parts["indicator"]), ship.name)

    def test_the_umgahs_charge_and_ships_without_lasting_state_show_nothing(self):
        for name in ("Umgah", "Earthling"):
            _surface, parts = _draw(_ship(name))
            self.assertNotIn("indicator", parts, name)
            self.assertNotIn("satellites", parts, name)

    def test_limpets_show_only_once_attached(self):
        ship = _ship("Earthling")
        _surface, parts = _draw(ship)
        self.assertNotIn("limpets", parts)
        ship.limpets_attached = 4
        with mock.patch.object(
            survivor_panel.status_bar,
            "draw_limpet_count",
            wraps=survivor_panel.status_bar.draw_limpet_count,
        ) as limpets:
            _surface, parts = _draw(ship)
        limpets.assert_called_once()
        self.assertIn("limpets", parts)

    def test_its_names_are_the_ships_and_its_captains(self):
        ship = _ship("Chmmr")
        font = mock.Mock(wraps=ui.uqm_font(24))
        draw_survivor_panel(
            pygame.Surface((480, 140)),
            RECT,
            ship,
            pygame.Surface((10, 10)),
            font,
            const.P1_COLOR,
        )
        texts = [call.args[0] for call in font.render.call_args_list]
        self.assertEqual(texts, ["Chmmr Avatar", "Hzzrn"])


class FleetHeaderTests(unittest.TestCase):
    def test_a_header_can_leave_out_the_player_for_a_panel_covering_its_end(self):
        fleet = ui_box.ShipSelectionFleet(0, 0, 688, 700, "Player 1 Fleet", (64, 64))
        fleet.current_ship_count, fleet.current_cost = 3, 59
        self.assertEqual(fleet.summary_label(), "Player 1: 3 Ships, Cost: 59")
        fleet.show_player_name = False
        self.assertEqual(fleet.summary_label(), "3 Ships, Cost: 59")


if __name__ == "__main__":
    unittest.main()
