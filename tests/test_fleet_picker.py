import os
import unittest
from types import SimpleNamespace
from unittest import mock


os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import src.const as Const

pygame.init()
pygame.display.set_mode((1, 1))

from src.Menus.pick_fleet import (
    FLEET_CONTROL_WEIGHTS,
    PICKER_BORDER_WIDTH,
    PICKER_BOX_COLOR,
    PICKER_CAPACITY,
    PICKER_CELL_COLOR,
    PICKER_CELL_GAP,
    PICKER_PILOT_DOT_COLORS,
    FLEET_COLUMNS,
    ShipPickerModal,
    cost_FONT_SIZE,
    fleet_control_rects,
    fleet_view,
    picker_band,
    player_at,
    player_control_rects,
    player_half,
)
from src.Menus import pick_fleet
from src.Objects.Ships.catalog import SHIP_DEFINITIONS
from src.Menus.pick_ship import (
    ShipSelectionAutomation,
    fleet_slot_indices_for_ships,
    fleet_slots_for_ships,
    selection_prompt,
    show_battle_countdown,
)
from src.menu_state import ShipSelectionState
from src.UI.ship_sprites import fit_ship_sprites, scale_ship_sprites
from src.UI.ship_sprites import populate_fleet_panel
from src.UI import ui
from src.UI.ui_box import (
    FLEET_BORDER_WIDTH,
    FLEET_BOX_COLOR,
    FLEET_CONTENT_INSET,
    FLEET_EDGE_LINE_WIDTH,
    FLEET_SLOT_COLOR,
    FLEET_SLOT_SPACING,
    FLEET_TITLE_HEIGHT,
    Fleet,
    SHIP_SELECTION_HOVER_FADE_MS,
    ShipSelectionFleet,
    ship_selection_hover_alpha,
)


class BattleCountdownTests(unittest.TestCase):
    def test_shows_each_number_for_configured_wall_clock_time(self):
        rendered_numbers = []

        class RecordingFont:
            def render(self, text, antialias, color):
                rendered_numbers.append(text)
                return pygame.Surface((40, 60), pygame.SRCALPHA)

        fake_clock = SimpleNamespace(
            tick=mock.Mock(return_value=0.25), reset=mock.Mock()
        )
        screen = pygame.Surface((320, 180))

        with (
            mock.patch(
                "src.Menus.pick_ship.PresentationClock", return_value=fake_clock
            ),
            mock.patch(
                "src.Menus.pick_ship.ui.uqm_font",
                return_value=RecordingFont(),
            ),
            mock.patch("src.Menus.pick_ship.pygame.mouse.set_pos") as set_pos,
            mock.patch("src.Menus.pick_ship.pygame.event.get", return_value=[]),
            mock.patch("src.Menus.pick_ship.pygame.display.flip") as flip,
        ):
            show_battle_countdown(screen, steps=3, step_time=0.5)

        self.assertEqual(rendered_numbers, ["3", "2", "1"])
        self.assertEqual(fake_clock.tick.call_count, 6)
        self.assertEqual(fake_clock.reset.call_count, 3)
        self.assertEqual(flip.call_count, 3)
        set_pos.assert_called_once_with((0, screen.get_height() - 1))
        self.assertEqual(screen.get_at((0, 0))[:3], ui.BLACK)

    def test_window_close_during_countdown_exits_immediately(self):
        fake_clock = SimpleNamespace(
            tick=mock.Mock(return_value=0.25), reset=mock.Mock()
        )
        screen = pygame.Surface((320, 180))
        quit_event = pygame.event.Event(pygame.QUIT)

        with (
            mock.patch(
                "src.Menus.pick_ship.PresentationClock", return_value=fake_clock
            ),
            mock.patch("src.Menus.pick_ship.pygame.mouse.set_pos"),
            mock.patch(
                "src.Menus.pick_ship.pygame.event.get", return_value=[quit_event]
            ),
            mock.patch("src.Menus.pick_ship.pygame.display.flip"),
            mock.patch("src.Menus.pick_ship.pygame.quit") as quit_pygame,
            self.assertRaises(SystemExit),
        ):
            show_battle_countdown(screen, steps=3, step_time=0.5)

        quit_pygame.assert_called_once_with()
        fake_clock.tick.assert_not_called()


class SelectionPromptTests(unittest.TestCase):
    def test_reincarnated_first_chooser_leaves_other_player_selecting_alone(self):
        shofixti_replacement = SimpleNamespace(
            name="Shofixti", currently_alive=True, current_hp=10
        )
        reborn_pkunk = SimpleNamespace(
            name="Pkunk", currently_alive=True, current_hp=1
        )
        state = ShipSelectionState(
            {1: [shofixti_replacement], 2: [reborn_pkunk]},
            {1: ["Shofixti"], 2: ["Pkunk"]},
            preselected={1: None, 2: reborn_pkunk},
            choose_second_player=1,
        )

        self.assertEqual(
            selection_prompt(state),
            ("Player 2 Survives - Player 1: Select Ship", "SELECT SHIP"),
        )


class ChoiceRng:
    def __init__(self, choices):
        self.choices = list(choices)

    def choice(self, values):
        choice = self.choices.pop(0)
        self.last_values = tuple(values)
        return choice


class ShipSelectionAutomationTests(unittest.TestCase):
    def state(self, player1, player2, **kwargs):
        return ShipSelectionState(
            {1: player1, 2: player2},
            {
                1: [ship.name for ship in player1],
                2: [ship.name for ship in player2],
            },
            **kwargs,
        )

    def ship(self, name, alive=True):
        return SimpleNamespace(
            name=name,
            currently_alive=alive,
            current_hp=10 if alive else 0,
        )

    def test_ai_random_fallback_selects_alive_ship_after_delay(self):
        dead = self.ship("Dead", alive=False)
        alive = self.ship("Alive")
        state = self.state([dead, alive], [self.ship("Opponent")])
        rng = ChoiceRng([1])
        automation = ShipSelectionAutomation(
            {1: True, 2: False},
            rng=rng,
            delay_seconds=0.5,
        )

        self.assertFalse(automation.update(state, 0.49))
        self.assertIsNone(state.selection(1))

        self.assertFalse(automation.update(state, 0.01))

        self.assertEqual(rng.last_values, (1,))
        self.assertEqual(state.selection(1).ship, alive)
        self.assertEqual(state.hidden_locked_players, frozenset({1}))

    def test_both_ai_auto_continue_waits_until_ready_then_delay(self):
        state = self.state([self.ship("P1")], [self.ship("P2")])
        automation = ShipSelectionAutomation(
            {1: True, 2: True},
            rng=ChoiceRng([0, 0]),
            delay_seconds=0.5,
        )

        self.assertFalse(automation.update(state, 0.5))
        self.assertTrue(state.confirmation_ready)
        self.assertFalse(automation.update(state, 0.49))
        self.assertTrue(automation.update(state, 0.01))

    def test_one_human_match_does_not_auto_continue(self):
        state = self.state([self.ship("P1")], [self.ship("P2")])
        state.select_hidden_index(1, 0)
        state.select_index(2, 0)
        automation = ShipSelectionAutomation(
            {1: True, 2: False},
            rng=ChoiceRng([]),
            delay_seconds=0.5,
        )

        self.assertFalse(automation.update(state, 2.0))

    def test_human_random_lock_allows_auto_continue_after_ai_selects(self):
        state = self.state([self.ship("Human")], [self.ship("AI")])
        self.assertTrue(state.select_hidden_index(1, 0))
        automation = ShipSelectionAutomation(
            {1: False, 2: True},
            rng=ChoiceRng([0]),
            delay_seconds=0.5,
        )

        self.assertFalse(automation.update(state, 0.5))
        self.assertTrue(state.confirmation_ready)
        self.assertFalse(automation.update(state, 0.49))
        self.assertTrue(automation.update(state, 0.01))

    def test_human_forced_first_lock_allows_ai_to_auto_continue(self):
        state = self.state(
            [self.ship("Human")],
            [self.ship("AI")],
            choose_second_player=2,
        )
        self.assertTrue(state.select_index(1, 0))
        self.assertFalse(state.selection_allowed(1))
        automation = ShipSelectionAutomation(
            {1: False, 2: True},
            rng=ChoiceRng([0]),
            delay_seconds=0.5,
        )

        self.assertFalse(automation.update(state, 0.5))
        self.assertTrue(state.confirmation_ready)
        self.assertFalse(automation.update(state, 0.49))
        self.assertTrue(automation.update(state, 0.01))

    def test_human_survivor_lock_allows_ai_to_auto_continue(self):
        survivor = self.ship("Human Survivor")
        state = self.state(
            [survivor],
            [self.ship("AI")],
            preselected={1: survivor},
        )
        automation = ShipSelectionAutomation(
            {1: False, 2: True},
            rng=ChoiceRng([0]),
            delay_seconds=0.5,
        )

        self.assertFalse(state.selection_allowed(1))
        self.assertFalse(automation.update(state, 0.5))
        self.assertTrue(state.confirmation_ready)
        self.assertFalse(automation.update(state, 0.49))
        self.assertTrue(automation.update(state, 0.01))

    def test_both_humans_random_locked_auto_continue(self):
        state = self.state([self.ship("P1")], [self.ship("P2")])
        state.select_hidden_index(1, 0)
        state.select_hidden_index(2, 0)
        automation = ShipSelectionAutomation(
            {1: False, 2: False},
            rng=ChoiceRng([]),
            delay_seconds=0.5,
        )

        self.assertTrue(state.confirmation_ready)
        self.assertFalse(automation.update(state, 0.49))
        self.assertTrue(automation.update(state, 0.01))

    def test_forced_order_starts_ai_timer_only_for_active_player(self):
        state = self.state(
            [self.ship("P1")],
            [self.ship("P2")],
            choose_second_player=1,
        )
        automation = ShipSelectionAutomation(
            {1: True, 2: True},
            rng=ChoiceRng([0, 0]),
            delay_seconds=0.5,
        )

        self.assertFalse(automation.update(state, 0.5))
        self.assertIsNone(state.selection(1))
        self.assertIsNotNone(state.selection(2))
        self.assertTrue(state.selection_allowed(1))

        self.assertFalse(automation.update(state, 0.49))
        self.assertIsNone(state.selection(1))
        self.assertFalse(automation.update(state, 0.01))
        self.assertIsNotNone(state.selection(1))


class FleetSlotTests(unittest.TestCase):
    def setUp(self):
        self.fleet = Fleet(0, 0, 640, 360, "Fleet", (0, 0))
        self.sprite = pygame.Surface((20, 10), pygame.SRCALPHA)

    def test_slot_hit_testing_includes_empty_slots(self):
        empty_slot = 17
        self.assertEqual(
            self.fleet.slot_index_at_pos(self.fleet.slot_rect(empty_slot).center),
            empty_slot,
        )

    def test_occupied_slot_hover_uses_full_square(self):
        self.fleet.set_ship_at_slot(0, self.sprite, "Shofixti", 5)
        hovered = self.fleet.occupied_slot_at_pos(self.fleet.slot_rect(0).topleft)

        self.assertEqual(hovered[0], 0)
        self.assertEqual(hovered[1][1:3], ("Shofixti", 5))
        self.assertIsNone(
            self.fleet.occupied_slot_at_pos(self.fleet.slot_rect(1).center)
        )

    def test_shared_ship_tooltip_format(self):
        self.assertEqual(
            ui.format_ship_tooltip("Shofixti", "Scout", 5),
            "Shofixti Scout: 5",
        )
        self.assertEqual(
            ui.format_ship_tooltip(
                "Shofixti", "Scout", 5, include_cost=False
            ),
            "Shofixti Scout",
        )

    def test_ship_tooltip_is_a_uqm_status_panel_below_the_cursor(self):
        screen = pygame.Surface((400, 300))
        screen_color = (20, 40, 60)
        screen.fill(screen_color)
        mouse_pos = (200, 100)
        anchor_rect = pygame.Rect(150, 75, 100, 100)

        tooltip_rect = ui.draw_ship_tooltip(
            screen, "Shofixti Scout: 5", mouse_pos, anchor_rect
        )

        self.assertLessEqual(abs(tooltip_rect.centerx - mouse_pos[0]), 1)
        self.assertEqual(
            tooltip_rect.top,
            mouse_pos[1] + Const.SHIP_TOOLTIP_VERTICAL_OFFSET,
        )
        self.assertEqual(
            screen.get_at((tooltip_rect.left - 1, tooltip_rect.top))[:3], screen_color
        )
        # A black edge all round, the bevelled panel inside it.
        for point in (
            (tooltip_rect.centerx, tooltip_rect.top),
            (tooltip_rect.left, tooltip_rect.centery),
            (tooltip_rect.right - 1, tooltip_rect.centery),
            (tooltip_rect.centerx, tooltip_rect.bottom - 1),
        ):
            self.assertEqual(screen.get_at(point)[:3], Const.SHIP_NAME_PANEL_OUTLINE)
        panel = tooltip_rect.inflate(
            -2 * Const.SHIP_NAME_PANEL_OUTLINE_WIDTH,
            -2 * Const.SHIP_NAME_PANEL_OUTLINE_WIDTH,
        )
        self.assertEqual(
            screen.get_at((panel.centerx, panel.top))[:3],
            Const.SHIP_NAME_PANEL_SHADE,
        )
        self.assertEqual(
            screen.get_at((panel.left, panel.centery))[:3],
            Const.SHIP_NAME_PANEL_SHADE,
        )
        self.assertEqual(
            screen.get_at((panel.right - 1, panel.centery))[:3],
            Const.SHIP_NAME_PANEL_LIGHT,
        )
        self.assertEqual(
            screen.get_at((panel.centerx, panel.bottom - 1))[:3],
            Const.SHIP_NAME_PANEL_LIGHT,
        )
        self.assertEqual(
            screen.get_at((panel.left + 4, panel.top + 4))[:3],
            Const.SHIP_NAME_PANEL_FILL,
        )
        # The name is drawn inside the panel, not just its black edge.
        bevel = Const.SHIP_NAME_PANEL_BEVEL
        lettering = panel.inflate(-2 * bevel, -2 * bevel)
        inside = [
            screen.get_at((x, y))[:3]
            for x in range(lettering.left, lettering.right)
            for y in range(lettering.top, lettering.bottom)
        ]
        self.assertIn(Const.SHIP_NAME_TEXT_COLOR, inside)

    def test_ship_tooltip_text_stands_out_from_its_panel(self):
        def luminance(colour):
            def linear(channel):
                c = channel / 255
                return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

            r, g, b = (linear(channel) for channel in colour[:3])
            return 0.2126 * r + 0.7152 * g + 0.0722 * b

        lighter, darker = sorted(
            (
                luminance(Const.SHIP_NAME_PANEL_FILL),
                luminance(Const.SHIP_NAME_TEXT_COLOR),
            ),
            reverse=True,
        )
        self.assertGreaterEqual((lighter + 0.05) / (darker + 0.05), 4.5)

    def test_visible_text_is_vertically_centered(self):
        font = pygame.font.SysFont(None, 40)
        text = font.render("Cancel", True, ui.WHITE)
        container = pygame.Rect(20, 30, 160, 50)

        text_rect = ui.centered_text_rect(text, container)
        visible_rect = text.get_bounding_rect().move(text_rect.topleft)

        self.assertEqual(visible_rect.centery, container.centery)

    def test_catalog_cost_font_is_three_times_original_size(self):
        self.assertEqual(Const.SHIP_CATALOG_COST_FONT_SIZE, 30)

    def test_slots_use_requested_background_and_gap(self):
        self.assertEqual(self.fleet.spacing, FLEET_SLOT_SPACING)
        self.assertEqual(FLEET_SLOT_SPACING, 3)

        screen = pygame.Surface((640, 360))
        font = pygame.font.SysFont(None, 20)
        self.fleet.draw(screen, font)

        self.assertEqual(screen.get_at(self.fleet.slot_rect(0).center)[:3], FLEET_SLOT_COLOR)
        self.assertEqual(FLEET_SLOT_COLOR, Const.SHIP_PANEL_BACKGROUND_COLOR)
        self.assertEqual(FLEET_BOX_COLOR, Const.SHIP_BOX_BACKGROUND_COLOR)

    def test_fleet_grid_is_seven_by_seven(self):
        self.assertEqual(self.fleet.icons_per_row, 7)
        self.assertEqual(self.fleet.max_fleet_size, 49)

    def test_grid_meets_edge_separator_without_outer_padding(self):
        icon_size = 50
        grid_size = 7 * icon_size + 6 * FLEET_SLOT_SPACING
        fleet = Fleet(
            0,
            0,
            grid_size + 2 * FLEET_CONTENT_INSET,
            FLEET_TITLE_HEIGHT + grid_size + FLEET_CONTENT_INSET,
            "Fleet",
            (0, 0),
        )
        first_slot = fleet.slot_rect(0)
        last_slot = fleet.slot_rect(fleet.max_fleet_size - 1)

        self.assertEqual(first_slot.left, FLEET_CONTENT_INSET)
        self.assertEqual(first_slot.top, FLEET_TITLE_HEIGHT)
        self.assertEqual(fleet.rect.right - fleet.slot_rect(6).right, FLEET_CONTENT_INSET)
        self.assertEqual(fleet.rect.bottom - last_slot.bottom, FLEET_CONTENT_INSET)
        self.assertEqual(first_slot.size, (icon_size, icon_size))
        self.assertEqual(first_slot.left - FLEET_BORDER_WIDTH, 3)
        self.assertEqual(
            fleet.slot_rect(1).left - first_slot.right,
            FLEET_SLOT_SPACING,
        )
        self.assertEqual(FLEET_EDGE_LINE_WIDTH, FLEET_SLOT_SPACING)

        screen = pygame.Surface(fleet.rect.size)
        fleet.draw(screen, pygame.font.SysFont(None, 20))
        for x in range(FLEET_BORDER_WIDTH, first_slot.left):
            self.assertEqual(
                screen.get_at((x, first_slot.centery))[:3],
                FLEET_BOX_COLOR,
            )
        for x in range(first_slot.right, fleet.slot_rect(1).left):
            self.assertEqual(
                screen.get_at((x, first_slot.centery))[:3],
                FLEET_BOX_COLOR,
            )

    def test_occupied_slot_is_replaced_and_empty_slot_appends(self):
        self.assertTrue(self.fleet.add_ship(self.sprite, "First", 1))
        self.assertTrue(self.fleet.set_ship_at_slot(0, self.sprite, "Replacement", 3))
        self.assertEqual(self.fleet.model.ship_names, ("Replacement",))
        self.assertEqual(self.fleet.model.total_cost, 3)

        self.assertTrue(self.fleet.set_ship_at_slot(10, self.sprite, "Second", 2))
        self.assertEqual(self.fleet.model.ship_names, ("Replacement", "Second"))

    def test_removing_ship_preserves_empty_slot(self):
        for name in ("First", "Second", "Third"):
            self.fleet.add_ship(self.sprite, name, 1)
        old_third_center = self.fleet.ships[2][3].center

        self.assertTrue(self.fleet.remove_ship_at_index(1))

        self.assertEqual(self.fleet.model.ship_names, ("First", "Third"))
        self.assertIsNone(self.fleet.ships[1])
        self.assertEqual(self.fleet.ships[2][3].center, old_third_center)

    def test_bulk_add_updates_the_ordered_sparse_view(self):
        self.fleet.set_ship_at_slot(0, self.sprite, "First", 1)
        self.fleet.set_ship_at_slot(47, self.sprite, "Last", 1)

        added = self.fleet.add_ships_after_last(
            self.sprite, "Bulk", 2, 4
        )

        self.assertEqual(added, 4)
        self.assertEqual(
            tuple(index for index, _ in self.fleet.occupied_slots()),
            (0, 1, 2, 3, 47, 48),
        )
        self.assertEqual(self.fleet.model.ship_slots[48], "Bulk")
        self.assertEqual(self.fleet.model.ship_slots[1:4], ("Bulk",) * 3)

    def test_population_preserves_persisted_empty_slots(self):
        sprites = {
            "First": self.sprite,
            "Second": self.sprite,
        }
        catalog = {
            "First": SimpleNamespace(cost=1),
            "Second": SimpleNamespace(cost=2),
        }

        populate_fleet_panel(
            self.fleet, ("First", None, "Second"), sprites, catalog
        )

        self.assertIsNotNone(self.fleet.ships[0])
        self.assertIsNone(self.fleet.ships[1])
        self.assertIsNotNone(self.fleet.ships[2])
        self.assertEqual(
            tuple(index for index, _ in self.fleet.occupied_slots()), (0, 2)
        )


class ShipPickerModalTests(unittest.TestCase):
    def test_fixed_grid_has_25_cells_and_maps_catalog_entries(self):
        catalog = {
            f"Ship {index}": SimpleNamespace(cost=index, ship_type="Scout")
            for index in range(PICKER_CAPACITY - 3)
        }
        sprites = {
            name: pygame.Surface((20, 10), pygame.SRCALPHA) for name in catalog
        }
        picker = ShipPickerModal(2, 7, catalog, sprites)

        self.assertEqual(len(picker.cell_rects), PICKER_CAPACITY)
        self.assertEqual(picker.ship_at_pos(picker.cell_rects[4].center)[0], "Ship 4")
        self.assertIsNone(picker.ship_at_pos(picker.cell_rects[-1].center))

    def test_cells_have_three_pixel_gaps_and_requested_background(self):
        catalog = {"Shofixti": SimpleNamespace(cost=5, ship_type="Scout")}
        sprites = {"Shofixti": pygame.Surface((20, 10), pygame.SRCALPHA)}
        picker = ShipPickerModal(1, 0, catalog, sprites)
        screen = pygame.Surface((1920, 1080))
        title_font = pygame.font.SysFont(None, 40)

        old_mouse_pos = pygame.mouse.get_pos
        pygame.mouse.get_pos = lambda: (-1, -1)
        try:
            picker.draw(screen, title_font)
        finally:
            pygame.mouse.get_pos = old_mouse_pos

        self.assertEqual(
            picker.cell_rects[1].left - picker.cell_rects[0].right,
            PICKER_CELL_GAP,
        )
        self.assertTrue(all(rect.width == rect.height for rect in picker.cell_rects))
        self.assertEqual(
            picker.cell_rects[0].left - picker.content_rect.left,
            PICKER_CELL_GAP,
        )
        self.assertEqual(
            picker.content_rect.right - picker.cell_rects[4].right,
            PICKER_CELL_GAP,
        )
        self.assertEqual(
            picker.content_rect.bottom - picker.cell_rects[-1].bottom,
            PICKER_CELL_GAP,
        )
        self.assertEqual(picker.content_rect.left - picker.rect.left, 5)
        self.assertEqual(PICKER_BORDER_WIDTH, 5)
        self.assertEqual(screen.get_at(picker.rect.topleft)[:3], picker.color)
        self.assertLess(picker.cancel_rect.bottom, picker.cell_rects[0].top)
        self.assertEqual(
            screen.get_at(picker.cell_rects[0].center)[:3], PICKER_CELL_COLOR
        )
        self.assertEqual(PICKER_CELL_COLOR, Const.SHIP_PANEL_BACKGROUND_COLOR)
        self.assertEqual(PICKER_BOX_COLOR, Const.SHIP_BOX_BACKGROUND_COLOR)
        self.assertEqual(
            screen.get_at(picker.title_rect.topleft)[:3], PICKER_BOX_COLOR
        )

    def test_tooltip_uses_constant_cursor_offset_and_can_overlap_ship(self):
        catalog = {"Shofixti": SimpleNamespace(cost=5, ship_type="Scout")}
        sprites = {"Shofixti": pygame.Surface((20, 10), pygame.SRCALPHA)}
        picker = ShipPickerModal(1, 0, catalog, sprites)
        cell_rect = picker.cell_rects[0]
        text = pygame.font.SysFont(None, 24).render(
            "Shofixti Scout: 5", True, (255, 255, 255)
        )

        tooltip_rect = picker._tooltip_rect(
            text, cell_rect.center, cell_rect, pygame.Rect(0, 0, 1920, 1080)
        )

        self.assertEqual(tooltip_rect.centerx, cell_rect.centerx)
        self.assertEqual(
            tooltip_rect.top,
            cell_rect.centery + Const.SHIP_TOOLTIP_VERTICAL_OFFSET,
        )
        self.assertLess(tooltip_rect.top, cell_rect.bottom)

    def test_catalog_draws_cost_in_cell_top_left(self):
        catalog = {"Shofixti": SimpleNamespace(cost=5, ship_type="Scout")}
        sprites = {"Shofixti": pygame.Surface((20, 10), pygame.SRCALPHA)}
        picker = ShipPickerModal(1, 0, catalog, sprites)
        screen = pygame.Surface((Const.SCREEN_WIDTH, Const.SCREEN_HEIGHT))

        old_mouse_pos = pygame.mouse.get_pos
        pygame.mouse.get_pos = lambda: (-1, -1)
        try:
            picker.draw(
                screen,
                pygame.font.SysFont(None, 40),
            )
        finally:
            pygame.mouse.get_pos = old_mouse_pos

        cell_rect = picker.cell_rects[0]
        cost_area = pygame.Rect(cell_rect.left, cell_rect.top, 15, 15)
        self.assertTrue(
            any(
                screen.get_at((x, y))[:3] == Const.SHIP_CATALOG_COST_COLOR
                for x in range(cost_area.left, cost_area.right)
                for y in range(cost_area.top, cost_area.bottom)
            )
        )

    def _dot_colors(self, sources):
        """The colours of the three dots' places below Earthling's cost,
        for a ship with pilots of ``sources``."""

        catalog = {"Earthling": SimpleNamespace(cost=11, ship_type="Cruiser")}
        sprites = {"Earthling": pygame.Surface((20, 10), pygame.SRCALPHA)}
        picker = ShipPickerModal(1, 0, catalog, sprites, pilot_sources={"Earthling": sources})
        screen = pygame.Surface((Const.SCREEN_WIDTH, Const.SCREEN_HEIGHT))

        old_mouse_pos = pygame.mouse.get_pos
        pygame.mouse.get_pos = lambda: (-1, -1)
        try:
            picker.draw(
                screen,
                pygame.font.SysFont(None, 40),
            )
        finally:
            pygame.mouse.get_pos = old_mouse_pos

        cell_rect = picker.cell_rects[0]
        cost_surface = picker.cost_font.render("11", True, Const.SHIP_CATALOG_COST_COLOR)
        dot_top = cell_rect.top + 2 + cost_surface.get_height() + 2
        colors = []
        for left in (cell_rect.left + 2, cell_rect.left + 8, cell_rect.left + 14, cell_rect.left + 20):
            dot = pygame.Rect(left, dot_top, 4, 4)
            found = {
                screen.get_at((x, y))[:3]
                for x in range(dot.left, dot.right)
                for y in range(dot.top, dot.bottom)
            }
            colors.append(next((color for color in PICKER_PILOT_DOT_COLORS.values() if color in found), None))
        return colors

    def test_catalog_draws_a_dot_per_pilot_below_the_cost_each_in_its_place(self):
        default, user, coded, original = (
            PICKER_PILOT_DOT_COLORS[source] for source in ("default", "user", "coded", "original")
        )

        self.assertEqual(
            self._dot_colors({"default", "user", "coded", "original"}), [default, user, coded, original]
        )
        self.assertEqual(self._dot_colors({"default", "user"}), [default, user, None, None])
        # A pilot missing leaves its place empty: the others stay put.
        self.assertEqual(self._dot_colors({"user", "coded"}), [None, user, coded, None])
        self.assertEqual(self._dot_colors({"default", "coded"}), [default, None, coded, None])
        self.assertEqual(self._dot_colors({"coded", "original"}), [None, None, coded, original])
        self.assertEqual(self._dot_colors(set()), [None, None, None, None])

    def test_every_ship_has_a_coded_pilot_in_the_picker(self):
        sources = pick_fleet.with_coded_pilots(
            {name: frozenset() for name in SHIP_DEFINITIONS}
        )
        self.assertEqual(set(sources), set(SHIP_DEFINITIONS))
        self.assertTrue(all(found == {"coded", "original"} for found in sources.values()))
        kept = pick_fleet.with_coded_pilots({"Earthling": frozenset({"default"})})
        self.assertEqual(kept, {"Earthling": {"default", "coded", "original"}})

    def test_a_legend_under_the_catalog_names_the_pilots_its_dots_show(self):
        catalog = {
            name: SimpleNamespace(cost=5, ship_type="Scout")
            for name in ("Earthling", "Shofixti")
        }
        sprites = {name: pygame.Surface((20, 10), pygame.SRCALPHA) for name in catalog}

        def legend(sources):
            picker = ShipPickerModal(1, 0, catalog, sprites, pilot_sources=sources)
            rendered = []
            picker.legend_font = mock.Mock()
            picker.legend_font.render.side_effect = (
                lambda text, *args: rendered.append(text) or pygame.Surface((30, 10))
            )
            screen = pygame.Surface((Const.SCREEN_WIDTH, Const.SCREEN_HEIGHT))
            with mock.patch("pygame.mouse.get_pos", return_value=(-1, -1)):
                picker.draw(screen, pygame.font.SysFont(None, 40))
            return picker, rendered, screen

        picker, rendered, screen = legend(
            {"Earthling": {"default", "coded"}, "Shofixti": {"default", "user", "coded", "original"}}
        )
        self.assertEqual(rendered, ["Has AI Pilot:", "Default", "User", "Coded", "Original"])
        self.assertLess(picker.cell_rects[-1].bottom, picker.legend_rect.top)
        self.assertLessEqual(picker.legend_rect.bottom, picker.content_rect.bottom)
        row = {
            screen.get_at((x, picker.legend_rect.centery))[:3]
            for x in range(picker.legend_rect.left, picker.legend_rect.right)
        }
        self.assertTrue(set(PICKER_PILOT_DOT_COLORS.values()) <= row)

        # Only the pilots some ship has; none, and no row.
        _, rendered, _ = legend({"Earthling": {"default"}})
        self.assertEqual(rendered, ["Has AI Pilot:", "Default"])
        picker, rendered, _ = legend({})
        self.assertEqual(rendered, [])
        self.assertEqual(
            picker.content_rect.bottom - picker.cell_rects[-1].bottom, PICKER_CELL_GAP
        )

    def test_each_players_picker_covers_their_controls_and_fleet(self):
        catalog = {
            name: SimpleNamespace(cost=5, ship_type="Scout")
            for name in ("Earthling", "Shofixti")
        }
        sprites = {name: pygame.Surface((20, 10), pygame.SRCALPHA) for name in catalog}
        title_font = ui.uqm_font(pick_fleet.TITLE_FONT_SIZE)
        title = title_font.render("Players: Pick your Fleets", True, ui.WHITE)
        title_ink = title.get_bounding_rect().move(
            title.get_rect(center=(Const.SCREEN_WIDTH // 2, int(0.05 * Const.SCREEN_HEIGHT))).topleft
        )
        for sources in ({}, {"Earthling": {"default", "user"}}):
            pickers = {
                player: ShipPickerModal(player, None, catalog, sprites, pilot_sources=sources)
                for player in (1, 2)
            }
            for player, picker in pickers.items():
                view = fleet_view(player)
                # The cells keep the size they had when one picker sat in
                # the middle of the screen.
                self.assertEqual(picker.cell_rects[0].size, (142, 142))
                # Over the whole of the player's controls and fleet, a
                # little past them, as far each way sideways.
                self.assertTrue(picker.rect.contains(view), (player, sources))
                self.assertEqual(view.left - picker.rect.left, picker.rect.right - view.right)
                self.assertLessEqual(view.left - picker.rect.left, 30)
                self.assertLessEqual(view.top - picker.rect.top, 30)
                self.assertLessEqual(picker.rect.bottom - view.bottom, 30)
                # Clear of the screen's title, and of Confirm and Cancel.
                self.assertTrue(picker_band().contains(picker.rect))
                self.assertGreater(picker.rect.top, title_ink.bottom)
                self.assertLess(picker.rect.bottom, ui.ok_button_top)
            self.assertFalse(pickers[1].rect.colliderect(pickers[2].rect))

    def test_the_halves_split_the_screen_between_the_players(self):
        middle = Const.SCREEN_WIDTH // 2
        self.assertEqual(player_at((middle - 1, 0)), 1)
        self.assertEqual(player_at((middle, 0)), 2)
        self.assertEqual(player_half(1).union(player_half(2)), pygame.Rect(0, 0, Const.SCREEN_WIDTH, Const.SCREEN_HEIGHT))
        self.assertFalse(player_half(1).colliderect(player_half(2)))

    def test_a_pickers_ship_names_stay_on_its_half(self):
        long_name = "A Ship With A Very Long Name"
        catalog = {
            **{f"Ship {index}": SimpleNamespace(cost=5, ship_type="Scout") for index in range(4)},
            long_name: SimpleNamespace(cost=5, ship_type="Dreadnought"),
        }
        sprites = {name: pygame.Surface((20, 10), pygame.SRCALPHA) for name in catalog}
        screen = pygame.Surface((Const.SCREEN_WIDTH, Const.SCREEN_HEIGHT))
        real = pick_fleet.menu_keys.draw_focused_ship_tooltip
        for player in (1, 2):
            picker = ShipPickerModal(player, None, catalog, sprites)
            # The catalog's right-hand column, the edge nearer the middle
            # for player 1; its left-hand one for player 2.
            picker.focus = 4 if player == 1 else 0
            if player == 2:
                picker.ships[0], picker.ships[4] = picker.ships[4], picker.ships[0]
            drawn = []
            with mock.patch.object(
                pick_fleet.menu_keys,
                "draw_focused_ship_tooltip",
                side_effect=lambda *args, **kwargs: drawn.append(real(*args, **kwargs)),
            ):
                picker.draw(screen, pygame.font.SysFont(None, 40), keyboard=True)
            self.assertEqual(len(drawn), 1)
            self.assertTrue(player_half(player).contains(drawn[0]), (player, drawn[0]))
            unbounded = ui.tooltip_rect(
                pygame.Surface((drawn[0].width, drawn[0].height)),
                picker.cell_rects[picker.focus].center,
                picker.cell_rects[picker.focus],
                screen.get_rect(),
                padding=(0, 0),
            )
            self.assertFalse(player_half(player).contains(unbounded), player)

    def test_catalog_larger_than_grid_is_rejected(self):
        catalog = {
            f"Ship {index}": SimpleNamespace(cost=index, ship_type="Scout")
            for index in range(PICKER_CAPACITY + 1)
        }
        sprites = {
            name: pygame.Surface((20, 10), pygame.SRCALPHA) for name in catalog
        }
        with self.assertRaisesRegex(ValueError, "supports 25 ships"):
            ShipPickerModal(1, 0, catalog, sprites)


class FleetControlLayoutTests(unittest.TestCase):
    def test_six_controls_fit_exactly_above_the_fleet(self):
        left = 50
        width = ui.SELECTION_WIDTH
        gap = ui.button_spaceH

        rects = fleet_control_rects(left, 100, width, 36, gap)

        self.assertEqual(tuple(rects), tuple(FLEET_CONTROL_WEIGHTS))
        self.assertEqual(rects["ai"].left, left)
        self.assertEqual(rects["clear"].right, left + width)
        for previous, current in zip(rects.values(), tuple(rects.values())[1:]):
            self.assertEqual(current.left - previous.right, gap)

    def test_each_controls_label_fits_its_button_in_starcon(self):
        font = ui.uqm_font(cost_FONT_SIZE)
        rects = player_control_rects(0)
        for name, label in (
            ("one_of_each", "1 of Each"),
            ("2x", "2x"),
            ("4x", "4x"),
            ("fill", "Fill"),
            ("clear", "Clear"),
        ):
            with self.subTest(control=name):
                self.assertLessEqual(font.size(label)[0] + 8, rects[name].width)


class UniformScalingTests(unittest.TestCase):
    def test_all_sprites_use_one_scale_factor(self):
        originals = {
            "Small": pygame.Surface((10, 20), pygame.SRCALPHA),
            "Large": pygame.Surface((20, 40), pygame.SRCALPHA),
        }

        scaled = scale_ship_sprites(originals, 80, {})

        self.assertEqual(scaled["Small"].get_size(), (20, 40))
        self.assertEqual(scaled["Large"].get_size(), (40, 80))

    def test_panel_fitting_never_upscales_source_art(self):
        originals = {
            "Small": pygame.Surface((10, 20), pygame.SRCALPHA),
            "Large": pygame.Surface((100, 200), pygame.SRCALPHA),
        }

        fitted = fit_ship_sprites(originals, 80)

        self.assertEqual(fitted["Small"].get_size(), (10, 20))
        self.assertEqual(fitted["Large"].get_size(), (40, 80))


class ShipSelectionFleetLayoutTests(unittest.TestCase):
    def test_defeated_icon_samples_edges_from_the_original_art(self):
        fleet = ShipSelectionFleet(0, 0, 640, 360, "Fleet", (0, 0))
        source = pygame.Surface((4, 4), pygame.SRCALPHA)
        source.fill("white", (0, 0, 1, 4))
        icon = pygame.transform.scale(source, (2, 2))
        fleet.set_ship_at_slot(0, icon, "First", 12)
        fleet.set_current_fleet(
            [SimpleNamespace(currently_alive=False, cost=12)],
            original_sprites={"First": source},
        )
        # A column covering half a display pixel gives a half-opacity outline.
        self.assertAlmostEqual(fleet.defeated[0].get_at((0, 1)).a, 128, delta=1)

    def test_ship_selection_fleet_is_black_without_slot_panels(self):
        fleet = ShipSelectionFleet(0, 0, 640, 360, "Fleet", (0, 0))
        first_slot = fleet.slot_rect(0)
        second_slot = fleet.slot_rect(1)
        screen = pygame.Surface(fleet.rect.size)

        fleet.draw(screen, pygame.font.SysFont(None, 20))

        self.assertEqual(screen.get_at(first_slot.center)[:3], ui.BLACK)
        self.assertEqual(screen.get_at(second_slot.center)[:3], ui.BLACK)
        self.assertEqual(screen.get_at(fleet.slot_rect(2).center)[:3], ui.BLACK)

    def test_ship_selection_fleet_summarizes_current_fleet(self):
        fleet = ShipSelectionFleet(0, 0, 640, 360, "Player 1 Fleet", (0, 0))
        sprite = pygame.Surface((10, 10))
        fleet.set_ship_at_slot(0, sprite, "First", 12)
        fleet.set_ship_at_slot(1, sprite, "Second", 8)
        fleet.set_current_fleet(
            (
                SimpleNamespace(currently_alive=True, cost=12),
                SimpleNamespace(currently_alive=False, cost=8),
            )
        )

        self.assertEqual(
            fleet.summary_label(),
            "Player 1: 1 Ship, Cost: 12",
        )

    def test_hover_outline_fades_to_zero_and_back(self):
        half_period = SHIP_SELECTION_HOVER_FADE_MS // 2

        self.assertEqual(ship_selection_hover_alpha(0), 0)
        self.assertEqual(ship_selection_hover_alpha(half_period), 255)
        self.assertEqual(ship_selection_hover_alpha(SHIP_SELECTION_HOVER_FADE_MS), 0)

    def test_runtime_order_maps_back_to_sparse_display_slots(self):
        ships = [
            SimpleNamespace(name="First", fleet_slot_index=7),
            SimpleNamespace(name="Second", fleet_slot_index=2),
        ]

        self.assertEqual(fleet_slot_indices_for_ships(ships), (7, 2))
        slots = fleet_slots_for_ships(ships)
        self.assertEqual(slots[2], "Second")
        self.assertEqual(slots[7], "First")
        self.assertIsNone(slots[0])


if __name__ == "__main__":
    unittest.main()
