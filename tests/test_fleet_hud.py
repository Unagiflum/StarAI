import os
import unittest
from types import SimpleNamespace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

pygame.init()
pygame.display.set_mode((1, 1))

import src.const as const
from src.Battle import fleet_hud
from src.UI import defeated_ship
from src.Battle.battle_draw import HUD_PANEL_BEVEL, hud_panel_rect, hud_panel_fill
from src.UI.menu_keys import FOCUS_COLOR


def ship(name="Orz", slot=None, alive=True, cost=23):
    return SimpleNamespace(
        name=name, fleet_slot_index=slot, currently_alive=alive, cost=cost, player=1
    )


SIDEBAR = pygame.Rect(0, 0, const.SCREEN_LEFT, const.SCREEN_HEIGHT)
PLATE_FILL = (40, 40, 40)


def plate():
    return fleet_hud.plate_rect(SIDEBAR, hud_panel_rect(SIDEBAR).bottom)


def draw(fleet, current):
    surface = pygame.Surface(SIDEBAR.size)
    rect = plate()
    fleet_hud.draw_fleet_plate(surface, rect, fleet, current, PLATE_FILL)
    return surface, fleet_hud.slot_rects(rect)


def colour_in(surface, rect, colour):
    return any(
        surface.get_at((x, y))[:3] == colour
        for x in range(rect.left, rect.right)
        for y in range(rect.top, rect.bottom)
    )


class FleetPlateLayoutTests(unittest.TestCase):
    def test_the_plate_fills_the_sidebar_under_the_captains_name(self):
        rect = plate()
        panel = hud_panel_rect(SIDEBAR)
        self.assertEqual(rect.top, panel.bottom)
        self.assertEqual(rect.bottom, SIDEBAR.bottom)
        self.assertEqual((rect.left, rect.width), (SIDEBAR.left, SIDEBAR.width))
        self.assertEqual(fleet_hud.PLATE_BEVEL, HUD_PANEL_BEVEL)

    def test_the_grid_takes_all_the_room_it_can(self):
        rect = plate()
        slots = fleet_hud.slot_rects(rect)
        inside = rect.inflate(-2 * fleet_hud.PLATE_BEVEL, -2 * fleet_hud.PLATE_BEVEL)
        grid = slots[0].unionall(slots[1:])
        self.assertAlmostEqual(grid.centerx, inside.centerx, delta=1)
        self.assertLessEqual(grid.bottom, inside.bottom)
        # Another pixel per slot would not fit under the tally.
        room = inside.bottom - fleet_hud.tally_rect(rect).bottom
        rows = const.SHIP_ROWS
        self.assertGreater(rows * (slots[0].height + 1) + (rows - 1) * fleet_hud.SLOT_SPACING, room)

    def test_the_grid_always_holds_the_whole_fleet_screen_grid(self):
        rect = plate()
        slots = fleet_hud.slot_rects(rect)
        self.assertEqual(len(slots), const.SHIP_COLS * const.SHIP_ROWS)
        tally = fleet_hud.tally_rect(rect)
        for index, slot in enumerate(slots):
            self.assertEqual(slot.width, slot.height)
            self.assertTrue(rect.contains(slot))
            self.assertGreaterEqual(slot.top, tally.bottom)
            for other in slots[index + 1 :]:
                self.assertFalse(slot.colliderect(other))
        self.assertEqual(slots[1].left - slots[0].right, 1)
        self.assertEqual(slots[const.SHIP_COLS].top - slots[0].bottom, 1)
        self.assertEqual(slots[0].width - 2 * fleet_hud.SHIP_INSET, 29)

    def test_no_room_no_plate(self):
        self.assertIsNone(fleet_hud.plate_rect(SIDEBAR, SIDEBAR.bottom))


class FleetTallyTests(unittest.TestCase):
    def test_counts_ships_and_points_alive_against_the_whole_fleet(self):
        tally = fleet_hud.fleet_tally(
            [ship(cost=10), ship(cost=20, alive=False), ship(cost=5)]
        )
        self.assertEqual(tally, fleet_hud.FleetTally(2, 3, 15, 35))
        self.assertEqual(tally.text(), "Ships 2/3  Points 15/35")

    def test_ships_keep_their_fleet_screen_slots(self):
        ships = [ship(slot=7), ship(slot=2), ship(slot=7), ship()]
        self.assertEqual(fleet_hud.fleet_slot_indices(ships), (7, 2, 0, 1))


class FleetPlateDrawingTests(unittest.TestCase):
    def test_infinite_fleet_fills_every_slot_and_highlights_only_one_ship(self):
        current = ship()
        surface, slots = draw(fleet_hud.FleetDisplay((current,), infinite=True), current)
        self.assertTrue(all(surface.get_at(r.center)[:3] != fleet_hud.SLOT_COLOR for r in slots))
        self.assertEqual(sum(colour_in(surface, r, FOCUS_COLOR) for r in slots), 1)
        self.assertTrue(colour_in(surface, fleet_hud.tally_rect(plate()), (255, 255, 255)))

    def test_a_dead_ship_is_outlined_on_dark_red_and_the_ship_flying_is_ringed(self):
        flying = ship("Orz", slot=3)
        dead = ship("Spathi", slot=10, alive=False)
        surface, slots = draw([ship("Arilou", slot=0), flying, dead], flying)

        ring_colour = FOCUS_COLOR
        self.assertTrue(colour_in(surface, slots[3], ring_colour))
        self.assertFalse(colour_in(surface, slots[0], ring_colour))
        self.assertEqual(surface.get_at(slots[10].topleft)[:3], (128, 32, 32))
        self.assertFalse(colour_in(surface, slots[10], (255, 255, 255)))
        # Check the sprite before the tinted background shows through its edges.
        size = slots[10].width - 2 * fleet_hud.SHIP_INSET
        sprite = fleet_hud.ship_sprite(dead.name, size, defeated=True)
        self.assertTrue(colour_in(sprite, sprite.get_rect(), defeated_ship.OUTLINE))
        self.assertTrue(slots[10].contains(sprite.get_rect(center=slots[10].center)))
        pixels = pygame.image.tobytes(sprite, "RGB")
        self.assertEqual(pixels[0::3], pixels[1::3])
        self.assertEqual(pixels[1::3], pixels[2::3])
        self.assertNotEqual(surface.get_at(slots[0].center)[:3], fleet_hud.SLOT_COLOR)
        # An empty slot stays dark.
        self.assertEqual(surface.get_at(slots[48].center)[:3], fleet_hud.SLOT_COLOR)

    def test_the_ring_stays_inside_its_slot(self):
        flying = ship("Orz", slot=8)
        surface, slots = draw([flying], flying)
        neighbour = slots[9]
        self.assertFalse(colour_in(surface, neighbour, FOCUS_COLOR))
        slot = slots[8]
        for x, step in ((slot.left, 1), (slot.right - 1, -1)):
            edge = [surface.get_at((x + i * step, slot.centery))[:3] for i in range(4)]
            self.assertEqual(edge[:3], [fleet_hud.SLOT_COLOR, FOCUS_COLOR, FOCUS_COLOR])
            self.assertNotEqual(edge[3], FOCUS_COLOR)

    def test_the_ring_is_yellow_not_the_players_colour(self):
        flying = ship("Orz", slot=0)
        surface, slots = draw([flying], flying)
        self.assertTrue(colour_in(surface, slots[0], FOCUS_COLOR))
        self.assertFalse(colour_in(surface, slots[0], const.P1_COLOR))
        self.assertFalse(colour_in(surface, slots[0], const.P2_COLOR))

    def test_a_dead_ship_flying_is_not_ringed(self):
        flying = ship("Orz", slot=0, alive=False)
        surface, slots = draw([flying], flying)
        self.assertFalse(colour_in(surface, slots[0], FOCUS_COLOR))

    def test_without_a_fleet_the_ship_flying_shows_alone(self):
        flying = ship("Orz")
        surface, slots = draw(None, flying)
        self.assertTrue(colour_in(surface, slots[0], FOCUS_COLOR))
        self.assertEqual(surface.get_at(slots[1].center)[:3], fleet_hud.SLOT_COLOR)

    def test_the_plate_is_the_players_hud_plate(self):
        rect = plate()
        surface = pygame.Surface(SIDEBAR.size)
        fill = hud_panel_fill(1)
        fleet_hud.draw_fleet_plate(surface, rect, [], None, fill)
        gap = fleet_hud.slot_rects(rect)[0]
        self.assertEqual(surface.get_at((gap.right, gap.centery))[:3], fill)
        self.assertEqual(surface.get_at((gap.right + 1, gap.centery))[:3], fleet_hud.SLOT_COLOR)


if __name__ == "__main__":
    unittest.main()
