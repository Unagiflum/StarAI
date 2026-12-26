"""Campaign deployment on the HD armada picker (pickship.c)."""

import pygame

from src.UI import menu_keys, menu_pointer, ui
from src.UI.training_cue import draw_training_cue, quit_game
from .frame import WHITE


def slot_rects(board):
    # Both HD packs use the same proportions. The central slot spans
    # two rows, with three berths on each side.
    origin = board.centerx - 304, board.centery - 134
    yield pygame.Rect(257, 12, 94, 201).move(origin)
    for y in (61, 141):
        for x in (17, 97, 177, 361, 441, 521):
            yield pygame.Rect(x, y, 70, 70).move(origin)


def draw_picker(view, name, ships, rects, focus):
    view.canvas.fill("black")
    center = view.canvas.get_rect().center
    view.stamp("graphics.pickship", 0, center, 608)
    for i, ship in enumerate(ships[1:], 1):
        slot = rects[i]
        view.canvas.fill("black", slot.inflate(-6, -6))
        view.stamp("ship." + ship.name.lower() + ".icons", 0, slot.center, 61)
        if ship.current_hp <= 0:
            for start, end in ((slot.topleft, slot.bottomright), (slot.topright, slot.bottomleft)):
                pygame.draw.line(view.canvas, (221, 58, 45), start, end, 6)
        elif i not in view.buttons:
            view.canvas.fill((45, 65, 130), slot, pygame.BLEND_RGB_MULT)
    ship = ships[focus]
    for i, rect in view.buttons.items():
        view.outline(rect, i == focus)
    crew = max(0, int(ship.current_hp) - int(focus == 0))
    capacity = ship.max_hp - int(focus == 0)
    count = str(crew) if crew >= capacity else f"{crew} / {capacity}"
    x, y = center
    view.text(ship.captain_name, (x - 170, y - 102), 39, (255, 170, 67), 220)
    view.text(count, (x + 170, y - 102), 39, (94, 243, 110), 220)
    view.text(name, (x, y + 108), 39, WHITE, 228)


def pick_ship(game, flagship, escorts, escaped):
    view = game.view
    ships = [flagship, *escorts]
    slots = list(slot_rects(view.canvas.get_rect()))
    rects = [slots[0]] + [slots[entry["bay"] + 1] for entry in game.state.escorts]
    choices = {i: rects[i] for i, ship in enumerate(ships) if ship.current_hp > 0 and ship not in escaped}
    order = sorted(choices, key=lambda i: game.state.escorts[i - 1]["bay"] if i else -1)
    focus = order[0]
    clock = pygame.time.Clock()
    while True:
        view.reset_buttons()
        view.buttons = choices.copy()
        draw_picker(view, game.state.flagship_name, ships, rects, focus)
        view.present()
        draw_training_cue(game.screen)
        pygame.display.flip()
        clock.tick(30)
        for event in view.controls.events(game.sounds, wheel_select=True):
            if event.type == pygame.QUIT:
                quit_game(game.screen, game.sounds)
            select = False
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                point = view.local(event.pos)
                hit = next((i for i, slot in choices.items() if slot.collidepoint(point)), None)
                if hit is not None:
                    select = focus == hit
                    focus = hit
            elif event.type == pygame.MOUSEWHEEL and event.y:
                focus = order[(order.index(focus) - event.y) % len(order)]
            elif event.type == pygame.KEYDOWN and not getattr(event, "repeat", False):
                command = game.keys.get(event.key, (None, None))[1]
                if command in menu_keys.DIRECTIONS:
                    focus = menu_keys.next_focus(choices, focus, command)
                select = command == menu_keys.SELECT
            if select:
                if game.sounds:
                    game.sounds.play_sound(ui.SUCCESS_SOUND)
                menu_pointer.show_for_gameplay(game.screen)
                return ships[focus]
