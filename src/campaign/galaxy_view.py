"""HD starmap, HyperSpace viewport and short-range radar."""

from math import cos, hypot, sin, tau
from random import Random

import pygame

from src.resources import directional_sprite
from .hyperspace import coordinates, distance, estimate, label, logical
from .motion import heading_sprite
from .planet_art import rotation_index
from .starmap import CHART, FIELD, SHORTCUTS
from .frame import BLUE, GOLD, ICE, MENU_TOP, MINT, PANEL, font_for, menu_size
from .stars import BY_POINT, COLORS, STARS


WARN = (255, 128, 104)
RADAR = pygame.Rect(PANEL.x, MENU_TOP + 88, PANEL.w, 188)


class GalaxyView:
    def __init__(self, view):
        self.view = view
        self.background = None
        self.layer = None
        self.symbols = {}

    def symbol(self, frame, size):
        key = frame, size
        if key not in self.symbols:
            image = self.view.art.image("graphics.miscdata", frame)
            # The dwarf stamps are only three pixels across in either
            # pack. Feather the corners as they grow with chart zoom.
            icon = pygame.transform.smoothscale(image, (size, size))
            mask = pygame.Surface(icon.size, pygame.SRCALPHA)
            pygame.draw.aacircle(mask, "white", mask.get_rect().center, size // 2)
            icon.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
            self.symbols[key] = icon
        return self.symbols[key]

    def grid(self, chart, state):
        # Cache the dense, static part while the cursor moves.
        key = (chart.center, chart.zoom, chart.ship, state.fuel, tuple(state.travel.visited))
        if self.background and self.background[0] == key:
            return self.background[1]
        sky = pygame.Surface(CHART.size)
        sky.fill((1, 4, 15))

        def local(point):
            x, y = chart.project(point)
            return x - CHART.x, y - CHART.y

        left, top = local((0, 9999))
        right, bottom = local((9999, 0))
        bounds = pygame.Rect(left, top, right - left, bottom - top)
        sky.fill((2, 10, 29), bounds)
        sky.set_clip(bounds.inflate(2, 2))
        sx, sy = chart.scale
        if state.fuel:
            area = pygame.Rect(0, 0, round(state.fuel * sx * 2), round(state.fuel * sy * 2))
            area.center = local(chart.ship)
            pygame.draw.ellipse(sky, (7, 42, 54), area)
            segments = min(2048, max(96, area.w))
            edge = [(area.centerx + area.w / 2 * cos(tau*i/segments),
                     area.centery + area.h / 2 * sin(tau*i/segments)) for i in range(segments)]
            pygame.draw.aalines(sky, (60, 183, 193), True, edge)
        for value in range(0, 10000, max(100, 1000 // chart.zoom)):
            color = (28, 65, 101) if value % 1000 == 0 else (15, 38, 64)
            pygame.draw.line(sky, color, local((value, 0)), local((value, 9999)))
            pygame.draw.line(sky, color, local((0, value)), local((9999, value)))
        sky.set_clip(None)
        pygame.draw.rect(sky, (40, 84, 119), bounds, 1)
        for star in STARS:
            pos = local(star.point)
            if not sky.get_rect().inflate(20, 20).collidepoint(pos):
                continue
            size = (7, 13, 19)[star.size] + (chart.zoom.bit_length() - 1) * 2
            pic = self.symbol(50 + star.size * 6 + star.color, size)
            sky.blit(pic, pic.get_rect(center=pos))
            if star.name in state.travel.visited:
                pygame.draw.aacircle(sky, MINT, pos, size // 2 + 5, 2)
        self.background = key, sky
        return sky

    def map(self, game):
        v, chart, state = self.view, game.chart, game.state
        canvas = v.canvas
        canvas.blit(self.grid(chart, state), CHART)
        canvas.set_clip(CHART)
        ship = chart.project(chart.ship)
        cursor = chart.project(chart.target)
        if chart.action is None and CHART.collidepoint(cursor):
            v.focus_at(cursor)
        if chart.course:
            end = chart.project(chart.course)
            dx, dy = end[0] - ship[0], end[1] - ship[1]
            length = max(1, hypot(dx, dy))
            for i in range(chart.frame % 12, int(length), 12):
                pygame.draw.circle(canvas, GOLD, (ship[0] + dx*i/length, ship[1] + dy*i/length), 2)
            pygame.draw.aacircle(canvas, GOLD, end, 13, 2)
        v.stamp("graphics.miscdata", 49, ship, 19)
        v.stamp("graphics.miscdata", 48, cursor, 39)
        pygame.draw.aacircle(canvas, GOLD, cursor, 18 + chart.frame // 5 % 3, 2)
        star = BY_POINT.get(chart.target)
        if star:
            x = max(150, min(876, cursor[0]))
            y = cursor[1] + (40 if cursor[1] < 160 else -40)
            width = min(260, font_for(star.name, 26).size(star.name)[0]) + 14
            canvas.fill((3, 11, 25), (x - width // 2, y - 16, width, 32))
            v.text(star.name, (x, y), 26, GOLD, 260)
        canvas.set_clip(None)

        canvas.fill(BLUE, (FIELD.x, FIELD.y, FIELD.w, 56))
        canvas.fill(BLUE, (FIELD.x, CHART.bottom + 2, FIELD.w, 56))
        if chart.search is not None:
            query = f"Find star    {chart.search}"
            v.edit_text(f"{query}      {len(chart.matches)} matches", (532, 68), 36, 980,
                        len(query), chart.blink_start, GOLD)
        else:
            v.text(f"{chart.zoom}x       Ship    {coordinates(chart.ship)}", (532, 68), 32, ICE)
        course = (f"Autopilot    {label(chart.course)}    {estimate(chart.ship, chart.course):.1f} fuel"
                  if chart.course else "Autopilot off")
        v.text(course, (532, 964), 36, GOLD)
        x = PANEL.centerx
        v.menu_title("Star Map")
        top = MENU_TOP + (40 if chart.search is not None else 5 * 39)
        canvas.fill(BLUE, (PANEL.x, top, PANEL.w, 138))
        v.text(star.name if star else "Deep space", (x, top + 14), 32, GOLD, 243)
        v.text(coordinates(chart.target), (x, top + 41), 32)
        if star:
            kind = ("dwarf", "giant", "supergiant")[star.size]
            v.text(f"{COLORS[star.color].title()} {kind}", (x, top + 68), 31, ICE, 242)
        cost = estimate(chart.ship, chart.target)
        enough = distance(chart.ship, chart.target) <= state.fuel
        v.text(f"Fuel required   {cost:.1f}", (x, top + 95), 31, MINT if enough else WARN, 242)
        if not enough:
            v.text("Outside fuel range", (x, top + 121), 33, WARN, 242)
        elif distance(chart.ship, chart.target) * 2 > state.fuel:
            v.text("One way only", (x, top + 121), 33, GOLD)
        if chart.search is not None:
            v.command_button("search", "Done", MENU_TOP, True, 40)
            return
        zoom = (("zoom out", "Zoom", "-"), ("zoom in", "Zoom", "+"))
        size = menu_size(("Zoom +", "Zoom -"), PANEL.w // 2 - 4)
        for i, (action, text, shortcut) in enumerate(zoom):
            v.button(action, text, 0, chart.action == action, pygame.Rect(PANEL.x + i * 126, MENU_TOP, 126, 39),
                     size=size, shortcut=shortcut)
        names = {"search": "Find star", "clear": "Clear", "fly": "Navigate", "back": "Back"}
        for i, action in enumerate(chart.actions[3:]):
            key, shortcut = SHORTCUTS[action]
            hint = f"[{shortcut}]" if key not in game.keys or key == pygame.K_ESCAPE else None
            v.command_button(action, names[action], MENU_TOP + (i + 1) * 39, chart.action == action, 39,
                             size=size, shortcut=hint)

    def prepare_space(self):
        art = self.view.art
        hulls = [art.image("ship.flagship.graphics.hyperspace", i) for i in range(16)]
        self.hulls = [pygame.transform.smoothscale_by(directional_sprite(hulls, i * 360 / 64),
                                                      105 / hulls[0].height) for i in range(64)]
        tile = pygame.transform.smoothscale(art.image("graphics.nebulae"), FIELD.size).convert()
        tile.fill((151, 24, 39), special_flags=pygame.BLEND_RGB_MULT)
        tile.fill((51, 0, 4), special_flags=pygame.BLEND_RGB_ADD)
        self.layer = {(i, j): pygame.transform.flip(tile, i, j) for i in range(2) for j in range(2)}
        rng = Random(17521450)
        self.dust = [(rng.randrange(FIELD.w), rng.randrange(FIELD.h), rng.randrange(1, 5))
                     for _ in range(210)]

    def space(self, game, menu=False):
        if self.layer is None:
            self.prepare_space()
        v, travel = self.view, game.state.travel
        canvas = v.canvas
        canvas.set_clip(FIELD)
        col, ox = divmod(round(travel.x / 12), FIELD.w)
        row, oy = divmod(round(travel.y / 12), FIELD.h)
        for i in range(2):
            for j in range(2):
                tile = self.layer[(col + i) % 2, (row + j) % 2]
                canvas.blit(tile, (FIELD.x + i * FIELD.w - ox, FIELD.y + j * FIELD.h - oy))
        for i, (x, y, z) in enumerate(self.dust):
            pos = (FIELD.x + (x - round(travel.x * z / 5)) % FIELD.w,
                   FIELD.y + (y - round(travel.y * z / 5)) % FIELD.h)
            if i % 16 == 0:
                v.stamp("graphics.ambient", 2, pos, 7 + (i + game.frame // 3) % 12)
            else:
                pygame.draw.circle(canvas, (72 + 38*z, 14*z, 13*z), pos, 1 + (z == 4))

        nearby = []
        ux, uy = travel.point
        for star in STARS:
            dx, dy = star.point[0] - ux, uy - star.point[1]
            if abs(dx) > 378 or abs(dy) > 300:
                continue
            nearby.append((star, dx, dy))
            x, y = logical(star.point)
            pos = round(FIELD.centerx + x - travel.x), round(FIELD.centery + y - travel.y)
            if FIELD.inflate(240, 240).collidepoint(pos):
                frame = game.frame % 32
                v.stamp("graphics.hyperholes", star.size * 32 + frame, pos, 150 + 40 * star.size)
                v.stamp("graphics.hypersuns", star.color * 96 + star.size * 32 + rotation_index(frame, 32),
                        pos, 55 + 24 * star.size)
                v.text(star.name, (pos[0], pos[1] - 92 - star.size * 20), 27, GOLD, 260)
                hit = pygame.Rect(0, 0, 140, 140)
                hit.center = pos
                v.buttons["star " + star.name] = hit.clip(FIELD)
        if travel.course:
            tx, ty = logical(travel.course)
            pygame.draw.aaline(canvas, (252, 153, 79), FIELD.center,
                               (FIELD.centerx + tx - travel.x, FIELD.centery + ty - travel.y))
        hull = heading_sprite(self.hulls, travel.heading)
        canvas.blit(hull, hull.get_rect(center=FIELD.center))
        canvas.set_clip(None)
        if menu:
            return
        radar = RADAR.copy()
        radar.top = MENU_TOP + len(game.navigation_options) * 44
        radar.height = RADAR.bottom - radar.top
        canvas.fill((0, 42, 24), radar)
        canvas.set_clip(radar)
        for i in range(1, 5):
            pygame.draw.circle(canvas, (9, 90, 54), radar.center, 32*i, 1)
        pygame.draw.line(canvas, (9, 90, 54), radar.midleft, radar.midright)
        pygame.draw.line(canvas, (9, 90, 54), radar.midtop, radar.midbottom)
        for star, dx, dy in nearby:
            pos = radar.centerx + round(dx*radar.w/756), radar.centery + round(dy*radar.h/600)
            icon = self.symbol(50 + star.size * 6 + star.color, 11 + 4 * star.size)
            canvas.blit(icon, icon.get_rect(center=pos))
            hit = pygame.Rect(0, 0, 24, 24)
            hit.center = pos
            v.buttons["radar " + star.name] = hit.clip(radar)
            if travel.course and tuple(travel.course) == star.point:
                pygame.draw.aacircle(canvas, GOLD, pos, 10, 2)
        pygame.draw.aacircle(canvas, MINT, radar.center, 5, 2)
        canvas.set_clip(None)
        pygame.draw.rect(canvas, (62, 151, 126), radar, 2)
        if travel.course:
            v.text(label(travel.course), (PANEL.centerx, radar.bottom + 15), 32, GOLD, PANEL.w)
            cost = estimate(travel.point, travel.course)
            v.text(f"Fuel required   {cost:.1f}", (PANEL.centerx, radar.bottom + 43), 29, MINT, PANEL.w)
