"""The flight chart, orbital survey and scrolling lander viewport share one HD canvas."""

from random import Random
from textwrap import wrap

import pygame

from . import lander
from .navigation import RADII, position
from .planet_art import Art
from .sol import BASE, CATEGORIES, GIANTS, HEIGHT, SHIELDED, WIDTH, WORLDS
from src.UI import ui


FIELD = pygame.Rect(16, 80, 1000, 700)
MAP = pygame.Rect(32, 464, 968, 300)
SURFACE = pygame.Rect(32, 96, 968, 348)
PANEL = pygame.Rect(1032, 80, 296, 700)
GOLD = (255, 214, 102)
ICE = (146, 215, 244)
MINT = (111, 239, 194)
WHITE = (229, 241, 255)
DIM = (44, 74, 99)
INK = (6, 14, 29)
ZOOM = 16


def map_point(point):
    return round(MAP.x + point[0] * 4), round(MAP.y + point[1] * 4)


def surface_point(center, point):
    dx, dy = lander.delta(center, point)
    return round(SURFACE.centerx + dx * ZOOM), round(SURFACE.centery + dy * ZOOM)


def diameter(name, system):
    if name == system:
        return 146
    if name in GIANTS:
        return 50
    if name in ("Mercury", "Pluto"):
        return 26
    return 36


class SolView:
    def __init__(self, content, screen):
        self.screen = screen
        self.canvas = pygame.Surface((1344, 880))
        self.frame = self.canvas.get_rect().fit(screen.get_rect())
        self.art = Art(content)
        self.sky = pygame.transform.smoothscale(self.art.image("graphics.nebulae"), (1000, 1000))
        self.sky.fill((170, 170, 190), special_flags=pygame.BLEND_RGB_MULT)
        rng = Random(334241042)
        for _ in range(570):
            color = rng.choice(((74, 91, 132), (144, 171, 209), (223, 211, 189)))
            pygame.draw.circle(self.sky, color, (rng.randrange(1000), rng.randrange(700)),
                               1 if rng.randrange(15) else 2)
        self.buttons = {}
        self.chart = None
        self.terrain = None

    def local(self, point):
        return ((point[0] - self.frame.x) * self.canvas.width // self.frame.w,
                (point[1] - self.frame.y) * self.canvas.height // self.frame.h)

    def text(self, text, center, size=28, color=WHITE, limit=980):
        label = ui.uqm_font(size).render(text, True, color)
        if label.width > limit:
            label = pygame.transform.smoothscale_by(label, limit / label.width)
        rect = label.get_rect(center=center)
        self.canvas.blit(label, rect)

    def stamp(self, key, i, center, size):
        pic = self.art.image(key, i)
        pic = pygame.transform.smoothscale_by(pic, size / max(pic.get_size()))
        self.canvas.blit(pic, pic.get_rect(center=center))

    def button(self, key, label, y, selected=False, rect=None):
        if rect is None:
            rect = pygame.Rect(1046, y, 268, 43)
        self.buttons[key] = rect
        hover = rect.collidepoint(self.mouse)
        pygame.draw.rect(self.canvas, (29, 66, 95) if hover or selected else (14, 32, 54), rect)
        pygame.draw.rect(self.canvas, GOLD if selected else ICE if hover else DIM, rect, 2)
        self.text(label, rect.center, 27, GOLD if selected else WHITE, rect.w - 22)

    def draw(self, game, transit=None):
        self.mouse = self.local(pygame.mouse.get_pos())
        self.buttons = {}
        self.canvas.fill(INK)
        self.canvas.blit(self.sky, FIELD, (0, 0, *FIELD.size))
        pygame.draw.rect(self.canvas, (9, 21, 39), PANEL)
        s, f = game.state, game.state.flight
        self.text(f.orbit or f.system, (148, 40), 50, GOLD, 260)
        self.text(s.day, (385, 40), 30, WHITE)
        self.text(f"Crew {s.crew}     Fuel {s.fuel / 100:.2f}     Landers {s.landers}     Escorts {len(s.escorts)}",
                  (787, 40), 27, MINT, 536)
        if transit:
            self.survey(game)
            self.stamp(*transit, (255, 270), 520)
        elif game.sortie:
            self.surface(game)
        elif game.report:
            self.report(game.report, f.orbit)
        elif s.stage:
            self.text(game.stage_title(), FIELD.center, 46, GOLD)
            self.button("continue", "Continue", 395, True)
        elif f.orbit:
            self.survey(game)
        else:
            self.flight(game)
        if not game.sortie and not game.report:
            self.button("pause", "Menu   Esc", 0, rect=pygame.Rect(1107, 16, 200, 46))
        pygame.draw.rect(self.canvas, DIM, FIELD, 2)
        pygame.draw.rect(self.canvas, DIM, PANEL, 2)
        self.text(game.message, (672, 811), 30, GOLD, 1296)
        self.text(game.hint(), (672, 851), 24, ICE, 1296)
        self.screen.fill((0, 0, 0))
        self.screen.blit(pygame.transform.smoothscale(self.canvas, self.frame.size), self.frame)

    def cargo(self, state, y):
        self.text(f"Cargo   {sum(state.cargo)} / {state.equipment.storage}", (1180, y), 27, MINT)
        for i, count in enumerate(state.cargo):
            if count:
                y += 25
                self.text(f"{CATEGORIES[i]}   {count}", (1180, y), 24, WHITE, 266)

    def flight(self, game):
        f = game.state.flight
        self.text("Set course", (1180, 115), 32, ICE)
        for i, name in enumerate(f.destinations):
            self.button(name, name, 149 + i * 50, name == (f.target or f.selected))
            if name != f.system:
                radius = RADII[name]
                ellipse = pygame.Rect(0, 0, radius * 2, round(radius * 1.36))
                ellipse.center = FIELD.center
                pygame.draw.ellipse(self.canvas, (44, 59, 87), ellipse, 1)
        if f.system == "Sol":
            self.stamp("graphics.truespacesunyellow", 32 + game.frame // 2 % 32, FIELD.center, 110)
        else:
            self.button("leave", "Return to Sol", 423)
        self.cargo(game.state, 621 if f.system == "Sol" else 510)
        if f.target:
            dx, dy = position(f.target, f.system)
            pygame.draw.line(self.canvas, MINT, (FIELD.x + f.x, FIELD.y + f.y),
                             (FIELD.x + dx, FIELD.y + dy), 1)
        for name in f.destinations:
            x, y = position(name, f.system)
            center = (round(FIELD.x + x), round(FIELD.y + y))
            size = diameter(name, f.system)
            hit = pygame.Rect(0, 0, max(50, size), max(50, size))
            hit.center = center
            self.buttons["go " + name] = hit
            if name == "Starbase":
                self.stamp("graphics.orbitbackground", 16, center, 52)
            else:
                if name == "Saturn":
                    ring = pygame.Rect(0, 0, size * 1.7, size * .5)
                    ring.center = center
                    pygame.draw.ellipse(self.canvas, (185, 166, 124), ring, max(2, size // 16))
                globe = self.art.globe(name, size, game.frame // 6 % 240 if name == f.system else 0)
                self.canvas.blit(globe, globe.get_rect(center=center))
            if name == (f.target or f.selected) or hit.collidepoint(self.mouse):
                pygame.draw.circle(self.canvas, GOLD, center, size // 2 + 8, 2)
                self.text(name, (center[0], center[1] + size // 2 + 25), 26, GOLD)
        if f.probe:
            self.stamp("ship.drone.meleeicons", 0, (FIELD.x + f.probe[0], FIELD.y + f.probe[1]), 36)
        self.stamp("graphics.flagship", f.heading, (FIELD.x + f.x, FIELD.y + f.y), 46)

    def map(self, game):
        state = game.state
        name = state.flight.orbit
        mask = state.scans.get(name, 0)
        if not self.chart or self.chart[0] != name:
            self.chart = name, pygame.transform.smoothscale(self.art.texture(name), MAP.size)
        self.canvas.blit(self.chart[1], MAP)
        self.canvas.set_clip(MAP)
        if mask & lander.MINERAL:
            for _, node in lander.remaining(state, name):
                point = map_point(node.point)
                pygame.draw.circle(self.canvas, INK, point, 8)
                self.stamp("graphics.miscdata", 10 + 5 * node.category + int(node.amount > 15), point, 15)
                if node.category == 6:
                    pygame.draw.circle(self.canvas, GOLD, point, 10, 2)
        if name == "Pluto" and mask & lander.ENERGY and not state.pluto_found:
            pygame.draw.circle(self.canvas, INK, map_point(lander.FWIFFO), 12)
            pygame.draw.circle(self.canvas, MINT, map_point(lander.FWIFFO), 10, 3)
        if name == "Moon":
            if mask & lander.ENERGY and not state.moonbase_destroyed:
                pygame.draw.circle(self.canvas, INK, map_point(BASE), 12)
                pygame.draw.circle(self.canvas, MINT, map_point(BASE), 10, 3)
            if mask & lander.BIOLOGICAL:
                for x, y, _ in (game.sortie.tractors if game.sortie else lander.tractors(name)):
                    pygame.draw.circle(self.canvas, (255, 142, 151), map_point((x, y)), 4)
        if game.choosing or game.sortie:
            x, y = map_point(game.sortie.point if game.sortie else game.site)
            for color, width in ((INK, 5), (WHITE, 2)):
                pygame.draw.circle(self.canvas, color, (x, y), 15, width)
                pygame.draw.line(self.canvas, color, (x - 21, y), (x + 21, y), width)
                pygame.draw.line(self.canvas, color, (x, y - 21), (x, y + 21), width)
        self.canvas.set_clip(None)
        pygame.draw.rect(self.canvas, ICE if game.choosing else DIM, MAP, 2)

    def survey(self, game):
        state = game.state
        name = state.flight.orbit
        w = WORLDS[name]
        globe = self.art.globe(name, 324, game.frame // 4 % 240)
        self.canvas.blit(globe, globe.get_rect(center=(255, 270)))
        if name == SHIELDED:
            pygame.draw.circle(self.canvas, (225, 35, 48), (255, 270), 165, 4)
        atmo = "Gas giant" if w.atmosphere is None else f"{w.atmosphere / 100:.2f} atm"
        rows = [
            ("Orbit", f"{w.au:.2f} AU"), ("Gravity", f"{w.gravity / 100:.2f} g"),
            ("Temperature", f"{w.temperature} C"), ("Atmosphere", atmo),
            ("Rotation", f"{w.rotation / 10:g} hours"), ("Axial tilt", f"{w.tilt} deg"),
            ("Weather", f"Class {w.weather + 1}"), ("Tectonics", f"Class {w.tectonics + 1}"),
        ]
        for i, (label, value) in enumerate(rows):
            self.text(label, (605, 129 + i * 39), 27, ICE)
            self.text(value, (858, 129 + i * 39), 27)
        self.map(game)
        self.text("Orbital survey", (1180, 114), 31, ICE)
        for i, action in enumerate(game.actions()):
            self.button(action, action, 148 + i * 50, game.focus == i)
        if name not in GIANTS and name != SHIELDED:
            self.text(f"Landing fuel   {w.cost / 100:.2f}", (1180, 485), 26, GOLD)
        self.cargo(state, 535)

    def surface(self, game):
        trip = game.sortie
        if not self.terrain or self.terrain[0] != trip.name:
            self.terrain = trip.name, pygame.transform.smoothscale(
                self.art.texture(trip.name), (WIDTH * ZOOM, HEIGHT * ZOOM))
        self.canvas.set_clip(SURFACE)
        self.canvas.fill(INK, SURFACE)
        origin = surface_point(trip.point, (0, 0))
        for x in (origin[0] - WIDTH * ZOOM, origin[0], origin[0] + WIDTH * ZOOM):
            self.canvas.blit(self.terrain[1], (x, origin[1]))
        for _, node in lander.remaining(game.state, trip.name):
            p = surface_point(trip.point, node.point)
            self.stamp("graphics.miscdata", 11 + node.category * 5 + int(node.amount > 15), p, 39)
            if node.category == 6:
                pygame.draw.circle(self.canvas, GOLD, p, 25, 2)
        if trip.name == "Moon" and not game.state.moonbase_destroyed:
            self.stamp("graphics.moonbase", game.frame // 5 % 10, surface_point(trip.point, BASE), 171)
        if trip.name == "Pluto" and not game.state.pluto_found:
            self.stamp("graphics.fwiffo", game.frame // 5 % 4, surface_point(trip.point, lander.FWIFFO), 130)
        for x, y, _ in trip.tractors:
            self.stamp("graphics.life.24", game.frame // 4 % 4, surface_point(trip.point, (x, y)), 70)
        for hazard in trip.hazards:
            frames = {"lavaspot": 24, "lightning": 10, "quake": 23}[hazard.kind]
            self.stamp("graphics." + hazard.kind, hazard.age * frames // hazard.duration,
                       surface_point(trip.point, hazard.point), 120 if hazard.kind == "lightning" else 76)
        if trip.target:
            pygame.draw.circle(self.canvas, MINT, surface_point(trip.point, trip.target), 15, 2)
        self.stamp("graphics.lander", trip.heading, SURFACE.center, 58)
        self.canvas.set_clip(None)
        pygame.draw.rect(self.canvas, DIM, SURFACE, 2)
        self.map(game)
        self.text("Lander", (1180, 140), 40, GOLD)
        self.text(f"Crew   {trip.crew}", (1180, 200), 30, MINT)
        self.text(f"Hold   {sum(trip.cargo)} / {trip.capacity}", (1180, 250), 30, MINT)
        for i, n in enumerate(trip.cargo):
            if n:
                self.text(f"{CATEGORIES[i]}   {n}", (1180, 300 + i * 36), 25)
        self.button("takeoff", "Return to orbit", 665, True)

    def report(self, report, orbit):
        self.canvas.fill((7, 27, 33), FIELD.inflate(-32, -32))
        lines = [row for line in report.splitlines() for row in (wrap(line.strip(), 74) or [""])]
        spacing = min(30, 605 // len(lines))
        for i, line in enumerate(lines):
            if line:
                self.text(line, (516, 430 + (i - (len(lines) - 1) / 2) * spacing), 24, MINT, 922)
        self.stamp("graphics.fwiffo" if orbit == "Pluto" else "graphics.moonbase", 0, (1180, 278), 210)
        self.button("continue", "Continue", 600, True)
