"""The flight chart, orbital survey and scrolling lander viewport share one HD canvas."""

from dataclasses import replace
from random import Random
from textwrap import wrap

import pygame

from src.UI import ui
from src.resources import directional_sprite
from . import hyperspace, lander
from .galaxy_view import GalaxyView
from .navigation import FPS, position, radius_of
from .planet_art import Art
from .sol import BASE, CATEGORIES, GIANTS, HEIGHT, SHIELDED, WIDTH, WORLDS
from .state import ESCORT_CAPACITY
from .starmap import FIELD
from .stars import BY_NAME, COLORS
from .systems import TYPES, planets


MAP = pygame.Rect(32, 464, 968, 300)
SURFACE = pygame.Rect(32, 96, 968, 348)
PANEL = pygame.Rect(1032, 80, 296, 700)
GLOBE = FIELD.centerx, 270
GOLD = (255, 214, 102)
ICE = (146, 215, 244)
MINT = (111, 239, 194)
WHITE = (229, 241, 255)
DIM = (44, 74, 99)
INK = (6, 14, 29)
ZOOM = 16
SCAN_TICKS = round(FPS * 1.75)
SCAN_COLORS = {lander.MINERAL: (255, 75, 65), lander.ENERGY: (255, 255, 255),
               lander.BIOLOGICAL: (52, 255, 80)}
MENU_ICONS = {"Scan": 0, "Star Map": 1, "Devices": 2, "Cargo": 3, "Roster": 4,
              "Game": 5, "Navigate": 6, "Minerals": 7, "Energy": 8, "Biological": 9,
              "Exit scan": 10, "Auto scan": 11, "Dispatch lander": 12, "Leave orbit": 6,
              "Fuel": 21, "Modules": 22, "Fleet": 25, "Exit": 24}
SCAN_LABELS = {lander.MINERAL: "Mineral scan", lander.ENERGY: "Energy scan",
               lander.BIOLOGICAL: "Biological scan"}
MODULES = {"Crew pod": 6, "Storage bay": 7, "Fuel tank": 8, "Dynamo": 10, "Ion bolt gun": 12}


def button_at(buttons, point):
    # Inner planets share some hit area when the view is zoomed out.
    hits = (name for name, rect in buttons.items() if rect.collidepoint(point))
    mouse = pygame.Vector2(point)
    return min(hits, key=lambda name: mouse.distance_squared_to(buttons[name].center), default=None)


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
        # Preserve the source hull's proportions through turns, including
        # the smaller bounding boxes at diagonal headings.
        hulls = [self.art.image("graphics.flagship", i) for i in range(16)]
        scale = 47 / hulls[0].height
        self.ship = [pygame.transform.smoothscale_by(directional_sprite(hulls, i * 360 / 64), scale)
                     for i in range(64)]
        self.orbits = None
        self.buttons = {}
        self.chart = None
        self.terrain = None
        self.galaxy = GalaxyView(self)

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
        fill = (24, 61, 138) if selected else (22, 44, 83) if hover else (12, 24, 49)
        pygame.draw.rect(self.canvas, fill, rect)
        pygame.draw.rect(self.canvas, GOLD if selected else ICE if hover else DIM, rect, 2)
        if key in MENU_ICONS:
            icon = self.art.image("graphics.playmenu", MENU_ICONS[key])
            icon = icon.subsurface((0, icon.height - icon.width, icon.width, icon.width))
            size = min(39, rect.h - 4)
            self.canvas.blit(pygame.transform.smoothscale(icon, (size, size)), (rect.x + 2, rect.y + 2))
            rect = pygame.Rect(rect.x + 40, rect.y, rect.w - 40, rect.h)
        self.text(label, rect.center, 27, GOLD if selected else WHITE, rect.w - 18)

    def draw(self, game, transit=None):
        self.mouse = self.local(pygame.mouse.get_pos())
        self.buttons = {}
        self.canvas.fill((38, 48, 65))
        self.canvas.fill(INK, (16, 10, 1000, 60))
        self.canvas.fill(INK, (16, 790, 1312, 82))
        self.canvas.blit(self.sky, FIELD, (0, 0, *FIELD.size))
        pygame.draw.rect(self.canvas, (9, 21, 39), PANEL)
        s, f = game.state, game.state.flight
        title = s.location if s.location != "Sol" else f.orbit or f.system
        self.text(title, (148, 40), 50, GOLD, 260)
        self.text(s.day, (385, 40), 30, WHITE)
        if f.orbit or s.stage or game.menu:
            summary = f"Crew {s.crew}     Fuel {s.fuel / 100:.2f}     Landers {s.landers}     Escorts {len(s.escorts)}"
            self.text(summary, (756, 40), 27, MINT, 494)
        else:
            self.button("cargo", f"Cargo   {sum(s.cargo)} / {s.equipment.storage}", 0, game.show_cargo,
                        pygame.Rect(516, 18, 245, 44))
            self.text(f"Landers {s.landers}    {s.resource_units} RU", (888, 40), 27, MINT, 230)
        if transit:
            self.map(game)
            self.draw_globe(game)
            self.canvas.set_clip(FIELD)
            self.stamp(*transit, GLOBE, 640)
            self.canvas.set_clip(None)
            self.lander_panel(game, transit[1])
        elif game.sortie:
            self.surface(game)
        elif game.report:
            self.report(game.report, f.orbit)
        elif s.stage:
            self.text(game.stage_title(), FIELD.center, 46, GOLD)
            self.button("continue", "Continue", 395, True)
        elif game.menu:
            self.commands(game)
        elif s.location == hyperspace.SPACE:
            self.galaxy.space(game)
        elif f.orbit:
            self.survey(game)
        else:
            self.flight(game)
        if not game.sortie and not game.report and not transit:
            key = "back" if game.menu else "pause" if s.stage or game.choosing else "menu"
            label = {"back": "Back   Esc", "pause": "Game   F1", "menu": "Menu   Space"}[key]
            self.button(key, label, 0, rect=pygame.Rect(1032, 10, 296, 60))
        for area in (FIELD, PANEL, pygame.Rect(16, 10, 1000, 60), pygame.Rect(16, 790, 1312, 82)):
            edge = area.inflate(4, 4)
            pygame.draw.rect(self.canvas, (111, 128, 148), edge, 2)
            pygame.draw.lines(self.canvas, (10, 16, 29), False,
                              (edge.bottomleft, edge.topleft, edge.topright), 2)
        message = game.message
        if game.menu:
            message = {"Star Map": "Chart a HyperSpace course or view the local system.", "Navigate": "Return to flight",
                       "Game": "Save game, settings and campaign menu"}.get(game.menu, game.menu)
            if game.page == "Star Map":
                chart = game.chart
                if chart.search is not None:
                    message = f"Find star    {chart.search}_      {len(chart.matches)} matches"
                else:
                    message = f"Ship    {hyperspace.coordinates(chart.ship)}       Green rings mark visited systems"
            elif game.page == "Local map":
                message = "Local courses use no fuel."
        elif s.location == hyperspace.SPACE or s.travel.course:
            prefix = ""
            if s.location == hyperspace.SPACE:
                prefix = hyperspace.coordinates(s.travel.point) + "     "
            if not s.fuel:
                message = "Out of fuel. Rescue encounters are not available yet. F1 opens Game."
            elif s.travel.course:
                cost = hyperspace.estimate(hyperspace.origin(s), s.travel.course)
                message = f"Autopilot    {hyperspace.label(s.travel.course)}     Fuel required   {cost:.1f}"
            message = prefix + message
        self.text(message, (672, 811), 30, GOLD, 1296)
        self.text(game.hint(), (672, 851), 24, ICE, 1296)
        self.screen.fill((0, 0, 0))
        self.screen.blit(pygame.transform.smoothscale(self.canvas, self.frame.size), self.frame)

    def cargo(self, state, y):
        self.text(f"Cargo   {sum(state.cargo)} / {state.equipment.storage}", (1180, y), 27, MINT)
        for i, count in enumerate(state.cargo):
            if count:
                y += 25
                self.text(f"{CATEGORIES[i]}   {count}", (1180, y), 24, WHITE, 266)

    def flagship_status(self, state, center):
        key = "graphics.flagshipstatus"
        base = self.art.image(key)
        # The 2x and 4x 3DO panels have different amounts of blank space
        # below the crew gauge. Normalize using the width of the ship.
        panel = pygame.transform.smoothscale_by(base, 191 / base.width)
        panel = panel.subsurface((0, 0, 191, 406))
        rect = pygame.Rect(0, 0, 284, 406)
        rect.center = center
        self.canvas.fill("black", rect)
        self.canvas.blit(panel, panel.get_rect(center=center))
        x, y = center[0], rect.top
        self.text("ZELNICK", (x, y + 41), 24)
        self.text(f"{state.fuel / 100:.2f}", (x, y + 80), 37, (255, 98, 78))
        self.text(str(state.crew), (x, y + 389), 31, (93, 255, 105))
        for i, part in enumerate(state.equipment.modules):
            if part:
                self.stamp(key, MODULES[part], (x, y + 320 - 9 * i), 32)
        for slots, index, offset, top in ((state.equipment.drives, 2, 38, 304),
                                          (state.equipment.jets, 4, 27, 276)):
            for slot in slots:
                for side in (0, 1):
                    self.stamp(key, index + side, (x + (2 * side - 1) * offset, y + top - 9 * slot), 6)
        for i, escort in enumerate(state.escorts):
            row = (2, 3, 1, 4, 0, 5)[i // 2]
            self.stamp("ship." + escort["ship"].lower() + ".icons", 0,
                       (x + (104 if i % 2 else -104), y + 119 + 47 * row), 44)

    def orbit_paths(self, f):
        # Supersample once per zoom level. Draw only the visible field,
        # even when an outer orbit is much larger than the viewport.
        key = f.system, f.zoom
        if self.orbits is None or self.orbits[0] != key:
            paths = pygame.Surface((FIELD.w * 3, FIELD.h * 3))
            for name in f.destinations:
                if name == f.system:
                    continue
                radius = round(radius_of(name, f.system) * f.zoom * 3)
                ellipse = pygame.Rect(0, 0, radius * 2, radius)
                ellipse.center = paths.width // 2, paths.height // 2 + radius // 4
                temp = WORLDS[name].temperature if name in WORLDS else 0
                color = (118, 61, 44) if temp > 100 else (46, 79, 122) if temp < -50 else (68, 112, 104)
                pygame.draw.ellipse(paths, color, ellipse, 4)
            self.orbits = key, pygame.transform.smoothscale(paths, FIELD.size)
        self.canvas.blit(self.orbits[1], FIELD, special_flags=pygame.BLEND_RGB_ADD)

    def flight(self, game):
        f = game.state.flight
        if game.show_cargo:
            self.stamp("graphics.playmenu", 3, (1180, 167), 145)
            self.cargo(game.state, 267)
        else:
            self.flagship_status(game.state, (1180, 290))
        self.button("chart", "Star Map", 0, rect=pygame.Rect(1046, 496, 268, 39))
        actions = list(f.destinations)
        if f.system not in BY_NAME:
            actions.append("leave")
        actions.append("brake")
        selected = "brake" if f.braking else f.target or f.selected
        for i, name in enumerate(actions):
            rect = pygame.Rect(1039 + (i % 2) * 144, 541 + (i // 2) * 47, 138, 42)
            label = {"leave": "Leave", "brake": "Brake"}.get(name, name)
            self.button(name, label, 0, name == selected, rect)
        self.draw_system(game, f, selected)

    def commands(self, game):
        state = game.state
        f = state.flight
        if game.page == "Star Map":
            self.galaxy.map(game)
            return
        self.flagship_status(state, (1180, 290))
        if game.page == "Local map":
            self.draw_system(game, replace(f, zoom=1, target=game.destination), game.destination)
            self.text(f.system, (1180, 518), 28, ICE)
            for i, name in enumerate(f.destinations):
                rect = pygame.Rect(1039 + i % 2 * 144, 541 + i // 2 * 47, 138, 42)
                self.button(name, name, 0, name == game.destination, rect)
            return
        if game.page:
            self.stamp("graphics.playmenu", MENU_ICONS[game.page], (1180, 625), 204)
            self.canvas.fill(INK, FIELD.inflate(-58, -54))
            self.text(game.page, (516, 154), 42, GOLD)
            if game.page == "Cargo":
                for i, category in enumerate(CATEGORIES):
                    y = 230 + i * 53
                    self.stamp("graphics.miscdata", 11 + i * 5, (309, y), 31)
                    self.text(category, (490, y), 30, WHITE)
                    self.text(str(state.cargo[i]), (717, y), 30, MINT)
                self.text(f"Hold   {sum(state.cargo)} / {state.equipment.storage}", (516, 692), 32, GOLD)
            elif game.page == "Roster":
                self.text(f"Vindicator    {state.crew} / {state.equipment.crew_capacity}", (516, 239), 34, MINT)
                for i, ship in enumerate(state.escorts):
                    x, y = 134 + i % 2 * 428, 332 + i // 2 * 69
                    name = ship["ship"]
                    self.stamp("ship." + name.lower() + ".icons", 0, (x, y), 53)
                    label = f"{ship.get('captain', name)}    {ship['crew']} / {ESCORT_CAPACITY[name]}"
                    self.text(label, (x + 195, y), 28, WHITE, 305)
            elif state.moonbase_on_ship:
                self.stamp("graphics.moonbase", 0, (516, 375), 217)
                self.text("Lunar base aboard", (516, 566), 34, MINT)
            else:
                self.text("No devices aboard", FIELD.center, 34, ICE)
            return
        if state.location == hyperspace.SPACE:
            self.galaxy.space(game, menu=True)
            self.buttons.clear()
        elif f.orbit:
            self.draw_globe(game)
            self.map(game)
        else:
            self.draw_system(game, f, f.target or f.selected)
            self.buttons.clear()
        tile = pygame.Rect(32, 96, 178, 220)
        self.stamp("graphics.playmenu", MENU_ICONS[game.menu], tile.center, 220)
        for i, action in enumerate(game.commands):
            self.button(action, action, 0, game.menu == action, pygame.Rect(1046, 497 + i * 40, 268, 39))
        self.buttons["activate"] = tile

    def draw_system(self, game, f, selected):
        self.canvas.set_clip(FIELD)
        self.orbit_paths(f)
        level = f.zoom.bit_length() - 1
        star = BY_NAME.get(f.system)
        foreign = star and f.system != "Sol"
        if star:
            self.stamp("graphics.truespacesun" + COLORS[star.color],
                       32 * min(4, star.size + level) + game.frame // 2 % 32,
                       FIELD.center, (38, 60, 86, 110)[level] + 18 * star.size)
        sx, sy = f.project(f.x, f.y)
        ship = FIELD.x + round(sx), FIELD.y + round(sy)
        if f.target:
            dx, dy = f.project(*position(f.target, f.system))
            pygame.draw.aaline(self.canvas, MINT, ship, (FIELD.x + dx, FIELD.y + dy))
        hits = []
        for name in f.destinations:
            x, y = f.project(*position(name, f.system))
            center = (round(FIELD.x + x), round(FIELD.y + y))
            size = diameter(name, f.system)
            if foreign:
                kind = planets(f.system)[name].kind
                size = 26 if kind < 29 else 36 if kind < 50 else 50
            if star:
                size = round(size * (.34, .5, .75, 1)[level])
            hit = pygame.Rect(0, 0, max(26, size + 8), max(26, size + 8))
            hit.center = center
            if not hit.colliderect(FIELD):
                continue
            hits.append((name, hit, size))
            self.buttons["go " + name] = hit.clip(FIELD)
            if foreign:
                self.stamp(f"planet.{TYPES[kind]}.small", 0, center, size)
            elif name == "Starbase":
                self.stamp("graphics.orbitbackground", 16, center, 52)
            else:
                if name == "Saturn":
                    ring = pygame.Rect(0, 0, size * 1.7, size * .5)
                    ring.center = center
                    pygame.draw.ellipse(self.canvas, (185, 166, 124), ring, max(2, size // 16))
                globe = self.art.globe(name, size, game.frame // 6 % 240 if name == f.system else 0)
                self.canvas.blit(globe, globe.get_rect(center=center))
        hovered = button_at(self.buttons, self.mouse)
        highlight = hovered[3:] if hovered and hovered.startswith("go ") else selected
        for name, hit, size in hits:
            if name == highlight:
                pygame.draw.aacircle(self.canvas, GOLD, hit.center, size // 2 + 5, 2)
                label_y = hit.centery + size // 2 + 22
                if label_y > FIELD.bottom - 17:
                    label_y = hit.centery - size // 2 - 22
                self.text(name, (min(FIELD.right - 65, max(FIELD.left + 65, hit.centerx)), label_y), 25, GOLD)
        if f.probe:
            self.stamp("ship.drone.meleeicons", 0, (FIELD.x + f.probe[0], FIELD.y + f.probe[1]), 36)
        hull = self.ship[f.heading]
        self.canvas.blit(hull, hull.get_rect(center=ship))
        self.canvas.set_clip(None)

    def map(self, game):
        state = game.state
        name = state.flight.orbit
        mask = game.scan_mask
        if not self.chart or self.chart[0] != name:
            self.chart = name, pygame.transform.smoothscale(self.art.texture(name), MAP.size)
        self.canvas.blit(self.chart[1], MAP)
        self.canvas.set_clip(MAP)
        sweep = None
        line = HEIGHT + 8
        if game.scan_started is not None:
            phase, tick = divmod(game.frame - game.scan_started, SCAN_TICKS)
            sweep = [channel for channel in SCAN_COLORS if channel & mask][phase]
            # ScanPlanet clears the previous pass and flashes new contacts
            # over eight scan lines. Auto restores all layers at the end.
            mask = sweep
            line = (HEIGHT + 9) * (tick + 1) // SCAN_TICKS - 1
            color = SCAN_COLORS[sweep]
            revealed = MAP.copy()
            revealed.height = min(MAP.h, (line + 1) * 4)
            self.canvas.fill(tuple(v // 5 for v in color), revealed, pygame.BLEND_RGB_ADD)
            pygame.draw.line(self.canvas, color, revealed.bottomleft, revealed.bottomright, 3)
        elif game.active_scan in SCAN_COLORS and not (game.choosing or game.sortie):
            self.canvas.fill(tuple(v // 5 for v in SCAN_COLORS[mask]), MAP, pygame.BLEND_RGB_ADD)

        def contact(point, index, size):
            age = line - int(point[1])
            if age < 0:
                return False
            pos = map_point(point)
            pygame.draw.circle(self.canvas, INK, pos, size // 2 + 1)
            if age < 8:
                grad = 255 - 255 * age // 7
                flash = {1: (grad, 255, 255), 2: (255, grad, grad), 4: (255, grad, 255)}
                pygame.draw.aacircle(self.canvas, flash[sweep], pos, min(size // 2, 4 + age * 2))
                return False
            self.stamp("graphics.miscdata", index, pos, size)
            return True

        if mask & lander.MINERAL:
            for _, node in lander.remaining(state, name):
                large = int(node.amount > 15)
                if contact(node.point, 9 + 5 * node.category + large, 16 + 6 * large) and node.category == 6:
                    pygame.draw.circle(self.canvas, GOLD, map_point(node.point), 11 + 3 * large, 2)
        if mask & lander.ENERGY:
            if ((name == "Pluto" and not state.pluto_found) or
                    (name == "Moon" and not state.moonbase_destroyed)):
                point = BASE if name == "Moon" else lander.FWIFFO
                if contact(point, 3, 17):
                    pygame.draw.aacircle(self.canvas, WHITE, map_point(point), 12, 2)
        if name == "Moon" and mask & lander.BIOLOGICAL:
            for x, y, _ in (game.sortie.tractors if game.sortie else lander.tractors(name)):
                contact((x, y), 7, 15)
        if game.choosing or game.sortie:
            x, y = map_point(game.sortie.point if game.sortie else game.site)
            # FLASH_INDEX in scan.c. Pulse at 16 Hz while picking a site.
            cursor = pygame.transform.smoothscale(self.art.image("graphics.miscdata", 105), (40, 40))
            if game.choosing:
                shade = 255 - abs(13 - (game.frame * 16 // FPS) % 26) * 14
                cursor.fill((shade, shade, shade), special_flags=pygame.BLEND_RGB_MULT)
            self.canvas.blit(cursor, cursor.get_rect(center=(x, y)))
        self.canvas.set_clip(None)
        pygame.draw.rect(self.canvas, ICE if game.choosing else DIM, MAP, 2)
        if sweep:
            self.canvas.fill(INK, (365, 418, 302, 43))
            self.text(SCAN_LABELS[sweep], (516, 439), 30, SCAN_COLORS[sweep])

    def draw_globe(self, game):
        name = game.state.flight.orbit
        globe = self.art.globe(name, 324, game.frame // 4 % 240)
        self.canvas.blit(globe, globe.get_rect(center=GLOBE))
        if name == SHIELDED:
            pygame.draw.aacircle(self.canvas, (225, 35, 48), GLOBE, 165, 4)

    def survey(self, game):
        state = game.state
        name = state.flight.orbit
        w = WORLDS[name]
        self.draw_globe(game)
        # PrintCoarseScanPC in scan.c lists conditions on the left and
        # physical properties in Earth units on the right.
        atmo = "Super thick" if w.atmosphere is None else f"{w.atmosphere / 100:.2f} atm"
        mass = max(1, (w.radius ** 3 // 100 * w.density + 5000) // 10000)
        rows = [
            ("Orbit", f"{w.au:.2f} AU"),
            ("Atmosphere", "Vacuum" if w.atmosphere == 0 else atmo),
            ("Temperature", f"{w.temperature} C"),
            ("Weather", "None" if w.atmosphere == 0 else f"Class {w.weather + 1}"),
            ("Tectonics", "None" if name in GIANTS else f"Class {w.tectonics + 1}"),
            ("Mass", f"{mass / 100:.2f} Earth"),
            ("Radius", f"{w.radius / 100:.2f} Earth"),
            ("Gravity", f"{w.gravity / 100:.2f} g"),
            ("Day", f"{w.rotation * 10 // 24 / 100:.2f} days"),
            ("Axial tilt", f"{abs(w.tilt)} deg"),
        ]
        for i, (label, value) in enumerate(rows):
            x = 187 if i < 5 else 845
            y = 124 + (i % 5) * 67
            self.text(label, (x, y), 24, ICE, 288)
            self.text(value, (x, y + 28), 30, WHITE, 288)
        self.map(game)
        self.text("Orbital survey", (1180, 114), 31, ICE)
        for i, action in enumerate(game.actions()):
            self.button(action, action, 140 + i * 46, game.focus == i)
        if not game.choosing and name != SHIELDED:
            self.button("Leave orbit", "Leave orbit", 421)
        if name not in GIANTS and name != SHIELDED:
            self.text(f"Landing fuel   {w.cost / 100:.2f}", (1180, 485), 26, GOLD)
        if game.choosing:
            self.lander_panel(game)
        else:
            self.cargo(state, 525)

    def lander_panel(self, game, launch_frame=None):
        trip = game.sortie
        if launch_frame is not None and not trip:
            self.flagship_status(game.state, (1180, 300))
            self.text("Returning to orbit", (1180, 584), 28, ICE)
            return
        crew = trip.crew if trip else min(12, game.state.crew)
        load = sum(trip.cargo) if trip else 0
        capacity = trip.capacity if trip else min(lander.HOLD, game.state.equipment.storage - sum(game.state.cargo))
        # LanderFrame 32 is the radar. BETA uses different spacing and
        # hot spots for the lights, six crew columns and fifty hold bars.
        key = "graphics.lander"
        radar = self.art.image(key, 32).copy()
        large = self.art.content.scale == 4
        x, y, pitch = (31, 103, 18) if large else (23, 69, 11.5)
        if launch_frame is not None:
            crew = min(crew, launch_frame + 1)
        for i in range(crew):
            radar.blit(self.art.image(key, 55), (round(x + i % 6 * pitch), round(y - i // 6 * pitch)))
        lights = ((77, 15), (78, 0), (54, 66), (71, 57)) if large else ((52, 10), (51, 0), (36, 45), (48, 39))
        for i, pos in enumerate(lights):
            if trip and (launch_frame is None or launch_frame >= i * 5):
                radar.blit(self.art.image(key, 33 + i), pos)
        for i in range(load):
            radar.blit(self.art.image(key, 43 + i % 2), (1, 147 - i * 3) if large else (2, 99 - i * 2))
        panel = pygame.transform.smoothscale_by(radar, 221 / radar.width)
        self.canvas.blit(panel, panel.get_rect(center=(1180, 286 if trip else 360)))
        if not trip:
            self.text(f"Crew   {crew}     Hold   {capacity}", (1180, 555), 27, MINT)
            self.text(f"Site   {int(game.site[0])}, {int(game.site[1])}", (1180, 606), 27, ICE)
            return
        self.text("Planet lander", (1180, 134), 34, GOLD)
        self.text(f"Crew   {crew}     Hold   {load} / {capacity}", (1180, 425), 27, MINT, 270)
        y = 464
        for i, n in enumerate(trip.cargo):
            if n:
                self.text(f"{CATEGORIES[i]}   {n}", (1180, y), 25)
                y += 29
        if launch_frame is None:
            self.button("takeoff", "Return to orbit", 712, True)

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
            self.stamp("graphics.miscdata", 10 + node.category * 5 + int(node.amount > 15), p,
                       42 if node.amount > 15 else 30)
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
        if trip.feedback:
            label, age, color = trip.feedback
            x, y = SURFACE.center
            self.text(label, (x + 2, y - 49 - age), 30, INK)
            self.text(label, (x, y - 51 - age), 30, color)
        self.canvas.set_clip(None)
        pygame.draw.rect(self.canvas, DIM, SURFACE, 2)
        self.map(game)
        self.lander_panel(game)

    def report(self, report, orbit):
        self.canvas.fill((7, 27, 33), FIELD.inflate(-32, -32))
        lines = [row for line in report.splitlines() for row in (wrap(line.strip(), 74) or [""])]
        spacing = min(30, 605 // len(lines))
        for i, line in enumerate(lines):
            if line:
                self.text(line, (516, 430 + (i - (len(lines) - 1) / 2) * spacing), 24, MINT, 922)
        self.stamp("graphics.fwiffo" if orbit == "Pluto" else "graphics.moonbase", 0, (1180, 278), 210)
        self.button("continue", "Continue", 600, True)
