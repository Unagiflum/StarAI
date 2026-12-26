"""The flight chart, orbital survey and scrolling lander viewport share one HD canvas."""

from dataclasses import replace
from datetime import date
from math import cos, sin, tau
from random import Random

import pygame

from src.UI import menu_keys
from src.resources import directional_sprite
from . import hyperspace, lander
from .galaxy_view import GalaxyView
from .lander import ZOOM
from .motion import heading_sprite
from .navigation import FPS, destination_grid, position, radius_of
from .planet_art import rotation_index
from .rings import SATURN, giant_rings
from .frame import (BLUE, CYAN, GOLD, GREY, ICE, INK, LILAC, MENU_TOP, MINT, MOTION, PANEL, READOUT,
                    STATUS, WHITE, CampaignFrame, button_face, escort_rect, font_for, inset, menu_size, outlined)
from .sol import BASE, CATEGORIES, GIANTS, HEIGHT, SHIELDED, WIDTH, WORLDS, WORTH
from .state import ESCORT_CAPACITY
from .starmap import CHART_KEYS, FIELD
from .stars import BY_NAME, COLORS
from .systems import TYPES, planets


MAP = pygame.Rect(48, 692, 968, 300)
SURFACE = pygame.Rect(48, 56, 968, 550)
GLOBE = FIELD.centerx, 348
DIM = (44, 74, 99)
SCAN_TICKS = round(FPS * 1.75)
SCAN_COLORS = {lander.MINERAL: (255, 75, 65), lander.ENERGY: (255, 255, 255),
               lander.BIOLOGICAL: (52, 255, 80)}
SCAN_LABELS = {lander.MINERAL: "Mineral scan", lander.ENERGY: "Energy scan",
               lander.BIOLOGICAL: "Biological scan"}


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
    if name == "Starbase":
        return 52
    if name == system:
        return 146
    if name in GIANTS:
        return 50
    if name in ("Mercury", "Pluto", "Charon"):
        return 26
    return 36


def planet_frame(state):
    # One turn in two campaign days. Use the saved clock so survey
    # animations, menus and reloading cannot change the longitude.
    ticks = date.fromisoformat(state.day).toordinal() * hyperspace.DAY_TICKS + state.ticks
    return ticks % (2 * hyperspace.DAY_TICKS) * 240 / (2 * hyperspace.DAY_TICKS)


class SolView(CampaignFrame):
    def __init__(self, content, screen):
        super().__init__(content, screen)
        self.sky = pygame.Surface(FIELD.size)
        rng = Random(334241042)
        for _ in range(470):
            color = rng.choice(((22, 59, 132), (98, 31, 119), (24, 89, 115), (43, 24, 142)))
            x, y = rng.randrange(FIELD.w), rng.randrange(FIELD.h)
            pygame.draw.aacircle(self.sky, color, (x, y), 2)
            if rng.randrange(12) == 0:
                pygame.draw.line(self.sky, color, (x-5, y), (x+5, y), 2)
                pygame.draw.line(self.sky, color, (x, y-5), (x, y+5), 2)
                pygame.draw.aacircle(self.sky, ICE, (x, y), 1)
        # Preserve the source hull's proportions through turns, including
        # the smaller bounding boxes at diagonal headings.
        hulls = [self.art.image("graphics.flagship", i) for i in range(16)]
        scale = 47 / hulls[0].height
        self.ship = [pygame.transform.smoothscale_by(directional_sprite(hulls, i * 360 / 64), scale)
                     for i in range(64)]
        for hull in self.ship:
            hull.fill((55, 65, 72), special_flags=pygame.BLEND_RGB_ADD)
        self.orbits = None
        self.chart = None
        self.terrain = None
        self.galaxy = GalaxyView(self)

    def draw(self, game, transit=None):
        s, f = game.state, game.state.flight
        self.begin(s)
        if game.page == "Star Map":
            self.controls.hide_keys = self.controls.menu_keys.union(CHART_KEYS)
        elif game.sortie:
            self.controls.hide_keys = set()
        elif not (game.menu or game.page or game.flight_focus or s.stage or f.orbit):
            # Keep the pointer available while steering. Hide it on entry
            # to the paused destination selector or a menu.
            commands = {menu_keys.DOWN, menu_keys.BACK}
            if s.location == hyperspace.SPACE:
                commands.add(menu_keys.SELECT)
            self.controls.hide_keys = {k for k, (_, action) in self.controls.keys.items() if action in commands}
            self.controls.hide_keys.update((pygame.K_c, pygame.K_PAUSE))
        self.canvas.blit(self.sky, FIELD)
        message = game.message
        message_y = 940
        if transit and transit[0] == "surface":
            self.surface(game, *transit[1])
            message = ""
        elif transit:
            self.map(game)
            self.draw_globe(game)
            self.canvas.set_clip(FIELD)
            self.stamp(*transit, GLOBE, 640)
            self.canvas.set_clip(None)
            self.lander_panel(game, transit[1])
            message = ""
        elif game.sortie:
            self.surface(game)
            message_y = 644
        elif game.report:
            self.report(game.report, f.orbit)
            message = ""
        elif s.stage:
            self.menu_title("Encounter")
            self.command_button("continue", "Continue", MENU_TOP, game.encounter_focus == "continue")
            self.command_button("game", "Game", MENU_TOP + 44, game.encounter_focus == "game")
        elif game.menu or game.page:
            self.commands(game)
            message = ""
            if game.page == "Star Map":
                self.present()
                return
        elif f.orbit:
            self.survey(game)
            message_y = 626
        else:
            self.menu_title("Navigation")
            local = s.location != hyperspace.SPACE
            departing = local and s.travel.course is not None
            row = 40 if departing else 44
            status, color = "Choose Target", MINT
            if game.flight_focus is None:
                status = "Autopilot" if s.travel.course or f.target else "Navigating"
                rate = FPS if local else hyperspace.FPS
                level = .65 + .35 * cos(2 * tau * game.frame / rate)
                color = tuple(round(channel * level) for channel in MINT)
            self.text(status, MOTION.move(STATUS.topleft).center, 36, color, MOTION.w - 6)
            options = game.navigation_options
            size = menu_size(("Resume autopilot",))
            if local:
                y, size = self.flight(game, size)
            else:
                self.galaxy.space(game)
                y = MENU_TOP
            if "resume" in options:
                self.command_button("resume", "Resume autopilot", y, game.flight_focus == "resume", row, size=size)
            elif local and game.flight_focus is None:
                self.text("↓ for Autopilot", (PANEL.centerx, y + row // 2), 35, WHITE, PANEL.w)
            # Pausing must leave Brake, Leave and Back under the same pixels.
            y += row
            self.command_button("brake", "Brake" if local else "Stop", y, game.flight_focus == "brake", row, size=size)
            y += row
            if "leave" in options:
                self.command_button("leave", "Leave", y, game.flight_focus == "leave", row, size=size)
                y += row
            self.command_button("menu", "Back", y, game.flight_focus == "menu", row, size=size)
            if not local and not s.fuel:
                message = "Out of fuel. Rescue encounters are not available yet."
            elif departing:
                cost = hyperspace.estimate(hyperspace.origin(s), s.travel.course)
                self.text(hyperspace.label(s.travel.course), (PANEL.centerx, y + row + 14), 31, GOLD, PANEL.w)
                self.text(f"Fuel required   {cost:.1f}", (PANEL.centerx, y + row + 38), 29, MINT, PANEL.w)
        if message:
            self.text(message, (FIELD.centerx, message_y), 35, GOLD, 968)
        self.present()

    def orbit_paths(self, f):
        # Supersample once per zoom level. Draw only the visible field,
        # even when an outer orbit is much larger than the viewport.
        key = f.system, f.zoom
        if self.orbits is None or self.orbits[0] != key:
            paths = pygame.Surface((FIELD.w * 3, FIELD.h * 3))
            for name in f.destinations:
                if name == f.system:
                    continue
                radius = radius_of(name, f.system) * f.zoom * 3
                count = max(24, round(tau * radius / 27))
                for i in range(count):
                    angle = tau * i / count
                    x = paths.width / 2 + radius * cos(angle)
                    y = paths.height / 2 + radius * (.25 + sin(angle) / 2)
                    pygame.draw.circle(paths, (8, 116, 39), (x, y), 6)
            self.orbits = key, pygame.transform.smoothscale(paths, FIELD.size)
        self.canvas.blit(self.orbits[1], FIELD, special_flags=pygame.BLEND_RGB_ADD)

    def destinations(self, flight, selected, *, departing=False, maximum=39):
        actions, columns = destination_grid(flight)
        width = PANEL.w // columns
        rows = (len(actions) + columns - 1) // columns
        # Keep five rows and three commands in the panel even when paused.
        height = 40 if rows == 5 else 42
        if departing:
            # Reserve two readings and the fixed Resume row.
            height = min(height, (120 if flight.system not in BY_NAME else 160) // rows)
        size = menu_size(flight.destinations, width, min(height, maximum))
        self.canvas.fill("black", (PANEL.x, MENU_TOP, PANEL.w, rows * height))
        for i, name in enumerate(actions):
            rect = pygame.Rect(PANEL.x + i % columns * width, MENU_TOP + i // columns * height, width, height)
            self.button(name, "" if name == "cancel" else name, 0, name == selected, rect,
                        destination=True, size=size)
            if name == "cancel":
                x, y = rect.center
                pygame.draw.aacircle(self.canvas, (184, 62, 70), rect.center, 13)
                for dy in (-6, 6):
                    pygame.draw.line(self.canvas, (255, 240, 237), (x - 6, y - dy), (x + 6, y + dy), 4)
        return MENU_TOP + rows * height, size

    def flight(self, game, maximum=39):
        f = game.state.flight
        selected = game.flight_focus or ("brake" if f.braking else f.target)
        if game.flight_focus:
            preview = f.target if selected == "resume" else selected
            f = replace(f, zoom=1, target=preview if preview in f.destinations else None)
        self.draw_system(game, f, navigating=True)
        return self.destinations(f, selected, departing=game.state.travel.course is not None, maximum=maximum)

    def commands(self, game):
        state = game.state
        f = state.flight
        if game.page == "Star Map":
            self.galaxy.map(game)
            return
        if state.location == hyperspace.SPACE:
            self.galaxy.space(game, menu=True)
        elif f.orbit:
            self.readings(game)
            self.map(game)
        else:
            self.draw_system(game, f)
        self.buttons.clear()
        if game.page:
            self.menu_title(game.page)
            self.command_button("back", "Back", MENU_TOP, game.inventory_button == "back")
            if game.page == "Roster" and game.transferring:
                self.command_button("add", "To escort", MENU_TOP + 44, game.inventory_button == "add")
                self.command_button("remove", "To flagship", MENU_TOP + 88, game.inventory_button == "remove")
            self.inventory(game)
            return
        self.menu_title("Commands")
        for i, action in enumerate(game.commands):
            y = MENU_TOP + i * 44
            self.command_button(action, action, y, game.menu == action)

    def inventory(self, game):
        state = game.state
        strip = MOTION.move(STATUS.topleft)
        if game.page == "Roster":
            if not state.escorts:
                return
            for i, escort in enumerate(state.escorts):
                slot = escort_rect(escort["bay"]).move(STATUS.topleft)
                self.buttons[i] = slot
                # Keep the recipient visible while a transfer button has focus.
                if i == game.item:
                    icon = self.escort_icon(escort["ship"], self.frame.h / self.canvas.height, True)
                    self.canvas.blit(icon, icon.get_rect(center=slot.center), special_flags=pygame.BLEND_PREMULTIPLIED)
                self.outline(slot, i == game.item and not game.inventory_button)
            escort = state.escorts[game.item]
            count = f"{escort['crew']} / {ESCORT_CAPACITY[escort['ship']]}"
            self.canvas.fill((0, 51, 13), strip)
            self.text(count, strip.center, 36, GOLD if game.transferring else MINT)
            return

        body = pygame.Rect(strip.x, STATUS.y + 80, strip.w, READOUT.y - 88)
        inset(self.canvas, body, BLUE)
        x, y = body.x, body.y
        self.text(game.page.upper(), (body.centerx, y + 20), 40, CYAN)
        if game.page == "Devices":
            if state.moonbase_on_ship:
                row = pygame.Rect(x + 4, y + 44, body.w - 8, 76)
                self.buttons["device"] = row
                button_face(self.canvas, row, not game.inventory_button, row.collidepoint(self.mouse))
                self.outline(row, not game.inventory_button)
                # MiscDataFrame 77 + LUNAR_BASE_DEVICE (27) in devices.c.
                self.stamp("graphics.miscdata", 104, (x + 43, row.centery), 60)
                self.text("Moon", (x + 155, row.centery - 15), 35, WHITE, 146)
                self.text("Base", (x + 155, row.centery + 15), 35, WHITE, 146)
            else:
                self.text("No devices aboard", (body.centerx, y + 72), 32, ICE, body.w - 12)
            return

        self.text("$", (x + 105, y + 51), 34, ICE)
        self.text("#", (x + 193, y + 51), 34, ICE)
        for i, (worth, amount) in enumerate(zip(WORTH, state.cargo)):
            row = pygame.Rect(x + 4, y + 68 + i * 39, body.w - 8, 39)
            self.buttons[i] = row
            active = i == game.item and not game.inventory_button
            button_face(self.canvas, row, active, row.collidepoint(self.mouse))
            self.outline(row, active)
            self.stamp("graphics.miscdata", 11 + i * 5, (x + 31, row.centery), 30)
            self.text(str(worth), (x + 105, row.centery), 36, WHITE if i == game.item else ICE)
            self.text(str(amount), (x + 193, row.centery), 36, WHITE if i == game.item else MINT, 84)
        self.text("Free", (x + 48, y + 403), 35, ICE)
        self.text(str(state.equipment.storage - sum(state.cargo)), (x + 193, y + 403), 36, MINT, 88)
        self.canvas.fill((0, 51, 13), strip)
        self.text(CATEGORIES[game.item], strip.center, 34, MINT, strip.w - 8)

    def draw_system(self, game, f, *, navigating=False):
        self.canvas.set_clip(FIELD)
        self.orbit_paths(f)
        level = f.zoom.bit_length() - 1
        star = BY_NAME.get(f.system)
        foreign = star and f.system != "Sol"
        if star:
            self.stamp("graphics.truespacesun" + COLORS[star.color],
                       32 * min(4, star.size + level) + rotation_index(game.frame // 2, 32),
                       FIELD.center, (38, 60, 86, 110)[level] + 18 * star.size)
        top = FIELD.centery - 350
        sx, sy = f.project(f.x, f.y)
        ship = FIELD.x + round(sx), top + round(sy)
        frame = planet_frame(game.state)
        hits = []
        course_end = None
        for name in f.destinations:
            x, y = f.project(*position(name, f.system))
            center = (round(FIELD.x + x), round(top + y))
            size = diameter(name, f.system)
            rings = SATURN if name == "Saturn" else None
            if foreign:
                planet = planets(f.system)[name]
                kind = planet.kind
                rings = giant_rings(f.system, planet) if kind >= 50 else None
                size = 26 if kind < 29 else 36 if kind < 50 else 50
            if star:
                size = round(size * (.34, .5, .75, 1)[level])
            # The station's arms reach into the corners of its sprite.
            radius = 37 if name == "Starbase" else size // 2 + 5
            if navigating and name == f.target:
                # Draw even for off-screen destinations, but never through
                # the ring or backwards when the ship is already inside.
                direction = pygame.Vector2(center) - ship
                if direction.length() > radius:
                    direction.scale_to_length(radius)
                    course_end = center - direction
            hit = pygame.Rect(0, 0, max(26, size + 8), max(26, size + 8))
            hit.center = center
            if not hit.colliderect(FIELD):
                continue
            hits.append((name, hit, radius))
            self.buttons["go " + name] = hit.clip(FIELD)
            if name == "Starbase":
                self.stamp("graphics.orbitbackground", 16, center, size)
            else:
                body = TYPES[kind] if foreign else name
                globe = self.art.globe(body, size, frame, rings)
                self.canvas.blit(globe, globe.get_rect(center=center))
        if course_end is not None:
            pygame.draw.aaline(self.canvas, MINT, ship, course_end)
        highlight = None
        if navigating:
            hovered = button_at(self.buttons, self.mouse)
            highlight = f.target
            if not f.target and not f.braking and not game.flight_focus and hovered and hovered.startswith("go "):
                highlight = hovered[3:]
        for name, hit, radius in hits:
            if name == highlight:
                pygame.draw.aacircle(self.canvas, GOLD, hit.center, radius, 2)
                label_y = hit.centery + radius + 17
                above = hit.centery - radius - 17
                if label_y > FIELD.bottom - 17 or (
                        name == f.target and ship[1] > hit.centery and above >= FIELD.top + 17):
                    label_y = above
                self.text(name, (min(FIELD.right - 65, max(FIELD.left + 65, hit.centerx)), label_y), 25, GOLD)
        if f.probe:
            self.stamp("ship.drone.meleeicons", 0, (FIELD.x + f.probe[0], top + f.probe[1]), 36)
        hull = heading_sprite(self.ship, f.heading)
        self.canvas.blit(hull, hull.get_rect(center=ship))
        self.canvas.set_clip(None)

    def map(self, game, trip=None):
        trip = trip or game.sortie
        state = game.state
        name = state.flight.orbit
        mask = game.scan_mask
        if not self.chart or self.chart[0] != name:
            self.chart = name, pygame.transform.smoothscale(self.art.texture(name), MAP.size)
        self.canvas.fill(GREY, (FIELD.x, MAP.y - 6, FIELD.w, MAP.h + 6))
        inset(self.canvas, MAP, "black")
        self.canvas.blit(self.chart[1], MAP)
        self.canvas.set_clip(MAP)
        sweep = None
        line = HEIGHT + 8
        if game.scan_started is not None:
            phase, tick = divmod(game.frame - game.scan_started, SCAN_TICKS)
            sweep = [channel for channel in SCAN_COLORS if channel & mask][phase]
            # Keep the completed passes on the map as the next sweep starts.
            mask &= 2 * sweep - 1
            line = (HEIGHT + 9) * (tick + 1) // SCAN_TICKS - 1
            color = SCAN_COLORS[sweep]
            revealed = MAP.copy()
            revealed.height = min(MAP.h, (line + 1) * 4)
            self.canvas.fill(tuple(v // 5 for v in color), revealed, pygame.BLEND_RGB_ADD)
            pygame.draw.line(self.canvas, color, revealed.bottomleft, revealed.bottomright, 3)
        elif game.active_scan in SCAN_COLORS and not (game.choosing or game.sortie):
            self.canvas.fill(tuple(v // 5 for v in SCAN_COLORS[mask]), MAP, pygame.BLEND_RGB_ADD)

        def contact(channel, point, index, size):
            age = line - int(point[1]) if channel == sweep else 8
            if age < 0:
                return False
            pos = map_point(point)
            if channel != lander.MINERAL:
                pygame.draw.circle(self.canvas, INK, pos, size // 2 + 1)
            if age < 8:
                grad = 255 - 255 * age // 7
                flash = {1: (grad, 255, 255), 2: (255, grad, grad), 4: (255, grad, 255)}
                pygame.draw.aacircle(self.canvas, flash[sweep], pos, min(size // 2, 4 + age * 2))
                return False
            self.stamp("graphics.miscdata", index, pos, size, outline=2 if channel == lander.MINERAL else 0)
            return True

        if mask & lander.MINERAL:
            for _, node in lander.remaining(state, name):
                large = int(node.amount > 15)
                contact(lander.MINERAL, node.point, 9 + 5 * node.category + large, 16 + 6 * large)
        if mask & lander.ENERGY:
            if ((name == "Pluto" and not state.pluto_found) or
                    (name == "Moon" and not state.moonbase_destroyed)):
                point = BASE if name == "Moon" else lander.FWIFFO
                if contact(lander.ENERGY, point, 3, 17):
                    pygame.draw.aacircle(self.canvas, WHITE, map_point(point), 12, 2)
        if name == "Moon" and mask & lander.BIOLOGICAL:
            vehicles = trip.tractors if trip else lander.tractors(name, state.destroyed_tractors)
            for x, y, _ in vehicles.values():
                contact(lander.BIOLOGICAL, (x, y), 7, 15)
        if game.choosing or trip:
            x, y = map_point(trip.point if trip else game.site)
            # FLASH_INDEX in scan.c. Pulse at 16 Hz while picking a site.
            cursor = pygame.transform.smoothscale(self.art.image("graphics.miscdata", 105), (40, 40))
            if game.choosing:
                shade = 255 - abs(13 - (game.frame * 16 // FPS) % 26) * 14
                cursor.fill((shade, shade, shade), special_flags=pygame.BLEND_RGB_MULT)
            self.canvas.blit(cursor, cursor.get_rect(center=(x, y)))
        self.canvas.set_clip(None)
        pygame.draw.rect(self.canvas, ICE if game.choosing else DIM, MAP, 2)
        if sweep:
            self.canvas.fill(INK, (365, 543, 330, 43))
            self.text(SCAN_LABELS[sweep], (532, 564), 36, SCAN_COLORS[sweep])

    def draw_globe(self, game):
        name = game.state.flight.orbit
        # Fit the projected A ring between the two reading columns.
        rings = SATURN if name == "Saturn" else None
        globe = self.art.globe(name, 160 if rings else 324, planet_frame(game.state), rings)
        self.canvas.blit(globe, globe.get_rect(center=GLOBE))
        if name == SHIELDED:
            pygame.draw.aacircle(self.canvas, (225, 35, 48), GLOBE, 165, 4)

    def readings(self, game):
        name = game.state.flight.orbit
        w = WORLDS[name]
        self.draw_globe(game)
        # Dim the stars behind the reading columns and the scan report.
        for area in ((32, 224, 330, 248), (702, 224, 330, 248), (32, 598, 1000, 88)):
            self.canvas.fill((58, 58, 58), area, pygame.BLEND_RGB_MULT)
        self.text("Luna" if name == "Moon" else name, (GLOBE[0], 103), 67, ICE)
        # PrintCoarseScanPC in scan.c, hundredths of Earth units.
        atmo = "Super thick" if w.atmosphere is None else f"{w.atmosphere / 100:.2f} atm"
        mass = max(1, (w.radius ** 3 // 100 * w.density + 5000) // 10000)
        rows = [
            ("Orbit", f"{w.au:.2f} AU"),
            ("Atmo", "Vacuum" if w.atmosphere == 0 else atmo),
            ("Temp", f"{w.temperature}° C"),
            ("Weather", "None" if w.atmosphere == 0 else f"Class {w.weather + 1}"),
            ("Tectonics", "None" if name in GIANTS else f"Class {w.tectonics + 1}"),
            ("Mass", f"{mass / 100:.2f} e.s."),
            ("Radius", f"{w.radius / 100:.2f} e.s."),
            ("Gravity", f"{max(1, w.gravity) / 100:.2f} g"),
            ("Day", f"{w.rotation * 10 // 24 / 100:.2f} days"),
            ("Tilt", f"{abs(w.tilt)}°"),
        ]
        readings = [(font_for(title + ":", 38).render(title + ":", True, ICE),
                     font_for(value, 38).render(value, True, LILAC)) for title, value in rows]
        scale = min(1, 299 / max(title.width + value.width for title, value in readings))
        for i, (title, value) in enumerate(readings):
            x = 43 if i < 5 else 713
            y = GLOBE[1] + (i % 5 - 2) * 47
            if scale < 1:
                title = pygame.transform.smoothscale_by(title, scale)
                value = pygame.transform.smoothscale_by(value, scale)
            self.canvas.blit(title, title.get_rect(midleft=(x, y)))
            self.canvas.blit(value, value.get_rect(midleft=(x + title.width + 10, y)))

    def survey(self, game):
        name = game.state.flight.orbit
        self.menu_title("Landing Site" if game.choosing else "Scan")
        self.readings(game)
        self.map(game)
        if name != SHIELDED and name not in GIANTS:
            self.text(f"Landing fuel   {WORLDS[name].cost / 100:.2f}", (532, 663), 36, MINT)
        if game.choosing:
            self.lander_panel(game)
            self.command_button("Launch", "Launch", MENU_TOP, game.focus == 0)
            self.command_button("Cancel", "Cancel", MENU_TOP + 44, game.focus == 1)
            return
        if name != SHIELDED:
            inset(self.canvas, pygame.Rect(PANEL.x, 890, PANEL.w, 100), BLUE)
            for i, worth in enumerate(WORTH):
                x, y = PANEL.x + 29 + 124 * (i // 4), 903 + 25 * (i % 4)
                self.stamp("graphics.miscdata", 11 + 5 * i, (x, y), 22)
                self.text(f"x{worth}", (x + 57, y), 32, MINT)
        actions = game.actions()
        size = menu_size(actions, maximum=38)
        for i, key in enumerate(actions):
            self.command_button(key, key, MENU_TOP + i * 38, game.focus == i, 38, size=size)

    def lander_panel(self, game, launch_frame=None, *, trip=None, moving=False):
        trip = trip or game.sortie
        if launch_frame is not None and not trip:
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
        panel = pygame.transform.smoothscale_by(radar, 177 / radar.width)
        center_y = 837 if not trip else 795
        self.canvas.blit(panel, panel.get_rect(center=(PANEL.centerx, center_y)))
        if not trip:
            self.text(f"Crew   {crew}     Hold   {capacity}", (PANEL.centerx, 942), 29, MINT, 252)
            return
        self.text(f"Crew   {crew}     Hold   {load} / {capacity}", (PANEL.centerx, 907), 33, MINT, 250)
        if launch_frame is None and not moving and crew:
            self.command_button("takeoff", "Return to orbit", 943)

    def surface(self, game, trip=None, altitude=None):
        self.menu_title("Lander")
        trip = trip or game.sortie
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
                       42 if node.amount > 15 else 30, outline=2)
        if trip.name == "Moon" and not game.state.moonbase_destroyed:
            self.stamp("graphics.moonbase", game.frame // 5 % 10, surface_point(trip.point, BASE), 171)
        if trip.name == "Pluto" and not game.state.pluto_found:
            self.stamp("graphics.fwiffo", game.frame // 5 % 4, surface_point(trip.point, lander.FWIFFO), 130)
        for x, y, _ in trip.tractors.values():
            self.stamp("graphics.life.24", game.frame // 4 % 13, surface_point(trip.point, (x, y)), 70)
        for hazard in trip.hazards:
            image, (hx, hy), _ = self.art.surface_frame(hazard.kind, hazard.frame)
            px, py = SURFACE.center if hazard.direct else surface_point(trip.point, hazard.point)
            self.canvas.blit(image, (px - hx, py - hy))
        for bolt in trip.shots:
            self.stamp("graphics.lander", 16 + bolt.heading, surface_point(trip.point, bolt.point), 21)
        if trip.impact:
            point, ticks = trip.impact
            pygame.draw.aacircle(self.canvas, WHITE, surface_point(trip.point, point), 19 - 3 * ticks, ticks)
        for point, age in trip.blasts:
            self.stamp("graphics.lander", 46 + age * 9 // lander.ROVER_BLAST, surface_point(trip.point, point), 150)
        x, y = SURFACE.center
        heading = round(trip.heading)
        hull, (hx, hy), _ = self.art.surface_frame("lander", heading % 16)
        if heading != trip.heading:
            angle = (heading - trip.heading) * 360 / 16
            pivot = pygame.Vector2(hx, hy) - hull.get_rect().center
            hull = pygame.transform.rotozoom(hull, angle, 1)
            hx, hy = pivot.rotate(-angle) + hull.get_rect().center
        if altitude is not None:
            # LandingTakeoffSequence draws the silhouette offset diagonally.
            shadow = hull.copy()
            shadow.fill("black", special_flags=pygame.BLEND_RGB_MULT)
            shadow.set_alpha(192)
            y -= altitude
            self.canvas.blit(shadow, (x - hx - altitude, y - hy))
        if trip.damage:
            hull = hull.copy()
            hull.fill("white", special_flags=pygame.BLEND_RGB_MAX)
            hull.fill(lander.FLASH[-trip.damage], special_flags=pygame.BLEND_RGB_MULT)
        if trip.death is None or trip.death < 6:
            self.canvas.blit(hull, (x - hx, y - hy))
        if trip.death is not None and trip.death < lander.EXPLOSION:
            self.stamp("graphics.lander", 46 + min(8, trip.death // 3), SURFACE.center, 150)
        if trip.feedback and altitude is None and trip.crew:
            label, age = trip.feedback
            image = outlined(font_for(label, 45).render(label, True, (255, 255, 255)), 3)
            self.canvas.blit(image, image.get_rect(center=(x, y - 51 - age)))
        self.canvas.set_clip(None)
        pygame.draw.rect(self.canvas, DIM, SURFACE, 2)
        self.map(game, trip)
        self.lander_panel(game, trip=trip, moving=altitude is not None)

    def report(self, report, orbit):
        self.menu_title("Report")
        report.draw(self)
        self.stamp("graphics.fwiffo" if orbit == "Pluto" else "graphics.moonbase", 0, (PANEL.centerx, 820), 210)
        self.command_button("continue", "Continue", MENU_TOP, True)
