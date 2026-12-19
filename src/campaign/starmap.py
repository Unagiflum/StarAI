"""Paused galaxy chart. Keep the raw cursor separate from star snapping."""

import pygame

from src.UI import menu_keys
from .hyperspace import LIMIT, origin
from .stars import STARS


FIELD = pygame.Rect(32, 40, 1000, 952)
CHART = FIELD.inflate(0, -116)
CENTER = (LIMIT // 2, LIMIT // 2)
STEPS = {menu_keys.LEFT: (-1, 0), menu_keys.RIGHT: (1, 0),
         menu_keys.UP: (0, -1), menu_keys.DOWN: (0, 1)}
SHORTCUTS = {"search": (pygame.K_F6, "F6"), "clear": (pygame.K_F7, "F7"),
             "fly": (pygame.K_F8, "F8"),
             "back": (pygame.K_ESCAPE, "Esc")}
CHART_KEYS = {code: action for action, (code, _) in SHORTCUTS.items()}
CHART_KEYS[pygame.K_SLASH] = "search"
CHART_KEYS.update(dict.fromkeys((pygame.K_PAGEUP, pygame.K_KP_PLUS, pygame.K_PLUS, pygame.K_EQUALS), "zoom in"))
CHART_KEYS.update(dict.fromkeys((pygame.K_PAGEDOWN, pygame.K_KP_MINUS, pygame.K_MINUS), "zoom out"))


def bound(value):
    return max(0, min(LIMIT, round(value)))


class Chart:
    def __init__(self, state):
        self.ship = origin(state)
        self.course = tuple(state.travel.course) if state.travel.course else None
        self.cursor = self.course or self.ship
        self.target = self.cursor
        self.pinned = self.target
        self.center = CENTER
        self.zoom = 1
        self.drag = None
        self.search = None
        self.blink_start = 0
        self.matches = []
        self.repeat = 0
        self.frame = 0
        self.action = None
        self.actions = (None, "zoom out", "zoom in", "search", "clear", "fly", "back")

    def cycle(self, step):
        self.action = self.actions[(self.actions.index(self.action) + step) % len(self.actions)]

    @property
    def scale(self):
        return (CHART.w - 16) * self.zoom / 10000, (CHART.h - 16) * self.zoom / 10000

    def project(self, point):
        sx, sy = self.scale
        return (round(CHART.centerx + (point[0] - self.center[0]) * sx),
                round(CHART.centery - (point[1] - self.center[1]) * sy))

    def unproject(self, pos):
        sx, sy = self.scale
        return (bound(self.center[0] + (pos[0] - CHART.centerx) / sx),
                bound(self.center[1] - (pos[1] - CHART.centery) / sy))

    def focus(self, point):
        self.pinned = self.target = self.cursor = point
        if not CHART.inflate(-8, -8).collidepoint(self.project(point)):
            self.center = point

    def magnify(self, direction):
        level = min(16, self.zoom * 2) if direction > 0 else max(1, self.zoom // 2)
        if level != self.zoom:
            self.zoom = level
            self.center = self.target if level > 1 else CENTER
            self.pinned = self.cursor = self.target

    def point_at(self, pos):
        self.cursor = self.unproject(pos)
        mouse = pygame.Vector2(pos)
        # Prefer the nearest rendered star, even in crowded clusters.
        nearby = [s.point for s in STARS if abs(s.point[0] - self.cursor[0]) < 120 / self.zoom]
        nearest = min(nearby, key=lambda p: mouse.distance_squared_to(self.project(p)), default=None)
        if nearest and mouse.distance_squared_to(self.project(nearest)) <= 100:
            self.target = nearest
        else:
            self.target = self.cursor

    def step(self, dx, dy):
        x, y = self.project(self.cursor)
        self.point_at((x + dx * 4, y + dy * 4))
        self.pinned = self.target
        if not CHART.collidepoint(self.project(self.cursor)):
            self.center = self.cursor

    def tick(self, pressed):
        self.frame += 1
        if self.repeat:
            self.repeat -= 1
        elif pressed and self.search is None:
            dx = (menu_keys.RIGHT in pressed) - (menu_keys.LEFT in pressed)
            dy = (menu_keys.DOWN in pressed) - (menu_keys.UP in pressed)
            if dx or dy:
                self.step(dx, dy)

    def pointer(self, event, pos):
        if event.type == pygame.MOUSEBUTTONDOWN and CHART.collidepoint(pos):
            if self.drag is None and event.button == 1:
                self.action = None
                self.drag = pos, self.center
                self.panning = False
                self.point_at(pos)
            return
        if event.type == pygame.MOUSEMOTION:
            if self.drag:
                (x, y), (cx, cy) = self.drag
                self.panning |= pygame.Vector2(pos).distance_to((x, y)) >= 5
                sx, sy = self.scale
                if self.zoom > 1 and self.panning:
                    self.center = bound(cx - (pos[0] - x) / sx), bound(cy + (pos[1] - y) / sy)
            if CHART.collidepoint(pos):
                self.point_at(pos)
            elif not self.drag:
                # Crossing to the side panel should not shift the zoom
                # focus to the last star under the mouse at the edge.
                self.cursor = self.target = self.pinned
        elif event.type == pygame.MOUSEBUTTONUP and self.drag and event.button == 1:
            if (not self.panning and CHART.collidepoint(pos)
                    and pygame.Vector2(pos).distance_to(self.drag[0]) < 5):
                self.point_at(pos)
                self.plot()
            else:
                self.pinned = self.target
            self.drag = None

    def plot(self):
        self.pinned = self.target
        self.course = None if self.target == self.ship else self.target
        self.action = "fly"

    def finish_search(self):
        self.search = None
        self.action = None
        if self.matches:
            self.focus(self.matches[0].point)
            self.plot()

    def search_key(self, event):
        self.blink_start = pygame.time.get_ticks()
        key = event.key
        if key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_RCTRL):
            self.finish_search()
            return
        if key == pygame.K_TAB and self.matches:
            self.matches.append(self.matches.pop(0))
        else:
            char = getattr(event, "unicode", "")
            if key == pygame.K_BACKSPACE:
                self.search = self.search[:-1]
            elif char.isprintable() and len(self.search) < 32:
                self.search += char
            query = self.search.casefold().strip()
            self.matches = sorted((s for s in STARS if query and query in s.name.casefold()),
                                  key=lambda s: (not s.name.casefold().startswith(query), s.name))
        if self.matches:
            self.focus(self.matches[0].point)
