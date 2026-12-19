"""The 4:3 campaign display, shared by flight, survey and communications."""

from datetime import date

import pygame

from src.UI import menu_pointer, ui
from src.resources import TINY_FONT
from .controls import CampaignControls
from .equipment import STORAGE_BAY_CAPACITY
from .hyperspace import SPACE, coordinates
from .media import outline_mask
from .planet_art import Art
from .starmap import FIELD
from .stars import BY_NAME


GOLD = (255, 221, 107)
DARK_AMBER = (53, 36, 0)
ARROWS = ("↑", "↓", "←", "→")
ICE = (143, 202, 255)
MINT = (107, 255, 196)
WHITE = (240, 248, 255)
INK = (6, 14, 29)
BLUE = (4, 7, 150)
CYAN = (76, 241, 255)
LILAC = (231, 152, 255)
GREY = (80, 80, 84)
STATUS = pygame.Rect(1082, 8, 252, 592)
PANEL = pygame.Rect(1082, 610, 252, 382)
MENU_TOP = PANEL.top + 48
BURGUNDY = (99, 21, 49)
BACK = (82, 31, 111)
BACK_HOVER = (115, 49, 148)
SHIP_GRID = pygame.Rect(4, 4, STATUS.w - 8, 508)
READOUT = pygame.Rect(SHIP_GRID.x, SHIP_GRID.bottom + 8, SHIP_GRID.w, 32)
DATE = pygame.Rect(READOUT.x, READOUT.y, 134, READOUT.h)
FUNDS = pygame.Rect(DATE.right, DATE.y, READOUT.right - DATE.right, DATE.h)
MOTION = pygame.Rect(READOUT.x, READOUT.bottom + 8, READOUT.w, 28)
MODULES = {"Crew pod": 6, "Storage bay": 7, "Fuel tank": 8, "Dynamo": 10, "Ion bolt gun": 12}


# SUPPORT_SHIP_PTS in sis.h places the first pair near the centre.
ESCORT_ROWS = (2, 3, 1, 4, 0, 5)
FORMATION = pygame.Rect(SHIP_GRID.x, 152, SHIP_GRID.w, 300)


def escort_rect(index):
    row = ESCORT_ROWS[index // 2]
    slot = pygame.Rect(0, 0, 52, 48)
    slot.center = (216 if index % 2 else 36, FORMATION.y + 25 + row * 50)
    return slot


def fuel_text(fuel):
    return f"FUEL  {fuel / 100:.2f}"


def storage_bays(panel, capacity, load):
    """DrawStorageBays fills each installed bay from the bottom in quarters."""
    count = capacity // STORAGE_BAY_CAPACITY
    left = (panel.width - count * 13 + 4) // 2
    for i in range(count):
        rect = pygame.Rect(left + 13 * i, SHIP_GRID.bottom - 22, 9, 16)
        panel.fill((72, 78, 90), rect)
        used = min(STORAGE_BAY_CAPACITY, max(0, load - i * STORAGE_BAY_CAPACITY))
        quarters = (4 * used + STORAGE_BAY_CAPACITY - 1) // STORAGE_BAY_CAPACITY
        if quarters:
            rect.top = rect.bottom - 4 * quarters
            rect.height = 4 * quarters
            panel.fill((194, 209, 224), rect)


def inset(surface, rect, color):
    edge = rect.inflate(8, 8)
    pygame.draw.rect(surface, (151, 151, 155), edge)
    pygame.draw.lines(surface, (40, 40, 46), False, (edge.bottomleft, edge.topleft, edge.topright), 4)
    surface.fill(color, rect)


def font_for(text, size):
    if text in ARROWS:
        return ui.monospace_font(size, bold=True)
    font = ui.uqm_font(size, TINY_FONT)
    return font if all(ch in font.font.glyphs for ch in text) else ui.key_name_font(size)


def menu_size(labels, width=PANEL.w, maximum=39):
    """Use the largest common size that fits every action in this group."""
    rows = [label.splitlines() for label in labels]
    if any(len(row) > 1 for row in rows):
        maximum = min(maximum, 32)
    available = width - 16
    widest = max((font_for(line, maximum).size(line)[0] for row in rows for line in row), default=0)
    if widest <= available:
        return maximum
    return max(1, maximum * available // widest)


def value_size(entries, width=PANEL.w, maximum=39):
    """Fit both columns together, reserving the same gap and margins as button()."""
    entries = tuple(entries)
    for size in range(maximum, 0, -1):
        if all(font_for(name, size).size(name)[0] + font_for(value, size).size(value)[0] <= width - 24
               for name, value in entries):
            return size
    return 1


def outlined(image, radius):
    border = outline_mask(image, radius)
    border.fill("black", special_flags=pygame.BLEND_RGB_MULT)
    border.blit(image, (radius, radius))
    return border


def label(surface, text, center, size, color, limit, *, center_ink=False, align="center", width_scale=1):
    if not text:
        return
    if text.startswith("↓ "):
        caption = font_for(text[1:], size).render(text[1:], True, color)
        arrow = font_for("↓", size).render("↓", True, color)
        image = pygame.Surface((caption.width + arrow.width, arrow.height), pygame.SRCALPHA)
        image.blit(arrow, (0, image.height // 2 - arrow.get_bounding_rect().centery))
        image.blit(caption, (arrow.width, image.height // 2 - caption.get_bounding_rect().centery))
    else:
        image = font_for(text, size).render(text, True, color)
    if width_scale != 1:
        image = pygame.transform.smoothscale(image, (min(limit, round(image.width * width_scale)), image.height))
    elif image.width > limit:
        image = pygame.transform.smoothscale_by(image, limit / image.width)
    rect = image.get_rect(center=center)
    if align == "left":
        rect.left = center[0]
    elif align == "right":
        rect.right = center[0]
    if center_ink or text in ARROWS:
        rect.y = center[1] - image.get_bounding_rect().centery
    surface.blit(image, rect)


def button_face(surface, rect, selected, hover, *, destination=False, warning=False, back=False):
    fill = (65, 76, 220) if selected else (25, 55, 185) if hover else BLUE
    if back:
        fill = (144, 68, 176) if selected else BACK_HOVER if hover else BACK
    elif destination:
        fill = (13, 112, 108) if selected else (9, 89, 96) if hover else (3, 57, 69)
    elif warning:
        fill = (169, 49, 76) if selected else (138, 35, 61) if hover else BURGUNDY
    surface.fill(fill, rect)
    pygame.draw.rect(surface, GOLD if selected else WHITE if hover else (100, 145, 226),
                     rect, 3 if selected else 2)


class CampaignFrame:
    def __init__(self, content, screen):
        self.screen = screen
        self.canvas = pygame.Surface((1344, 1008))
        self.frame = self.canvas.get_rect().fit(screen.get_rect())
        self.controls = CampaignControls(screen)
        self.art = Art(content)
        self.buttons = {}
        self.button_focus = None
        self.highlight = GOLD
        self.status_key = None
        self.escort_icons = {}
        self.outlined_icons = {}
        self.illustrations = {}

    def local(self, point):
        return ((point[0] - self.frame.x) * self.canvas.width // self.frame.w,
                (point[1] - self.frame.y) * self.canvas.height // self.frame.h)

    def reset_buttons(self):
        self.mouse = self.local(menu_pointer.position(self.screen))
        self.buttons.clear()
        self.button_focus = None
        self.highlight = GOLD if self.controls.ticks() % 700 < 450 else (255, 164, 56)
        self.controls.pointer.anchor = None
        self.controls.hide_keys = self.controls.menu_keys

    def focus_at(self, point):
        x, y = point
        self.controls.pointer.anchor = (self.frame.x + round(x * self.frame.w / self.canvas.width),
                                        self.frame.y + round(y * self.frame.h / self.canvas.height))

    def outline(self, rect, selected):
        if selected:
            self.focus_at(rect.center)
            pygame.draw.rect(self.canvas, self.highlight, rect, 3)
        elif rect.collidepoint(self.mouse):
            pygame.draw.rect(self.canvas, WHITE, rect, 2)

    def present(self):
        self.screen.fill("black")
        self.screen.blit(pygame.transform.smoothscale(self.canvas, self.frame.size), self.frame)
        self.controls.buttons.draw(self.screen, False)

    def text(self, text, center, size=34, color=WHITE, limit=980, *, align="center", width_scale=1):
        label(self.canvas, text, center, size, color, limit, align=align, width_scale=width_scale)

    def edit_text(self, text, center, size, limit, cursor, blink_start, color=WHITE):
        """A selected value keeps its caret at the end until the first edit."""
        font = font_for(text, size)
        width = font.size(text)[0] if text else 0
        scale = min(1, limit / max(1, width))
        left = center[0] - min(width, limit) // 2
        height = size - 5
        top = center[1] - height // 2
        if cursor is None:
            cursor = len(text)
            if text:
                self.canvas.fill((29, 79, 159), (left - 4, top, min(width, limit) + 8, height))
        self.text(text, center, size, color, limit)
        if ui.caret_visible(blink_start):
            offset = round(font.size(text[:cursor])[0] * scale) if cursor else 0
            self.canvas.fill(GOLD, (left + offset, top, 3, height))

    def stamp(self, key, i, center, size, *, outline=0):
        self.fit_stamp(self.canvas, key, i, center, size, outline=outline)

    def picture(self, key, index, area, crop=None, *, bottom=False):
        """Fit an illustration inside its entire viewport, with black letterboxing."""
        image = self.art.image(key, index)
        if crop:
            image = image.subsurface(crop)
        dest = image.get_rect().fit(area)
        if bottom:
            dest.bottom = area.bottom
        self.canvas.fill("black", area)
        self.canvas.blit(pygame.transform.smoothscale(image, dest.size), dest)

    def file_picture(self, path, area, crop):
        """Keep only the panel-sized versions of high-resolution artwork."""
        dest = pygame.Rect(crop).fit(area)
        key = path, dest.size, crop
        if key not in self.illustrations:
            image = pygame.image.load(path).subsurface(crop)
            self.illustrations[key] = pygame.transform.smoothscale(image, dest.size)
        self.canvas.fill("black", area)
        self.canvas.blit(self.illustrations[key], dest)

    def button(self, key, text, y, selected=False, rect=None, *, destination=False, size=39,
               shortcut=None, value=None, width_scale=1):
        if rect is None:
            rect = pygame.Rect(PANEL.x, y, PANEL.w, 44)
        self.buttons[key] = rect
        if self.button_focus is not None:
            selected = self.button_focus == key
        warning = text in ("Stop", "Delete")
        button_face(self.canvas, rect, selected, rect.collidepoint(self.mouse),
                    destination=destination, warning=warning, back=text == "Back")
        if selected:
            self.outline(rect, True)
        color = WHITE if selected or warning else CYAN
        size = min(size, rect.h)
        detail = value or shortcut
        if detail:
            width = round(font_for(detail, size).size(detail)[0] * width_scale)
            self.text(text, (rect.x + 9, rect.centery), size, color, rect.w - width - 24,
                      align="left", width_scale=width_scale)
            self.text(detail, (rect.right - 9, rect.centery), size, MINT if value else GOLD, width,
                      align="right", width_scale=width_scale)
        elif "\n" in text:
            name, detail = text.split("\n", 1)
            self.text(name, (rect.centerx, rect.centery - 12), size, color, rect.w - 14)
            self.text(detail, (rect.centerx, rect.centery + 12), size, MINT, rect.w - 14)
        else:
            self.text(text, rect.center, size, color, rect.w - 14)

    def menu_title(self, text):
        plate = pygame.Rect(PANEL.x, PANEL.top, PANEL.w, MENU_TOP - PANEL.top)
        ui.draw_embossed(self.canvas, plate, (24, 38, 75), 5)
        self.text(text, plate.center, 44, GOLD, plate.w - 16)

    def plate_button(self, key, text, rect, selected, size):
        self.buttons[key] = rect
        ui.draw_embossed(self.canvas, rect, (132, 133, 137) if selected else (163, 164, 168), 9)
        self.outline(rect, selected)
        self.text(text, rect.center, size, (255, 255, 119) if selected else (9, 10, 16), rect.w - 24)

    def command_button(self, key, text, y, selected=False, height=44, *, size=39, shortcut=None):
        self.button(key, text, y, selected, pygame.Rect(PANEL.x, y, PANEL.w, height),
                    size=size, shortcut=shortcut)

    def begin(self, state, *, title=None, place=None):
        self.reset_buttons()
        self.canvas.fill(GREY)
        inset(self.canvas, FIELD, "black")
        pygame.draw.line(self.canvas, (35, 35, 40), (1059, 0), (1059, 1007), 6)
        pygame.draw.line(self.canvas, (157, 157, 160), (1064, 0), (1064, 1007), 4)
        pygame.draw.line(self.canvas, (36, 36, 39), (1066, 605), (1343, 605), 4)
        flight = state.flight
        if place is None:
            place = flight.system if flight.system not in BY_NAME else flight.orbit or ""
            if state.location == SPACE:
                place = coordinates(state.travel.point)
        for rect, title in ((pygame.Rect(FIELD.x, 2, 716, 34), title or state.location),
                            (pygame.Rect(FIELD.right - 240, 2, 240, 34), place)):
            inset(self.canvas, rect, BLUE)
            self.text(title, rect.center, 41, LILAC, rect.w - 8)
        self.flagship_status(state, STATUS.center)

    def flagship_status(self, state, center, width=STATUS.w):
        equipment = state.equipment
        key = (state.captain_name, state.flagship_name, state.day, state.crew, state.fuel, state.resource_units,
               state.landers, sum(state.cargo), tuple(equipment.modules), tuple(equipment.drives),
               tuple(equipment.jets), state.escort_formation, width)
        if self.status_key != key:
            panel = self.build_status(state)
            self.status = pygame.transform.smoothscale_by(panel, width / STATUS.w)
            self.status_key = key
        self.canvas.blit(self.status, self.status.get_rect(center=center))

    def escort_icon(self, name, scale, highlighted=False):
        radius = round(3 / scale)
        key = name, radius, highlighted
        if key not in self.escort_icons:
            icon = self.art.image("ship." + name.lower() + ".icons").copy()
            icon.fill((255, 255, 255) if highlighted else (76, 84, 100), special_flags=pygame.BLEND_RGB_ADD)
            # Work at twice canvas resolution for a 1.5 screen pixel outline.
            size = tuple(round(side * 42 / max(icon.size)) for side in icon.size)
            layer = pygame.Surface(icon.size, pygame.SRCALPHA)
            layer.blit(icon, (0, 0))
            large = pygame.transform.smoothscale(layer.premul_alpha(), tuple(2 * n for n in size))
            outline = outline_mask(large, radius)
            outline.fill("black", special_flags=pygame.BLEND_RGB_MULT)
            outline.blit(large, (radius, radius), special_flags=pygame.BLEND_PREMULTIPLIED)
            self.escort_icons[key] = pygame.transform.smoothscale_by(outline, .5)
        return self.escort_icons[key]

    def formation(self, equipment, escorts, scale):
        grid = pygame.Surface(FORMATION.size)
        blue = (6, 10, 61)
        for sign in (-1, 1):
            for offset in (54, 83, 112):
                x = grid.width // 2 + sign * offset
                pygame.draw.line(grid, blue, (x, 0), (x, grid.height), 3)
        for y in range(5, grid.height, 29):
            pygame.draw.line(grid, blue, (0, y), (grid.width // 2 - 54, y), 3)
            pygame.draw.line(grid, blue, (grid.width // 2 + 54, y), (grid.width, y), 3)
        # The BETA packs use different scales and bottom margins. Place the
        # equipment on the 4x hull, then crop away the dense baked-in grid.
        key = "graphics.flagshipstatus"
        base = self.art.image(key)
        hull = pygame.transform.smoothscale_by(base, 191 / base.width)
        for i, part in enumerate(equipment.modules):
            if part:
                self.fit_stamp(hull, key, MODULES[part], (96, 320 - 9 * i), 32)
        for slots, index, offset, top in ((equipment.drives, 2, 38, 304),
                                          (equipment.jets, 4, 27, 276)):
            for slot in slots:
                for side in (0, 1):
                    self.fit_stamp(hull, key, index + side,
                                   (96 + (2 * side - 1) * offset, top - 9 * slot), 6)
        top = 139 if base.width == 191 else 137
        body = pygame.transform.smoothscale(hull.subsurface((56, top, 83, 215)), (100, 260))
        rect = body.get_rect(center=grid.get_rect().center)
        border = round(3 / scale)
        grid.fill("black", rect.inflate(border, border))
        grid.blit(body, rect)
        for bay, name in escorts:
            center = escort_rect(bay).move(-FORMATION.x, -FORMATION.y).center
            icon = self.escort_icon(name, scale)
            grid.blit(icon, icon.get_rect(center=center), special_flags=pygame.BLEND_PREMULTIPLIED)
        return grid

    def build_status(self, state):
        # The grid, bay lights and date share the same bevel. Keep the
        # black behind the lights inside the grid's vertical borders.
        panel = pygame.Surface(STATUS.size)
        inset(panel, SHIP_GRID, "black")
        inset(panel, READOUT, (0, 51, 13))
        inset(panel, MOTION, INK)
        panel.fill(DARK_AMBER, FUNDS)
        label(panel, f"{state.resource_units} RU", (FUNDS.right - 4, FUNDS.centery),
              28, GOLD, FUNDS.w - 8, center_ink=True, align="right")
        grid = self.formation(state.equipment, state.escort_formation, self.frame.h / self.canvas.height)
        panel.blit(grid, FORMATION)
        panel.fill(BLUE, (SHIP_GRID.x, SHIP_GRID.y, SHIP_GRID.w, 68))
        storage_bays(panel, state.equipment.storage, sum(state.cargo))
        count = min(10, state.landers)
        for i in range(count):
            self.fit_stamp(panel, "graphics.flagshipstatus", 1, (126 + (2 * i - count + 1) * 10, 116), 18)
        day = date.fromisoformat(state.day)
        for text, y, color, size in (
                ("CAPTAIN", 21, ICE, 37), (state.captain_name, 53, LILAC, 44),
                (state.flagship_name, 94, (255, 160, 55), 44),
                (fuel_text(state.fuel), 146, (255, 97, 80), 38),
                ("CREW", 451, (91, 244, 110), 32), (str(state.crew), 474, (91, 244, 110), 35)):
            label(panel, text, (126, y), size, color, 232)
        label(panel, day.strftime("%b %d %Y").upper(), DATE.center, 28, (113, 255, 126), DATE.w - 6, center_ink=True)
        return panel

    def fit_stamp(self, surface, key, index, center, size, *, outline=0):
        cache_key = key, index, size, outline
        image = self.outlined_icons.get(cache_key) if outline else None
        if image is None:
            image = self.art.image(key, index)
            image = pygame.transform.smoothscale_by(image, size / max(image.size))
            if outline:
                image = self.outlined_icons[cache_key] = outlined(image, outline)
        surface.blit(image, image.get_rect(center=center))
