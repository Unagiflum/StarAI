"""Earth starbase editors. Hit boxes use the native coordinates of each HD pack."""

from functools import cached_property

import pygame

from src import const
from src.UI import menu_keys, ui
from src.UI.training_cue import draw_training_cue, quit_game
from .equipment import FUEL_RESERVE, FUEL_TANK_CAPACITY, MOUNTS, MOUNT_NAMES, PRICES
from .frame import CYAN, GOLD, ICE, INK, MENU_TOP, PANEL, STATUS, WHITE, fuel_text, label, value_size
from .media import load_png
from .starmap import FIELD
from .starbase import FUEL_COST, SHIP_COST, change_crew, change_fuel, crew_cost, trade_module
from .state import ESCORT_CAPACITY


# The green outline of the Modules schematic reaches the frame in both packs.
MODULES_CROPS = {4: (12, 61, 146, 132), 2: (9, 41, 97, 89)}
PART_CROPS = {4: (14, 61, 145, 133), 2: (10, 41, 95, 87)}
FUEL_ART = const.source_path("campaign/art/red-atom.png")
ION_ART = const.source_path("campaign/art/ion-bolt-gun.png")
BUILDABLE = {"Earthling": "Earthling Cruiser"}
PARTS = {"Lander": 0, "Thruster": 1, "Turning jet": 2, "Crew pod": 3,
         "Storage bay": 4, "Fuel tank": 5, "Dynamo": 7, "Ion bolt gun": 9}
GROUPS = ("Thruster", "Turning jet", "Module", "Lander")
SLOTS = (11, 8, 16, 10)
PART_COST = 500  # Thrusters, turning jets and landers.
UP, DOWN, LEFT, RIGHT = menu_keys.DIRECTIONS
LIST_ROWS = 5
ADJUSTMENTS = (("Buy", UP, 1, "↑"), ("Sell", DOWN, -1, "↓"),
               ("Buy bar", RIGHT, 10, "→"), ("Sell bar", LEFT, -10, "←"))
FUEL_ACTIONS = tuple((key, f"{'Buy' if amount > 0 else 'Sell'} {abs(amount)}", arrow)
                     for key, _, amount, arrow in ADJUSTMENTS)
OFFER_TOP = PANEL.bottom - 88
FUEL_GAUGE = pygame.Rect(STATUS.x + 12, STATUS.y + 127, STATUS.w - 24, 38)
# Keep the full click target, but stop the bevel above the first row of escorts.
FUEL_FACE = pygame.Rect(FUEL_GAUGE.topleft, (FUEL_GAUGE.w, 29))
CREW_GAUGE = pygame.Rect(STATUS.x + 64, STATUS.y + 460, STATUS.w - 128, 30)


class Workshop:
    list_key = True

    def __init__(self, state):
        self.state = state
        self.mode = "menu"
        self.focus = 0
        self.note = ""
        self.button_focus = None
        self.list_start = 0
        self.targets = []
        self.now = 0

    def back(self):
        self.note = ""
        if self.mode == "list":
            self.mode = "preview"
            self.focus = self.before_list
            return
        if self.mode == "menu":
            return "exit"
        if self.mode in ("slots", "fuel"):
            self.focus = self.menu.index("Fuel" if self.mode == "fuel" else self.editor)
            self.mode = "menu"
        else:
            self.mode = "slots"
            self.focus = 0

    def click(self, hit):
        """A diagram slot and its priced action share one selection."""
        if isinstance(hit, tuple):
            if self.button_focus is not None and self.slot == hit and self.mode in ("slots", "preview", "list"):
                self.button_focus = None
                return
            self.button_focus = None
            return self.handle(None, hit)

        if self.mode == "menu" and hit in self.menu:
            index = self.menu.index(hit)
            if self.button_focus is not None or index != self.focus:
                self.focus = index
                self.button_focus = None
                return
        elif self.mode == "list" and hit in self.options():
            index = self.options().index(hit)
            if self.button_focus is not None or index != self.focus:
                self.focus = index
                self.button_focus = None
                return
        elif (hit in ("Back", "Fuel gauge", "List", "Preview", "Previous", "Next")
              or self.mode in ("fuel", "crew", "scrap") and hit != "Scrap"):
            if self.button_focus != hit:
                self.button_focus = hit
                return
        elif self.button_focus is not None:
            self.button_focus = None
            return
        return self.handle(None, hit)

    def handle(self, command, hit=None):
        if command == menu_keys.SELECT and self.button_focus is not None:
            command, hit = None, self.button_focus
        if command is not None or hit == "Back":
            self.button_focus = None
        mode = self.mode
        result = self.activate(command, hit)
        if mode != self.mode:
            self.button_focus = None
        return result

    def scroll(self, steps):
        if self.mode in ("fuel", "crew"):
            for _ in range(abs(steps)):
                self.handle(None, "Buy" if steps < 0 else "Sell")
                if self.mode == "scrap" or self.note:
                    break
            return
        if self.mode == "scrap":
            # Only an explicit confirmation can sell the hull.
            if steps < 0:
                self.handle(UP)
            return
        self.button_focus = None
        self.note = ""
        if self.mode == "slots":
            slots = self.slot_order
            self.slot = slots[(slots.index(self.slot) + steps) % len(slots)]
        else:
            choices = self.menu if self.mode == "menu" else self.options()
            self.focus = (self.focus + steps) % len(choices)

    def activate(self, command, hit):
        if command == menu_keys.BACK or hit == "Back":
            return self.back()
        if hit == "Fuel gauge" and "Fuel" in self.menu:
            self.mode = "fuel"
            self.note = ""
            return
        if isinstance(hit, tuple) and hit == self.slot and self.mode in ("slots", "preview", "list"):
            # Both views of a highlighted slot activate the same action as A1.
            # Crew editing and SCRAP have their own explicit controls.
            command, hit = menu_keys.SELECT, None
        elif isinstance(hit, tuple):
            self.slot = hit
            self.mode = "slots"
            self.focus = 0
            self.note = ""
            if not self.empty_slot():
                return
            hit = "Select"
        if self.mode == "slots":
            if command in menu_keys.DIRECTIONS:
                self.move(command)
                self.note = ""
                return
            action = self.slot_action()
            if command != menu_keys.SELECT and hit != action:
                return
            if action == "Select":
                self.note = ""
                self.focus = 0
                self.open_slot()
            else:
                self.transact(action)
            return
        if self.mode == "scrap":
            if command == menu_keys.SELECT or hit == "Scrap":
                self.transact("Scrap")
            elif command in (UP, RIGHT) or hit == "Buy":
                # The last crew member and the hull refund are still pending.
                self.mode = "crew"
            return
        if self.mode in ("fuel", "crew"):
            if command == menu_keys.SELECT:
                return self.back()
            if self.mode == "fuel":
                command = {"page up": RIGHT, "page down": LEFT}.get(command, command)
            for key, direction, amount, _ in ADJUSTMENTS:
                if hit == key or command == direction:
                    if self.mode == "fuel":
                        self.note = change_fuel(self.state, amount)
                    else:
                        self.adjust_crew(amount)
                    break
            return
        if self.mode in ("preview", "list"):
            self.choose_item(command, hit)
            return
        if command in menu_keys.DIRECTIONS:
            self.focus = (self.focus + (-1 if command in (LEFT, UP) else 1)) % len(self.menu)
            return
        if command != menu_keys.SELECT and hit not in self.menu:
            return
        action = hit or self.menu[self.focus]
        self.focus = 0
        self.note = ""
        if action == self.editor:
            self.mode = "slots"
            self.slot = (2, 0)
        elif action == "Fuel":
            self.mode = "fuel"
        elif action == "Back":
            return "exit"

    def choose_item(self, command, hit):
        options = self.options()
        if command == "list":
            hit = "Preview" if self.mode == "list" else "List"
        if hit == "List" and self.mode == "preview" and len(options) > 1:
            self.before_list = self.focus
            self.list_start = min(self.focus // LIST_ROWS * LIST_ROWS, max(0, len(options) - LIST_ROWS))
            self.mode = "list"
            self.note = ""
            return
        if command in menu_keys.DIRECTIONS or hit in ("Previous", "Next"):
            step = -1 if command in (LEFT, UP) or hit == "Previous" else 1
            if self.mode == "list" and len(options) > LIST_ROWS and hit in ("Previous", "Next"):
                pages = (len(options) + LIST_ROWS - 1) // LIST_ROWS
                self.focus = ((self.focus // LIST_ROWS + step) % pages) * LIST_ROWS
            else:
                self.focus = (self.focus + step) % len(options)
            self.note = ""
            return
        if self.mode == "list":
            if hit in options:
                self.focus = options.index(hit)
            elif command != menu_keys.SELECT and hit != "Preview":
                return
            self.mode = "preview"
        elif command == menu_keys.SELECT or hit == options[self.focus] or hit == "Build":
            self.transact(options[self.focus])

    def draw(self, game, background):
        view = game.view
        self.now = view.controls.ticks()
        view.begin(self.state, title=self.title, place="Starbase")
        if self.list_key and "Modules" in self.menu:
            view.controls.hide_keys = view.controls.menu_keys | {pygame.K_l}
        view.button_focus = self.button_focus
        self.targets.clear()
        self.diagram(view, background)
        # Pulse the active control, keeping the corresponding hull position
        # visible as an anchor while choosing an item or changing crew.
        highlight = view.highlight
        for slot, rect in self.targets:
            if self.mode not in ("menu", "fuel") and slot == self.slot:
                active = self.button_focus is None and self.mode in ("slots", "preview")
                pygame.draw.rect(view.canvas, highlight if active else ICE, rect, 3)
                if self.mode == "crew":
                    gauge = CREW_GAUGE if self.index == 0 else pygame.Rect(rect.x, rect.bottom - 38, rect.w, 38)
                    if self.button_focus is None:
                        view.outline(gauge, True)
            elif rect.collidepoint(view.mouse):
                pygame.draw.rect(view.canvas, WHITE, rect, 2)
        if "Fuel" in self.menu:
            view.buttons["Fuel gauge"] = FUEL_GAUGE
            active = self.mode == "fuel"
            hover = FUEL_GAUGE.collidepoint(view.mouse)
            fill = (117, 23, 36) if hover and not active else (82, 10, 22)
            ui.draw_embossed(view.canvas, FUEL_FACE, fill, 3, pressed=active)
            view.outline(FUEL_FACE, self.button_focus == "Fuel gauge" or active and self.button_focus is None)
            label(view.canvas, fuel_text(self.state.fuel), FUEL_FACE.center, 38,
                  (255, 128, 111), FUEL_FACE.w - 14, center_ink=True)
        view.canvas.fill(INK, PANEL)
        if self.mode == "menu":
            self.menu_panel(view)
            for i, name in enumerate(self.menu):
                view.button(name, name, PANEL.bottom - (len(self.menu) - i) * 44, i == self.focus)
        else:
            size = self.controls(view)
            view.button("Back", "Back", PANEL.bottom - 44, size=size)
        if self.mode == "slots" and self.button_focus is None:
            view.focus_at(dict(self.targets)[self.slot].center)
        if self.note:
            bar = pygame.Rect(FIELD.x, FIELD.top, FIELD.w, 47)
            view.canvas.fill(INK, bar)
            view.text(self.note, bar.center, 35, GOLD, bar.w - 12)
        view.present()

    def offer(self, view, key, label, cost, size, *, width_scale=1):
        view.button(key, label, OFFER_TOP, True, size=size, value=cost, width_scale=width_scale)
        return size

    def arrows(self, view, top, size):
        side = 44
        view.button("Previous", "←", top, rect=pygame.Rect(PANEL.left, top, side, 44), size=size)
        view.button("Next", "→", top, rect=pygame.Rect(PANEL.right - side, top, side, 44), size=size)
        return side

    def hit(self, point, view):
        for slot, rect in self.targets:
            if rect.collidepoint(point):
                return slot
        return next((name for name, rect in view.buttons.items() if rect.collidepoint(point)), None)

    def _control_state(self):
        # Selling changes the action on the same slot without moving focus.
        action = self.slot_action() if self.mode == "slots" else None
        price = self.focus if self.mode == "preview" else None
        return self.mode, self.slot, price, action

    def run(self, game, background):
        clock = pygame.time.Clock()
        self.list_key = pygame.K_l not in game.keys
        held = None
        focused = True
        while True:
            self.draw(game, background)
            draw_training_cue(game.screen)
            pygame.display.flip()
            clock.tick(30)
            now = game.view.controls.ticks()
            controls_current = True
            diagram_current = True
            for event in game.view.controls.events(game.sounds):
                hit = command = None
                if event.type == pygame.QUIT:
                    quit_game(game.screen, game.sounds)
                elif event.type == pygame.WINDOWFOCUSLOST:
                    held = None
                    # Pause also emits a release event after returning to the game.
                    focused = pygame.display.get_init() and pygame.key.get_focused()
                    continue
                elif event.type == pygame.WINDOWFOCUSGAINED:
                    focused = True
                    continue
                elif event.type == pygame.KEYUP and held and event.key == held[0]:
                    held = None
                    continue
                elif menu_keys.back_click(event):
                    command = menu_keys.BACK
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    hit = self.hit(game.view.local(event.pos), game.view)
                    if hit is None:
                        continue
                    if isinstance(hit, tuple):
                        if not diagram_current:
                            continue
                    elif not controls_current and hit not in ("Back", "Fuel gauge"):
                        continue
                elif event.type == pygame.MOUSEWHEEL and event.y:
                    # Never spend or dismiss on momentum from the opening event batch.
                    if not focused or (not controls_current and self.mode in ("fuel", "crew", "scrap")):
                        continue
                    held = None
                    before = self._control_state()
                    self.scroll(-event.y)
                    if before != self._control_state():
                        controls_current = diagram_current = False
                    continue
                elif event.type == pygame.KEYDOWN:
                    if getattr(event, "repeat", False):
                        continue
                    command = game.keys.get(event.key, (None, None))[1]
                    if not command and event.key in (pygame.K_PAGEUP, pygame.K_KP9):
                        command = "page up"
                    elif not command and event.key in (pygame.K_PAGEDOWN, pygame.K_KP3):
                        command = "page down"
                    elif self.list_key and event.key == pygame.K_l and "Modules" in self.menu:
                        command = "list"
                else:
                    continue
                held = None
                if event.type == pygame.KEYDOWN and command in menu_keys.DIRECTIONS:
                    held = event.key, command, self.mode
                    repeat_at = now + 400
                before = self._control_state()
                selecting = isinstance(hit, tuple) and (self.mode in ("menu", "fuel") or hit != self.slot)
                result = self.click(hit) if hit is not None else self.handle(command)
                if result == "exit":
                    return False
                # Never use an old button for a new selection. Keep reading
                # events for releases, Back and rapid clicks on stable controls.
                if before != self._control_state():
                    controls_current = False
                    diagram_current = selecting or (isinstance(hit, tuple) and self.mode == "preview")
            # Repeat movement and unit changes only within the original
            # mode. Holding Down can never confirm scrapping an escort.
            if held and self.mode == held[2] and now >= repeat_at:
                self.handle(held[1])
                repeat_at = now + 80

    def plate(self, view, image, area, targets):
        dest = image.get_rect().fit(area)
        view.canvas.blit(pygame.transform.smoothscale(image, dest.size), dest)
        for slot, rect in targets:
            # Shared edges must round to the same pixel at both scales.
            left = round(rect.left * dest.w / image.width)
            top = round(rect.top * dest.h / image.height)
            right = round(rect.right * dest.w / image.width)
            bottom = round(rect.bottom * dest.h / image.height)
            self.targets.append((slot, pygame.Rect(dest.x + left, dest.y + top, right - left, bottom - top)))


class Outfit(Workshop):
    title = "Outfit Starship"
    editor = "Modules"
    menu = ("Fuel", "Modules", "Back")
    slot = (2, 0)
    slot_order = tuple((group, i) for group, count in enumerate(SLOTS) for i in range(count))

    def menu_panel(self, view):
        view.menu_title("Outfit")
        self.menu_picture(view, self.menu[self.focus])

    def menu_picture(self, view, name):
        # Both the entry menu and the fuel editor reserve three button rows.
        area = pygame.Rect(PANEL.left, MENU_TOP, PANEL.w, PANEL.bottom - len(self.menu) * 44 - MENU_TOP)
        if name == "Fuel":
            view.file_picture(FUEL_ART, area, (145, 180, 960, 860))
        elif name == "Modules":
            view.canvas.fill("black", area)
            view.picture("graphics.playmenu", 22, area.inflate(0, -10), MODULES_CROPS[view.art.content.scale])

    @cached_property
    def fuel_button_size(self):
        return value_size(((text, arrow) for _, text, arrow in FUEL_ACTIONS), width=PANEL.w // 2)

    def move(self, command):
        group, i = self.slot
        if command in (UP, DOWN):
            self.slot = ((group + (1 if command == DOWN else -1)) % 4, 0)
        else:
            self.slot = (group, (i + (1 if command == RIGHT else -1)) % SLOTS[group])

    def installed(self):
        group, i = self.slot
        e = self.state.equipment
        if group == 2:
            return e.modules[i]
        occupied = i < self.state.landers if group == 3 else i in (e.drives, e.jets)[group]
        return GROUPS[group] if occupied else ""

    def empty_slot(self):
        return not self.installed()

    def slot_action(self):
        return "Sell" if self.installed() else "Select"

    def open_slot(self):
        self.mode = "preview"

    def options(self):
        group, i = self.slot
        if group != 2:
            return (GROUPS[group],)
        return tuple(p for p in PRICES if p != "Ion bolt gun" or i in MOUNTS)

    def transact(self, action):
        s = self.state
        group, i = self.slot
        buying = action != "Sell"
        if group == 2:
            self.note = trade_module(s, i, action if buying else "")
        elif buying and s.resource_units < PART_COST:
            self.note = "Insufficient RU."
        else:
            delta = 1 if buying else -1
            if group == 3:
                s.landers += delta
                # Landers fill from the left. Follow the bay that changed.
                self.slot = group, s.landers - 1 if buying else s.landers
            else:
                slots = (s.equipment.drives, s.equipment.jets)[group]
                if buying:
                    slots.append(i)
                else:
                    slots.remove(i)
            s.resource_units -= PART_COST * delta
            self.note = ""
        if not self.note:
            self.mode = "slots"
            self.focus = 0

    @cached_property
    def action_size(self):
        return value_size((part.title(), f"{PRICES.get(part, PART_COST):,}RU") for part in PARTS)

    @cached_property
    def sale_width(self):
        # Use one condensed width for every refund. Keep the same letter
        # height as the purchase and list rows even at the smallest resolution.
        size = value_size(((f"Sell {p.title()}", f"+{PRICES.get(p, PART_COST):,}RU") for p in PARTS),
                          maximum=self.action_size)
        return size / self.action_size

    def equipment_offer(self, view, part, *, selling=False):
        # Reserve the selector row after installation so the artwork stays put.
        top = MENU_TOP + (44 if len(self.options()) > 1 else 0)
        area = pygame.Rect(PANEL.left, top, PANEL.w, OFFER_TOP - top)
        if part == "Ion bolt gun":
            # Centre the complete housing with a narrow black margin.
            view.file_picture(ION_ART, area, (11, 16, 1220, 1220))
        else:
            # The drive artwork runs off the bottom edge. Keep it flush with
            # the action and let the black sky above absorb any extra height.
            view.picture("graphics.modulesmenu", PARTS[part], area, PART_CROPS[view.art.content.scale],
                         bottom=part in ("Thruster", "Turning jet", "Lander"))
        cost = f"{PRICES.get(part, PART_COST):,}RU"
        if selling:
            return self.offer(view, "Sell", f"Sell {part.title()}", "+" + cost, self.action_size,
                              width_scale=self.sale_width)
        return self.offer(view, part, part.title(), cost, self.action_size)

    def picker(self, view):
        options = self.options()
        top = MENU_TOP
        listing = self.mode == "list"
        size = self.action_size
        if len(options) > 1:
            side = self.arrows(view, top, size)
            label = "Preview" if listing else "List"
            rect = pygame.Rect(PANEL.left + side, top, PANEL.w - 2 * side, 44)
            view.button(label, label, top, rect=rect, size=size,
                        shortcut="[L]" if self.list_key else None)
            top += 44
        if listing:
            if not self.list_start <= self.focus < self.list_start + LIST_ROWS:
                self.list_start = min(self.focus // LIST_ROWS * LIST_ROWS, max(0, len(options) - LIST_ROWS))
            start = self.list_start
            height = (PANEL.bottom - 44 - top) // LIST_ROWS
            for row, part in enumerate(options[start:start + LIST_ROWS]):
                rect = pygame.Rect(PANEL.left, top + row * height, PANEL.w, height)
                view.button(part, part.title(), rect.y, self.focus == start + row, rect=rect,
                            size=size, value=f"{PRICES[part]:,}RU")
            return size
        return self.equipment_offer(view, options[self.focus])

    def controls(self, view):
        if self.mode == "fuel":
            view.menu_title(f"Fuel: {FUEL_COST} RU")
            self.menu_picture(view, "Fuel")
            width = PANEL.w // 2
            for i, (key, text, arrow) in enumerate(FUEL_ACTIONS):
                row, col = divmod(i, 2)
                rect = pygame.Rect(PANEL.left + col * width, PANEL.bottom - (3 - row) * 44, width, 44)
                view.button(key, text, rect.y, rect=rect, shortcut=arrow, size=self.fuel_button_size)
            return 39
        group, i = self.slot
        title = MOUNT_NAMES.get(i) if group == 2 else None
        view.menu_title(title or f"{GROUPS[group]} {i+1}")
        if self.mode in ("preview", "list"):
            return self.picker(view)
        part = self.installed()
        if part:
            return self.equipment_offer(view, part, selling=True)
        view.text("Empty", (PANEL.centerx, MENU_TOP + 123), 36, ICE)
        view.button("Select", "Install...", OFFER_TOP, True, size=self.action_size)
        return self.action_size

    def stats(self, view):
        # Display units follow DrawFlagshipStats in sis.c.
        e = self.state.equipment
        readings = (("Maximum velocity", str((10 + 2 * len(e.drives)) * 4)),
                    ("Turning rate", str(18 - e.turn_wait)),
                    ("Combat energy", f"{24 / (1 + e.energy_wait):.1f}"),
                    ("Maximum fuel", f"{e.fuel_capacity / 100:.2f}"))
        for row, ((slot, mount), (name, value)) in enumerate(zip(MOUNT_NAMES.items(), readings)):
            y = FIELD.bottom - 136 + 36 * row
            part = "Gun" if e.modules[slot] == "Ion bolt gun" else "None"
            view.text(mount, (FIELD.x + 152, y), 36, ICE, 142, align="right")
            view.text(part, (FIELD.x + 175, y), 36, WHITE, 156, align="left")
            view.text(name, (FIELD.right - 182, y), 36, CYAN, 411, align="right")
            view.text(value, (FIELD.right - 20, y), 36, WHITE, 152, align="right")

    def diagram(self, view, background):
        picture = background.copy()
        large = view.art.content.scale == 4
        e = self.state.equipment
        key = "graphics.outfitmodules"
        x, step, top, height = (123, 47, 527, 145) if large else (57, 22, 248, 68)
        targets = []
        # GetFuelTankForFuelUnit fills tanks from the bow after the reserve.
        fuel = self.state.fuel - FUEL_RESERVE
        for i in reversed(range(len(e.modules))):
            part = e.modules[i]
            left = x + step * i
            side = pygame.Rect(left, 60 if large else 28, step, 121 if large else 57)
            targets.extend([((2, i), side), ((2, i), pygame.Rect(left, top, step, height))])
            if part:
                index = PARTS[part]
                picture.blit(view.art.image(key, index), (left, top))
                piece = view.art.image(key, index + 25)
                y = side.centery - piece.get_bounding_rect().centery
                picture.blit(piece, (left, y))
                if part == "Fuel tank":
                    # Five ten-unit bars inside the window on the side sprite.
                    x0, bottom, width, pitch = (17, 98, 15, 3) if large else (8, 46, 6, 1)
                    for bar in range(5):
                        color = (160 + 23 * bar, 24, 0) if fuel > bar * (FUEL_TANK_CAPACITY // 5) else (64, 0, 0)
                        picture.fill(color, (left + x0, y + bottom - (bar + 1) * pitch, width, max(1, pitch - 1)))
                    fuel -= FUEL_TANK_CAPACITY
        # The sprites span both views. Split the space between the jets
        # and thrusters at the midpoint of each pair of rows.
        if large:
            pitch = 46
            rows = (((270, 310), (402, 439), (757, 794)), ((238, 270), (439, 471), (711, 757)))
        else:
            pitch = 21
            rows = (((126, 146), (188, 205), (356, 372)), ((112, 126), (205, 220), (336, 356)))
        for group, slots in enumerate((e.drives, e.jets)):
            piece = view.art.image(key, group + 1)
            start = (232, 366)[group] if large else (108, 172)[group]
            y = (272, 255)[group] if large else (127, 120)[group]
            for i in range(SLOTS[group]):
                left = start + i * pitch
                if i in slots:
                    picture.blit(piece, (left, y))
                cx = left + piece.width // 2
                for upper, lower in rows[group]:
                    rect = pygame.Rect(cx - pitch // 2, upper, pitch, lower - upper)
                    targets.append(((group, i), rect))
        for i in range(SLOTS[3]):
            rect = pygame.Rect(210 + i * 60, 332, 52, 60) if large else pygame.Rect(97 + i * 28, 156, 25, 28)
            targets.append(((3, i), rect))
            if i < self.state.landers:
                piece = view.art.image(key, 0)
                picture.blit(piece, piece.get_rect(center=rect.center))
        self.plate(view, picture, (FIELD.x, FIELD.y + 17, FIELD.w, FIELD.h - 176), targets)
        view.text(f"Flagship {self.state.flagship_name}", (FIELD.centerx, FIELD.top + 26), 45, ICE, FIELD.w - 30)
        self.stats(view)


class Shipyard(Workshop):
    title = "Shipyard"
    editor = "Crew & Ships"
    menu = (editor, "Back")
    slot = (2, 0)  # DMS_MoveCursor treats the flagship as the third row.

    @property
    def slot_order(self):
        return ((2, self.slot[1]), *(divmod(i, 6) for i in range(12)))

    def __init__(self, state):
        super().__init__(state)
        self.door = None
        self.lines = None

    @property
    def bays(self):
        return [ship["bay"] for ship in self.state.escorts]

    def run(self, game, background):
        # Preserve the indexed PNG for animatePowerLines. Converting to
        # true colour in Art.image would lose the eight cycling indices.
        art = game.view.art
        path, (x, y) = art.frame_info("graphics.shipyard", 24)
        _, (bx, by) = art.frame_info("graphics.shipyard", 0)
        self.lines = load_png(art.content, path)
        self.line_offset = int(bx) - int(x), int(by) - int(y)
        return super().run(game, background)

    def draw_doors(self, view):
        bay, _, start = self.door
        rect = self.targets[bay + 1][1]
        # ShowCombatShip moves each half by one classic pixel per 24 Hz
        # frame. Keep input live and restrict the animation to this bay.
        step = min(17, (self.now - start) * 24 // 1000)
        opening = bay in self.bays
        offset = round(rect.w * (step if opening else 17 - step) / 34)
        clip = view.canvas.get_clip()
        view.canvas.set_clip(rect)
        for index, x in ((1, rect.left - offset), (2, rect.centerx + offset)):
            door = view.art.image("graphics.shipyard", index)
            image = pygame.transform.smoothscale(door, ((rect.w + 1) // 2, rect.h))
            view.canvas.blit(image, (x, rect.y))
        view.canvas.set_clip(clip)

    @property
    def index(self):
        row, col = self.slot
        if row == 2:
            return 0
        bay = row * 6 + col
        bays = self.bays
        return bays.index(bay) + 1 if bay in bays else None

    def move(self, command):
        row, col = self.slot
        if command in (UP, DOWN):
            row = (row + (1 if command == DOWN else -1)) % 3
        elif row != 2:
            col = (col + (1 if command == RIGHT else -1)) % 6
        self.slot = row, col

    def menu_panel(self, view):
        view.menu_title(self.title)

    def empty_slot(self):
        return self.index is None

    def slot_action(self):
        return "Select"

    def open_slot(self):
        self.mode = "preview" if self.index is None else "crew"

    def options(self):
        return tuple(BUILDABLE)

    def adjust_crew(self, delta):
        # Price each berth separately, including when crossing the hire
        # threshold. Leave the final escort dismissal pending until A1.
        index = self.index
        step = 1 if delta > 0 else -1
        self.note = ""
        for i in range(abs(delta)):
            if index and step < 0 and self.state.escorts[index - 1]["crew"] == 1:
                self.mode = "scrap"
                return
            error = change_crew(self.state, index, step)
            if error:
                if not i:
                    self.note = error
                return

    def transact(self, action):
        if action in BUILDABLE:
            if self.state.resource_units < SHIP_COST[action]:
                self.note = "Insufficient RU."
                return
            self.state.resource_units -= SHIP_COST[action]
            bay = 6 * self.slot[0] + self.slot[1]
            self.state.escorts.append({"ship": action, "crew": 1, "bay": bay})
            self.door = bay, action, self.now
            self.mode = "crew"
            self.note = ""
        elif action == "Scrap":
            index = self.index
            ship = self.state.escorts[index - 1]
            self.door = ship["bay"], ship["ship"], self.now
            change_crew(self.state, index, -1)
            self.note = ""
            self.mode = "slots"

    def controls(self, view):
        if self.mode == "preview":
            options = self.options()
            name = options[self.focus]
            size = value_size(("Build", f"{SHIP_COST[ship]:,} RU") for ship in options)
            view.menu_title(BUILDABLE[name])
            top = MENU_TOP
            if len(options) > 1:
                self.arrows(view, top, size)
                top += 44
            area = pygame.Rect(PANEL.left, top, PANEL.w, OFFER_TOP - top)
            view.picture("ship." + name.lower() + ".icons", 1, area)
            return self.offer(view, "Build", "Build", f"{SHIP_COST[name]:,} RU", size)
        if self.mode == "crew":
            self.menu_panel(view)
            # The former Build / Edit crew target stays non-interactive.
            view.text(f"Crew: {crew_cost(self.state, 1)} RU", (PANEL.centerx, OFFER_TOP + 22), 39, GOLD, PANEL.w - 16)
            for i, (key, _, amount, arrow) in enumerate(ADJUSTMENTS):
                text = f"{'Hire' if amount > 0 else 'Dismiss'} {abs(amount)}"
                view.button(key, text, PANEL.bottom - (6 - i) * 44, shortcut=arrow)
            return 39
        self.menu_panel(view)
        if self.mode == "scrap":
            name = self.state.escorts[self.index - 1]["ship"]
            size = value_size(("Scrap", f"+{price:,} RU") for price in SHIP_COST.values())
            # A second click on Dismiss 10 must never sell the ship.
            view.button("Scrap", "Scrap", PANEL.bottom - 7 * 44, True, size=size, value=f"+{SHIP_COST[name]:,} RU")
            view.button("Buy", "Hire 1", PANEL.bottom - 6 * 44, shortcut="↑", size=size)
            return size
        view.button("Select", "Build..." if self.index is None else "Edit crew", OFFER_TOP, True)
        return 39

    def diagram(self, view, background):
        large = view.art.content.scale == 4
        blueprint = view.art.image("graphics.blueprints", 22).copy()
        e = self.state.equipment
        pods = []
        for i, part in enumerate(e.modules):
            # The empty sections connect the bow and stern of the blueprint.
            piece = view.art.image("graphics.blueprints", PARTS[part] - 1 if part else 21)
            center = (144 + 47 * i, 91) if large else (68 + 22 * i, 43)
            blueprint.blit(piece, piece.get_rect(center=center))
            if part == "Crew pod":
                pods.append(center)
        for j, group in enumerate((e.drives, e.jets)):
            for i in group:
                piece = view.art.image("graphics.blueprints", j)
                if large:
                    pos = (232 + i * 46, 211) if j == 0 else (374 + i * 46, 193)
                else:
                    pos = (106 + i * 21, 99) if j == 0 else (174 + i * 21, 91)
                blueprint.blit(piece, pos)
        blueprint.fill((37, 77, 0), special_flags=pygame.BLEND_RGB_ADD)
        pitch = 8 if large else 4
        for i in range(min(self.state.crew, len(pods) * 50)):
            x, y = pods[i // 50]
            dot = pygame.Rect(0, 0, pitch // 2, pitch // 2)
            dot.center = x + (i % 5 - 2) * pitch, y + (6 - i % 50 // 5) * pitch
            blueprint.fill((42, 252, 87), dot)
        picture = background.copy()
        if self.lines is not None:
            # hangar.ct rotates these eight orange entries at 15 fps.
            phase = self.now * 15 // 1000
            for i, green in enumerate((136, 80, 24, 80, 136, 184, 240, 184)):
                self.lines.set_palette_at(224 + (i + phase) % 8, (248, green, 0))
            picture.blit(self.lines, self.line_offset)
        if self.door and self.now - self.door[2] >= 750:
            self.door = None
        deck = pygame.Rect(FIELD.x, 0, FIELD.w, round(FIELD.w * picture.height / picture.width))
        deck.bottom = FIELD.bottom
        self.plate(view, blueprint, (FIELD.x + 8, FIELD.y, FIELD.w - 16, deck.y - FIELD.y),
                   [((2, self.slot[1]), blueprint.get_rect())])
        if large:
            left, right, step, top, gap, width, height = 4, 579, 168, 54, 338, 156, 168
        else:
            left, right, step, top, gap, width, height = 2, 269, 78, 20, 169, 72, 78
        targets = []
        occupied = dict(self.state.escort_formation)
        for i in range(12):
            row, col = divmod(i, 6)
            x = (left if col < 3 else right) + step * (col % 3)
            bay = pygame.Rect(x, top + row * gap, width, height)
            targets.append(((row, col), bay))
            if i in occupied:
                name = occupied[i]
            elif self.door and self.door[0] == i:
                name = self.door[1]
            else:
                continue
            picture.fill("black", bay)
            pygame.draw.rect(picture, (99, 100, 110), bay, 3 if large else 2)
            icon = view.art.image("ship." + name.lower() + ".icons", 1)
            area = bay.inflate(-6, -6)
            area.h -= height // 5
            rect = icon.get_rect().fit(area)
            picture.blit(pygame.transform.smoothscale(icon, rect.size), rect)
        self.plate(view, picture, deck, targets)
        for i, ship in enumerate(self.state.escorts):
            rect = self.targets[1 + ship["bay"]][1]
            crew, capacity = ship["crew"], ESCORT_CAPACITY[ship["ship"]]
            count = str(crew) if crew == capacity else f"{crew}/{capacity}"
            scrap = self.mode == "scrap" and self.index == i + 1
            view.text("SCRAP" if scrap else count, (rect.centerx, rect.bottom - 19), 39,
                      (255, 82, 72) if scrap else (73, 249, 96), rect.width - 10)
        if self.door:
            self.draw_doors(view)
