"""Earth starbase editors. Hit boxes use the native coordinates of each HD pack."""

import pygame

from src.UI import menu_keys
from src.UI.training_cue import draw_training_cue, quit_game
from .equipment import FUEL_RESERVE, FUEL_TANK_CAPACITY, MOUNTS, MOUNT_NAMES, PRICES
from .frame import CYAN, GOLD, ICE, INK, MENU_TOP, MINT, PANEL, STATUS, WHITE, menu_size
from .media import load_png
from .starmap import FIELD
from .starbase import SHIP_COST, change_crew, change_fuel, crew_cost, trade_module
from .state import ESCORT_CAPACITY


MENU_ICONS = {"Fuel": 21, "Modules": 22, "Exit": 24}
PARTS = {"Lander": 0, "Thruster": 1, "Turning jet": 2, "Crew pod": 3,
         "Storage bay": 4, "Fuel tank": 5, "Dynamo": 7, "Ion bolt gun": 9}
GROUPS = ("Thruster", "Turning jet", "Module", "Lander")
SLOTS = (11, 8, 16, 10)
PART_COST = 500  # Thrusters, turning jets and landers.
UP, DOWN, LEFT, RIGHT = menu_keys.DIRECTIONS
LIST_ROWS = 5
FUEL_GAUGE = pygame.Rect(STATUS.x + 12, STATUS.y + 127, STATUS.w - 24, 38)
CREW_GAUGE = pygame.Rect(STATUS.x + 64, STATUS.y + 460, STATUS.w - 128, 30)


class Workshop:
    menu = ()

    def __init__(self, state):
        self.state = state
        self.mode = "menu" if self.menu else "slots"
        self.focus = 0
        self.note = ""
        self.targets = []
        self.now = 0

    def back(self):
        self.note = ""
        if self.mode == "list":
            self.mode = "preview"
            self.focus = self.before_list
            return
        if self.mode == "menu" or (self.mode == "slots" and not self.menu):
            return "exit"
        if self.mode in ("slots", "fuel"):
            self.focus = self.menu.index("Fuel" if self.mode == "fuel" else self.editor)
            self.mode = "menu"
        else:
            self.mode = "slots"
            self.focus = 0

    def handle(self, command, hit=None):
        if command == menu_keys.BACK or hit == "Back":
            return self.back()
        if hit == "Fuel gauge" and self.menu:
            self.mode = "fuel"
            self.note = ""
            return
        if isinstance(hit, tuple):
            # A diagram click can open an editor but only the priced
            # action or keyboard Select can spend or refund RU.
            self.slot = hit
            self.mode = "slots"
            self.focus = 0
            self.note = ""
            hit = "Select"
        if self.mode == "slots":
            if command in menu_keys.DIRECTIONS:
                self.move(command)
                self.note = ""
                return
            action, _ = self.slot_button()
            if command != menu_keys.SELECT and hit != action:
                return
            if action == "Select":
                self.note = ""
                self.focus = 0
                self.open_slot()
            else:
                self.transact(action)
            return
        if self.mode in ("fuel", "crew"):
            if command == menu_keys.SELECT:
                return self.back()
            amount = {UP: 1, DOWN: -1, RIGHT: 10, LEFT: -10,
                      "page up": 10, "page down": -10}.get(command, 0)
            if hit:
                amount = {"Buy": 1, "Sell": -1, "Buy bar": 10, "Sell bar": -10}.get(hit, 0)
            if amount:
                if self.mode == "fuel":
                    self.note = change_fuel(self.state, amount)
                elif abs(amount) == 1:
                    self.adjust_crew(amount)
            return
        if self.mode == "scrap":
            if command == menu_keys.SELECT or hit == "Scrap":
                self.transact("Scrap")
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
        elif action == "Exit":
            return "exit"

    def choose_item(self, command, hit):
        options = self.options()
        if hit == "List" and self.mode == "preview" and len(options) > 1:
            self.before_list = self.focus
            self.mode = "list"
            self.note = ""
            return
        if command in menu_keys.DIRECTIONS or hit in ("Previous", "Next"):
            step = -1 if command in (LEFT, UP) or hit == "Previous" else 1
            if self.mode == "list" and hit in ("Previous", "Next"):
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
        elif command == menu_keys.SELECT or hit == options[self.focus]:
            self.transact(options[self.focus])

    def draw(self, game, background):
        view = game.view
        self.now = view.controls.ticks()
        view.begin(self.state, title=self.title, place="Starbase")
        self.targets.clear()
        self.diagram(view, background)
        # Pulse the active control, keeping the corresponding hull position
        # visible as an anchor while choosing an item or changing crew.
        highlight = GOLD if self.now % 700 < 450 else (255, 164, 56)
        for slot, rect in self.targets:
            if self.mode not in ("menu", "fuel") and slot == self.slot:
                pygame.draw.rect(view.canvas, ICE if self.mode == "crew" else highlight, rect, 3)
                if self.mode == "crew":
                    gauge = CREW_GAUGE if self.index == 0 else pygame.Rect(rect.x, rect.bottom - 38, rect.w, 38)
                    pygame.draw.rect(view.canvas, highlight, gauge, 3)
            elif rect.collidepoint(view.mouse):
                pygame.draw.rect(view.canvas, ICE, rect, 2)
        if self.menu:
            view.buttons["Fuel gauge"] = FUEL_GAUGE
            if self.mode == "fuel" or FUEL_GAUGE.collidepoint(view.mouse):
                pygame.draw.rect(view.canvas, highlight if self.mode == "fuel" else ICE, FUEL_GAUGE, 3)
        view.canvas.fill(INK, PANEL)
        if self.mode == "menu":
            view.menu_title("Outfit")
            view.stamp("graphics.playmenu", MENU_ICONS[self.menu[self.focus]], (PANEL.centerx, 755), 170)
            for i, name in enumerate(self.menu):
                view.button(name, name, PANEL.bottom - (len(self.menu) - i) * 44, i == self.focus)
        else:
            size = self.controls(view)
            view.button("Back", "Back", PANEL.bottom - 44, size=size)
        if self.note:
            bar = pygame.Rect(FIELD.x, FIELD.top, FIELD.w, 47)
            view.canvas.fill(INK, bar)
            view.text(self.note, bar.center, 35, GOLD, bar.w - 12)
        view.present()

    def actions(self, view, entries, selected=None):
        size = menu_size([label for _, label in entries] + ["Back"])
        top = PANEL.bottom - 44 * (len(entries) + 1)
        for i, (key, label) in enumerate(entries):
            view.button(key, label, top + 44 * i, selected == i, size=size)
        return size

    def offer(self, view, key, verb, price, art, index, top=MENU_TOP):
        # Cover just the bottom edge of the framed HD picture with the
        # priced action. Leave the printed name at the top unobstructed.
        height = PANEL.bottom - 44 - top - (24 if art == "graphics.modulesmenu" else 54)
        view.stamp(art, index, (PANEL.centerx, top + height // 2), height)
        cost = f"{price:,} RU"
        size = menu_size([f"{verb}   {cost}"])
        view.button(key, verb, PANEL.bottom - 88, True, size=size, price=cost)
        return size

    def hit(self, point, view):
        for slot, rect in self.targets:
            if rect.collidepoint(point):
                return slot
        return next((name for name, rect in view.buttons.items() if rect.collidepoint(point)), None)

    def run(self, game, background):
        clock = pygame.time.Clock()
        held = None
        while True:
            self.draw(game, background)
            draw_training_cue(game.screen)
            pygame.display.flip()
            clock.tick(30)
            now = game.view.controls.ticks()
            for event in game.view.controls.events(game.sounds):
                hit = command = None
                if event.type == pygame.QUIT:
                    quit_game(game.screen, game.sounds)
                elif event.type == pygame.WINDOWFOCUSLOST or (
                        event.type == pygame.KEYUP and held and event.key == held[0]):
                    held = None
                    continue
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    hit = self.hit(game.view.local(event.pos), game.view)
                elif event.type == pygame.MOUSEWHEEL and event.y:
                    command = UP if event.y > 0 else DOWN
                elif event.type == pygame.KEYDOWN:
                    if getattr(event, "repeat", False):
                        continue
                    command = game.keys.get(event.key, (None, None))[1]
                    if not command and event.key in (pygame.K_PAGEUP, pygame.K_KP9):
                        command = "page up"
                    elif not command and event.key in (pygame.K_PAGEDOWN, pygame.K_KP3):
                        command = "page down"
                else:
                    continue
                held = None
                if event.type == pygame.KEYDOWN and command in menu_keys.DIRECTIONS:
                    held = event.key, command, self.mode
                    repeat_at = now + 400
                result = self.handle(command, hit)
                if result == "exit":
                    return False
                if hit or result:
                    break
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
    menu = ("Fuel", "Modules", "Exit")
    slot = (2, 0)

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

    def slot_button(self):
        old = self.installed()
        if old:
            return "Sell", f"Sell   +{PRICES.get(old, PART_COST):,} RU"
        return "Select", "Install..."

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

    def picker(self, view):
        options = self.options()
        top = MENU_TOP
        if len(options) > 1:
            listing = self.mode == "list"
            side = 0 if listing and len(options) <= LIST_ROWS else 56
            if side:
                view.button("Previous", "←", top, rect=pygame.Rect(PANEL.left, top, side, 44))
                view.button("Next", "→", top, rect=pygame.Rect(PANEL.right - side, top, side, 44))
            label = "Preview" if listing else "List"
            view.button(label, label, top, rect=pygame.Rect(PANEL.left + side, top, PANEL.w - 2 * side, 44))
            top += 44
        if self.mode == "list":
            start = self.focus // LIST_ROWS * LIST_ROWS
            size = menu_size([f"{p} {PRICES[p]:,} RU" for p in options], width=PANEL.w - 4)
            height = (PANEL.bottom - 44 - top) // LIST_ROWS
            for row, part in enumerate(options[start:start + LIST_ROWS]):
                rect = pygame.Rect(PANEL.left, top + row * height, PANEL.w, height)
                view.button(part, part, rect.y, self.focus == start + row, rect=rect,
                            size=size, price=f"{PRICES[part]:,} RU")
            return size
        part = options[self.focus]
        return self.offer(view, part, "Install", PRICES.get(part, PART_COST),
                          "graphics.modulesmenu", PARTS[part], top)

    def controls(self, view):
        x = PANEL.centerx
        if self.mode == "fuel":
            view.menu_title("Fuel")
            view.stamp("graphics.playmenu", 21, (x, MENU_TOP + 36), 70)
            view.text("20 RU per unit", (x, MENU_TOP + 91), 32, MINT)
            return self.actions(view, (("Buy", "Buy 1"), ("Sell", "Sell 1"),
                                       ("Buy bar", "Buy up to 10"), ("Sell bar", "Sell up to 10")))
        group, i = self.slot
        title = MOUNT_NAMES.get(i) if group == 2 else None
        view.menu_title(title or f"{GROUPS[group]} {i+1}")
        if self.mode in ("preview", "list"):
            return self.picker(view)
        part = self.installed()
        if part:
            view.stamp("graphics.modulesmenu", PARTS[part], (x, MENU_TOP + 123), 238)
        else:
            view.text("Empty", (x, MENU_TOP + 123), 36, ICE)
        return self.actions(view, (self.slot_button(),), 0)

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
    editor = "Fleet"
    slot = (2, 0)  # DMS_MoveCursor treats the flagship as the third row.

    def __init__(self, state):
        super().__init__(state)
        # Campaign saves keep an ordered roster. Allow gaps while in the yard.
        self.bays = list(range(len(state.escorts)))
        self.door = None
        self.lines = None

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
        return self.bays.index(bay) + 1 if bay in self.bays else None

    def move(self, command):
        row, col = self.slot
        if command in (UP, DOWN):
            row = (row + (1 if command == DOWN else -1)) % 3
        elif row != 2:
            col = (col + (1 if command == RIGHT else -1)) % 6
        self.slot = row, col

    def slot_button(self):
        if self.index is None:
            return "Select", "Build..."
        return "Select", "Edit crew"

    def open_slot(self):
        self.mode = "preview" if self.index is None else "crew"

    def options(self):
        return ("Build",)

    def adjust_crew(self, delta):
        if self.index and delta < 0 and self.state.escorts[self.index - 1]["crew"] == 1:
            self.mode = "scrap"
            self.note = "Dismissing the last crew member will scrap this ship."
        else:
            self.note = change_crew(self.state, self.index, delta)

    def transact(self, action):
        if action == "Build":
            if self.state.resource_units < SHIP_COST["Earthling"]:
                self.note = "Insufficient RU."
                return
            self.state.resource_units -= SHIP_COST["Earthling"]
            self.state.escorts.append({"ship": "Earthling", "crew": 1})
            self.bays.append(6 * self.slot[0] + self.slot[1])
            self.door = self.bays[-1], "Earthling", self.now
            self.mode = "crew"
            self.note = ""
        elif action == "Scrap":
            index = self.index
            self.door = self.bays[index - 1], self.state.escorts[index - 1]["ship"], self.now
            change_crew(self.state, index, -1)
            self.bays.pop(index - 1)
            self.note = ""
            self.mode = "slots"

    def controls(self, view):
        index = self.index
        s = self.state
        x = PANEL.centerx
        if index is None:
            if self.mode == "preview":
                view.menu_title("Earthling Cruiser")
                return self.offer(view, "Build", "Build", SHIP_COST["Earthling"], "ship.earthling.icons", 1)
            view.menu_title(f"Bay {self.slot[0] * 6 + self.slot[1] + 1}")
            view.text("Empty bay", (x, MENU_TOP + 123), 36, ICE)
            return self.actions(view, (self.slot_button(),), 0)
        ship = s.escorts[index - 1] if index else None
        name = ship["ship"] if ship else "Earthling"
        if index == 0:
            view.menu_title(s.flagship_name)
            view.stamp("ship.flagship.icons", 0, (x, MENU_TOP + 78), 136)
            label = f"Crew   {s.crew} / {s.equipment.crew_capacity}"
        else:
            view.menu_title("Fwiffo's Eluder" if name == "Spathi" else "Earthling Cruiser")
            view.stamp("ship." + name.lower() + ".icons", 1, (x, MENU_TOP + 78), 135)
            label = f"Crew   {ship['crew']} / {ESCORT_CAPACITY[name]}"
        view.text(label, (x, MENU_TOP + 173), 34, MINT, PANEL.w - 12)
        if self.mode == "crew":
            dismiss = "Scrap ship..." if index and ship["crew"] == 1 else f"Dismiss   +{crew_cost(s, -1)} RU"
            return self.actions(view, (("Buy", f"Hire   {crew_cost(s, 1)} RU"), ("Sell", dismiss)))
        if self.mode == "scrap":
            return self.actions(view, (("Scrap", f"Scrap  +{SHIP_COST[name]:,} RU"),), 0)
        return self.actions(view, (self.slot_button(),), 0)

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
        for i in range(12):
            row, col = divmod(i, 6)
            x = (left if col < 3 else right) + step * (col % 3)
            bay = pygame.Rect(x, top + row * gap, width, height)
            targets.append(((row, col), bay))
            if i in self.bays:
                name = self.state.escorts[self.bays.index(i)]["ship"]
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
        for i, bay in enumerate(self.bays):
            rect = self.targets[1 + bay][1]
            ship = self.state.escorts[i]
            crew, capacity = ship["crew"], ESCORT_CAPACITY[ship["ship"]]
            count = str(crew) if crew == capacity else f"{crew}/{capacity}"
            scrap = self.mode == "scrap" and self.index == i + 1
            view.text("SCRAP" if scrap else count, (rect.centerx, rect.bottom - 19), 39,
                      (255, 82, 72) if scrap else (73, 249, 96), rect.width - 10)
        if self.door:
            self.draw_doors(view)
