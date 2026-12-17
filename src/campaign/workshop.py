"""Earth starbase editors. Hit boxes use the native coordinates of each HD pack."""

import pygame

from src.UI import menu_keys
from src.UI.training_cue import draw_training_cue, quit_game
from .equipment import MOUNTS, MOUNT_NAMES, PRICES
from .frame import CYAN, GOLD, ICE, INK, MENU_TOP, MINT, PANEL, WHITE, menu_size
from .starmap import FIELD
from .starbase import SHIP_COST, change_crew, change_fuel, crew_cost, trade_module
from .state import ESCORT_CAPACITY


MENU_ICONS = {"Fuel": 21, "Modules": 22, "Back": 24}
PARTS = {"Lander": 0, "Thruster": 1, "Turning jet": 2, "Crew pod": 3,
         "Storage bay": 4, "Fuel tank": 5, "Dynamo": 7, "Ion bolt gun": 9}
GROUPS = ("Thruster", "Turning jet", "Module", "Lander")
SLOTS = (11, 8, 16, 10)
PART_COST = 500  # Thrusters, turning jets and landers.
UP, DOWN, LEFT, RIGHT = menu_keys.DIRECTIONS


class Workshop:
    menu = ()

    def __init__(self, state):
        self.state = state
        self.mode = "menu" if self.menu else "slots"
        self.focus = 0
        self.note = ""
        self.targets = []

    def back(self):
        self.note = ""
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
                self.open_slot()
            else:
                self.transact(action)
            return
        if self.mode in ("fuel", "crew"):
            if command == menu_keys.SELECT:
                return self.back()
            amount = {UP: 1, DOWN: -1, "page up": 10, "page down": -10}.get(command, 0)
            if hit:
                amount = {"Buy": 1, "Sell": -1, "Buy bar": 10, "Sell bar": -10}.get(hit, 0)
            if amount:
                if self.mode == "fuel":
                    self.note = change_fuel(self.state, amount)
                elif abs(amount) == 1:
                    self.adjust_crew(amount)
            return
        options = self.menu if self.mode == "menu" else self.options()
        if command in menu_keys.DIRECTIONS:
            self.focus = (self.focus + (-1 if command in (LEFT, UP) else 1)) % len(options)
            return
        if command != menu_keys.SELECT and hit not in options:
            return
        action = hit or options[self.focus]
        self.focus = 0
        self.note = ""
        if action == self.editor:
            self.mode = "slots"
        elif action == "Fuel":
            self.mode = "fuel"
        elif action == "Back":
            return "exit"
        else:
            self.transact(action)

    def draw(self, game, background):
        view = game.view
        view.begin(self.state, title=self.title, place="Starbase")
        self.targets.clear()
        self.diagram(view, background)
        for slot, rect in self.targets:
            if self.mode not in ("menu", "fuel") and slot == self.slot:
                pygame.draw.rect(view.canvas, GOLD, rect, 3)
            elif rect.collidepoint(view.mouse):
                pygame.draw.rect(view.canvas, ICE, rect, 2)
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
                    command = game.keys.get(event.key, (None, None))[1]
                    if event.key in (pygame.K_PAGEUP, pygame.K_KP9):
                        command = "page up"
                    elif event.key in (pygame.K_PAGEDOWN, pygame.K_KP3):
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
            self.targets.append((slot, pygame.Rect(
                dest.x + round(rect.x * dest.w / image.width), dest.y + round(rect.y * dest.h / image.height),
                round(rect.w * dest.w / image.width), round(rect.h * dest.h / image.height))))


class Outfit(Workshop):
    title = "Outfit Starship"
    editor = "Modules"
    menu = ("Fuel", "Modules", "Back")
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
        group, _ = self.slot
        if group != 2:
            return GROUPS[group], f"Install   {PART_COST} RU"
        return "Select", "Install"

    def open_slot(self):
        self.mode = "trade"
        self.focus = 0

    def options(self):
        _, i = self.slot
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
        self.mode = "slots"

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
        options = self.options() if self.mode == "trade" else ()
        part = options[self.focus] if options else self.installed()
        if self.mode == "slots":
            view.text(part or "Empty", (x, MENU_TOP + 24), 34, MINT if part else ICE)
            if part or group != 2:
                view.stamp("graphics.modulesmenu", PARTS[part or GROUPS[group]], (x, MENU_TOP + 142), 180)
            return self.actions(view, (self.slot_button(),), 0)
        room = PANEL.bottom - 44 * (len(options) + 1) - MENU_TOP
        view.stamp("graphics.modulesmenu", PARTS[part], (x, MENU_TOP + room // 2), room - 6)
        return self.actions(view, [(p, f"{p}   {PRICES[p]:,} RU") for p in options], self.focus)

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
        for i, part in enumerate(e.modules):
            left = x + step * i
            side = pygame.Rect(left, 60 if large else 28, step, 121 if large else 57)
            targets.extend([((2, i), side), ((2, i), pygame.Rect(left, top, step, height))])
            if part:
                index = PARTS[part]
                picture.blit(view.art.image(key, index), (left, top))
                piece = view.art.image(key, index + 25)
                picture.blit(piece, (left, side.centery - piece.get_bounding_rect().centery))
        for group, slots in enumerate((e.drives, e.jets)):
            for i in range(SLOTS[group]):
                left = ((232, 366)[group] + i * 46 if large else (108, 172)[group] + i * 21)
                y = (272, 255)[group] if large else (127, 120)[group]
                piece = view.art.image(key, group + 1)
                if i in slots:
                    picture.blit(piece, (left, y))
                # The HD sprites span both views. Choose distinct rows for
                # thrusters and jets even where their bounding boxes overlap.
                cx = left + piece.width // 2
                rows = ((287, 426, 769), (257, 452, 744)) if large else ((135, 198, 362), (121, 212, 349))
                for cy in rows[group]:
                    rect = pygame.Rect(0, 0, step - 2, 24 if large else 12)
                    rect.center = cx, cy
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
            return "Build", f"Build   {SHIP_COST['Earthling']:,} RU"
        return "Select", "Edit crew"

    def open_slot(self):
        self.mode = "crew"

    def options(self):
        return ("Scrap",)

    def adjust_crew(self, delta):
        if self.index and delta < 0 and self.state.escorts[self.index - 1]["crew"] == 1:
            self.mode = "trade"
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
            self.mode = "crew"
            self.note = ""
        elif action == "Scrap":
            index = self.index
            change_crew(self.state, index, -1)
            self.bays.pop(index - 1)
            self.mode = "slots"

    def controls(self, view):
        index = self.index
        s = self.state
        ship = s.escorts[index - 1] if index else None
        name = ship["ship"] if ship else "Earthling"
        x = PANEL.centerx
        if index == 0:
            view.menu_title(s.flagship_name)
            view.stamp("ship.flagship.icons", 0, (x, MENU_TOP + 78), 136)
            label = f"Crew   {s.crew} / {s.equipment.crew_capacity}"
        else:
            view.menu_title("Fwiffo's Eluder" if name == "Spathi" else "Earthling Cruiser")
            view.stamp("ship." + name.lower() + ".icons", 1, (x, MENU_TOP + 78), 135)
            label = f"Crew   {ship['crew']} / {ESCORT_CAPACITY[name]}" if ship else "Empty bay"
        view.text(label, (x, MENU_TOP + 173), 34, MINT, PANEL.w - 12)
        if self.mode == "crew":
            dismiss = "Scrap ship..." if index and ship["crew"] == 1 else f"Dismiss   +{crew_cost(s, -1)} RU"
            return self.actions(view, (("Buy", f"Hire   {crew_cost(s, 1)} RU"), ("Sell", dismiss)))
        if self.mode == "trade":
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
                ship = self.state.escorts[self.bays.index(i)]
                picture.fill("black", bay)
                pygame.draw.rect(picture, (99, 100, 110), bay, 3 if large else 2)
                icon = view.art.image("ship." + ship["ship"].lower() + ".icons", 1)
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
            scrap = self.mode == "trade" and self.index == i + 1
            view.text("SCRAP" if scrap else count, (rect.centerx, rect.bottom - 19), 39,
                      (255, 82, 72) if scrap else (73, 249, 96), rect.width - 10)
