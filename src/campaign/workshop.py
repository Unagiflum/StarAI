"""Earth starbase editors. Hit boxes use the native coordinates of each HD pack."""

import pygame

from src.UI import menu_keys
from src.UI.training_cue import draw_training_cue, quit_game
from .equipment import MOUNTS, MOUNT_NAMES, PRICES
from .sol_view import GOLD, ICE, INK, MINT, WHITE, MENU_ICONS
from .starbase import SHIP_COST, change_crew, change_fuel, crew_cost, trade_module
from .state import ESCORT_CAPACITY


PARTS = {"Lander": 0, "Thruster": 1, "Turning jet": 2, "Crew pod": 3,
         "Storage bay": 4, "Fuel tank": 5, "Dynamo": 7, "Ion bolt gun": 9}
GROUPS = ("Thruster", "Turning jet", "Module", "Lander")
SLOTS = (11, 8, 16, 10)
UP, DOWN, LEFT, RIGHT = menu_keys.DIRECTIONS


class Workshop:
    def __init__(self, state):
        self.state = state
        self.mode = "menu"
        self.focus = 0
        self.note = ""
        self.targets = []

    def back(self):
        self.note = ""
        if self.mode == "menu":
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
            # Pointing at hardware only opens its editor. Purchases and
            # sales always require a separate action.
            self.slot = hit
            self.focus = 0
            self.note = ""
            self.open_slot()
            return
        if self.mode == "slots":
            if command in menu_keys.DIRECTIONS:
                self.move(command)
                self.note = ""
            elif command == menu_keys.SELECT or hit == "Select":
                self.open_slot()
            return
        if self.mode in ("fuel", "crew"):
            if command == menu_keys.SELECT or hit == "Done":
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
        elif action == "Exit":
            return "exit"
        elif action == "Game":
            return "pause"
        else:
            self.transact(action)

    def draw(self, game, background):
        view, s = game.view, self.state
        view.mouse = view.local(pygame.mouse.get_pos())
        view.buttons.clear()
        view.canvas.fill(INK)
        view.canvas.fill((12, 29, 50), (1026, 0, 318, 880))
        view.text(self.title, (153, 39), 36, GOLD, 278)
        view.text(f"Vindicator    Crew {s.crew} / {s.equipment.crew_capacity}    "
                  f"Fuel {s.fuel / 100:g} / {s.equipment.fuel_capacity // 100}",
                  (657, 40), 29, WHITE, 684)
        view.text(f"{s.resource_units} RU", (1185, 40), 37, GOLD, 280)
        self.targets.clear()
        self.diagram(view, background)
        for slot, rect in self.targets:
            if self.mode not in ("menu", "fuel") and slot == self.slot:
                pygame.draw.rect(view.canvas, GOLD, rect, 3)
            elif rect.collidepoint(view.mouse):
                pygame.draw.rect(view.canvas, ICE, rect, 2)
        if self.mode == "menu":
            options = self.menu
            view.stamp("graphics.playmenu", MENU_ICONS[options[self.focus]], (1180, 202), 219)
            for i, name in enumerate(options):
                view.button(name, name, 369 + 54 * i, i == self.focus)
            hint = "Click a slot or use arrows and Enter    Esc exits"
        else:
            hint = self.controls(view)
            view.button("Back", "Back", 700)
        view.text(self.note or self.summary(), (672, 804), 29, GOLD, 1300)
        view.text(hint, (672, 848), 26, ICE, 1300)
        game.screen.fill("black")
        game.screen.blit(pygame.transform.smoothscale(view.canvas, view.frame.size), view.frame)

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
            now = pygame.time.get_ticks()
            for event in pygame.event.get():
                hit = command = None
                if event.type == pygame.QUIT:
                    quit_game(game.screen, game.sounds)
                elif event.type == pygame.WINDOWFOCUSLOST or (
                        event.type == pygame.KEYUP and held and event.key == held[0]):
                    held = None
                    continue
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    hit = self.hit(game.view.local(event.pos), game.view)
                elif event.type == pygame.MOUSEWHEEL and self.mode in ("menu", "slots", "trade"):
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
                if result == "pause" and game.pause(self.state):
                    return True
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
    title = "Outfit starship"
    editor = "Modules"
    menu = ("Fuel", "Modules", "Game", "Exit")
    slot = (2, 0)

    def summary(self):
        e = self.state.equipment
        return (f"Thrusters {len(e.drives)} / 11     Jets {len(e.jets)} / 8     Landers {self.state.landers} / 10"
                f"     Cargo {sum(self.state.cargo)} / {e.storage}     Volley {len(e.arcs)}     Recharge {e.energy_wait}")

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

    def open_slot(self):
        self.mode = "trade"
        self.focus = 0

    def options(self):
        group, i = self.slot
        if self.installed():
            return ("Sell",)
        if group != 2:
            return (GROUPS[group],)
        return tuple(p for p in PRICES if p != "Ion bolt gun" or i in MOUNTS)

    def transact(self, action):
        s = self.state
        group, i = self.slot
        buying = action != "Sell"
        if group == 2:
            self.note = trade_module(s, i, action if buying else "")
        elif buying and s.resource_units < 500:
            self.note = "Insufficient RU."
        else:
            delta = 1 if buying else -1
            if group == 3:
                s.landers += delta
            else:
                slots = (s.equipment.drives, s.equipment.jets)[group]
                if buying:
                    slots.append(i)
                else:
                    slots.remove(i)
            s.resource_units -= 500 * delta
            self.note = ("Installed " if buying else "Sold ") + GROUPS[group]
        self.mode = "slots"

    def controls(self, view):
        if self.mode == "fuel":
            view.stamp("graphics.playmenu", 21, (1180, 198), 211)
            view.text("20 RU per unit", (1180, 346), 28, MINT)
            for i, (key, label) in enumerate((("Buy", "Buy 1"), ("Sell", "Sell 1"),
                                               ("Buy bar", "Buy up to 10"), ("Sell bar", "Sell up to 10"))):
                view.button(key, label, 403 + i * 55)
            return "Up buys    Down sells    Page Up / Page Down change one bar    Enter or Esc finishes"
        group, i = self.slot
        title = MOUNT_NAMES.get(i) if group == 2 else None
        view.text(title or f"{GROUPS[group]} {i+1}", (1180, 102), 29, MINT)
        old = self.installed()
        options = self.options()
        part = old or (options[self.focus] if self.mode == "trade" else "")
        if part:
            view.stamp("graphics.modulesmenu", PARTS[part], (1180, 241), 205)
        else:
            view.text("Empty", (1180, 241), 31, ICE)
        if self.mode == "slots":
            view.button("Select", "Remove" if old else "Install", 425, True)
            return "Up / Down change row    Left / Right change slot    Enter selects    Esc goes back"
        for j, option in enumerate(options):
            price = PRICES.get(old or option, 500)
            label = f"Sell   +{price} RU" if old else f"{option}   {price} RU"
            view.button(option, label, 372 + j * 53, j == self.focus)
        return "Arrows choose equipment    Enter confirms    Esc cancels"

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
                picture.blit(piece, piece.get_rect(center=side.center))
        for group, slots in enumerate((e.drives, e.jets)):
            for i in range(SLOTS[group]):
                left = ((232, 321)[group] + i * 46 if large else (108, 149)[group] + i * 21)
                y = (272, 270)[group] if large else 127
                piece = view.art.image(key, group + 1)
                if i in slots:
                    picture.blit(piece, (left, y))
                # The HD sprites span both views. Choose distinct rows for
                # thrusters and jets even where their bounding boxes overlap.
                cx = left + piece.width // 2
                for cy in ((287, 426, 769) if group == 0 else (467, 733)):
                    rect = pygame.Rect(0, 0, step - 2, 30 if large else 14)
                    rect.center = cx, cy if large else round(cy * 0.47)
                    targets.append(((group, i), rect))
        for i in range(10):
            rect = pygame.Rect(210 + i * 60, 332, 52, 60) if large else pygame.Rect(97 + i * 28, 156, 25, 28)
            targets.append(((3, i), rect))
            if i < self.state.landers:
                piece = view.art.image(key, 0)
                picture.blit(piece, piece.get_rect(center=rect.center))
        self.plate(view, picture, (10, 75, 1006, 704), targets)


class Shipyard(Workshop):
    title = "Shipyard"
    menu = ("Fleet", "Game", "Exit")
    editor = "Fleet"
    slot = (2, 0)  # DMS_MoveCursor treats the flagship as the third row.

    def __init__(self, state):
        super().__init__(state)
        # Campaign saves keep an ordered roster. Allow gaps while in the yard.
        self.bays = list(range(len(state.escorts)))

    def summary(self):
        return f"Vindicator     {len(self.bays)} / 12 escorts     Hire crew for {crew_cost(self.state, 1)} RU each"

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

    def open_slot(self):
        self.mode = "trade" if self.index is None else "crew"

    def options(self):
        return ("Build",) if self.index is None else ("Scrap",)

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
            self.note = "Cruiser built."
        else:
            index = self.index
            change_crew(self.state, index, -1)
            self.bays.pop(index - 1)
            self.mode = "slots"
            self.note = "Ship scrapped."

    def controls(self, view):
        index = self.index
        s = self.state
        ship = s.escorts[index - 1] if index else None
        name = ship["ship"] if ship else "Earthling"
        if index == 0:
            view.flagship_status(s, (1180, 293))
        else:
            title = "Fwiffo's Eluder" if name == "Spathi" else "Earthling Cruiser"
            view.text(title, (1180, 157), 31, MINT, 280)
            view.stamp("ship." + name.lower() + ".icons", 1, (1180, 292), 182)
            label = f"Crew   {ship['crew']} / {ESCORT_CAPACITY[name]}" if ship else "Empty bay"
            view.text(label, (1180, 433), 30, WHITE)
        if self.mode == "crew":
            view.button("Buy", f"Hire   {crew_cost(s, 1)} RU", 516)
            dismiss = "Scrap ship..." if index and ship["crew"] == 1 else f"Dismiss   +{crew_cost(s, -1)} RU"
            view.button("Sell", dismiss, 570)
            view.button("Done", "Done", 624)
            return "Up hires    Down dismisses    Enter or Esc finishes"
        if self.mode == "trade":
            if index is None:
                view.button("Build", f"Build   {SHIP_COST[name]} RU", 543, True)
            else:
                view.button("Scrap", f"Scrap   +{SHIP_COST[name]} RU", 543, True)
            return "Enter confirms    Esc cancels"
        view.button("Select", "Build ship" if index is None else "Edit crew", 543, True)
        return "Arrows select ship or bay    Enter edits    Esc goes back"

    def diagram(self, view, background):
        large = view.art.content.scale == 4
        blueprint = view.art.image("graphics.blueprints", 22).copy()
        e = self.state.equipment
        for i, part in enumerate(e.modules):
            if part:
                piece = view.art.image("graphics.blueprints", PARTS[part] - 1)
                center = (139 + 47 * i, 91) if large else (67 + 22 * i, 43)
                blueprint.blit(piece, piece.get_rect(center=center))
        for j, group in enumerate((e.drives, e.jets)):
            for i in group:
                piece = view.art.image("graphics.blueprints", j)
                x = (223 + i * 46 if j == 0 else 318 + i * 46)
                y = 211 if j == 0 else 193
                blueprint.blit(piece, (x, y) if large else (round(x * .47), round(y * .47)))
        blueprint.fill((50, 100, 0, 0), special_flags=pygame.BLEND_RGB_ADD)
        self.plate(view, blueprint, (12, 74, 1000, 208), [((2, self.slot[1]), blueprint.get_rect())])
        picture = background.copy()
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
                picture.fill((8, 18, 30), bay)
                icon = view.art.image("ship." + ship["ship"].lower() + ".icons", 1)
                area = bay.inflate(-6, -6)
                area.h -= height // 5
                rect = icon.get_rect().fit(area)
                picture.blit(pygame.transform.smoothscale(icon, rect.size), rect)
        self.plate(view, picture, (12, 291, 1000, 487), targets)
        for i, bay in enumerate(self.bays):
            rect = self.targets[1 + bay][1]
            ship = self.state.escorts[i]
            view.text(f"{ship['crew']} / {ESCORT_CAPACITY[ship['ship']]}", (rect.centerx, rect.bottom - 14), 24, MINT)
