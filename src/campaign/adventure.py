"""Run campaign flight, surveys and encounters in the StarAI window."""

from io import BytesIO
from math import hypot
from pathlib import PurePosixPath

import pygame

from src import const
from src.frame_timing import FixedStepScheduler, PresentationClock
from src.UI import menu_keys, ui
from src.UI.training_cue import draw_training_cue, quit_game
from . import commander, encounters, hyperspace, lander, navigation
from .content import ContentError
from .controls import campaign_keys
from .frame import escort_rect
from .media import campaign_music
from .motion import Motion
from .panel import choose, game_menu
from .report import SurfaceReport
from .sol import GIANTS, HEIGHT, SHIELDED, WIDTH, WORLD_TYPES
from .sol_view import MAP, SCAN_TICKS, SolView, button_at
from .starmap import CHART_KEYS, Chart, STEPS
from .stars import BY_NAME
from .state import ESCORT_CAPACITY


SCANS = {"Autoscan": lander.ALL, "Minerals": lander.MINERAL,
         "Energy": lander.ENERGY, "Biological": lander.BIOLOGICAL}
COMMANDS = ("Scan", "Star Map", "Devices", "Cargo", "Roster", "Navigate", "Game")


class Adventure:
    def __init__(self, content, screen, sounds, audio, state):
        self.content = content
        self.screen = screen
        self.sounds = sounds
        self.audio = audio
        self.state = state
        self.view = SolView(content, screen)
        self.keys = campaign_keys()
        self.flight_focus = None
        self.flight_column = 0
        self.menu = self.page = None
        self.item = 0
        self.inventory_button = None
        self.transferring = False
        self.repeat_transfer = None
        self.chart = None
        self.active_scan = None
        self.scan_started = None
        self.held = set()
        self.frame = self.focus = 0
        self.encounter_focus = "continue"
        self.choosing = False
        self.site = WIDTH / 2, HEIGHT / 2
        self.sortie = None
        self.transit = None
        self.report = None
        self.effects = {}
        self.message = ""
        self.resume()

    def resume(self):
        s = self.state
        self.held.clear()
        self.flight_focus = None
        self.message = ""
        if s.flight.orbit == SHIELDED:
            self.message = "Earth is enclosed in a slave shield."
        elif s.flight.orbit in GIANTS:
            self.message = "Gas giant. No solid surface for a landing."
        if s.flight.system == "Earth" and not s.probe_delivered and not s.flight.probe:
            s.flight.probe = list(navigation.CENTER)

    def actions(self):
        if self.choosing:
            return ("Launch", "Cancel")
        if self.state.flight.orbit == SHIELDED:
            return ("Back",)
        return (*SCANS, "Dispatch", "Back")

    @property
    def scan_mask(self):
        if self.active_scan is not None and not (self.sortie or self.choosing):
            return self.active_scan
        return self.state.scans.get(self.state.flight.orbit, 0)

    def scan(self, action):
        name = self.state.flight.orbit
        mask = self.active_scan = SCANS[action]
        self.scan_started = self.frame
        self.focus = self.actions().index(action)
        if mask != lander.ALL:
            self.state.scans[name] = self.state.scans.get(name, 0) | mask
        self.message = ""

    def update_scan(self, *, skip=False):
        phase = (self.frame - self.scan_started) // SCAN_TICKS
        if skip:
            phase += 1
            self.scan_started = self.frame - phase * SCAN_TICKS
        if self.active_scan != lander.ALL:
            if phase:
                self.scan_started = None
            return
        complete = phase >= 3
        discovered = lander.ALL if complete else (1 << phase) - 1
        if discovered:
            name = self.state.flight.orbit
            self.state.scans[name] = self.state.scans.get(name, 0) | discovered
        if complete:
            self.scan_started = None

    def choose_site(self):
        self.scan_started = None
        error = lander.landing_error(self.state)
        if error:
            self.message = error
            return
        self.choosing = True
        self.focus = 0
        self.message = ""

    def orbit_action(self, action):
        f = self.state.flight
        if action in SCANS:
            self.scan(action)
        elif action == "Dispatch":
            self.choose_site()
        elif action == "Launch":
            self.scan_started = None
            self.sortie = lander.Sortie(self.state, self.site, overlap=self.view.art.hazard_overlap)
            self.transit = "graphics.landerlaunch", self.sortie
            self.choosing = False
            self.held.clear()
            self.message = ""
        elif action == "Cancel":
            self.choosing = False
            self.focus = self.actions().index("Dispatch")
            self.resume()
        elif action == "Back":
            self.open_menu()
        elif action == "Leave orbit":
            self.active_scan = self.scan_started = None
            f.orbit = None
            self.focus = 0
            self.resume()

    @property
    def commands(self):
        return COMMANDS if self.state.flight.orbit else COMMANDS[1:]

    @property
    def navigation_options(self):
        f = self.state.flight
        options = ()
        if self.state.location != hyperspace.SPACE:
            options, _ = navigation.destination_grid(f)
        if self.flight_focus is not None and (f.target or self.state.travel.course):
            options += ("resume",)
        options += ("brake",)
        if self.state.location != hyperspace.SPACE and f.system not in BY_NAME:
            options += ("leave",)
        return (*options, "menu")

    def focus_navigation(self, step=0, *, target=None):
        self.held.clear()
        f = self.state.flight
        entering = self.flight_focus is None
        if target is not None:
            self.flight_focus = target
        elif entering:
            if self.state.travel.course:
                self.flight_focus = "resume"
            elif self.state.location == hyperspace.SPACE:
                self.flight_focus = "menu"
            else:
                self.flight_focus = "brake" if f.braking else f.target or f.selected
        options = self.navigation_options
        index = options.index(self.flight_focus)
        self.flight_focus = options[(index + step) % len(options)]
        if self.state.location != hyperspace.SPACE:
            choices, columns = navigation.destination_grid(f)
            if self.flight_focus in choices:
                self.flight_column = choices.index(self.flight_focus) % columns
            elif entering:
                self.flight_column = choices.index(f.selected) % columns

    def move_navigation(self, command):
        step = -1 if command in (menu_keys.UP, menu_keys.LEFT) else 1
        if self.state.location == hyperspace.SPACE:
            return self.focus_navigation(step)
        choices, columns = navigation.destination_grid(self.state.flight)
        count = len(choices)
        options = self.navigation_options
        index = options.index(self.flight_focus)
        if command in (menu_keys.LEFT, menu_keys.RIGHT):
            target = index + step
            if index < count and 0 <= target < count and target // columns == index // columns:
                self.flight_column = target % columns
                self.flight_focus = options[target]
            return
        # Full-width rows belong to every column, including a short last row.
        column = (*range(self.flight_column, count, columns), *range(count, len(options)))
        row = column.index(index) + step
        if 0 <= row < len(column):
            self.flight_focus = options[column[row]]

    def open_menu(self):
        self.held.clear()
        self.scan_started = None
        self.menu = self.commands[0]
        self.page = None

    def open_chart(self):
        self.held.clear()
        self.menu = "Star Map"
        self.page = "Star Map"
        self.chart = Chart(self.state)

    def chart_input(self, event, key, command, action, select, back, wheel):
        chart = self.chart
        state = self.state
        if chart.search is not None:
            if action == "search":
                chart.finish_search()
            elif (action == "back" or menu_keys.back_click(event) or key == pygame.K_ESCAPE
                  or (back and not getattr(event, "unicode", "").isprintable())):
                chart.search = None
                chart.action = None
            elif key is not None:
                chart.search_key(event)
            return
        if action not in chart.actions:
            return
        if action and action != chart.action:
            chart.action = action
            self.held.clear()
            return
        if key == pygame.K_TAB and command is None:
            chart.cycle(1)
            self.held.clear()
            return
        if chart.action and command in menu_keys.DIRECTIONS:
            chart.cycle(-1 if command in (menu_keys.UP, menu_keys.LEFT) else 1)
            return
        if select and chart.action:
            action = chart.action
        elif key is not None and command is None:
            action = CHART_KEYS.get(key)
        if back or action in ("back", "fly"):
            self.held.clear()
            chart.drag = None
            self.page = self.chart = None
            if back or action == "back":
                return
            self.menu = None
            if state.flight.orbit:
                self.orbit_action("Leave orbit")
            if chart.course:
                state.flight.target = None
                state.flight.braking = False
                state.travel.course = list(chart.course)
            else:
                state.travel.course = None
        elif action == "search":
            self.held.clear()
            # Search takes over input, including the drag's button release.
            chart.drag = None
            chart.search = ""
            chart.blink_start = pygame.time.get_ticks()
            chart.matches = []
        elif wheel > 0 or action == "zoom in":
            chart.magnify(1)
        elif wheel < 0 or action == "zoom out":
            chart.magnify(-1)
        elif action == "clear":
            self.held.clear()
            state.travel.course = chart.course = None
            chart.focus(chart.ship)
            chart.action = "fly"
        elif command in STEPS:
            self.held.add(key)
            chart.step(*STEPS[command])
            chart.repeat = 6
        elif select:
            self.held.clear()
            chart.plot()
        elif event.type == pygame.MOUSEBUTTONDOWN:
            chart.pointer(event, self.view.local(event.pos))

    def open_inventory(self, name):
        self.held.clear()
        self.repeat_transfer = None
        self.page = name
        self.item = 0
        self.inventory_button = None if self.has_inventory_items() else "back"
        self.transferring = False

    def has_inventory_items(self):
        if self.page == "Devices":
            return self.state.moonbase_on_ship
        if self.page == "Roster":
            return bool(self.state.escorts)
        return True

    def inventory_input(self, action, command, *, repeating=False, wheel_steps=0):
        state = self.state
        select = command == menu_keys.SELECT
        if wheel_steps:
            if not self.has_inventory_items() or self.transferring and self.inventory_button == "back":
                return
            if not self.transferring:
                self.inventory_button = None
        elif command in menu_keys.DIRECTIONS and self.has_inventory_items():
            self.inventory_button = None
        if select and self.inventory_button:
            action = self.inventory_button
        if action in ("back", "add", "remove") and self.inventory_button != action:
            self.inventory_button = action
            return
        if action == "back" or command == menu_keys.BACK:
            self.inventory_button = None
            if self.transferring:
                self.transferring = False
            else:
                self.page = None
            return
        if isinstance(action, int) and (self.inventory_button or self.item != action):
            if self.item != action:
                self.transferring = False
            self.inventory_button = None
            self.item = action
            return
        if action == "device" and self.inventory_button:
            self.inventory_button = None
            return
        step = wheel_steps or {menu_keys.UP: -1, menu_keys.DOWN: 1}.get(command, 0)
        if self.page == "Cargo":
            if not isinstance(action, int) and not select:
                if command in (menu_keys.LEFT, menu_keys.RIGHT):
                    step = -1 if command == menu_keys.LEFT else 1
                self.item = (self.item + step) % len(state.cargo)
                return
            success = bool(state.cargo[self.item])
            state.cargo[self.item] = 0
        elif self.page == "Roster" and state.escorts:
            if action in ("add", "remove") and self.transferring:
                step = -1 if action == "add" else 1
            elif isinstance(action, int) or select:
                self.transferring = not self.transferring
                return
            if not self.transferring:
                if wheel_steps:
                    order = sorted(range(len(state.escorts)), key=lambda i: state.escorts[i]["bay"])
                    self.item = order[(order.index(self.item) + wheel_steps) % len(order)]
                    return
                slots = {i: escort_rect(ship["bay"]) for i, ship in enumerate(state.escorts)}
                here = slots[self.item]
                if step:
                    column = sorted((i for i in slots if slots[i].x == here.x), key=lambda i: slots[i].y)
                    self.item = column[(column.index(self.item) + step) % len(column)]
                elif command in (menu_keys.LEFT, menu_keys.RIGHT):
                    # A sparse fleet may have no ship directly across the flagship.
                    direction = 1 if command == menu_keys.RIGHT else -1
                    across = (i for i in slots if (slots[i].x - here.x) * direction > 0)
                    self.item = min(across, key=lambda i: abs(slots[i].y - here.y), default=self.item)
                return
            if not step:
                return
            escort = state.escorts[self.item]
            if step < 0:
                berths = ESCORT_CAPACITY[escort["ship"]] - escort["crew"]
                delta = min(-step, state.crew, max(0, berths))
            else:
                berths = state.equipment.crew_capacity - state.crew
                delta = -min(step, max(0, escort["crew"] - 1), max(0, berths))
            escort["crew"] += delta
            state.crew -= delta
            success = bool(delta)
        elif self.page == "Devices" and (select or action == "device"):
            # InvokeDevice in devices.c has no active use for the lunar base.
            success = False
        else:
            return
        if self.sounds and (success or not repeating):
            self.sounds.play_sound(ui.SUCCESS_SOUND if success else ui.FAILURE_SOUND)
        return success

    def repeat_crew(self):
        if not self.repeat_transfer:
            return
        key, command, escort, due = self.repeat_transfer
        if self.page != "Roster" or not self.transferring or self.item != escort:
            self.repeat_transfer = None
            return
        now = self.view.controls.ticks()
        if now >= due:
            moved = self.inventory_input(None, command, repeating=True)
            self.repeat_transfer = (key, command, escort, now + 80) if moved else None

    def menu_input(self, action, step, select, back):
        f = self.state.flight
        if back or action == "back":
            self.menu = None
            return
        if step:
            self.menu = self.commands[(self.commands.index(self.menu) + step) % len(self.commands)]
        if action in self.commands:
            if action != self.menu:
                self.menu = action
                return
        elif not select:
            return
        if self.menu == "Game":
            return "game"
        if self.menu == "Star Map":
            self.open_chart()
        elif self.menu in ("Navigate", "Scan"):
            if self.menu == "Navigate" and f.orbit:
                self.orbit_action("Leave orbit")
            elif self.menu == "Scan":
                self.focus = 0
            self.menu = None
        else:
            self.open_inventory(self.menu)

    def effect(self, bank, index):
        key = bank, index
        if key not in self.effects:
            path = self.content.lookup(bank, "SNDRES")
            files = [s.strip() for s in self.content.text(path).splitlines() if s.strip()]
            if index >= len(files):
                raise ContentError(f"Missing sound in {bank}.")
            data = self.content.read(str(PurePosixPath(path).parent / files[index]))
            self.effects[key] = pygame.mixer.Sound(file=BytesIO(data))
        return self.effects[key]

    def report_sound(self):
        if self.audio and self.audio.enabled and pygame.mixer.get_init():
            tone = self.effect("sounds.menu", 0)
            tone.stop()
            tone.set_volume(.16)
            tone.play()

    def play_effects(self, trip):
        if self.audio and self.audio.enabled and pygame.mixer.get_init():
            for index in trip.sounds:
                effect = self.effect("sounds.lander", index)
                if effect.play() is None and index in (4, 12):
                    # A storm can fill the mixer. Use separate fallback
                    # channels so these cues cannot interrupt each other.
                    slot = 0 if index == 4 else pygame.mixer.get_num_channels() - 1
                    pygame.mixer.Channel(slot).play(effect)
        trip.sounds.clear()

    def finish_sortie(self):
        self.sortie.takeoff()
        self.play_effects(self.sortie)
        if self.sortie.report:
            key = "text.fwiffo" if self.sortie.name == "Pluto" else "text.moonbase"
            path = self.content.lookup(key, "STRTAB")
            text = self.content.text(path).partition("\n")[2].strip()
            if not text:
                raise ContentError("Missing surface report.")
            self.report = SurfaceReport(text)
        self.message = self.sortie.notice
        if self.sortie.crew:
            self.transit = "graphics.landerreturn", self.sortie
            self.focus = self.actions().index("Dispatch")
        else:
            self.focus = 0
        self.sortie = None
        self.held.clear()

    def scroll(self, steps):
        """Positive steps move forward in the current menu. Never confirm a choice."""
        if self.page:
            self.repeat_transfer = None
            self.inventory_input(None, None, wheel_steps=steps)
        elif self.menu:
            self.menu_input(None, steps, False, False)
        elif self.state.stage:
            if steps % 2:
                self.encounter_focus = "game" if self.encounter_focus == "continue" else "continue"
        elif self.state.flight.orbit:
            self.focus = (self.focus + steps) % len(self.actions())
        else:
            self.focus_navigation(steps)

    def handle(self, event):
        if event.type == pygame.QUIT:
            quit_game(self.screen, self.sounds)
            return
        if event.type in (pygame.WINDOWFOCUSLOST, pygame.KEYUP):
            if event.type == pygame.WINDOWFOCUSLOST or self.repeat_transfer and event.key == self.repeat_transfer[0]:
                self.repeat_transfer = None
            if event.type == pygame.KEYUP:
                self.held.discard(event.key)
            else:
                self.held.clear()
                if self.transferring:
                    self.inventory_button = "back"
                if self.sortie:
                    self.sortie.fire_pressed = False
                if self.chart:
                    self.chart.drag = None
            return
        f = self.state.flight
        if self.page == "Star Map" and event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONUP):
            if self.chart.search is None:
                self.chart.pointer(event, self.view.local(event.pos))
            return
        click = event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
        in_menu = self.page or self.menu or self.flight_focus is not None or f.orbit or self.state.stage
        back_click = in_menu and not self.sortie and menu_keys.back_click(event)
        key = event.key if event.type == pygame.KEYDOWN else None
        wheel = event.y if event.type == pygame.MOUSEWHEEL else 0
        if not click and not back_click and key is None and not wheel:
            return
        command = menu_keys.BACK if back_click else self.keys.get(key, (None, None))[1]
        select = command == menu_keys.SELECT
        back = command == menu_keys.BACK or key == pygame.K_ESCAPE
        point = self.view.local(event.pos) if click else None
        action = button_at(self.view.buttons, point) if click else None
        if self.report:
            if click or (key is not None and not getattr(event, "repeat", False)):
                if self.report.complete:
                    self.report = None
                else:
                    self.report.reveal()
            return
        if self.sortie:
            if not self.sortie.crew:
                return
            if back or action == "takeoff":
                self.finish_sortie()
            elif select:
                self.sortie.fire_pressed = True
                self.held.add(key)
            elif command in menu_keys.DIRECTIONS:
                self.held.add(key)
            return
        if self.scan_started is not None:
            # Consume the dismissal even on the last sweep, before a click
            # can pick a site or a direction can change the selected button.
            if click or (key is not None and not getattr(event, "repeat", False)):
                self.update_scan(skip=True)
            return
        if self.choosing and (back or key == pygame.K_BACKSPACE):
            self.orbit_action("Cancel")
            return
        step = -1 if command in (menu_keys.UP, menu_keys.LEFT) else 1
        if (key == pygame.K_PAUSE and not command) or (back and self.state.stage):
            self.held.clear()
            self.repeat_transfer = None
            return "game"
        if self.page == "Star Map":
            return self.chart_input(event, key, command, action, select, back, wheel)
        if wheel:
            return self.scroll(-wheel)
        cargo_key = key == pygame.K_c and command is None
        if self.page:
            if cargo_key and self.page == "Cargo":
                self.page = None
                return
            if getattr(event, "repeat", False) and self.page == "Roster":
                return
            self.repeat_transfer = None
            moved = self.inventory_input(action, command)
            if moved and self.page == "Roster" and command in (menu_keys.UP, menu_keys.DOWN):
                self.repeat_transfer = key, command, self.item, self.view.controls.ticks() + 400
            return
        if self.menu:
            return self.menu_input(action, step if command in menu_keys.DIRECTIONS else 0, select, back)
        # Browsing never changes the active course or the saved destination.
        if (click and not f.orbit and not self.state.stage and action in self.navigation_options
                and action != self.flight_focus):
            return self.focus_navigation(target=action)
        if self.flight_focus is not None:
            if back:
                self.flight_focus = None
                return
            if command in menu_keys.DIRECTIONS:
                return self.move_navigation(command)
            if select:
                action, select = self.flight_focus, False
            elif not action:
                return
            self.flight_focus = None
        elif not f.orbit and not self.state.stage and command == menu_keys.DOWN:
            return self.focus_navigation()
        if action == "resume":
            return
        if back or action == "menu" or (select and self.state.location == hyperspace.SPACE):
            self.open_menu()
            return
        if self.state.stage:
            if command in menu_keys.DIRECTIONS:
                self.encounter_focus = "game" if self.encounter_focus == "continue" else "continue"
            elif select or action == self.encounter_focus:
                return self.encounter_focus
            elif action in ("game", "continue"):
                self.encounter_focus = action
            return
        if cargo_key and not self.choosing:
            self.open_inventory("Cargo")
            return
        if f.orbit:
            if click and MAP.collidepoint(point):
                self.site = ((point[0] - MAP.x) / 4, (point[1] - MAP.y) / 4)
                self.choose_site()
            elif self.choosing and command in menu_keys.DIRECTIONS:
                self.focus = 0
                self.held.add(key)
                self.move_site({command})
            elif select:
                self.orbit_action(self.actions()[self.focus])
            elif action in self.actions():
                if self.actions()[self.focus] == action:
                    self.orbit_action(action)
                else:
                    self.focus = self.actions().index(action)
            elif key == pygame.K_BACKSPACE:
                self.orbit_action("Leave orbit")
            elif not self.choosing and command in menu_keys.DIRECTIONS:
                self.focus = (self.focus + step) % len(self.actions())
            return

        if self.state.location == hyperspace.SPACE:
            if action == "brake" or key == pygame.K_END:
                self.state.travel.course = None
                self.held.clear()
            elif action and action.startswith(("star ", "radar ")):
                self.open_chart()
                self.chart.focus(BY_NAME[action.split(" ", 1)[1]].point)
                self.chart.plot()
                self.chart.magnify(1)
            elif command in menu_keys.DIRECTIONS:
                self.held.add(key)
        elif action == "cancel":
            self.held.clear()
            self.state.travel.course = f.target = None
            f.braking = False
        elif action == "leave" or (key == pygame.K_BACKSPACE and f.system not in BY_NAME):
            self.state.travel.course = None
            f.leave_system()
            self.resume()
        elif (key == pygame.K_END and command is None) or action == "brake":
            self.state.travel.course = None
            f.target = None
            f.braking = bool(f.vx or f.vy)
        elif action and action.removeprefix("go ") in f.destinations:
            self.state.travel.course = None
            f.braking = False
            f.selected = f.target = action.removeprefix("go ")
        elif command in menu_keys.DIRECTIONS:
            self.held.add(key)

    def move_site(self, pressed):
        dx = (menu_keys.RIGHT in pressed) - (menu_keys.LEFT in pressed)
        dy = (menu_keys.DOWN in pressed) - (menu_keys.UP in pressed)
        self.site = (self.site[0] + dx) % WIDTH, min(HEIGHT - 1, max(0, self.site[1] + dy))

    def tick(self):
        if self.flight_focus is not None:
            return
        if self.menu or self.page:
            if self.page == "Star Map":
                self.chart.tick({self.keys[key][1] for key in self.held})
            return
        self.frame += 1
        if self.scan_started is not None:
            self.update_scan()
        pressed = {self.keys[key][1] for key in self.held}
        turn = (menu_keys.RIGHT in pressed) - (menu_keys.LEFT in pressed)
        thrust = menu_keys.UP in pressed
        s, f = self.state, self.state.flight
        if self.sortie:
            self.sortie.tick(turn, thrust, menu_keys.SELECT in pressed)
            if self.sortie.done and (self.sortie.crew or self.sortie.death == lander.DEATH_WAIT):
                self.finish_sortie()
            else:
                self.play_effects(self.sortie)
                if self.sortie.crew and self.sortie.notice:
                    self.message = self.sortie.notice
        elif self.choosing:
            self.move_site(pressed)
        elif not f.orbit and not s.stage:
            system, location = f.system, s.location
            arrival = hyperspace.tick(s, turn, thrust)
            if s.location != location:
                self.resume()
                return
            if f.system != system:
                self.resume()
            if s.location != "Sol":
                if arrival:
                    self.message = f"{s.location} {arrival}    /    Planetary surveys outside Sol are not available yet."
                return
            if arrival == "Starbase":
                if s.established:
                    s.stage = "docked"
                    return "continue"
                return "hayes"
            if f.orbit:
                if f.orbit not in s.visited:
                    s.visited.append(f.orbit)
                self.site = WIDTH / 2, HEIGHT / 2
                self.resume()
            elif f.probe:
                dx, dy = f.x - f.probe[0], f.y - f.probe[1]
                distance = hypot(dx, dy)
                if distance <= 34:
                    return "drone"
                f.probe = [f.probe[0] + 9 * dx / distance, f.probe[1] + 9 * dy / distance]

    def animate_transit(self, clock):
        (key, trip), self.transit = self.transit, None
        landing = key == "graphics.landerlaunch"
        # LandingTakeoffSequence crosses the surface in 13 accelerating
        # steps. Hazards develop during IdlePlanetSide but cannot hurt crew.
        steps = 13
        idle = lander.FPS if landing else lander.FPS // 2
        trip.sounds.append(10 if landing else 11)
        self.play_effects(trip)
        for sequence in ((key, "surface") if landing else ("surface", key)):
            surface = sequence == "surface"
            length = steps + idle if surface else 28 if landing else 20
            progress = 0
            advanced = 0
            while True:
                if surface:
                    while advanced < int(progress):
                        trip.advance_effects()
                        trip.hazards_tick(transit=True)
                        advanced += 1
                    self.play_effects(trip)
                    step = min(steps, length - progress if landing else progress)
                    frame = trip, round(2 * step * (step + 1))
                else:
                    frame = int(progress)
                self.view.draw(self, (sequence, frame))
                draw_training_cue(self.screen)
                pygame.display.flip()
                elapsed = clock.tick()
                skip = False
                for event in self.view.controls.events(self.sounds):
                    if event.type == pygame.QUIT:
                        quit_game(self.screen, self.sounds)
                    if event.type == pygame.WINDOWFOCUSLOST:
                        clock.reset()
                    if event.type in (pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN):
                        skip = True
                if skip or progress >= length:
                    if surface and skip:
                        # Skipping the visuals must not reroll the landing.
                        for _ in range(advanced, length):
                            trip.advance_effects()
                            trip.hazards_tick(transit=True)
                        trip.sounds.clear()
                    break
                progress += elapsed * (lander.FPS if surface else 22)
                if surface:
                    progress = min(length, progress)
                elif progress >= length:
                    break

    def input_layout(self):
        """Only reuse click targets while the same controls are on screen."""
        return (self.menu is not None, self.page, self.chart is not None and self.chart.search is not None,
                self.choosing, self.transferring, self.report is not None, self.scan_started is not None)

    def scene(self):
        clock = PresentationClock(const.FPS, const.VIDEO_FPS_MULTIPLIER)
        orbit, location = self.state.flight.orbit, self.state.location
        rate = hyperspace.FPS if location == hyperspace.SPACE else navigation.FPS
        scheduler = FixedStepScheduler(lander.FPS if self.sortie else rate, start_ready=False)
        motion = None
        alpha = 0
        while orbit == self.state.flight.orbit and location == self.state.location:
            if self.transit and not self.report:
                self.animate_transit(clock)
                if self.state.stage == "fwiffo":
                    return "continue"
                clock.reset()
                scheduler = FixedStepScheduler(lander.FPS if self.sortie else rate, start_ready=False)
                motion = None
            if self.report and self.report.update(self.view.controls.ticks()):
                self.report_sound()
            self.view.draw(motion.render(self, alpha) if motion else self)
            draw_training_cue(self.screen)
            pygame.display.flip()
            elapsed = clock.tick()
            layout = self.input_layout()
            transfer_visible = self.transferring
            browsing = not (self.report or self.sortie or self.scan_started is not None or self.page == "Star Map"
                            or self.transferring or self.page and not self.has_inventory_items())
            for event in self.view.controls.events(self.sounds, wheel_select=browsing):
                if (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
                        and layout != self.input_layout()):
                    continue
                if event.type == pygame.MOUSEWHEEL and self.transferring and not transfer_visible:
                    continue
                result = self.handle(event)
                # Re-entering transfers in the same batch also needs a redraw.
                transfer_visible = transfer_visible and self.transferring
                if event.type == pygame.WINDOWFOCUSLOST:
                    # The pause dialog consumes its own time and input.
                    clock.reset()
                if result == "game":
                    game_menu(self)
                    clock.reset()
                    elapsed = 0
                    motion = None
                    break
                if result:
                    return result
                if (self.transit and not self.report) or orbit != self.state.flight.orbit:
                    break
            if self.transit:
                continue
            if orbit != self.state.flight.orbit:
                return
            self.repeat_crew()
            moving = (self.sortie or not orbit) and not (
                self.menu or self.page or self.flight_focus is not None or self.state.stage)
            if not moving:
                motion = None
            steps, alpha = scheduler.advance(elapsed)
            for _ in range(steps):
                motion = Motion(self) if moving else None
                result = self.tick()
                if result:
                    return result
                if self.transit or orbit != self.state.flight.orbit or location != self.state.location:
                    break
                if motion and motion.trip and not self.sortie:
                    # Loss returns directly to the orbital survey.
                    motion = None
                    scheduler = FixedStepScheduler(rate, start_ready=False)
                    break

    def proceed(self):
        s = self.state
        stage = s.stage
        if stage in ("fwiffo", "ilwrath", "alliance"):
            speaker, converse = {"fwiffo": ("spathi", encounters.fwiffo),
                                 "ilwrath": ("ilwrath", encounters.challenge),
                                 "alliance": ("commander", encounters.alliance)}[stage]
            with commander.contact(self, speaker) as say:
                converse(s, say)
        elif stage in ("spathi", "defend"):
            from .combat import Encounter
            Encounter(self).run()
        elif stage in ("ready", "docked"):
            from .starbase import visit
            return visit(self)
        if s.stage == "lost":
            choose(self, "Flagship destroyed", ["Campaign menu"],
                   (f"Captain {s.captain_name} was lost.",))
            return True
        self.resume()

    def advance_encounters(self):
        # Loaded checkpoints can start anywhere, including after the jump.
        while self.state.stage:
            stage = self.state.stage
            try:
                if self.proceed():
                    return True
            except ContentError as exc:
                self.message = str(exc)
                break
            if self.state.stage == stage:
                break

    def run(self):
        try:
            if self.advance_encounters():
                return
            while True:
                orbit = self.state.flight.orbit
                key = f"music.orbit{WORLD_TYPES[orbit] % 5 + 1}" if orbit else "music.space"
                if self.state.location == hyperspace.SPACE:
                    key = "music.hyperspace"
                path = self.content.lookup(key, "MUSICRES")
                with campaign_music(self.audio, self.content.read(path), .25) as music:
                    if music:
                        music.play(loops=-1)
                    result = self.scene()
                if result == "continue":
                    if self.advance_encounters():
                        return
                elif result in ("drone", "hayes"):
                    encounter = commander.drone_warning if result == "drone" else commander.speak_to_commander
                    try:
                        encounter(self.content, self.screen, self.sounds, self.audio, self.state)
                    except ContentError as exc:
                        # Leave the ship in flight and allow saving if a voice pack is missing.
                        self.state.flight.stop()
                        self.held.clear()
                        self.message = str(exc)
                        if result == "drone":
                            self.state.flight.probe = None
                        continue
                    if self.state.probe_delivered:
                        self.state.flight.probe = None
                    self.resume()
                    if self.advance_encounters():
                        return
        finally:
            if pygame.mixer.get_init():
                for sound in self.effects.values():
                    sound.stop()
