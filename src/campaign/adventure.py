"""Run campaign flight, surveys and encounters in the StarAI window."""

from io import BytesIO
from math import hypot
from pathlib import PurePosixPath

import pygame

from src.UI import menu_keys, ui
from src.UI.training_cue import draw_training_cue, quit_game
from . import commander, encounters, hyperspace, lander, navigation
from .content import ContentError
from .controls import campaign_keys
from .frame import escort_rect
from .media import campaign_music
from .panel import choose, game_menu
from .sol import GIANTS, HEIGHT, SHIELDED, WIDTH, WORLD_TYPES
from .sol_view import MAP, SCAN_TICKS, SURFACE, ZOOM, SolView, button_at
from .starmap import CHART_KEYS, Chart, STEPS
from .stars import BY_NAME
from .state import ESCORT_CAPACITY


SCANS = {"Auto scan": lander.ALL, "Minerals": lander.MINERAL,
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
        self.transferring = False
        self.chart = None
        self.active_scan = None
        self.scan_started = None
        self.held = set()
        self.frame = self.focus = 0
        self.choosing = False
        self.site = WIDTH / 2, HEIGHT / 2
        self.sortie = None
        self.transit = None
        self.report = ""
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
        # menustat.h, rotated to start on ScanSystem's default selection.
        return ("Auto scan", "Dispatch lander", "Minerals", "Energy", "Biological", "Back")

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
        results = []
        if mask & lander.MINERAL:
            nodes = list(lander.remaining(self.state, name))
            results.append(f"{len(nodes)} deposits")
        if mask & lander.ENERGY:
            if ((name == "Moon" and not self.state.moonbase_destroyed)
                    or (name == "Pluto" and not self.state.pluto_found)):
                results.append("Energy signal")
            else:
                results.append("No energy")
        if mask & lander.BIOLOGICAL:
            results.append("10 moving objects" if name == "Moon" else "No life")
        self.message = "    /    ".join(results)

    def update_scan(self, *, skip=False, finish=False):
        phase = (self.frame - self.scan_started) // SCAN_TICKS
        if skip:
            phase += 1
            self.scan_started = self.frame - phase * SCAN_TICKS
        if self.active_scan != lander.ALL:
            if phase:
                self.scan_started = None
            return
        complete = finish or phase >= 3
        discovered = lander.ALL if complete else (1 << phase) - 1
        if discovered:
            name = self.state.flight.orbit
            self.state.scans[name] = self.state.scans.get(name, 0) | discovered
        if complete:
            self.scan_started = None
            self.focus = self.actions().index("Dispatch lander")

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
        elif action == "Dispatch lander":
            self.choose_site()
        elif action == "Launch":
            self.scan_started = None
            self.sortie = lander.Sortie(self.state, self.site)
            self.transit = "graphics.landerlaunch", self.sortie
            self.choosing = False
            self.held.clear()
            self.message = ""
        elif action == "Cancel":
            self.choosing = False
            self.focus = 0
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
            if f.system not in BY_NAME:
                options += ("leave",)
        if self.flight_focus is not None and (f.target or self.state.travel.course):
            options += ("resume",)
        return (*options, "brake", "menu")

    def focus_navigation(self, step=0):
        self.held.clear()
        f = self.state.flight
        entering = self.flight_focus is None
        if entering:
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
            if action in ("back", "search") or (back and not getattr(event, "unicode", "").isprintable()):
                chart.search = None
                chart.action = None
            elif key is not None:
                chart.search_key(event)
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
        self.page = name
        self.item = 0
        self.transferring = False

    def inventory_input(self, action, command, wheel):
        state = self.state
        select = command == menu_keys.SELECT
        if action == "back" or command == menu_keys.BACK:
            if self.transferring:
                self.transferring = False
            else:
                self.page = None
            return
        step = -wheel if wheel else {menu_keys.UP: -1, menu_keys.DOWN: 1}.get(command, 0)
        if self.page == "Cargo":
            if isinstance(action, int):
                self.item = action
            elif not select:
                if command in (menu_keys.LEFT, menu_keys.RIGHT):
                    step = -1 if command == menu_keys.LEFT else 1
                self.item = (self.item + step) % len(state.cargo)
                return
            success = bool(state.cargo[self.item])
            state.cargo[self.item] = 0
        elif self.page == "Roster" and state.escorts:
            if isinstance(action, int):
                self.transferring = self.item != action or not self.transferring
                self.item = action
                return
            if select:
                self.transferring = not self.transferring
                return
            if not self.transferring:
                slots = {i: escort_rect(i) for i in range(len(state.escorts))}
                if step:
                    column = sorted((i for i in slots if i % 2 == self.item % 2), key=lambda i: slots[i].y)
                    self.item = column[(column.index(self.item) + step) % len(column)]
                elif command in (menu_keys.LEFT, menu_keys.RIGHT):
                    self.item = menu_keys.next_focus(slots, self.item, command)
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
        if self.sounds:
            self.sounds.play_sound(ui.SUCCESS_SOUND if success else ui.FAILURE_SOUND)

    def menu_input(self, action, step, select, back):
        f = self.state.flight
        if back or action == "back":
            self.menu = None
            return
        if step:
            self.menu = self.commands[(self.commands.index(self.menu) + step) % len(self.commands)]
        if action in self.commands:
            self.menu = action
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

    def play_effects(self, trip):
        if self.audio and self.audio.enabled and pygame.mixer.get_init():
            for index in trip.sounds:
                if index not in self.effects:
                    path = self.content.lookup("sounds.lander", "SNDRES")
                    files = [s.strip() for s in self.content.text(path).splitlines() if s.strip()]
                    if index >= len(files):
                        raise ContentError("Missing lander sound.")
                    data = self.content.read(str(PurePosixPath(path).parent / files[index]))
                    self.effects[index] = pygame.mixer.Sound(file=BytesIO(data))
                self.effects[index].play()
        trip.sounds.clear()

    def finish_sortie(self):
        self.sortie.takeoff()
        self.play_effects(self.sortie)
        if self.sortie.report:
            key = "text.fwiffo" if self.sortie.name == "Pluto" else "text.moonbase"
            path = self.content.lookup(key, "STRTAB")
            self.report = self.content.text(path).partition("\n")[2].strip()
            if not self.report:
                raise ContentError("Missing surface report.")
        self.message = self.sortie.notice
        if self.sortie.crew:
            self.transit = "graphics.landerreturn", self.sortie
        self.sortie = None
        self.focus = 0
        self.held.clear()

    def handle(self, event):
        if event.type == pygame.QUIT:
            quit_game(self.screen, self.sounds)
            return
        if event.type in (pygame.WINDOWFOCUSLOST, pygame.KEYUP):
            if event.type == pygame.KEYUP:
                self.held.discard(event.key)
            else:
                self.held.clear()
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
        key = event.key if event.type == pygame.KEYDOWN else None
        wheel = event.y if event.type == pygame.MOUSEWHEEL else 0
        if not click and key is None and not wheel and not (
                self.page == "Star Map" and event.type == pygame.MOUSEBUTTONDOWN):
            return
        command = self.keys.get(key, (None, None))[1]
        select = command == menu_keys.SELECT
        back = command == menu_keys.BACK or key == pygame.K_ESCAPE
        point = self.view.local(event.pos) if click else None
        action = button_at(self.view.buttons, point) if click else None
        if self.report:
            if click or select or back or key == pygame.K_SPACE:
                self.report = ""
            return
        if self.sortie:
            if back or action == "takeoff":
                self.finish_sortie()
            elif select or action == "fire":
                self.sortie.fire_pressed = True
                if select:
                    self.held.add(key)
            elif click and SURFACE.collidepoint(point):
                x, y = self.sortie.point
                self.sortie.target = ((x + (point[0] - SURFACE.centerx) / ZOOM) % WIDTH,
                                      min(HEIGHT - .25, max(0, y + (point[1] - SURFACE.centery) / ZOOM)))
            elif click and MAP.collidepoint(point):
                self.sortie.target = ((point[0] - MAP.x) / 4, (point[1] - MAP.y) / 4)
            elif command in menu_keys.DIRECTIONS:
                self.held.add(key)
            return
        if self.scan_started is not None and self.active_scan == lander.ALL:
            if key == pygame.K_SPACE or command in menu_keys.DIRECTIONS or select or action == "Auto scan":
                if not getattr(event, "repeat", False):
                    self.update_scan(skip=True)
            elif back or action == "Back":
                self.update_scan(finish=True)
            return
        if self.scan_started is not None and back:
            self.scan_started = None
            return
        if self.choosing and (back or key == pygame.K_BACKSPACE):
            self.orbit_action("Cancel")
            return
        step = -1 if wheel > 0 or command in (menu_keys.UP, menu_keys.LEFT) else 1
        if action == "game" or (key == pygame.K_PAUSE and not command) or (back and self.state.stage):
            self.held.clear()
            return "game"
        if self.page == "Star Map":
            return self.chart_input(event, key, command, action, select, back, wheel)
        cargo_key = key == pygame.K_c and command is None
        if self.page:
            if cargo_key and self.page == "Cargo":
                self.page = None
                return
            return self.inventory_input(action, command, wheel)
        if self.menu:
            return self.menu_input(action, step if wheel or command in menu_keys.DIRECTIONS else 0, select, back)
        # Browsing never changes the active course or the saved destination.
        if self.flight_focus is not None:
            if back:
                self.flight_focus = None
                return
            if wheel:
                return self.focus_navigation(step)
            if command in menu_keys.DIRECTIONS:
                return self.move_navigation(command)
            if select:
                action, select = self.flight_focus, False
            elif not action:
                return
            self.flight_focus = None
        elif not f.orbit and not self.state.stage and (command == menu_keys.DOWN or wheel):
            return self.focus_navigation(step if wheel else 0)
        if action == "resume":
            return
        if back or action == "menu" or (select and self.state.location == hyperspace.SPACE):
            self.open_menu()
            return
        if self.state.stage:
            if select or action == "continue":
                return "continue"
            return
        if cargo_key and not self.choosing:
            self.open_inventory("Cargo")
            return
        if f.orbit:
            if click and MAP.collidepoint(point):
                self.site = ((point[0] - MAP.x) / 4, (point[1] - MAP.y) / 4)
                self.choose_site()
            elif self.choosing and command in menu_keys.DIRECTIONS:
                self.held.add(key)
                self.move_site({command})
            elif select:
                self.orbit_action(self.actions()[self.focus])
            elif action in self.actions():
                self.orbit_action(action)
            elif key == pygame.K_BACKSPACE:
                self.orbit_action("Leave orbit")
            elif not self.choosing and (wheel or command in menu_keys.DIRECTIONS):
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
        elif select or (action and action.removeprefix("go ") in f.destinations):
            self.state.travel.course = None
            f.braking = False
            f.selected = f.target = action.removeprefix("go ") if action else f.selected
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
            if self.sortie.done:
                self.finish_sortie()
            else:
                self.play_effects(self.sortie)
                if self.sortie.notice:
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
        # Accelerate away from the ground, reversing the sequence on
        # descent. Keep all movement and hazard timers still in transit.
        steps = 21
        height = SURFACE.h // 2 + 32
        offsets = [round(height * i * (i + 1) / (steps * (steps + 1))) for i in range(steps + 1)]
        for sequence in ((key, "surface") if landing else ("surface", key)):
            if sequence == "surface":
                trip.sounds.append(10 if landing else 11)
                self.play_effects(trip)
                frames = ((trip, y) for y in (reversed(offsets) if landing else offsets))
            else:
                frames = range(28 if landing else 20)
            for frame in frames:
                self.view.draw(self, (sequence, frame))
                draw_training_cue(self.screen)
                pygame.display.flip()
                clock.tick(lander.FPS if sequence == "surface" else 22)
                skip = False
                for event in self.view.controls.events(self.sounds):
                    if event.type == pygame.QUIT:
                        quit_game(self.screen, self.sounds)
                    if event.type in (pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN):
                        skip = True
                if skip:
                    break

    def scene(self):
        clock = pygame.time.Clock()
        orbit, location = self.state.flight.orbit, self.state.location
        while orbit == self.state.flight.orbit and location == self.state.location:
            if self.transit and not self.report:
                self.animate_transit(clock)
                if self.state.stage == "fwiffo":
                    return "continue"
            self.view.draw(self)
            draw_training_cue(self.screen)
            pygame.display.flip()
            rate = hyperspace.FPS if location == hyperspace.SPACE else navigation.FPS
            clock.tick(lander.FPS if self.sortie else rate)
            for event in self.view.controls.events(self.sounds):
                result = self.handle(event)
                if result == "game":
                    game_menu(self)
                    break
                if result:
                    return result
                if (self.transit and not self.report) or orbit != self.state.flight.orbit:
                    break
            if self.transit:
                continue
            if orbit != self.state.flight.orbit:
                return
            result = self.tick()
            if result:
                return result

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

    def advance_encounters(self, *, confirmed=False):
        # Loaded checkpoints can start anywhere in the chain. Only wait
        # for input at the time jump or after an explicit cancel or error.
        while self.state.stage:
            stage = self.state.stage
            if stage == "ready" and not confirmed:
                break
            confirmed = False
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
                    if self.advance_encounters(confirmed=True):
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
