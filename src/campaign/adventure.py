"""Run campaign flight, surveys and encounters in the StarAI window."""

from io import BytesIO
from math import hypot
from pathlib import PurePosixPath

import pygame

from src.UI import menu_keys
from src.UI.training_cue import draw_training_cue, quit_game
from . import commander, encounters, hyperspace, lander, navigation
from .content import ContentError
from .controls import campaign_keys
from .media import campaign_music
from .sol import GIANTS, HEIGHT, SHIELDED, WIDTH, WORLDS, WORLD_TYPES
from .sol_view import MAP, SCAN_TICKS, SURFACE, ZOOM, SolView, button_at
from .starmap import Chart, STEPS
from .stars import BY_NAME


SCANS = {"Auto scan": lander.ALL, "Minerals": lander.MINERAL,
         "Energy": lander.ENERGY, "Biological": lander.BIOLOGICAL}
COMMANDS = ("Scan", "Star Map", "Devices", "Cargo", "Roster", "Game", "Navigate")


class Adventure:
    def __init__(self, content, screen, sounds, audio, state, pause):
        self.content = content
        self.screen = screen
        self.sounds = sounds
        self.audio = audio
        self.state = state
        self.pause = pause
        self.view = SolView(content, screen)
        self.keys = campaign_keys()
        self.show_cargo = False
        self.menu = self.page = None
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
        if s.stage:
            self.message = "Space or Esc opens the campaign menu. You can save here."
        elif s.location == hyperspace.SPACE:
            self.message = "Release thrust to slow down. Fly into a star to enter its system."
        elif s.location != "Sol":
            self.message = "Fly to a planet for a closer look. Surveys outside Sol are not available yet."
        elif s.flight.orbit:
            self.message = "Choose a scan or select a landing site."
            if s.flight.orbit == SHIELDED:
                self.message = "Earth is enclosed in a slave shield."
            elif s.flight.orbit in GIANTS:
                self.message = "Gas giant. No solid surface for a landing."
        elif s.established:
            self.message = f"Starbase operational. {s.resource_units} RU. Approach Starbase for services."
        elif s.radioactives_provided:
            self.message = ("Report to Hayes at Starbase." if s.moonbase_destroyed
                            else "Investigate the Moon near Earth.")
        elif s.cargo[6]:
            self.message = "Radioactives aboard. Approach Starbase near Earth."
        elif s.starbase_visited:
            self.message = "Hayes needs radioactives. Survey Mercury for uranium."
        else:
            self.message = "Approach Earth and rendezvous with Starbase."
        if s.flight.system == "Earth" and not s.probe_delivered and not s.flight.probe:
            s.flight.probe = list(navigation.CENTER)

    def stage_title(self):
        return {"fwiffo": "Incoming transmission from Pluto", "spathi": "Spathi Eluder",
                "ilwrath": "Ilwrath Avenger incoming", "defend": "Defend the starbase",
                "alliance": "Victory! Commander Hayes is calling", "ready": "Two weeks later",
                "docked": "Earth Starbase", "lost": "Flagship destroyed"}[self.state.stage]

    def actions(self):
        if self.choosing:
            return ("Launch", "Cancel")
        if self.state.flight.orbit == SHIELDED:
            return ("Leave orbit",)
        # menustat.h, rotated to start on ScanSystem's default selection.
        return ("Auto scan", "Dispatch lander", "Minerals", "Energy", "Biological", "Exit scan")

    def hint(self):
        if self.page == "Star Map":
            if self.chart.search is not None:
                return "Type a star name    Tab next match    Enter ends search    Esc closes search"
            return "Arrows move    PgUp / PgDn or wheel zoom    Drag to pan    / search    Click or Enter plots    Esc exits map"
        if self.page == "Local map":
            return "Select a local destination with arrows or click    Enter plots course    Esc goes back"
        if self.page:
            return "Enter, Esc or Back returns to the command menu"
        if self.menu:
            return "Arrows select    Enter confirms    Space or Esc goes back    F1 opens Game"
        if self.sortie:
            return "Click terrain or map to drive    Left / Right turn    Up moves    Esc returns to orbit"
        if self.report or self.state.stage:
            return "Press Enter or click to continue"
        if self.choosing:
            return "Click map or use arrows to select site    Enter launches    Esc cancels"
        if self.state.flight.orbit:
            if self.scan_started is not None:
                return "Space finishes scan    Click another scan to switch    Click map to select site"
            return "Arrows select    Enter confirms    Click map to select site    Space menu    Backspace leaves orbit"
        if self.state.location == hyperspace.SPACE:
            return "Left / Right turn    Up thrusts    Steering cancels autopilot    Space menu    F1 Game"
        return ("Click or Down + Enter    Left / Right turn    Up thrusts    End brakes    Space menu"
                + ("    Backspace exits system" if self.state.flight.system not in BY_NAME else "    Fly off edge to leave"))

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
        self.state.scans[name] = self.state.scans.get(name, 0) | mask
        results = []
        if mask & lander.MINERAL:
            nodes = list(lander.remaining(self.state, name))
            results.append(f"{len(nodes)} deposits")
            if any(node.category == 6 for _, node in nodes):
                results.append("Radioactives in gold")
        if mask & lander.ENERGY:
            if ((name == "Moon" and not self.state.moonbase_destroyed)
                    or (name == "Pluto" and not self.state.pluto_found)):
                results.append("Energy signal in white")
            else:
                results.append("No energy")
        if mask & lander.BIOLOGICAL:
            results.append("10 moving objects in green" if name == "Moon" else "No life")
        self.message = "    /    ".join(results)
        if action == "Auto scan":
            self.focus = self.actions().index("Dispatch lander")

    def choose_site(self):
        self.scan_started = None
        error = lander.landing_error(self.state)
        if error:
            self.message = error
            return
        self.choosing = True
        self.focus = 0
        cost = WORLDS[self.state.flight.orbit].cost
        self.message = f"Launch costs {cost / 100:.2f} fuel. Touchdown may drift from the selected site."

    def orbit_action(self, action):
        f = self.state.flight
        if action in SCANS:
            self.scan(action)
        elif action == "Dispatch lander":
            self.choose_site()
        elif action == "Launch":
            self.scan_started = None
            self.sortie = lander.Sortie(self.state, self.site)
            self.transit = "graphics.landerlaunch"
            self.choosing = False
            self.held.clear()
            self.message = "Drive over deposits and energy signals."
            self.play_effects()
        elif action == "Cancel":
            self.choosing = False
            self.focus = 0
            self.resume()
        elif action == "Exit scan":
            self.open_menu()
        elif action == "Leave orbit":
            self.active_scan = self.scan_started = None
            f.orbit = None
            self.focus = 0
            self.resume()

    @property
    def commands(self):
        return COMMANDS if self.state.flight.orbit else COMMANDS[1:]

    def open_menu(self):
        self.held.clear()
        self.scan_started = None
        self.menu = self.commands[0]
        self.page = None

    def open_chart(self):
        self.held.clear()
        self.page = self.menu = "Star Map"
        self.chart = Chart(self.state)

    def chart_input(self, event, key, command, action, select, back, wheel):
        chart = self.chart
        state = self.state
        if chart.search is not None:
            if key is not None:
                chart.search_key(event)
            elif action in ("back", "search"):
                chart.search = None
            return
        if back or action in ("back", "fly"):
            self.held.clear()
            self.page = self.chart = None
            if chart.course:
                if state.flight.orbit:
                    self.orbit_action("Leave orbit")
                state.flight.target = None
                state.flight.braking = False
                state.travel.course = list(chart.course)
                self.menu = None
            else:
                state.travel.course = None
                if not state.flight.orbit:
                    self.menu = None
        elif key in (pygame.K_SLASH, pygame.K_F6) or action == "search":
            self.held.clear()
            chart.search = ""
            chart.matches = []
        elif key in (pygame.K_PAGEUP, pygame.K_KP_PLUS) or wheel > 0 or action == "zoom in":
            chart.magnify(1)
        elif key in (pygame.K_PAGEDOWN, pygame.K_KP_MINUS) or wheel < 0 or action == "zoom out":
            chart.magnify(-1)
        elif action == "clear":
            chart.course = None
            chart.focus(chart.ship)
        elif (key == pygame.K_l or action == "local") and state.location != hyperspace.SPACE:
            self.held.clear()
            self.page = "Local map"
            self.destination = state.flight.selected
        elif command in STEPS:
            self.held.add(key)
            chart.step(*STEPS[command])
            chart.repeat = 6
        elif select:
            chart.plot()
        elif event.type == pygame.MOUSEBUTTONDOWN:
            chart.pointer(event, self.view.local(event.pos))

    def menu_input(self, action, step, select, back):
        f = self.state.flight
        if back or action == "back":
            if self.page:
                self.page = None
            else:
                self.menu = None
            return
        if self.page == "Local map":
            if step:
                self.destination = f.destinations[(f.destinations.index(self.destination) + step) % len(f.destinations)]
            if select or action and action.removeprefix("go ") in f.destinations:
                if f.orbit:
                    self.orbit_action("Leave orbit")
                f.selected = f.target = action.removeprefix("go ") if action else self.destination
                self.state.travel.course = None
                f.braking = False
                self.menu = self.page = None
            return
        if self.page:
            if select:
                self.page = None
            return
        if step:
            self.menu = self.commands[(self.commands.index(self.menu) + step) % len(self.commands)]
        if action in self.commands:
            self.menu = action
        elif not select and action != "activate":
            return
        if self.menu == "Game":
            self.menu = None
            return "pause"
        if self.menu == "Star Map":
            self.open_chart()
        elif self.menu in ("Navigate", "Scan"):
            if self.menu == "Navigate" and f.orbit:
                self.orbit_action("Leave orbit")
            elif self.menu == "Scan":
                self.focus = 0
            self.menu = None
        else:
            self.page = self.menu
            self.destination = f.selected

    def play_effects(self):
        if self.audio and self.audio.enabled and pygame.mixer.get_init():
            for index in self.sortie.sounds:
                if index not in self.effects:
                    path = self.content.lookup("sounds.lander", "SNDRES")
                    files = [s.strip() for s in self.content.text(path).splitlines() if s.strip()]
                    if index >= len(files):
                        raise ContentError("Missing lander sound.")
                    data = self.content.read(str(PurePosixPath(path).parent / files[index]))
                    self.effects[index] = pygame.mixer.Sound(file=BytesIO(data))
                self.effects[index].play()
        self.sortie.sounds.clear()

    def finish_sortie(self):
        self.sortie.takeoff()
        self.play_effects()
        if self.sortie.report:
            key = "text.fwiffo" if self.sortie.name == "Pluto" else "text.moonbase"
            path = self.content.lookup(key, "STRTAB")
            self.report = self.content.text(path).partition("\n")[2].strip()
            if not self.report:
                raise ContentError("Missing surface report.")
        self.message = self.sortie.notice
        if self.sortie.crew:
            self.transit = "graphics.landerreturn"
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
        select = command == menu_keys.SELECT or key == pygame.K_RETURN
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
            elif click and SURFACE.collidepoint(point):
                x, y = self.sortie.point
                self.sortie.target = ((x + (point[0] - SURFACE.centerx) / ZOOM) % WIDTH,
                                      min(HEIGHT - .25, max(0, y + (point[1] - SURFACE.centery) / ZOOM)))
            elif click and MAP.collidepoint(point):
                self.sortie.target = ((point[0] - MAP.x) / 4, (point[1] - MAP.y) / 4)
            elif command in menu_keys.DIRECTIONS:
                self.held.add(key)
            return
        if self.scan_started is not None and back:
            self.scan_started = None
            return
        if self.choosing and (back or key == pygame.K_BACKSPACE):
            self.orbit_action("Cancel")
            return
        step = -1 if wheel > 0 or command in (menu_keys.UP, menu_keys.LEFT) else 1
        if key in (pygame.K_F1, pygame.K_PAUSE) or action == "pause" or (back and self.state.stage):
            self.held.clear()
            return "pause"
        if self.page == "Star Map":
            return self.chart_input(event, key, command, action, select, back, wheel)
        if self.menu:
            return self.menu_input(action, step if wheel or command in menu_keys.DIRECTIONS else 0, select, back)
        if back or action == "menu" or (select and self.state.location == hyperspace.SPACE):
            self.open_menu()
            return
        if self.state.stage:
            if select or action == "continue":
                return "continue"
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
            elif key == pygame.K_BACKSPACE or action == "Leave orbit":
                self.orbit_action("Leave orbit")
            elif not self.choosing and (wheel or command in menu_keys.DIRECTIONS):
                self.focus = (self.focus + step) % len(self.actions())
            return

        if action == "chart":
            self.open_chart()
        elif action == "cargo" or (key == pygame.K_c and command is None):
            self.show_cargo = not self.show_cargo
        elif self.state.location == hyperspace.SPACE:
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
        elif command == menu_keys.DOWN or wheel:
            f.selected = f.destinations[(f.destinations.index(f.selected) + step) % len(f.destinations)]
            f.target = None
        elif command in menu_keys.DIRECTIONS:
            self.held.add(key)

    def move_site(self, pressed):
        dx = (menu_keys.RIGHT in pressed) - (menu_keys.LEFT in pressed)
        dy = (menu_keys.DOWN in pressed) - (menu_keys.UP in pressed)
        self.site = (self.site[0] + dx) % WIDTH, min(HEIGHT - 1, max(0, self.site[1] + dy))

    def tick(self):
        self.frame += 1
        if self.menu:
            if self.page == "Star Map":
                self.chart.tick({self.keys[key][1] for key in self.held})
            return
        if self.scan_started is not None and self.frame - self.scan_started >= self.scan_mask.bit_count() * SCAN_TICKS:
            self.scan_started = None
        pressed = {self.keys[key][1] for key in self.held}
        turn = (menu_keys.RIGHT in pressed) - (menu_keys.LEFT in pressed)
        thrust = menu_keys.UP in pressed
        s, f = self.state, self.state.flight
        if self.sortie:
            self.sortie.tick(turn, thrust)
            if self.sortie.done:
                self.finish_sortie()
            else:
                self.play_effects()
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
        # AnimateLaunch in lander.c plays both sets at 22 frames per second.
        key, self.transit = self.transit, None
        for index in range(28 if key == "graphics.landerlaunch" else 20):
            self.view.draw(self, (key, index))
            draw_training_cue(self.screen)
            pygame.display.flip()
            clock.tick(22)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    quit_game(self.screen, self.sounds)
                if event.type in (pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN):
                    return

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
            for event in pygame.event.get():
                result = self.handle(event)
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
            if s.stage == "lost":
                from .panel import choose
                choose(self, "Flagship destroyed", ["Campaign menu"],
                       ("Captain Zelnick was lost.", "Load a saved campaign to try again."))
                return True
        elif stage in ("ready", "docked"):
            from .starbase import visit
            return visit(self)
        self.resume()
        if stage == "spathi" and not s.stage:
            self.message = f"Encounter over. {s.resource_units} RU."
        elif stage == "fwiffo" and not s.stage and any(e["ship"] == "Spathi" for e in s.escorts):
            self.message = "Captain Fwiffo and his Eluder have joined your fleet."

    def run(self):
        try:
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
                if result == "pause":
                    if self.pause(self.state):
                        return
                elif result == "continue":
                    try:
                        if self.proceed():
                            return
                    except ContentError as exc:
                        self.message = str(exc)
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
        finally:
            if pygame.mixer.get_init():
                for sound in self.effects.values():
                    sound.stop()
