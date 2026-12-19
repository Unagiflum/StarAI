"""Run a finite Sol encounter as one StarAI battle, including replacement rounds."""

import pygame

from src import const
from src.Battle import battle
from src.Battle.fleet_hud import FleetDisplay
from src.Objects.Ships.registry import create_ship
from src.UI import menu_pointer
from .controls import CampaignExit, request_exit
from .flagship import Flagship, FlagshipAssets
from .frame import FORMATION
from .picker import pick_ship


# UQM's flee_preprocess uses 5-bit colour channels. DoRunAway starts
# one shade above the darkest red in the repeating sequence.
WARP_COLORS = tuple((r * 255 // 31, g * 255 // 31, g * 255 // 31)
                    for r, g in ((10, 0), (14, 0), (19, 0), (23, 0), (27, 0), (31, 0),
                                 (31, 4), (31, 10), (31, 15), (31, 19), (31, 25)))


def controller(label):
    return "user" if label == "User-Trained" else label.lower()


class Encounter:
    def __init__(self, game):
        self.game = game
        state = game.state
        self.stage = state.stage
        self.escaped = set()
        self.infinite_enemy = False
        self.formation_key = None
        self.warp_frame = None
        if self.stage == "defend":
            self.enemy = create_ship("Ilwrath", 2, audio_service=game.audio)
            self.enemy.current_hp = 7
            # ilwrath.c omits the AI cloak decision during this encounter.
            self.enemy.suppress_original_special = True
        elif self.stage == "spathi":
            self.enemy = create_ship("Spathi", 2, audio_service=game.audio)
            self.enemy.current_hp = 1
            self.enemy.captain_name = "Fwiffo"
        else:
            raise ValueError("No battle pending")
        self.escorts = []
        for entry in state.escorts:
            ship = create_ship(entry["ship"], 1, audio_service=game.audio)
            ship.current_hp = entry["crew"]
            ship.captain_name = entry.get("captain", ship.captain_name)
            self.escorts.append(ship)
        self.flagship = Flagship(state.equipment, state.crew, FlagshipAssets(game.content, game.audio),
                                 game.audio, state.captain_name, state.flagship_name)
        settings = state.settings
        enemy = controller(settings["Enemy pilot"])
        self.managers = {}
        for kind in ("Escort", "Flagship"):
            pilots = {1: controller(settings[kind + " pilot"]), 2: enemy}
            neural = any(key in ("user", "default") for key in pilots.values())
            self.managers[kind] = battle.prepare_battle_ai(
                pilots, model_inference_available=None if neural else False)

    def manager(self, ship):
        return self.managers["Flagship" if ship is self.flagship else "Escort"]

    def deploy(self):
        if self.game.state.settings["Ship selection"] == "Automatic":
            return next((ship for ship in self.escorts if ship.current_hp > 0 and ship not in self.escaped),
                        self.flagship)
        return pick_ship(self.game, self.flagship, self.escorts, self.escaped)

    def draw_formation(self, screen, area):
        escorts = tuple((entry["bay"], ship.name) for entry, ship in zip(self.game.state.escorts, self.escorts)
                        if ship.current_hp > 0)
        dest = FORMATION.fit(area)
        key = escorts, dest.size
        if self.formation_key != key:
            window = self.game.screen.get_rect()
            scale = min(window.w / const.SCREEN_WIDTH, window.h / const.SCREEN_HEIGHT)
            grid = self.game.view.formation(self.game.state.equipment, escorts, scale * dest.h / FORMATION.h)
            self.formation_image = pygame.transform.smoothscale(grid, dest.size)
            self.formation_key = key
        screen.fill("black", area)
        screen.blit(self.formation_image, dest)

    def hud_fleets(self):
        return {1: FleetDisplay(draw_formation=self.draw_formation),
                2: FleetDisplay(ships=(self.enemy,), infinite=self.infinite_enemy)}

    def finish(self, *, retreat=False):
        # All changes remain on the combat hulls until the encounter ends.
        state = self.game.state
        if state.stage != self.stage:
            return
        state.escorts = [
            {**entry, "crew": int(ship.current_hp)}
            for entry, ship in zip(state.escorts, self.escorts) if ship.current_hp > 0
        ]
        state.crew = max(0, int(self.flagship.current_hp) - 1)
        if self.flagship.current_hp <= 0:
            state.stage = "lost"
        elif retreat:
            state.fuel = max(0, state.fuel - 500)
            state.stage = ""
        elif self.stage == "defend":
            state.stage = "alliance"
        else:
            # encount.c awards one eighth of the Spathi shipyard cost.
            state.resource_units += 1800 >> 3
            state.stage = ""

    def next_round(self):
        if self.enemy.current_hp <= 0 or self.flagship.current_hp <= 0 or self.flagship in self.escaped:
            self.finish(retreat=self.flagship in self.escaped)
            return None
        selected = self.deploy()
        return (selected, self.enemy), self.manager(selected)

    def request_exit(self):
        request_exit(self.game.screen, self.game.sounds)
        menu_pointer.show_for_gameplay(self.game.screen)

    def start_warp(self, simulation):
        ship = simulation.player1
        if (not self.game.state.established or simulation.entry or simulation.aftermath
                or ship.current_hp <= 0 or self.warp_frame is not None):
            return
        self.warp_mass = ship.mass
        ship.mass = 100  # MAX_SHIP_MASS * 10 in DoRunAway
        ship.velocity = [0.0, 0.0]
        ship.reset_controls()
        self.warp_frame = 0
        ship.warp_color = (11 * 255 // 31, 0, 0)

    def advance_warp(self, simulation):
        """Follow DoRunAway and flee_preprocess while the ship is vulnerable."""
        ship = simulation.player1
        self.warp_frame += 1
        # First colour change at tick 3. Two cycles at two ticks per
        # colour, then two and a half cycles at one tick per colour.
        frame = self.warp_frame
        step = max(0, (frame - 1) // 2) if frame <= 81 else 40 + frame - 81
        interrupted = simulation.aftermath is not None or ship.current_hp <= 0
        if interrupted or step == 90:
            ship.mass = self.warp_mass
            self.warp_frame = ship.warp_color = None
            if interrupted:
                return False
            self.escaped.add(ship)
            return True
        if step:
            ship.warp_color = WARP_COLORS[10 - abs(10 - step % 20)]
        return False

    def run(self):
        menu_pointer.show_for_gameplay(self.game.screen)
        selected = self.deploy()
        try:
            battle.run(self.game.screen, selected, self.enemy, [*self.escorts, self.flagship], [self.enemy],
                       audio_service=self.game.audio, menu_sound_manager=self.game.sounds,
                       ai_manager=self.manager(selected), encounter=self)
        except CampaignExit:
            if self.game.audio:
                self.game.audio.stop_music()
            raise
        finally:
            if self.game.audio and self.game.audio.enabled and pygame.mixer.get_init():
                pygame.mixer.stop()
