"""Run a finite Sol encounter as one StarAI battle, including replacement rounds."""

import pygame

from src.Battle import battle
from src.Battle.battle_ai import CONTROLLER_LABELS
from src.Objects.Ships.registry import create_ship
from .controls import CampaignExit, request_exit
from .flagship import Flagship, FlagshipAssets
from .panel import choose


# UQM's flee_preprocess uses 5-bit colour channels. DoRunAway starts
# one shade above the darkest red in the repeating sequence.
WARP_COLORS = tuple((r * 255 // 31, g * 255 // 31, g * 255 // 31)
                    for r, g in ((10, 0), (14, 0), (19, 0), (23, 0), (27, 0), (31, 0),
                                 (31, 4), (31, 10), (31, 15), (31, 19), (31, 25)))


def controller(label):
    return "user" if label == "User-Trained" else label.lower()


def pilot_label(manager, player, ship):
    preference = manager.controllers[player]
    if preference == "human":
        return "Human"
    requested = CONTROLLER_LABELS[preference]
    if preference in ("user", "default"):
        pilot, _ = manager.resolve_pilot(player, ship.name)
        actual = CONTROLLER_LABELS[pilot.pilot.source] if pilot else "Coded"
        if actual != requested:
            return f"{actual} ({requested} unavailable)"
    return requested


class Encounter:
    def __init__(self, game):
        self.game = game
        state = game.state
        self.stage = state.stage
        self.escaped = set()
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
        available = [ship for ship in self.escorts if ship.current_hp > 0 and ship not in self.escaped]
        if not self.escorts:
            return self.flagship
        if self.game.state.settings["Ship selection"] == "Automatic":
            return available[0] if available else self.flagship
        ships = [*available, self.flagship]
        labels = []
        for ship in ships:
            label = self.game.state.flagship_name if ship is self.flagship else f"{ship.name} {ship.ship_type}"
            if ship.name == "Spathi":
                label += " (Fwiffo)"
            labels.append(f"{label}    {ship.current_hp} crew    {pilot_label(self.manager(ship), 1, ship)}")
        enemy = self.enemy
        details = (f"{enemy.name} {enemy.ship_type}     {enemy.current_hp} crew",
                   "Enemy pilot   " + pilot_label(self.manager(enemy), 2, enemy),
                   f"Flagship crew includes Captain {self.game.state.captain_name}.",
                   "Losing the flagship ends the campaign.",
                   "Emergency warp available" if self.game.state.established else "Emergency warp unavailable")
        # UQM's DoPickBattleShip requires a selection unless the session ends.
        index = choose(self.game, "Deploy a ship", labels, details, picture=enemy.sprites[0], required=True)
        return ships[index]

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
