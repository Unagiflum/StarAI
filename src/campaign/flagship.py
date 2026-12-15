"""Opening SIS in the StarAI simulator. No changes to the melee catalogue."""

from io import BytesIO
from pathlib import PurePosixPath
from random import Random

import pygame

from src import const
from src.Objects.Ships.ability import Ability
from src.Objects.Ships.catalog import AbilityDefinition, ShipDefinition
from src.Objects.Ships.launch_geometry import direction_vector, place_projectile_at_gun
from src.Objects.Ships.space_ship import SpaceShip
from src.resources import (AbilityAssets, CaptainAssets, ShipAssets, default_assets,
                           _expand_directional_sprites)
from src.training.baseline.observation_view import ObservationView
from src.training.baseline.ship_specs import ShipSpec, ship_spec
from src.training.original import OriginalController
from src.training.original.cyborg import Frame
from src.training.original.geometry import intercept, rotate
from .content import ContentError
from .planet_art import Art
from .state import CAPTAIN, FLAGSHIP


BOLT = AbilityDefinition(
    ship_name="Flagship", ability_type="projectile", action="A1", start_hp=(2,), damage=(2,),
    tracking=False, parent_vel=0, speed=96, life_time=12, inertia=True, hit_parent=False,
    hit_self=False, hit_team=False, omnidirectional=True, file_path="", has_sound=False,
)


class FlagshipAssets:
    """An encounter-local overlay. All regular arena assets use StarAI's cache."""

    def __init__(self, content, audio):
        self.base = default_assets()
        art = Art(content)

        def image(key, index):
            pic = art.image("ship.flagship.graphics." + key, index)
            if content.scale == 2:
                pic = pygame.transform.smoothscale_by(pic, 2)
            return pic

        sprites, masks = _expand_directional_sprites(tuple(image("flagship.large", i) for i in range(16)))
        ditty = content.lookup("ship.flagship.ditty", "MUSICRES")
        self.ditty = content.read(ditty)
        self.hull = ShipAssets(sprites, masks, self.base._opaque_size(masks[0]), ditty)
        bolt = image("blaster.large", 0)
        self.bolt = AbilityAssets((bolt,), (pygame.mask.from_surface(bolt),), (), (bolt.get_size(),))
        cap = "ship.flagship.graphics.captain"
        rows = content.text(content.lookup(cap, "GFXRES")).splitlines()
        try:
            offsets = tuple(tuple(-int(n) for n in row.split()[-2:]) for row in rows if row.strip())
            self.bridge = CaptainAssets(tuple(art.image(cap, i) for i in range(15)), offsets)
            self.launch = None
            if audio and audio.enabled and pygame.mixer.get_init():
                snd = content.lookup("ship.flagship.sounds", "SNDRES")
                path = PurePosixPath(snd).parent / content.text(snd).splitlines()[0].strip()
                self.launch = pygame.mixer.Sound(file=BytesIO(content.read(str(path))))
                self.launch.set_volume(const.SOUND_EFFECT_VOLUME)
        except (pygame.error, ValueError, IndexError) as exc:
            raise ContentError("Invalid flagship bridge or sound data.") from exc

    def __getattr__(self, name):
        return getattr(self.base, name)

    def ship(self, name):
        return self.hull if name == "Flagship" else self.base.ship(name)

    def ability(self, name):
        return self.bolt if name == "FlagshipA1" else self.base.ability(name)

    def captain(self, name):
        return self.bridge if name == "Flagship" else self.base.captain(name)

    def play_music(self, path, volume, loops=0):
        if path != self.hull.ditty_path:
            return self.base.play_music(path, volume, loops)
        pygame.mixer.music.load(BytesIO(self.ditty), "ogg" if self.ditty.startswith(b"OggS") else "mod")
        pygame.mixer.music.set_volume(volume)
        pygame.mixer.music.play(loops)


def muzzle(arc):
    angle = arc * const.TURN_ANGLE
    return angle, 80 if abs(arc) == 16 else 112


class IonBolt(Ability):
    def __init__(self, parent, arc):
        super().__init__("FlagshipA1", parent, definition=BOLT)
        self.launch_sound = parent.resources.launch
        angle, offset = muzzle(arc)
        dx, dy = direction_vector(angle)
        x, y = parent.sprites[0].get_rect().center
        place_projectile_at_gun(self, (x + offset * dx, y + offset * dy), angle)


class Flagship(SpaceShip):
    def __init__(self, equipment, crew, resources, audio, captain=CAPTAIN, name=FLAGSHIP):
        self.equipment = equipment
        self.definition = ShipDefinition(
            ship_type=name, cost=0, max_hp=equipment.crew_capacity + 1, start_hp=crew + 1,
            max_energy=42, start_energy=42, energy_regen=1, energy_wait=equipment.energy_wait,
            max_thrust=equipment.max_thrust, thrust_increment=4, thrust_wait=equipment.thrust_wait,
            turn_wait=equipment.turn_wait, a1_cost=equipment.weapon_cost, a2_cost=0, a3_cost=0,
            a1_wait=6, a2_wait=9, a3_wait=0, mass=10, inertia=True, sprite_path="",
        )
        super().__init__("Flagship", 1, resources, audio, definition=self.definition)
        self.captain_name = captain
        self.fleet_icon = self.sprites[0]

    def _intrinsic_movement_definition(self):
        return self.definition

    def can_action1(self):
        return bool(self.equipment.arcs) and super().can_action1()

    def plan_action1(self):
        return self.validate_action(1, lambda ship: [IonBolt(ship, arc) for arc in self.equipment.arcs])

    def can_action2(self):
        return False

    def original_pilot(self, name, seed, player):
        return FlagshipPilot(self, f"original|{seed}|{player}")


class FlagshipFrame(Frame):
    def hit(self, obj, margin=0, action=1):
        radius = ship_spec(self.foe).shot_reach if obj is self.enemy else 10
        for arc in self.arcs:
            angle, offset = muzzle(arc)
            angle += self.rotation
            x, y = rotate(obj.forward, obj.right, -angle)
            vx, vy = rotate(obj.velocity_forward + self.velocity[0], obj.velocity_right + self.velocity[1], -angle)
            if intercept(x - offset, y, vx - BOLT.speed, vy, radius + margin + 12, 11) <= 11:
                return True
        return False


class FlagshipPilot(OriginalController):
    def __init__(self, ship, seed):
        self.ship_name = ship.name
        self.random = Random(seed)
        self.arcs = ship.equipment.arcs
        self.spec = ShipSpec(ship.name, ship.max_thrust, ship.a1_cost, 0, 0, True,
                             ship.thrust_increment, ship.thrust_wait, ship.turn_wait, 94, 60)
        self.reset()

    def decide(self, observation):
        # sis_intelligence delegates to ship_intelligence without a tracker
        # or point defence. No homing shots on the opening Avenger.
        frame = FlagshipFrame(self.ship_name, ObservationView(observation), self.random,
                              self.memory, spec=self.spec, reach=BOLT.speed * BOLT.life_time)
        frame.arcs = self.arcs
        frame.standard()
        return frame.action()
