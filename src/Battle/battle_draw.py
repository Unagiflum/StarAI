import pygame
import pygame.gfxdraw
import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache

from src.UI import ui
from src.UI.player_type import CONTROLLER_LETTERS, draw_controller_icon
from src.UI.battle_buttons import BattleButtons
from src.UI.training_cue import OUTLINE_WIDTH, SUPERSAMPLE, draw_training_cue, outlined_overlay
from src.Battle.status_bar import (
    draw_player_status,
    draw_boarded_marine_icons,
    draw_limpet_count,
    draw_special_indicator,
    StatusBar,
)
from src.Battle.battle_entry import draw_entry_silhouettes
from src.Battle.captain_window import draw_captain_window, window_height
from src.Battle.fleet_hud import FleetDisplay, draw_fleet_plate, plate_rect
from src.resources import STARCON_FONT, TINY_FONT, default_assets
import src.const as const
from src.toroidal import view_center_and_size, wrapped_delta, wrapped_midpoint
from src.Battle.world import World
from src.Battle.interpolation import interpolated_position
from src.Battle.effects import BattleEffect
from src.Objects.object import ThrustMarker
from src.Objects.Space.space_obj import Asteroid, Planet, Star
from src.Objects.Ships.ability import Ability
from src.Objects.Ships.catalog import SHIP_DEFINITIONS
from src.Objects.Ships.space_ship import SpaceShip

DISPLAY_STAR_SEED = 314159

# HUD layout constants
VIEWPORT_SIZE = 200
VIEWPORT_MARGIN = 7
BAR_WIDTH = 30
VIEWPORT_COLUMN_WIDTH = (
    VIEWPORT_SIZE + 2 * VIEWPORT_MARGIN
)  # gap that holds the viewport

# Shared HUD colour (fill only; HUD_BORDER is imported from status_bar)
HUD_FILL = (0, 0, 0)
# The heading, ship view and captain's name each have a raised plate.
HUD_PANEL_BEVEL = 4
# Mirror the status row and its 3 px gap to the bevel above the viewport.
HUD_BOTTOM_PADDING = 24
HUD_VIEWPORT_INSET = HUD_PANEL_BEVEL + 3 + HUD_BOTTOM_PADDING
# Under the status row, a border across the sidebar at the arena's middle
# closes the ship's HUD; the captain at work hangs from it, as wide as the
# sidebar.
HUD_DIVIDER_WIDTH = 2
# Under the captain, the captain's name in UQM's Tiny font on its plate:
# the gap from the captain to the name's row, and from the row to the
# plate's foot, each take in the plate's edge.
HUD_CAPTAIN_NAME_SCALE = 1.5
HUD_CAPTAIN_NAME_GAP = HUD_PANEL_BEVEL + 3
HUD_CAPTAIN_NAME_HEIGHT = 28
HUD_CAPTAIN_BOTTOM_MARGIN = HUD_PANEL_BEVEL + 3
# Names in UQM's bitmap fonts are white, edged in black.
HUD_TEXT_OUTLINE = (0, 0, 0)
HUD_TEXT_OUTLINE_WIDTH = 1
# The heading has the ship's status light on the left, who plays on the
# right and the ship's name between them.
HUD_HEADING_HEIGHT = 48
HUD_HEADING_TOP = HUD_PANEL_BEVEL
HUD_HEADING_PLATE_HEIGHT = HUD_HEADING_HEIGHT + 2 * HUD_PANEL_BEVEL
HUD_TOP_HEIGHT = HUD_HEADING_PLATE_HEIGHT + HUD_VIEWPORT_INSET
HUD_HEADING_GAP = 10
# Space kept above and below the name's letters.
HUD_NAME_MARGIN = 6
HUD_BADGE_SIZE = 35
HUD_BADGE_GAP = 3
HUD_BADGE_BORDER_WIDTH = 2
HUD_BADGE_FONT_SIZE = 18
# Who plays: the player-type pictogram on a rounded square at the heading's
# right end, in line with the energy bar.
HUD_CONTROLLER_BADGE_SIZE = 42
HUD_CONTROLLER_BADGE_RADIUS = 7
HUD_CONTROLLER_ICON_INSET = 4
HUD_BADGE_MIN_FONT_SIZE = 8
HUD_BADGE_TEXT_PADDING = 4
# Names the bundled monospaced font (ui.monospace_font), which measures the
# same on every platform.
MONOSPACE_FONT_NAME = "monospace"
HUD_COUNTDOWN_FONT_NAME = MONOSPACE_FONT_NAME
HUD_COUNTDOWN_FIT_TEXT = "000"

# Derived layout — constant once the screen geometry is set.
_TOTAL_WIDTH = (BAR_WIDTH * 2) + VIEWPORT_COLUMN_WIDTH
_LEFT_PANEL_W = const.SCREEN_LEFT
_RIGHT_PANEL_W = const.SCREEN_WIDTH - (const.SCREEN_LEFT + const.SCREEN_HEIGHT)
# Viewport surface geometry.  Object draw methods cull against
# SCREEN_HEIGHT and offset x by SCREEN_LEFT, so the viewport
# translation must keep objects in the range that passes those checks.
# The surface is sized to just contain the clip region.
VP_CENTER_X = const.SCREEN_LEFT + const.SCREEN_HEIGHT // 2
VP_CENTER_Y = const.SCREEN_HEIGHT // 2
VP_SURF_W = VP_CENTER_X + VIEWPORT_SIZE // 2
VP_SURF_H = VP_CENTER_Y + VIEWPORT_SIZE // 2
VP_CLIP_RECT = pygame.Rect(
    VP_CENTER_X - VIEWPORT_SIZE // 2,
    VP_CENTER_Y - VIEWPORT_SIZE // 2,
    VIEWPORT_SIZE,
    VIEWPORT_SIZE,
)

# Cached viewport surface (module-level instead of function attribute).
_viewport_surface = None


@dataclass(frozen=True)
class RenderSnapshot:
    stars: tuple
    planets: tuple
    thrust_markers: tuple
    asteroids: tuple
    abilities: tuple
    ships: tuple
    effects: tuple
    live_ships: tuple

    @classmethod
    def capture(cls, game_objects):
        if isinstance(game_objects, cls):
            return game_objects

        stars = []
        planets = []
        thrust_markers = []
        asteroids = []
        abilities = []
        ships = []
        effects = []

        for obj in World.coerce(game_objects):
            if isinstance(obj, Star):
                stars.append(obj)
            elif isinstance(obj, Planet):
                planets.append(obj)
            elif isinstance(obj, ThrustMarker):
                thrust_markers.append(obj)
            elif isinstance(obj, Asteroid):
                asteroids.append(obj)
            elif isinstance(obj, Ability):
                abilities.append(obj)
            elif isinstance(obj, SpaceShip):
                ships.append(obj)
            elif isinstance(obj, BattleEffect):
                effects.append(obj)

        return cls(
            stars=tuple(stars),
            planets=tuple(planets),
            thrust_markers=tuple(thrust_markers),
            asteroids=tuple(asteroids),
            abilities=tuple(abilities),
            ships=tuple(ships),
            effects=tuple(effects),
            live_ships=tuple(ship for ship in ships if World.is_alive(ship)),
        )


@dataclass(frozen=True)
class BattleDrawLayout:
    arena_rect: pygame.Rect
    player1_hud_rect: pygame.Rect | None
    player2_hud_rect: pygame.Rect | None


@dataclass(frozen=True)
class HudBadge:
    kind: str
    value: int | None = None


@dataclass(frozen=True)
class BattleDrawOptions:
    draw_arena: bool = True
    draw_huds: bool = True
    draw_instructions: bool = False
    is_paused: bool = False
    show_entry_trails: bool = True
    interp_t: float = 0.0
    hud_badges: Mapping[int, HudBadge] | None = None
    # Each player's fleet, its ships in order, for the plates under the
    # captains; without it a plate shows the ship flying alone.
    fleets: Mapping[int, object] | None = None
    buttons: BattleButtons | None = None
    fight_start_frame: int = 0


def create_play_battle_layout(arena_rect):
    return BattleDrawLayout(
        arena_rect=pygame.Rect(arena_rect),
        player1_hud_rect=pygame.Rect(0, 0, _LEFT_PANEL_W, const.SCREEN_HEIGHT),
        player2_hud_rect=pygame.Rect(
            const.SCREEN_LEFT + const.SCREEN_HEIGHT,
            0,
            _RIGHT_PANEL_W,
            const.SCREEN_HEIGHT,
        ),
    )


def _draw_empty_rect(surface, rect, border_color, fill_color):
    """Draw a filled rect with a colored border — used for dead-ship HUD slots."""
    pygame.draw.rect(surface, fill_color, rect)
    pygame.draw.rect(surface, border_color, rect, 2)


def _draw_dashed_circle(surface, ship, scale_factor, translation, interp_t=0.0):
    radius = int(100 * scale_factor)
    if radius <= 0:
        return

    color = const.P1_COLOR if ship.player == 1 else const.P2_COLOR
    color_with_alpha = (*color, 255)

    surf_size = radius * 2 + 12
    circle_surf = pygame.Surface((surf_size, surf_size), pygame.SRCALPHA)
    rect = pygame.Rect(6, 6, radius * 2, radius * 2)

    angles_deg = [45, 135, 225, 315]
    arc_length_rad = math.radians(4)

    for angle_deg in angles_deg:
        center_rad = math.radians(angle_deg)
        start_angle = center_rad - arc_length_rad / 2
        end_angle = center_rad + arc_length_rad / 2
        pygame.draw.arc(circle_surf, color_with_alpha, rect, start_angle, end_angle, 6)

    pos = interpolated_position(ship, interp_t)
    screen_x = int((pos[0] + translation[0]) * scale_factor)
    screen_y = int((pos[1] + translation[1]) * scale_factor)

    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            pos_x = screen_x + dx * const.ARENA_SIZE * scale_factor
            pos_y = screen_y + dy * const.ARENA_SIZE * scale_factor

            if (
                -surf_size <= pos_x <= const.SCREEN_HEIGHT + surf_size
                and -surf_size <= pos_y <= const.SCREEN_HEIGHT + surf_size
            ):
                surface.blit(
                    circle_surf,
                    (
                        const.SCREEN_LEFT + pos_x - surf_size // 2,
                        pos_y - surf_size // 2,
                    ),
                )


class StarFieldRenderer:
    def __init__(self):
        pass

    def draw(
        self,
        screen,
        stars_or_scale_factor,
        scale_factor_or_translation=None,
        translation_or_midpoint=None,
        midpoint=None,
    ):
        if midpoint is None:
            stars = ()
            scale_factor = stars_or_scale_factor
            translation = scale_factor_or_translation
            midpoint = translation_or_midpoint
        else:
            stars = stars_or_scale_factor
            scale_factor = scale_factor_or_translation
            translation = translation_or_midpoint

        stars_by_depth = [[] for _ in range(const.STAR_DEPTHS)]
        for star in stars:
            stars_by_depth[star.depth].append(star)

        scaled_star_cache = {}

        for depth, depth_stars in enumerate(stars_by_depth):
            parallax_factor = 0.5 + 0.5 * (depth / (const.STAR_DEPTHS - 1))
            self.draw_depth_stars(
                screen,
                depth_stars,
                scale_factor,
                translation,
                midpoint,
                parallax_factor,
                scaled_star_cache,
            )

    def draw_depth_stars(
        self,
        screen,
        stars,
        scale_factor,
        translation,
        midpoint,
        parallax_factor,
        scaled_star_cache,
    ):
        for star in stars:
            dx, dy = wrapped_delta(midpoint, star.position)

            relative_x = midpoint[0] + dx * parallax_factor
            relative_y = midpoint[1] + dy * parallax_factor

            screen_x = int((relative_x + translation[0]) * scale_factor)
            screen_y = int((relative_y + translation[1]) * scale_factor)

            img_id = id(star.image)
            if img_id not in scaled_star_cache:
                scaled_image = pygame.transform.smoothscale_by(star.image, scale_factor)
                scaled_image.set_alpha(const.STAR_ALPHA)
                scaled_star_cache[img_id] = scaled_image
            
            scaled_image = scaled_star_cache[img_id]
            star_size = scaled_image.get_width()

            if (
                -star_size <= screen_x <= const.SCREEN_HEIGHT + star_size
                and -star_size <= screen_y <= const.SCREEN_HEIGHT + star_size
            ):
                screen.blit(
                    scaled_image,
                    (
                        const.SCREEN_LEFT + screen_x - star_size // 2,
                        screen_y - star_size // 2,
                    ),
                )


class DisplayStarField:
    """Display-owned star collection with RNG isolated from battle simulation."""

    def __init__(
        self,
        resources=None,
        *,
        rng=None,
        seed=DISPLAY_STAR_SEED,
        count=const.STAR_COUNT,
        renderer=None,
    ):
        star_rng = rng if rng is not None else random.Random(seed)
        self.stars = tuple(Star.create_random_stars(count, resources, star_rng))
        self.renderer = renderer or StarFieldRenderer()

    def draw(self, screen, scale_factor, translation, midpoint):
        self.renderer.draw(screen, self.stars, scale_factor, translation, midpoint)


def calculate_view_parameters(game_objects, camera_targets=None, interp_t=0.0):
    snapshot = RenderSnapshot.capture(game_objects)
    targets = camera_targets
    if targets is None:
        targets = snapshot.live_ships

    if not targets:
        return 1.0, [0, 0]

    positions = []
    for target in targets[:2]:
        position = getattr(target, "camera_position", target.position)
        if position == target.position:
            position = interpolated_position(target, interp_t)
        positions.append(position)
    center, view_size = view_center_and_size(positions)

    scale_factor = min(const.MAX_ZOOM, const.SCREEN_HEIGHT / view_size)
    translation = [
        const.SCREEN_HEIGHT / (2 * scale_factor) - center[0],
        const.SCREEN_HEIGHT / (2 * scale_factor) - center[1],
    ]

    return scale_factor, translation


def _render_world_to_surface(
    surface,
    snapshot,
    scale_factor,
    translation,
    midpoint,
    entry_state,
    frame_id,
    star_field_renderer,
    skip_stars=False,
    show_gravity_range=True,
    show_entry_trails=True,
    show_crosshairs=False,
    interp_t=0.0,
):
    if not skip_stars:
        star_field_renderer.draw(surface, scale_factor, translation, midpoint)

    if show_gravity_range:
        for planet in snapshot.planets:
            planet.draw_gravity_range(
                surface,
                scale_factor,
                translation,
                interp_t=interp_t,
            )

    for planet in snapshot.planets:
        planet.draw(surface, scale_factor, translation, interp_t=interp_t)

    for marker in snapshot.thrust_markers:
        marker.draw(surface, scale_factor, translation, interp_t=interp_t)

    for asteroid in snapshot.asteroids:
        asteroid.draw(surface, scale_factor, translation, interp_t=interp_t)

    foreground_types = {"special_object", "projectile", "laser", "area"}
    for ability in snapshot.abilities:
        if getattr(ability, "type", None) in foreground_types:
            continue
        ability.draw(surface, scale_factor, translation, interp_t=interp_t)

    entering_ships = set(entry_state.entering_ships if entry_state else ())
    if entry_state and show_entry_trails:
        draw_entry_silhouettes(
            surface,
            entry_state,
            frame_id,
            scale_factor,
            translation,
        )

    for ship in snapshot.ships:
        if ship not in entering_ships:
            physics = getattr(ship, "physical_collision_capabilities", None)
            if (
                show_crosshairs
                and not getattr(ship, "cloaked", False)
                and not (physics and physics.is_intangible)
            ):
                _draw_dashed_circle(surface, ship, scale_factor, translation, interp_t)
            ship.draw(surface, scale_factor, translation, interp_t=interp_t)

    for ability_type in ("special_object", "projectile", "laser"):
        for ability in snapshot.abilities:
            if getattr(ability, "type", None) == ability_type:
                ability.draw(surface, scale_factor, translation, interp_t=interp_t)

    after_laser_effects = tuple(
        effect
        for effect in snapshot.effects
        if getattr(effect, "render_layer", None) == "after_lasers"
    )
    for effect in after_laser_effects:
        effect.draw(surface, scale_factor, translation, interp_t=interp_t)

    for ability in snapshot.abilities:
        draw_foreground = getattr(ability, "draw_foreground", None)
        if draw_foreground is not None:
            draw_foreground(
                surface,
                scale_factor,
                translation,
                interp_t=interp_t,
            )

    area_abilities = sorted(
        (
            ability
            for ability in snapshot.abilities
            if getattr(ability, "type", None) == "area"
        ),
        key=lambda ability: getattr(ability, "render_priority", 0),
    )
    for ability in area_abilities:
        ability.draw(surface, scale_factor, translation, interp_t=interp_t)

    for effect in snapshot.effects:
        if effect not in after_laser_effects:
            effect.draw(surface, scale_factor, translation, interp_t=interp_t)


def _should_show_crosshairs(mode, is_mirror):
    return mode == "always" or (mode == "mirror_match_only" and is_mirror)


def _battle_camera_state(
    snapshot,
    camera_targets=None,
    original_ships=None,
    interp_t=0.0,
):
    scale_factor, translation = calculate_view_parameters(
        snapshot, camera_targets, interp_t
    )

    players = snapshot.live_ships
    is_mirror = False
    if original_ships and len(original_ships) == 2:
        is_mirror = original_ships[0].name == original_ships[1].name
    elif len(players) == 2:
        is_mirror = players[0].name == players[1].name

    show_crosshairs = _should_show_crosshairs(const.SHIP_CROSSHAIRS, is_mirror)

    midpoint = [
        const.SCREEN_HEIGHT / (2 * scale_factor) - translation[0],
        const.SCREEN_HEIGHT / (2 * scale_factor) - translation[1],
    ]
    return scale_factor, translation, midpoint, show_crosshairs


def _draw_play_huds(
    screen,
    snapshot,
    layout,
    star_field_renderer,
    entry_state=None,
    frame_id=0,
    original_ships=None,
    interp_t=0.0,
    midpoint=None,
    hud_badges=None,
    fleets=None,
):
    # Draw status bars and viewports for both players.
    global _viewport_surface
    if _viewport_surface is None or _viewport_surface.get_size() != (
        VP_SURF_W,
        VP_SURF_H,
    ):
        _viewport_surface = pygame.Surface((VP_SURF_W, VP_SURF_H))
    viewport_surface = _viewport_surface

    hud_rects = {
        1: layout.player1_hud_rect,
        2: layout.player2_hud_rect,
    }

    for player_id in (1, 2):
        hud_rect = hud_rects[player_id]
        if hud_rect is None:
            continue
        _draw_player_hud(
            screen,
            snapshot,
            pygame.Rect(hud_rect),
            player_id,
            viewport_surface,
            star_field_renderer,
            entry_state=entry_state,
            frame_id=frame_id,
            original_ships=original_ships,
            interp_t=interp_t,
            midpoint=midpoint,
            hud_badge=(hud_badges or {}).get(player_id),
            fleet=(fleets or {}).get(player_id),
        )


def _draw_player_hud(
    screen,
    snapshot,
    hud_rect,
    player_id,
    viewport_surface,
    star_field_renderer,
    entry_state=None,
    frame_id=0,
    original_ships=None,
    interp_t=0.0,
    midpoint=None,
    hud_badge=None,
    fleet=None,
):
    if hud_rect.width <= 0 or hud_rect.height <= 0:
        return

    players = snapshot.live_ships
    panel_w = hud_rect.width

    live_ship = next((s for s in players if s.player == player_id), None)
    ship_to_track = live_ship or next(
        (s for s in snapshot.ships if s.player == player_id), None
    )

    # Calculate max height of elements to size the panel.
    if live_ship:
        hp_height = StatusBar.calculate_height(live_ship.max_hp)
        energy_height = StatusBar.calculate_height(live_ship.max_energy)
    else:
        dead_ship = None
        if original_ships:
            dead_ship = next(
                (s for s in original_ships if s.player == player_id), None
            )
        elif ship_to_track:
            dead_ship = ship_to_track

        if dead_ship:
            hp_height = StatusBar.calculate_height(dead_ship.max_hp)
            energy_height = StatusBar.calculate_height(dead_ship.max_energy)
        else:
            hp_height = VIEWPORT_SIZE
            energy_height = VIEWPORT_SIZE

    highest_bar = max(hp_height, energy_height, VIEWPORT_SIZE)

    panel_rect = hud_panel_rect(hud_rect, highest_bar)
    panel_h = panel_rect.height
    panel_surface = pygame.Surface((panel_w, panel_h))
    panel_fill = hud_panel_fill(player_id)

    local_base_y = HUD_TOP_HEIGHT + highest_bar
    divider_top = local_base_y + HUD_VIEWPORT_INSET
    ui.draw_embossed(
        panel_surface, (0, 0, panel_w, HUD_HEADING_PLATE_HEIGHT), panel_fill, HUD_PANEL_BEVEL
    )
    ui.draw_embossed(
        panel_surface,
        (0, HUD_HEADING_PLATE_HEIGHT, panel_w, divider_top - HUD_HEADING_PLATE_HEIGHT),
        panel_fill,
        HUD_PANEL_BEVEL,
    )
    draw_x_offset = (panel_w - _TOTAL_WIDTH) // 2

    if live_ship:
        draw_player_status(
            panel_surface,
            live_ship,
            draw_x_offset,
            local_base_y,
            BAR_WIDTH,
            VIEWPORT_COLUMN_WIDTH,
            viewport_size=VIEWPORT_SIZE,
        )
    else:
        _draw_empty_rect(
            panel_surface,
            pygame.Rect(draw_x_offset, local_base_y - hp_height, BAR_WIDTH, hp_height),
            const.HUD_BAR_BORDER,
            const.HUD_BAR_BG,
        )
        _draw_empty_rect(
            panel_surface,
            pygame.Rect(
                draw_x_offset + BAR_WIDTH + VIEWPORT_COLUMN_WIDTH,
                local_base_y - energy_height,
                BAR_WIDTH,
                energy_height,
            ),
            const.HUD_BAR_BORDER,
            const.HUD_BAR_BG,
        )

    dest_x = draw_x_offset + BAR_WIDTH + VIEWPORT_MARGIN
    dest_y = local_base_y - VIEWPORT_SIZE
    dest_rect = pygame.Rect(dest_x, dest_y, VIEWPORT_SIZE, VIEWPORT_SIZE)

    if ship_to_track:
        viewport_surface.set_clip(VP_CLIP_RECT)
        viewport_surface.fill((0, 0, 0))

        base_pos = getattr(ship_to_track, "camera_position", ship_to_track.position)
        if base_pos == ship_to_track.position:
            ship_pos = interpolated_position(ship_to_track, interp_t)
        else:
            ship_pos = base_pos

        ship_translation = [
            const.SCREEN_HEIGHT / 2 - ship_pos[0],
            const.SCREEN_HEIGHT / 2 - ship_pos[1],
        ]

        _render_world_to_surface(
            viewport_surface,
            snapshot,
            1.0,
            ship_translation,
            midpoint or [0, 0],
            entry_state,
            frame_id,
            star_field_renderer,
            skip_stars=True,
            show_gravity_range=False,
            show_entry_trails=False,
            show_crosshairs=False,
            interp_t=interp_t,
        )

        viewport_surface.set_clip(None)

        panel_surface.blit(viewport_surface, dest_rect, area=VP_CLIP_RECT)
        pygame.draw.rect(panel_surface, const.HUD_VIEWPORT_BORDER, dest_rect, 2)
    else:
        _draw_empty_rect(
            panel_surface,
            dest_rect,
            const.HUD_VIEWPORT_BORDER,
            HUD_FILL,
        )

    captain_ship = live_ship or ship_to_track
    if captain_ship is None and original_ships:
        captain_ship = next(
            (s for s in original_ships if s.player == player_id), None
        )
    panel_surface.fill(
        const.HUD_VIEWPORT_BORDER,
        pygame.Rect(0, divider_top, panel_w, HUD_DIVIDER_WIDTH),
    )
    captain_rect = pygame.Rect(
        0, divider_top + HUD_DIVIDER_WIDTH, panel_w, window_height(panel_w)
    )
    ui.draw_embossed(
        panel_surface,
        (0, captain_rect.bottom, panel_w, panel_h - captain_rect.bottom),
        panel_fill,
        HUD_PANEL_BEVEL,
    )
    draw_captain_window(
        panel_surface,
        captain_rect,
        player_id,
        captain_ship,
        live_ship is not None,
        frame_id,
    )
    _draw_captain_name(panel_surface, captain_ship, captain_rect)

    _draw_ship_name(panel_surface, live_ship or ship_to_track, draw_x_offset)
    if live_ship:
        _draw_heading_indicator(panel_surface, live_ship, draw_x_offset)
        # Under the viewport: limpets against its right edge, marines from
        # its left as far as its middle, then a count.
        draw_limpet_count(
            panel_surface,
            live_ship,
            dest_rect.left,
            local_base_y,
            dest_rect.width,
            HUD_BOTTOM_PADDING,
        )
        draw_boarded_marine_icons(
            panel_surface,
            live_ship,
            dest_rect.left,
            local_base_y,
            dest_rect.width // 2,
            HUD_BOTTOM_PADDING,
        )

    previous_clip = screen.get_clip()
    screen.set_clip(hud_rect)
    screen.blit(panel_surface, panel_rect.topleft)
    draw_hud_badge(screen, panel_rect, player_id, hud_badge)
    fleet_plate = plate_rect(hud_rect, panel_rect.bottom)
    if fleet_plate is not None:
        current_ship = next(
            (s for s in original_ships or () if getattr(s, "player", None) == player_id),
            live_ship or ship_to_track,
        )
        draw_fleet_plate(
            screen,
            fleet_plate,
            fleet,
            current_ship,
            panel_fill,
        )
    screen.set_clip(previous_clip)


def hud_panel_rect(hud_rect, highest_bar=VIEWPORT_SIZE):
    """Where a player's HUD panel lies in its sidebar: the ship's part over
    a border across the sidebar's middle, which is the arena's, and the
    captain and the captain's name under it."""

    hud_rect = pygame.Rect(hud_rect)
    divider_top = hud_rect.centery - HUD_DIVIDER_WIDTH // 2
    ship_part = HUD_TOP_HEIGHT + highest_bar + HUD_VIEWPORT_INSET
    below_divider = (
        HUD_DIVIDER_WIDTH
        + window_height(hud_rect.width)
        + HUD_CAPTAIN_NAME_GAP
        + HUD_CAPTAIN_NAME_HEIGHT
        + HUD_CAPTAIN_BOTTOM_MARGIN
    )
    return pygame.Rect(
        hud_rect.left, divider_top - ship_part, hud_rect.width, ship_part + below_divider
    )


def hud_panel_fill(player_id):
    """The HUD's plates' colour: the player's, at the panel's alpha over
    black."""

    colour = const.P1_COLOR if player_id == 1 else const.P2_COLOR
    return tuple(round(c * const.HUD_PANEL_ALPHA / 255) for c in colour)


_name_scales = {}


def _heading_name_room():
    """The heading's room for the name: its width between the status light
    and who plays, kept the same on both sides so the name centres over
    the viewport, and the height its letters may take."""

    side = max(HUD_CONTROLLER_BADGE_SIZE, *_status_light_sizes()) + HUD_HEADING_GAP
    return _TOTAL_WIDTH - 2 * side, HUD_HEADING_HEIGHT - 2 * HUD_NAME_MARGIN


def _status_light_sizes():
    return tuple(
        definition.circle_size
        for definition in SHIP_DEFINITIONS.values()
        if getattr(definition, "circle_size", None)
    ) or (0,)


def _name_scale(name):
    """The largest scale at which every ship's name fits the heading in the
    StarCon font; for a name not in the catalog, that scale or a smaller one
    it fits."""

    key = None if name in SHIP_DEFINITIONS else name
    scale = _name_scales.get(key)
    if scale is None:
        if key is None:
            scale = _fitted_scale(tuple(SHIP_DEFINITIONS))
        else:
            scale = min(_name_scale(next(iter(SHIP_DEFINITIONS))), _fitted_scale((name,)))
        _name_scales[key] = scale
    return scale


def _fitted_scale(texts):
    """The largest scale at which texts all fit the heading, edge included."""

    font = default_assets().bitmap_font(STARCON_FONT)
    width, height = _heading_name_room()
    widest = max(font.width(text) for text in texts)
    if not widest or not font.height:
        return 1.0
    edge = 2 * HUD_TEXT_OUTLINE_WIDTH
    return min((width - edge) / widest, (height - edge) / font.height)


def _draw_ship_name(panel_surface, ship, content_left):
    """The ship's name in the heading in UQM's StarCon font, centred over
    the viewport."""

    name = getattr(ship, "name", None)
    if not isinstance(name, str) or not name:
        return
    font = default_assets().bitmap_font(STARCON_FONT)
    scale = _name_scale(name)
    text = font.render(name, ui.WHITE, scale, HUD_TEXT_OUTLINE)
    panel_surface.blit(
        text,
        (
            content_left + _TOTAL_WIDTH // 2 - text.get_bounding_rect().centerx,
            HUD_HEADING_TOP + HUD_HEADING_HEIGHT // 2 - font.capitals(scale, outline=True).centery,
        ),
    )


def _draw_captain_name(panel_surface, ship, captain_rect):
    """The captain's name under the captain, in UQM's Tiny font."""

    name = getattr(ship, "captain_name", None)
    if not isinstance(name, str) or not name:
        return
    font = default_assets().bitmap_font(TINY_FONT)
    text = font.render(name, ui.WHITE, HUD_CAPTAIN_NAME_SCALE, HUD_TEXT_OUTLINE)
    capitals = font.capitals(HUD_CAPTAIN_NAME_SCALE, outline=True)
    row_centre = captain_rect.bottom + HUD_CAPTAIN_NAME_GAP + HUD_CAPTAIN_NAME_HEIGHT // 2
    panel_surface.blit(
        text,
        (
            captain_rect.centerx - text.get_bounding_rect().centerx,
            row_centre - capitals.centery,
        ),
    )


def _draw_heading_indicator(panel_surface, ship, left):
    """The ship's status light (the Shofixti's arming, the Umgah's battery,
    the Pkunk's heart) at the heading's left end, in line with the crew
    bar. Returns its right edge, or ``left`` without one."""

    size = getattr(ship, "hud_indicator_size", None)
    gap = getattr(ship, "hud_indicator_gap", None)
    if getattr(ship, "hud_indicator_color", None) is None or size is None or gap is None:
        return left
    box = pygame.Rect(
        left - gap,
        HUD_HEADING_TOP + (HUD_HEADING_HEIGHT - size) // 2 - gap,
        size + 2 * gap,
        size + 2 * gap,
    ).clip(panel_surface.get_rect())
    draw_special_indicator(panel_surface.subsurface(box), ship)
    return left + size


# The badges that show who plays a player's ship (spec D12).
CONTROLLER_BADGE_KINDS = frozenset({"human", *CONTROLLER_LETTERS})


def _hud_badge_text(badge):
    if badge is None:
        return None
    if badge.kind == "countdown" and badge.value is not None:
        return str(max(0, int(badge.value)))
    return None


def _render_hud_badge_text(
    text,
    color,
    max_font_size=HUD_BADGE_FONT_SIZE,
    *,
    font_name=None,
    fit_text=None,
):
    max_width = HUD_BADGE_SIZE - 2 * HUD_BADGE_TEXT_PADDING
    max_height = HUD_BADGE_SIZE - 2 * HUD_BADGE_TEXT_PADDING
    fit_text = text if fit_text is None else fit_text
    for size in range(int(max_font_size), HUD_BADGE_MIN_FONT_SIZE - 1, -1):
        font = _hud_font(font_name, size)
        fit_width, fit_height = font.size(fit_text)
        if fit_width <= max_width and fit_height <= max_height:
            return font.render(text, True, color)
    return _hud_font(font_name, HUD_BADGE_MIN_FONT_SIZE).render(
        text,
        True,
        color,
    )


def _hud_font(font_name, size):
    if font_name == MONOSPACE_FONT_NAME:
        return ui.monospace_font(size)
    return pygame.font.SysFont(font_name, size)


def controller_badge_rect(hud_rect):
    """Where a HUD shows who plays: the heading's right end, in line with
    the energy bar."""

    right = hud_rect.left + (hud_rect.width - _TOTAL_WIDTH) // 2 + _TOTAL_WIDTH
    return pygame.Rect(
        int(right - HUD_CONTROLLER_BADGE_SIZE),
        int(hud_rect.top + HUD_HEADING_TOP + (HUD_HEADING_HEIGHT - HUD_CONTROLLER_BADGE_SIZE) // 2),
        HUD_CONTROLLER_BADGE_SIZE,
        HUD_CONTROLLER_BADGE_SIZE,
    )


def _draw_controller_badge(screen, hud_rect, player_id, controller):
    rect = controller_badge_rect(hud_rect)
    border_color = const.P1_COLOR if int(player_id) == 1 else const.P2_COLOR
    pygame.draw.rect(screen, border_color, rect, border_radius=HUD_CONTROLLER_BADGE_RADIUS)
    pygame.draw.rect(
        screen,
        HUD_FILL,
        rect.inflate(-2 * HUD_BADGE_BORDER_WIDTH, -2 * HUD_BADGE_BORDER_WIDTH),
        border_radius=max(0, HUD_CONTROLLER_BADGE_RADIUS - HUD_BADGE_BORDER_WIDTH),
    )
    draw_controller_icon(
        screen,
        rect.inflate(-2 * HUD_CONTROLLER_ICON_INSET, -2 * HUD_CONTROLLER_ICON_INSET),
        controller,
        ui.WHITE,
    )


def draw_hud_badge(screen, hud_rect, player_id, badge):
    if badge is None:
        return
    if badge.kind in CONTROLLER_BADGE_KINDS:
        _draw_controller_badge(screen, hud_rect, player_id, badge.kind)
        return
    if badge.kind != "countdown":
        return

    radius = HUD_BADGE_SIZE // 2
    center = (
        int(hud_rect.right - HUD_BADGE_GAP - radius),
        int(hud_rect.top + HUD_BADGE_GAP + radius),
    )
    border_color = const.P1_COLOR if int(player_id) == 1 else const.P2_COLOR
    pygame.gfxdraw.filled_circle(
        screen,
        center[0],
        center[1],
        radius,
        border_color,
    )
    pygame.gfxdraw.aacircle(
        screen,
        center[0],
        center[1],
        radius,
        border_color,
    )
    inner_radius = max(1, radius - HUD_BADGE_BORDER_WIDTH)
    pygame.gfxdraw.filled_circle(
        screen,
        center[0],
        center[1],
        inner_radius,
        HUD_FILL,
    )
    pygame.gfxdraw.aacircle(
        screen,
        center[0],
        center[1],
        inner_radius,
        HUD_FILL,
    )

    text = _hud_badge_text(badge)
    if not text:
        return
    rendered = _render_hud_badge_text(
        text,
        ui.WHITE,
        max_font_size=HUD_BADGE_FONT_SIZE,
        font_name=HUD_COUNTDOWN_FONT_NAME,
        fit_text=HUD_COUNTDOWN_FIT_TEXT,
    )
    rendered_rect = rendered.get_rect(center=center)
    painted_bounds = rendered.get_bounding_rect()
    if painted_bounds.height:
        rendered_rect.y = center[1] - painted_bounds.centery
    screen.blit(rendered, rendered_rect)


def _timer_text(seconds):
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}".rjust(9)


@lru_cache(maxsize=2)
def _battle_timers(fight_seconds, match_seconds, available_width):
    """Keep the label edges and digit columns fixed between clock updates."""
    match = _timer_text(match_seconds)
    fight = _timer_text(fight_seconds).rjust(len(match))
    # Measure at render resolution so font hinting can't clip the outline.
    fit_text = "Match: " + "4" * len(match)
    scale = SUPERSAMPLE
    pad = OUTLINE_WIDTH * scale
    for size in range(15, 0, -1):
        font = ui.monospace_font(size * scale, bold=True)
        width = math.ceil(font.size(fit_text)[0] / scale) + 2 * OUTLINE_WIDTH
        if width <= available_width:
            break

    # Leave one extra pixel above each row for the rounded outline.
    height = math.ceil(font.get_height() / scale) + 1
    digits_x = pad + font.size("Match: ")[0]
    block = pygame.Surface((width * scale, 2 * height * scale), pygame.SRCALPHA)
    for y, label, value, color in (
        (scale, "Fight:", fight, (100, 225, 255)),
        ((height + 1) * scale, "Match:", match, (255, 208, 100)),
    ):
        title = font.render(label, True, color).premul_alpha()
        digits = font.render(value, True, color).premul_alpha()
        label_x = pad - title.get_bounding_rect().left
        block.blit(title, (label_x, y), special_flags=pygame.BLEND_PREMULTIPLIED)
        block.blit(digits, (digits_x, y), special_flags=pygame.BLEND_PREMULTIPLIED)
    return outlined_overlay(block, (width, 2 * height))


def _draw_pause_overlay(screen):
    ui.draw_pause_plate(screen)


class BattleDrawController:
    def __init__(self):
        self._native_arena_surface = None

    def _draw_arena(
        self,
        screen,
        snapshot,
        arena_rect,
        border_color,
        star_field_renderer,
        scale_factor,
        translation,
        midpoint,
        show_crosshairs,
        entry_state,
        frame_id,
        options,
    ):
        native_arena_rect = pygame.Rect(
            const.SCREEN_LEFT,
            0,
            const.SCREEN_HEIGHT,
            const.SCREEN_HEIGHT,
        )

        if arena_rect == native_arena_rect:
            target_surface = screen
            target_rect = arena_rect
        else:
            if (
                self._native_arena_surface is None
                or self._native_arena_surface.get_size()
                != (const.SCREEN_WIDTH, const.SCREEN_HEIGHT)
            ):
                self._native_arena_surface = pygame.Surface(
                    (const.SCREEN_WIDTH, const.SCREEN_HEIGHT)
                )
            target_surface = self._native_arena_surface
            target_rect = native_arena_rect

        pygame.draw.rect(target_surface, ui.BLACK, target_rect)
        previous_clip = target_surface.get_clip()
        target_surface.set_clip(target_rect)

        _render_world_to_surface(
            target_surface,
            snapshot,
            scale_factor,
            translation,
            midpoint,
            entry_state,
            frame_id,
            star_field_renderer,
            show_gravity_range=const.SHOW_PLANET_GRAVITY_MARKER,
            show_entry_trails=options.show_entry_trails,
            show_crosshairs=show_crosshairs,
            interp_t=options.interp_t,
        )

        pygame.draw.rect(target_surface, border_color, target_rect, 2)
        target_surface.set_clip(previous_clip)

        if target_surface is screen:
            return

        previous_screen_clip = screen.get_clip()
        screen.set_clip(arena_rect)
        if arena_rect.size == native_arena_rect.size:
            screen.blit(target_surface, arena_rect, native_arena_rect)
        else:
            arena_image = target_surface.subsurface(native_arena_rect).copy()
            arena_image = pygame.transform.smoothscale(arena_image, arena_rect.size)
            screen.blit(arena_image, arena_rect)
        screen.set_clip(previous_screen_clip)

    def draw(
        self,
        screen,
        game_objects,
        layout,
        border_color,
        star_field_renderer,
        camera_targets=None,
        entry_state=None,
        frame_id=0,
        original_ships=None,
        options=None,
    ):
        if options is None:
            options = BattleDrawOptions()

        # Campaign frames can be smaller than the fixed combat layout.
        # Fit both sidebars with the arena before drawing window controls.
        window = screen
        native = const.SCREEN_WIDTH, const.SCREEN_HEIGHT
        if isinstance((options.fleets or {}).get(1), FleetDisplay) and window.get_size() != native:
            screen = pygame.Surface(native)

        snapshot = RenderSnapshot.capture(game_objects)
        scale_factor, translation, midpoint, show_crosshairs = _battle_camera_state(
            snapshot,
            camera_targets,
            original_ships,
            options.interp_t,
        )

        if options.draw_arena:
            arena_rect = pygame.Rect(layout.arena_rect)
            self._draw_arena(
                screen,
                snapshot,
                arena_rect,
                border_color,
                star_field_renderer,
                scale_factor,
                translation,
                midpoint,
                show_crosshairs,
                entry_state,
                frame_id,
                options,
            )

        if options.draw_huds:
            _draw_play_huds(
                screen,
                snapshot,
                layout,
                star_field_renderer,
                entry_state=entry_state,
                frame_id=frame_id,
                original_ships=original_ships,
                interp_t=options.interp_t,
                midpoint=midpoint,
                hud_badges=options.hud_badges,
                fleets=options.fleets,
            )

        arena_left = layout.arena_rect.left
        if screen is not window:
            dest = screen.get_rect().fit(window.get_rect())
            arena_left = dest.left + round(arena_left * dest.width / screen.width)
            window.blit(pygame.transform.smoothscale(screen, dest.size), dest)
            screen = window

        if options.draw_instructions:
            buttons = options.buttons or BattleButtons(screen.get_width())
            buttons.draw(screen, options.is_paused)
            pause = buttons.rects[pygame.K_F1]
            right = arena_left - pause.left
            timers = _battle_timers(
                (frame_id - options.fight_start_frame) // const.FPS,
                frame_id // const.FPS,
                right - pause.right - 2,
            )
            screen.blit(
                timers, timers.get_rect(midright=(right, pause.centery)),
                special_flags=pygame.BLEND_PREMULTIPLIED,
            )
            draw_training_cue(screen)

        if options.is_paused:
            _draw_pause_overlay(screen)


def draw_battle_arena(
    screen,
    game_objects,
    border_rect,
    border_color,
    star_field_renderer,
    camera_targets=None,
    entry_state=None,
    frame_id=0,
    original_ships=None,
    interp_t=0.0,
):
    """Compatibility wrapper for drawing only the battle arena without flipping."""
    BattleDrawController().draw(
        screen,
        game_objects,
        BattleDrawLayout(
            arena_rect=pygame.Rect(border_rect),
            player1_hud_rect=None,
            player2_hud_rect=None,
        ),
        border_color,
        star_field_renderer,
        camera_targets=camera_targets,
        entry_state=entry_state,
        frame_id=frame_id,
        original_ships=original_ships,
        options=BattleDrawOptions(draw_huds=False, interp_t=interp_t),
    )


def draw_battle(
    screen,
    game_objects,
    border_rect,
    border_color,
    star_field_renderer,
    camera_targets=None,
    entry_state=None,
    frame_id=0,
    original_ships=None,
    is_paused=False,
    interp_t=0.0,
    hud_badges=None,
    fleets=None,
    buttons=None,
    fight_start_frame=0,
):
    screen.fill(ui.BLACK)
    BattleDrawController().draw(
        screen,
        game_objects,
        create_play_battle_layout(border_rect),
        border_color,
        star_field_renderer,
        camera_targets=camera_targets,
        entry_state=entry_state,
        frame_id=frame_id,
        original_ships=original_ships,
        options=BattleDrawOptions(
            draw_instructions=True,
            is_paused=is_paused,
            interp_t=interp_t,
            hud_badges=hud_badges,
            fleets=fleets,
            buttons=buttons,
            fight_start_frame=fight_start_frame,
        ),
    )

    pygame.display.flip()
