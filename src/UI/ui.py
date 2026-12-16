import pygame
import src.const as Const
from src.resources import STARCON_FONT, default_assets
from src.UI.bitmap_font import SizedFont
from src.audio import compatibility_audio_service

button_spaceH = int(Const.SCREEN_WIDTH * 0.005)
button_spaceV = int(Const.SCREEN_HEIGHT * 0.00625)

ok_button_width = int(0.150 * Const.SCREEN_WIDTH)
ok_button_height = int(0.05 * Const.SCREEN_HEIGHT)
ok_button_left = (
    Const.SCREEN_WIDTH // 2 - ok_button_width - int(0.0167 * Const.SCREEN_WIDTH)
)
can_button_left = Const.SCREEN_WIDTH // 2 + int(0.0167 * Const.SCREEN_WIDTH)
ok_button_top = Const.SCREEN_HEIGHT - ok_button_height - button_spaceV * 4

SELECTION_WIDTH = int(0.448 * Const.SCREEN_WIDTH)
SELECTION_HEIGHT = int(0.35 * Const.SCREEN_HEIGHT)
FLEET_HEIGHT = int(0.753 * Const.SCREEN_HEIGHT)

# Colors
WHITE = (255, 255, 255)
LIGHT_GREY = (170, 170, 170)
GREY = (100, 100, 100)

DARK_GREY = (50, 50, 50)
BLACK = (0, 0, 0)

ORANGE = (255, 100, 0)
RED = (255, 0, 0)
DARK_RED = (50, 0, 0)

BRIGHT_GREEN = (150, 255, 100)
DARK_GREEN = (0, 50, 0)

OK_GREEN = (0, 155, 0, 75)
OK_GREEN_HI = (0, 155, 0, 255)
CAN_RED = (155, 0, 0, 75)
CAN_RED_HI = (155, 0, 0, 255)

MENU_BUTTON_COLOR = (0, 175, 175, 75)
MENU_BUTTON_COLOR_HI = (0, 175, 175, 255)

DISABLED_BUTTON = (100, 100, 100, 75)

MAIN_BUTTON_COLOR = (0, 0, 0, 125)
MAIN_BUTTON_COLOR_HI = (0, 0, 0, 255)

SLIDER_BG = (50, 50, 100, 100)
SLIDER_BG_HI = (50, 50, 100, 255)
SLIDER_LINE = (100, 100, 100)

SETTINGS_PANEL = (100, 100, 100, 128)

HANDLE_COLOR = (255, 0, 0)
BG_COLOR = (0, 0, 20)


def caret_visible(since):
    """Start each focus or edit with a visible half-second."""
    return (pygame.time.get_ticks() - since) % 1000 < 500


def top_corner_rect(width, *, right=False):
    """Align the session controls and training status on every screen."""
    # A 4:3 campaign frame in the 16:10 window leaves 1/12 on each side.
    margin = round(width / 12)
    padding = min(6, margin // 20)
    rect = pygame.Rect(padding, min(16, margin // 7), min(152, margin - 2 * padding), 38)
    if right:
        rect.right = width - padding
    return rect


def load_background(path, screen_width, screen_height, resources=None):
    """Load and scale the background image to fit the screen."""
    try:
        return (resources or default_assets()).background(
            path, (screen_width, screen_height)
        )
    except pygame.error as e:
        print(f"Could not load background image: {e}")
        return None


_monospace_fonts = {}


def monospace_font(size, bold=False):
    """The bundled monospaced font at ``size``, the same on every platform."""
    key = (int(size), bool(bold))
    font = _monospace_fonts.get(key)
    if font is None:
        path = Const.MONOSPACE_BOLD_FONT_PATH if bold else Const.MONOSPACE_FONT_PATH
        font = pygame.font.Font(str(path), key[0])
        _monospace_fonts[key] = font
    return font


# pygame's default font's capitals stand half its size tall; UQM's text
# stands in for it at the same capital height.
_DEFAULT_FONT_CAPITALS_PER_SIZE = 0.5
_uqm_fonts = {}


def uqm_font(size, face=STARCON_FONT):
    """UQM's font (StarCon unless ``face`` says otherwise) sized to stand in
    for ``pygame.font.SysFont(None, size)``: its capitals as tall."""
    key = (int(size), face)
    font = _uqm_fonts.get(key)
    if font is None:
        bitmap = default_assets().bitmap_font(face)
        capitals = bitmap.capitals().height or 1
        scale = key[0] * _DEFAULT_FONT_CAPITALS_PER_SIZE / capitals
        font = SizedFont(bitmap, scale, point_size=key[0])
        _uqm_fonts[key] = font
    return font


class _FallbackFont:
    """``primary``, a UQM font, but for text with a character it lacks,
    which ``fallback`` draws: a key named in another alphabet, say."""

    def __init__(self, primary, fallback):
        self.primary = primary
        self.fallback = fallback

    def _for(self, text):
        glyphs = self.primary.font.glyphs
        return self.primary if all(char in glyphs for char in text) else self.fallback

    def render(self, text, antialias=True, color=(255, 255, 255), background=None):
        return self._for(text).render(text, antialias, color, background)

    def size(self, text):
        return self._for(text).size(text)

    def get_height(self):
        return self.primary.get_height()

    def get_linesize(self):
        return self.primary.get_linesize()


def key_name_font(size):
    """StarCon for key names, standing in for pygame's default at
    ``size``; DejaVu for a name StarCon can't spell."""
    return _FallbackFont(uqm_font(size), monospace_font(max(1, int(size * 0.7))))


def _mixed(colour, towards, share):
    return tuple(round(c + (t - c) * share) for c, t in zip(colour[:3], towards))


def draw_embossed(surface, rect, colour, bevel, light=0.55, shade=0.6, *, pressed=False):
    """Fill rect with colour and edge it as a raised plate, lit from the
    upper left: its top and left edges lighter, its bottom and right
    darker, ``bevel`` pixels wide and strongest at the outside. ``light``
    and ``shade`` are how far the outermost pixels go to white and black."""

    rect = pygame.Rect(rect)
    surface.fill(colour, rect)
    bevel = max(0, min(bevel, rect.width // 2, rect.height // 2))
    for ring in range(bevel):
        strength = (bevel - ring) / bevel
        lit = _mixed(colour, (255, 255, 255), light * strength)
        dark = _mixed(colour, (0, 0, 0), shade * strength)
        if pressed:
            lit, dark = dark, lit
        left, top = rect.left + ring, rect.top + ring
        right, bottom = rect.right - 1 - ring, rect.bottom - 1 - ring
        # Each ring's corners meet on the diagonal, the light edges taking
        # the upper right and lower left corners.
        surface.fill(lit, (left, top, right - left + 1, 1))
        surface.fill(lit, (left, top, 1, bottom - top + 1))
        surface.fill(dark, (left + 1, bottom, right - left, 1))
        surface.fill(dark, (right, top + 1, 1, bottom - top))


def draw_pause_plate(screen):
    height = screen.get_height()
    edge = max(2, round(height / 310))
    title = uqm_font(round(height * .07)).render("PAUSED", True, WHITE)
    ink = title.get_bounding_rect()
    plate = ink.inflate(round(height * .09), round(height * .045))
    plate.center = screen.get_rect().center
    screen.fill(BLACK, plate.inflate(4 * edge, 4 * edge))
    screen.fill((222, 225, 230), plate.inflate(2 * edge, 2 * edge))
    draw_embossed(screen, plate, (80, 80, 84), 3 * edge, light=.85, shade=.85)
    screen.blit(title, (plate.centerx - ink.centerx, plate.centery - ink.centery))


def draw_title(screen, text, font_size=40, y_pos=50, font=None):
    """Draw a title centred across the screen at ``y_pos``, in ``font`` or
    pygame's default font at ``font_size``."""
    font = font or pygame.font.SysFont(None, font_size)
    title_surf = font.render(text, True, WHITE)
    title_rect = title_surf.get_rect(center=(screen.get_width() // 2, y_pos))
    screen.blit(title_surf, title_rect)


# The room between a focused control's ring and the name hung beside it.
TOOLTIP_CLEARANCE = 2


def format_ship_tooltip(name, ship_type, cost=None, *, include_cost=True):
    """Return the shared ship tooltip label."""
    label = f"{name} {ship_type}" if ship_type else name
    return f"{label}: {cost}" if include_cost and cost is not None else label


def tooltip_rect(
    text_surface,
    mouse_pos,
    anchor_rect,
    screen_rect,
    padding=Const.SHIP_TOOLTIP_PADDING,
    offset=Const.SHIP_TOOLTIP_VERTICAL_OFFSET,
    clear_of=None,
    avoid=(),
):
    """Position a tooltip at a fixed distance below the cursor.

    With ``clear_of``, a rectangle (a focused control's ring), the tooltip
    hangs just below it instead, or just above it when it would leave the
    screen below or cover one of the ``avoid`` rectangles there (another
    player's focus), so it never hides the control it names."""
    _ = anchor_rect  # Retained for compatibility with existing callers.
    rect = pygame.Rect(
        0,
        0,
        text_surface.get_width() + 2 * padding[0],
        text_surface.get_height() + 2 * padding[1],
    )
    if clear_of is None:
        rect.midtop = (mouse_pos[0], mouse_pos[1] + offset)
        rect.clamp_ip(screen_rect)
        return rect

    clear_of = pygame.Rect(clear_of)
    gap = TOOLTIP_CLEARANCE
    below = rect.copy()
    below.midtop = (clear_of.centerx, clear_of.bottom + gap)
    above = rect.copy()
    above.midbottom = (clear_of.centerx, clear_of.top - gap)
    for candidate in (below, above):
        # Sideways only: a candidate moved up or down onto the control
        # wouldn't do.
        candidate.clamp_ip(
            pygame.Rect(screen_rect.left, candidate.top, screen_rect.width, candidate.height)
        )
    fits = [
        candidate
        for candidate in (below, above)
        if screen_rect.top <= candidate.top and candidate.bottom <= screen_rect.bottom
    ]
    clear = [
        candidate
        for candidate in fits
        if not any(candidate.colliderect(pygame.Rect(other)) for other in avoid)
    ]
    chosen = (clear or fits or [below])[0]
    chosen.clamp_ip(screen_rect)
    return chosen


def centered_text_rect(text_surface, container_rect):
    """Center the visible glyphs instead of the font surface's line box."""
    bounds = text_surface.get_bounding_rect()
    return text_surface.get_rect(
        x=container_rect.centerx - bounds.centerx,
        y=container_rect.centery - bounds.centery,
    )


def draw_ship_tooltip(
    screen, label, mouse_pos, anchor_rect, *, clear_of=None, avoid=(), bounds=None
):
    """Draw a ship's name in UQM's StarCon font on a panel like UQM's ship
    status panel, edged in black, below the cursor, or clear of
    ``clear_of`` and ``avoid`` (``tooltip_rect``), inside ``bounds`` (the
    screen by default), and return its rectangle, edge included."""
    font = default_assets().bitmap_font(STARCON_FONT)
    scale = Const.SHIP_NAME_TEXT_SCALE
    text = font.render(label, Const.SHIP_NAME_TEXT_COLOR, scale)
    highlight = font.render(label, Const.SHIP_NAME_PANEL_LIGHT, scale)
    offset = Const.SHIP_NAME_HIGHLIGHT_OFFSET
    ink = text.get_bounding_rect()
    lettering = pygame.Surface((ink.width, ink.height + offset), pygame.SRCALPHA)
    lettering.blit(highlight, (-ink.x, offset - ink.y))
    lettering.blit(text, (-ink.x, -ink.y))

    bevel = Const.SHIP_NAME_PANEL_BEVEL
    edge = Const.SHIP_NAME_PANEL_OUTLINE_WIDTH
    padding = (
        Const.SHIP_TOOLTIP_PADDING[0] + bevel + edge,
        Const.SHIP_TOOLTIP_PADDING[1] + bevel + edge,
    )
    outer = tooltip_rect(
        lettering,
        mouse_pos,
        anchor_rect,
        screen.get_rect() if bounds is None else pygame.Rect(bounds),
        padding=padding,
        clear_of=clear_of,
        avoid=avoid,
    )
    screen.fill(Const.SHIP_NAME_PANEL_OUTLINE, outer)
    rect = outer.inflate(-2 * edge, -2 * edge)
    screen.fill(Const.SHIP_NAME_PANEL_FILL, rect)
    screen.fill(Const.SHIP_NAME_PANEL_SHADE, (rect.left, rect.top, rect.width, bevel))
    screen.fill(Const.SHIP_NAME_PANEL_SHADE, (rect.left, rect.top, bevel, rect.height))
    screen.fill(
        Const.SHIP_NAME_PANEL_LIGHT,
        (rect.right - bevel, rect.top + bevel, bevel, rect.height - bevel),
    )
    screen.fill(
        Const.SHIP_NAME_PANEL_LIGHT,
        (rect.left + bevel, rect.bottom - bevel, rect.width - bevel, bevel),
    )
    screen.blit(lettering, (outer.left + padding[0], outer.top + padding[1]))
    return outer


def _wrapped_tooltip_lines(font, label, max_width):
    """Wrap tooltip copy without splitting ordinary words."""
    lines = []
    for paragraph in str(label).splitlines() or [""]:
        words = paragraph.split()
        if not words:
            lines.append("")
            continue
        current = words[0]
        for word in words[1:]:
            candidate = f"{current} {word}"
            if font.size(candidate)[0] <= max_width:
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)
    return tuple(lines)


def draw_tooltip(
    screen,
    font,
    label,
    mouse_pos,
    anchor_rect,
    *,
    max_width=420,
    warning=None,
    above=False,
):
    """Draw a wrapped explanatory tooltip and return its screen rectangle.

    It hangs below the mouse, or with ``above`` sits clear above
    ``anchor_rect``, so it never covers the control it explains."""
    padding_x, padding_y = Const.SHIP_TOOLTIP_PADDING
    max_text_width = max(1, min(
        int(max_width) - 2 * padding_x,
        screen.get_width() - 2 * padding_x,
    ))
    styled_lines = [
        (line, Const.SHIP_TOOLTIP_TEXT_COLOR)
        for line in _wrapped_tooltip_lines(font, label, max_text_width)
    ]
    if warning:
        styled_lines.extend(
            (line, Const.SHIP_TOOLTIP_WARNING_TEXT_COLOR)
            for line in _wrapped_tooltip_lines(font, warning, max_text_width)
        )
    rendered_lines = [
        font.render(line, True, color)
        for line, color in styled_lines
    ]
    line_height = font.get_linesize()
    text_width = max((line.get_width() for line in rendered_lines), default=0)
    rect = pygame.Rect(
        0,
        0,
        text_width + 2 * padding_x,
        len(rendered_lines) * line_height + 2 * padding_y,
    )
    if above:
        rect.midbottom = (mouse_pos[0], anchor_rect.top - 4)
    else:
        rect.midtop = (
            mouse_pos[0],
            mouse_pos[1] + Const.SHIP_TOOLTIP_VERTICAL_OFFSET,
        )
    rect.clamp_ip(screen.get_rect())

    tooltip_surface = pygame.Surface(rect.size, pygame.SRCALPHA)
    surface_rect = tooltip_surface.get_rect()
    pygame.draw.rect(
        tooltip_surface,
        (*Const.SHIP_TOOLTIP_BACKGROUND_COLOR, Const.SHIP_TOOLTIP_ALPHA),
        surface_rect,
        border_radius=Const.SHIP_TOOLTIP_BORDER_RADIUS,
    )
    pygame.draw.rect(
        tooltip_surface,
        Const.SHIP_TOOLTIP_BORDER_COLOR,
        surface_rect,
        Const.SHIP_TOOLTIP_BORDER_WIDTH,
        border_radius=Const.SHIP_TOOLTIP_BORDER_RADIUS,
    )
    y = padding_y
    for rendered in rendered_lines:
        tooltip_surface.blit(rendered, (padding_x, y))
        y += line_height
    screen.blit(tooltip_surface, rect)
    return rect


# The menu sounds, as UQM uses them (sounds.h): MOVE for a focus moved, a
# value stepped or something closed unchanged; SUCCESS for something chosen
# or done; FAILURE for a press refused, such as Confirm with a fleet empty.
MOVE_SOUND = "move"
SUCCESS_SOUND = "success"
FAILURE_SOUND = "failure"


class SoundManager:
    def __init__(self, enabled=True, resources=None, audio_service=None):
        self.resources = resources or default_assets()
        self.audio_service = (
            audio_service
            if audio_service is not None
            else compatibility_audio_service(enabled, self.resources)
        )
        self.enabled = self.audio_service.enabled
        self.sounds = {}
        self.volume = 1.0

    def load_sounds(self):
        if not self.enabled:
            return
        sound_files = {
            MOVE_SOUND: Const.MENU_MOVE_WAV_PATH,
            SUCCESS_SOUND: Const.MENU_SUCCESS_WAV_PATH,
            FAILURE_SOUND: Const.MENU_FAILURE_WAV_PATH,
        }
        for sound_name, path in sound_files.items():
            try:
                sound = self.audio_service.load_effect(path, self.volume)
                if sound is None:
                    continue
                self.sounds[sound_name] = sound
            except pygame.error as e:
                print(f"Could not load sound '{sound_name}' from {path}: {e}")

    def play_sound(self, sound_name):
        if not self.enabled:
            return
        if sound_name in self.sounds:
            self.sounds[sound_name].play()
        else:
            print(f"Warning: Sound '{sound_name}' not found")

    def set_volume(self, volume):
        self.volume = max(0.0, min(1.0, volume))
        for sound in self.sounds.values():
            sound.set_volume(self.volume)
