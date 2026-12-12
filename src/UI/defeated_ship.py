"""How a defeated ship looks in a fleet: its sprite greyed out under a red X,
on the ship screen and in battle's fleet plate alike."""

import pygame

# The X's alpha is halfway from the 100 it once had to opaque.
X_COLOR = (255, 100, 100, 178)
# The X's strokes are this share of its side.
X_THICKNESS_SHARE = 0.2
DEFEATED_SHADE = (150, 150, 150)


def greyed_out(sprite):
    """A defeated ship's sprite: grey, and darker than the living ships."""
    grey = pygame.transform.grayscale(sprite)
    grey.fill(DEFEATED_SHADE, special_flags=pygame.BLEND_RGB_MULT)
    return grey


def x_thickness(size):
    """How thick an X ``size`` pixels a side draws its strokes."""
    return max(1, int(X_THICKNESS_SHARE * size))


def draw_x(surface, centre, size, thickness=None):
    """A red X ``size`` pixels a side, centred on ``centre``."""
    thickness = x_thickness(size) if thickness is None else thickness
    x_surface = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.draw.line(x_surface, X_COLOR, (0, 0), (size, size), thickness)
    pygame.draw.line(x_surface, X_COLOR, (0, size), (size, 0), thickness)
    surface.blit(x_surface, x_surface.get_rect(center=centre))
