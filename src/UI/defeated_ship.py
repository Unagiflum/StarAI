"""Defeated ships in the battle fleet and the ship picker."""

import pygame

BACKGROUND = (128, 32, 32)
OUTLINE = (20, 20, 20)
DEFEATED_SHADE = (128, 128, 128)


def outlined(sprite):
    """Outline the final-size silhouette, leaving one pixel on every side."""
    grey = pygame.transform.grayscale(sprite)
    grey.fill(DEFEATED_SHADE, special_flags=pygame.BLEND_RGB_MULT)
    # Keep the sprite's antialiasing. Take the strongest neighbouring alpha
    # so overlapping edges don't build up opacity, with half coverage at corners.
    silhouette = pygame.transform.solid_overlay(sprite, OUTLINE, keep_alpha=True)
    result = pygame.Surface(sprite.get_rect().inflate(2, 2).size, pygame.SRCALPHA)
    for offset in ((0, 0), (2, 0), (0, 2), (2, 2)):
        result.blit(silhouette, offset, special_flags=pygame.BLEND_RGBA_MAX)
    result.fill((255, 255, 255, 128), special_flags=pygame.BLEND_RGBA_MULT)
    for offset in ((1, 0), (0, 1), (2, 1), (1, 2)):
        result.blit(silhouette, offset, special_flags=pygame.BLEND_RGBA_MAX)
    result.blit(grey, (1, 1))
    return result
