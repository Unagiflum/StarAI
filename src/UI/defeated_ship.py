"""Defeated ships in the battle fleet and the ship picker."""

import pygame

BACKGROUND = (76, 76, 76)
DEFEATED_SHADE = (150, 150, 150)


def outlined(sprite):
    """Outline the final-size silhouette, leaving one pixel on every side."""
    grey = pygame.transform.grayscale(sprite)
    grey.fill(DEFEATED_SHADE, special_flags=pygame.BLEND_RGB_MULT)
    silhouette = pygame.mask.from_surface(sprite)
    edge = pygame.Mask(sprite.get_rect().inflate(2, 2).size)
    for x in range(3):
        for y in range(3):
            edge.draw(silhouette, (x, y))
    edge.erase(silhouette, (1, 1))
    result = edge.to_surface(setcolor="white", unsetcolor=None)
    result.blit(grey, (1, 1))
    return result
