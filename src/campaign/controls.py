"""UQM menu.key defaults alongside StarAI's configured campaign controls."""

import pygame

from src.UI import menu_keys


def campaign_keys():
    keys = menu_keys.menu_key_map()
    for command, codes in (
        (menu_keys.UP, (pygame.K_UP, pygame.K_KP8)),
        (menu_keys.DOWN, (pygame.K_DOWN, pygame.K_KP2)),
        (menu_keys.LEFT, (pygame.K_LEFT, pygame.K_KP4)),
        (menu_keys.RIGHT, (pygame.K_RIGHT, pygame.K_KP6)),
        (menu_keys.SELECT, (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_RCTRL)),
        (menu_keys.BACK, (pygame.K_SPACE, pygame.K_ESCAPE, pygame.K_KP0, pygame.K_RSHIFT)),
    ):
        for code in codes:
            keys.setdefault(code, (1, command))
    return keys
