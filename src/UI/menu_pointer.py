"""Switch between keyboard focus and the window's native mouse pointer."""

import pygame


MOVE_THRESHOLD = 4


def show_for_gameplay(screen):
    """Hand the visible pointer back to screens with direct mouse controls."""
    if screen is pygame.display.get_surface() and screen is not None:
        pygame.mouse.set_visible(True)


def position(screen=None):
    """Keep invisible pointers out of hit tests and hover effects."""
    window = pygame.display.get_surface()
    if window is not None and (screen is None or screen is window) and not pygame.mouse.get_visible():
        return -1, -1
    try:
        return pygame.mouse.get_pos()
    except pygame.error:
        return -1, -1


class MenuPointer:
    def __init__(self, screen=None):
        self.screen = screen
        self.anchor = None
        self.motion = pygame.Vector2()
        self.origin = (0, 0)
        self.revealing = False
        self.wheel_focus = False

    def consume(self, event, *, keyboard=False, wheel=False):
        """Handle hidden motion, reveal clicks and clicks on a wheel selection.

        Visibility belongs to the window, so opening a submenu with A1
        keeps the pointer hidden until that submenu has a focus to show.
        """
        window = pygame.display.get_surface()
        if window is None or self.screen is not None and self.screen is not window:
            return False
        if event.type in (pygame.WINDOWFOCUSLOST, pygame.WINDOWLEAVE):
            self.revealing = False
            self.wheel_focus = False
            pygame.mouse.set_visible(True)
            return False
        if event.type == pygame.KEYDOWN or event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
            # A shortcut can change menus even when it isn't a navigation key.
            self.wheel_focus = False
        if keyboard or wheel:
            # On a navigation wheel event, get_pressed() may already include
            # a click queued behind it. That click must wait for a redraw.
            if (pygame.mouse.get_focused() and pygame.key.get_focused()
                    and (wheel or not any(pygame.mouse.get_pressed()))):
                self.motion.update(0, 0)
                self.origin = pygame.mouse.get_pos()
                pygame.mouse.set_visible(False)
                self.wheel_focus = wheel
                if wheel:
                    # Only the next draw knows where the new selection is.
                    self.anchor = None
            return False
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1 and self.revealing:
            self.revealing = False
            return True
        click = event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
        if click:
            self.revealing = False
        if not (click or event.type == pygame.MOUSEMOTION) or pygame.mouse.get_visible():
            return False
        if not click:
            if hasattr(event, "rel"):
                self.motion += event.rel
            else:
                self.motion = pygame.Vector2(event.pos) - self.origin
            if self.motion.length_squared() < MOVE_THRESHOLD ** 2:
                return True
        self.revealing = click
        if click and self.wheel_focus and self.anchor is None:
            # The wheel and click arrived before the new choice was shown.
            return True
        activate = False
        if self.anchor is not None and pygame.mouse.get_focused() and pygame.key.get_focused() and (
                click or not any(getattr(event, "buttons", ()))):
            pygame.mouse.set_pos(self.anchor)
            if click and self.wheel_focus:
                # SDL recorded the old location. Hit-test where the pointer is now.
                event.pos = self.anchor
                activate = True
        self.wheel_focus = False
        pygame.mouse.set_visible(True)
        return not activate
