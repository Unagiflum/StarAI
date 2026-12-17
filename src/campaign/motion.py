"""Interpolate drawing only. Input, saves and collisions use whole simulation steps."""

from copy import copy
from dataclasses import replace

import pygame

from .hyperspace import SPACE
from .lander import delta
from .sol import WIDTH


def heading_sprite(sprites, heading):
    index = round(heading)
    image = sprites[index % len(sprites)]
    if heading == index:
        return image
    return pygame.transform.rotozoom(image, (index - heading) * 360 / len(sprites), 1)


def surface_lerp(start, end, alpha):
    dx, dy = delta(start, end)
    return (start[0] + alpha * dx) % WIDTH, start[1] + alpha * dy


def interpolate_turn(start, end, alpha, count):
    turn = (end - start + count // 2) % count - count // 2
    return (start + turn * alpha) % count


class Motion:
    """Capture just the moving parts immediately before a simulation update."""

    def __init__(self, game):
        self.trip = trip = game.sortie
        if trip:
            self.point = trip.point
            self.heading = trip.heading
            self.tractors = trip.tractors.copy()
            self.shots = {id(shot): shot.point for shot in trip.shots}
        else:
            state = game.state
            self.space = state.location == SPACE
            self.ship = copy(state.travel if self.space else state.flight)

    def render(self, game, alpha):
        if self.trip is not game.sortie or game.menu or game.page or game.flight_focus is not None:
            return game
        view = copy(game)
        if self.trip:
            trip = view.sortie = copy(self.trip)
            trip.point = surface_lerp(self.point, trip.point, alpha)
            trip.heading = interpolate_turn(self.heading, trip.heading, alpha, 16)
            trip.tractors = {i: (*surface_lerp(self.tractors[i], p, alpha), p[2])
                             for i, p in trip.tractors.items()}
            trip.shots = [replace(b, point=surface_lerp(self.shots.get(id(b), self.point), b.point, alpha))
                          for b in trip.shots]
            return view
        state = view.state = copy(game.state)
        old = self.ship
        if self.space:
            ship = state.travel = copy(state.travel)
        else:
            ship = state.flight = copy(state.flight)
            if (old.system, old.zoom) != (ship.system, ship.zoom):
                return game
            if old.probe and ship.probe:
                ship.probe = pygame.Vector2(old.probe).lerp(ship.probe, alpha)
            # planet_frame uses elapsed campaign ticks, including across midnight.
            state.ticks -= 1 - alpha
        ship.x = old.x + (ship.x - old.x) * alpha
        ship.y = old.y + (ship.y - old.y) * alpha
        ship.heading = interpolate_turn(old.heading, ship.heading, alpha, 64)
        return view
