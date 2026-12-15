"""Hayes and the first Earth shipyard and outfit inventory."""

from random import choice

import pygame

from .commander import contact
from .content import ContentError
from .equipment import MOUNTS, PRICES
from .media import campaign_music
from .panel import choose
from .sol_view import GOLD, ICE, MINT
from .state import ESCORT_CAPACITY


WORTH = (1, 2, 3, 4, 5, 6, 8, 25)
SHIP_COST = {"Earthling": 1100, "Spathi": 1800}
FUNCTIONS = (("modules",), ("fuel",), ("ships", "crew"), ("ru", "minerals", "life"))


def sell_minerals(state):
    total = sum(n * price for n, price in zip(state.cargo, WORTH))
    state.resource_units += total
    state.cargo = [0] * len(WORTH)
    tier = 0 if total < 1000 else 1 if total < 2500 else 2
    visit = state.mineral_loads[tier]
    state.mineral_loads[tier] = min(6, visit + 1)
    return ("LIGHT", "MEDIUM", "HEAVY")[tier] + "_LOAD_" + "ABCDEFG"[visit]


def talk(state, say):
    if state.stage == "ready":
        phrase = "STARBASE_IS_READY_A"
    elif state.starbase_visited:
        phrase = "RETURN_HELLO"
    else:
        phrase = f"NORMAL_HELLO_{choice('ABCDEFGH')}0"
    while True:
        options = ["have_minerals"] if any(state.cargo) else []
        answer = say(phrase, (*options, "need_info", "goodbye_commander"))
        if state.stage == "ready":
            state.stage = "docked"
            state.established = state.day
            state.moonbase_on_ship = False
            state.resource_units += 2500
        state.starbase_visited = True
        if not answer:
            return
        if answer == "goodbye_commander":
            say(f"NORMAL_GOODBYE_{choice('ABCDEFGH')}0")
            return
        if answer == "have_minerals":
            load = sell_minerals(state)
            if load == "LIGHT_LOAD_C":
                say(load + "0")
                phrase = load + "1"
            else:
                phrase = load + "0"
            continue
        phrase = "WHAT_KIND_OF_INFO"
        while True:
            topic = say(phrase, ("starbase_functions", "no_need_info"))
            if not topic:
                return
            if topic == "no_need_info":
                phrase = "OK_NO_NEED_INFO"
                break
            phrase = "WHICH_FUNCTION"
            used = set()
            while True:
                questions = [next((k for k in group if k not in used), None) for group in FUNCTIONS]
                options = ["tell_me_about_" + k for k in questions if k]
                answer = say(phrase, (*options, "enough_starbase"))
                if not answer:
                    return
                if answer == "enough_starbase":
                    phrase = "OK_ENOUGH_STARBASE"
                    break
                key = answer.removeprefix("tell_me_about_")
                used.add(key)
                phrase = "ABOUT_CREW0" if key == "crew" else "ABOUT_" + key.upper()


def trade_module(state, slot, part):
    equipment = state.equipment
    old = equipment.modules[slot]
    if bool(old) == bool(part) or (part == "Ion bolt gun" and slot not in MOUNTS):
        return "Select a vacant, compatible slot."
    cost = PRICES[part] if part else -PRICES[old]
    if state.resource_units < cost:
        return "Insufficient RU."
    equipment.modules[slot] = part
    if (state.crew > equipment.crew_capacity or state.fuel > equipment.fuel_capacity
            or sum(state.cargo) > equipment.storage):
        equipment.modules[slot] = old
        return "This module is still in use."
    state.resource_units -= cost
    return "Installed " + part if part else "Sold " + old


def change_fuel(state, units):
    # ChangeFuelQuantity clamps a ten-unit bar to budget and tank limits.
    room = (state.equipment.fuel_capacity - state.fuel) // 100
    amount = max(-(state.fuel // 100), min(units, room, state.resource_units // 20))
    if not amount:
        return "No fuel left." if units < 0 else "Tank full." if not room else "Insufficient RU."
    state.fuel += amount * 100
    state.resource_units -= amount * 20
    return f"Fuel {amount:+d}     RU {-20 * amount:+d}"


def outfit(game, background):
    # DoOutfit rounds the remaining fuel on entry.
    from .workshop import Outfit
    game.state.fuel = (game.state.fuel + 50) // 100 * 100
    return Outfit(game.state).run(game, background)


def crew_cost(state, delta):
    return 5 if state.crew_bought + min(delta, 0) >= 1000 else 3


def change_crew(state, index, delta):
    escort = state.escorts[index - 1] if index else None
    crew = escort["crew"] if escort else state.crew
    capacity = ESCORT_CAPACITY[escort["ship"]] if escort else state.equipment.crew_capacity
    if not 0 <= crew + delta <= capacity:
        return "No free berths." if delta > 0 else "No crew to dismiss."
    cost = delta * crew_cost(state, delta)
    if state.resource_units < cost:
        return "Insufficient RU."
    if escort and crew + delta == 0:
        cost = -SHIP_COST[escort["ship"]]
        state.escorts.pop(index - 1)
    elif escort:
        escort["crew"] += delta
    else:
        state.crew += delta
    state.resource_units -= cost
    state.crew_bought = max(0, state.crew_bought + delta)
    return "Crew hired." if delta > 0 else "Crew dismissed."


def shipyard(game, background):
    from .workshop import Shipyard
    return Shipyard(game.state).run(game, background)


def service(game, name, function):
    track = game.content.lookup("music." + name, "MUSICRES")
    with campaign_music(game.audio, game.content.read(track), .25) as music:
        if music:
            music.play(loops=-1)
        return function(game, game.view.art.image("graphics." + name))


def base_menu(game, background):
    state = game.state
    path = game.content.lookup("graphics.starbase", "GFXRES")
    try:
        offsets = [(-int(r.split()[3]), -int(r.split()[4])) for r in game.content.text(path).splitlines()
                   if r.strip()]
    except (ValueError, IndexError) as exc:
        raise ContentError("Invalid HD starbase animation.") from exc
    frame = background.copy()
    view = game.view
    # Place the four actions on the plates built into the HD background.
    rects = [pygame.Rect(109, 457 + i * 68, 280, 47) for i in range(4)]
    rects.insert(3, pygame.Rect(1104, 741, 227, 54))
    start = pygame.time.get_ticks()
    previous = 0

    def rotate():
        nonlocal previous
        elapsed = (pygame.time.get_ticks() - start) // 50
        while previous < elapsed and len(offsets) > 1:
            i = 1 + previous % (len(offsets) - 1)
            frame.blit(view.art.image("graphics.starbase", i), offsets[i])
            previous += 1
        view.canvas.blit(pygame.transform.smoothscale(frame, (1152, 864)), (0, 0))
        pygame.draw.rect(view.canvas, (9, 21, 39), (1090, 0, 254, 880))
        view.text("Earth Starbase", (1217, 66), 32, GOLD, 226)
        view.text(state.day, (1217, 121), 29, ICE)
        view.flagship_status(state, (1217, 383))
        view.text(f"{state.resource_units} RU", (1217, 618), 30, GOLD, 226)
        view.text(f"Landers {state.landers}", (1217, 660), 27, MINT, 226)
        view.text(f"Minerals {sum(state.cargo)}", (1217, 699), 27, MINT, 226)
        view.text("Up / Down select     Enter confirms     Esc departs", (541, 825), 26, ICE)

    return choose(game, "Earth Starbase", ["Talk to Hayes", "Outfit starship", "Shipyard",
                                            "Menu / Save", "Depart starbase"], layout=(rects, rotate))


def visit(game):
    state = game.state
    while True:
        selected = 0 if state.stage == "ready" else service(game, "starbase", base_menu)
        if selected == 0:
            with contact(game, "starbase") as say:
                talk(state, say)
        elif selected == 1:
            if service(game, "outfit", outfit):
                return True
        elif selected == 2:
            if service(game, "shipyard", shipyard):
                return True
        elif selected == 3:
            if game.pause(state):
                return True
        else:
            state.starbase_visited = False
            state.stage = ""
            game.resume()
            return False
