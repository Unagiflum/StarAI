"""Hayes and the first Earth shipyard and outfit inventory."""

from random import choice

import pygame

from .commander import contact
from .content import ContentError
from .equipment import MOUNTS, MOUNT_NAMES, PRICES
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


def modules(game, picture):
    state = game.state
    equipment = state.equipment
    focus = 0
    note = "Sell a module to move it at full value."
    while True:
        labels = [f"{MOUNT_NAMES.get(i, 'Slot ' + str(i + 1))}     {equipment.modules[i] or 'Empty'}"
                  for i in reversed(range(16))]
        selected = choose(game, "Module slots", [*labels, "Back"], stats(state, note),
                          first=focus, picture=picture)
        if selected is None or selected == 16:
            return
        focus = selected
        slot = 15 - selected
        old = equipment.modules[slot]
        parts = [""] if old else [p for p in PRICES if p != "Ion bolt gun" or slot in MOUNTS]
        labels = [f"Install {p}   {PRICES[p]} RU" if p else f"Sell {old}   +{PRICES[old]} RU" for p in parts]
        action = choose(game, "Module slot " + str(slot + 1), [*labels, "Back"], stats(state, note), picture=picture)
        if action is not None and action < len(parts):
            note = trade_module(state, slot, parts[action])


def stats(state, note):
    e = state.equipment
    return (f"{state.resource_units} RU    Fuel {state.fuel / 100:g} / {e.fuel_capacity // 100}",
            f"Crew {state.crew} / {e.crew_capacity}    Cargo {sum(state.cargo)} / {e.storage}",
            f"Thrusters {len(e.drives)} / 11    Jets {len(e.jets)} / 8    Landers {state.landers}",
            f"Ion bolts per volley {len(e.arcs)}    Recharge delay {e.energy_wait}", note)


def outfit_picture(game, background):
    """BETA's two outfit diagrams have different slot origins and spacing."""
    e = game.state.equipment
    key = "graphics.outfitmodules"
    art = game.view.art
    picture = background.copy()
    large = game.content.scale == 4
    x, step, side, top = (123, 47, 48, 527) if large else (57, 22, 23, 248)
    indices = {"Crew pod": 3, "Storage bay": 4, "Fuel tank": 5, "Dynamo": 7, "Ion bolt gun": 9}
    for i, part in enumerate(e.modules):
        if part:
            index = indices[part]
            picture.blit(art.image(key, index), (x + step * i, top))
            piece = art.image(key, index + 25)
            picture.blit(piece, (x + step * i, side + (145 if large else 68) // 2 - piece.height // 2))
    for i in e.drives:
        picture.blit(art.image(key, 1), (232 + i * 46, 272) if large else (108 + i * 21, 127))
    for i in e.jets:
        picture.blit(art.image(key, 2), (321 + i * 46, 270) if large else (149 + i * 21, 127))
    for i in range(game.state.landers):
        picture.blit(art.image(key, 0), (216 + i * 60, 340) if large else (100 + i * 28, 159))
    return picture


def outfit(game, background):
    state = game.state
    e = state.equipment
    # DoOutfit rounds the remaining fuel when entering the outfit screen.
    state.fuel = (state.fuel + 50) // 100 * 100
    labels = ["Module slots", "Buy 1 fuel    20 RU", "Sell 1 fuel    +20 RU"]
    for part in ("thruster", "turning jet", "lander"):
        labels.extend([f"Buy {part}    500 RU", f"Sell {part}    +500 RU"])
    focus = 0
    note = ""
    while True:
        picture = outfit_picture(game, background)
        action = choose(game, "Outfit Vindicator", [*labels, "Back"], stats(state, note),
                        first=focus, picture=picture)
        if action is None or action == len(labels):
            return
        focus = action
        if action == 0:
            modules(game, lambda: outfit_picture(game, background))
            continue
        kind = (action - 1) // 2
        delta = 1 if action % 2 else -1
        cost = delta * (20 if kind == 0 else 500)
        count, limit = ((state.fuel // 100, e.fuel_capacity // 100), (len(e.drives), 11),
                        (len(e.jets), 8), (state.landers, 10))[kind]
        if state.resource_units < cost or not 0 <= count + delta <= limit:
            note = "Capacity reached." if delta > 0 else "None left."
            if state.resource_units < cost:
                note = "Insufficient RU."
            continue
        if kind == 0:
            state.fuel += delta * 100
        elif kind == 3:
            state.landers += delta
        else:
            slots = e.drives if kind == 1 else e.jets
            if delta > 0:
                slots.append(next(i for i in range(limit) if i not in slots))
            else:
                slots.pop()
        state.resource_units -= cost
        note = "Purchase complete." if delta > 0 else "Sale complete."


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


def shipyard_picture(game, background):
    picture = background.copy()
    if game.content.scale == 4:
        left, right, step, top, gap, width, height = 6, 575, 169, 40, 333, 156, 168
    else:
        left, right, step, top, gap, width, height = 3, 270, 78, 20, 168, 72, 78
    for i, ship in enumerate(game.state.escorts):
        row, column = divmod(i, 6)
        x = (left if column < 3 else right) + step * (column % 3)
        bay = pygame.Rect(x, top + row * gap, width, height)
        picture.fill((8, 18, 30), bay)
        icon = game.view.art.image("ship." + ship["ship"].lower() + ".icons", 1)
        rect = icon.get_rect().fit(bay.inflate(-10, -10))
        picture.blit(pygame.transform.smoothscale(icon, rect.size), rect)
    return picture


def shipyard(game, background):
    state = game.state
    focus = 0
    note = ""
    while True:
        picture = shipyard_picture(game, background)
        labels = [f"Vindicator    {state.crew} / {state.equipment.crew_capacity}"]
        for entry in state.escorts:
            name = entry["ship"]
            title = "Fwiffo's Eluder" if name == "Spathi" else "Earthling Cruiser"
            labels.append(f"{title}    {entry['crew']} / {ESCORT_CAPACITY[name]}")
        build = len(labels)
        index = choose(game, "Shipyard", [*labels, "Build Cruiser    1100 RU", "Back"],
                       stats(state, note), first=focus, picture=picture)
        if index is None or index > build:
            return
        focus = index
        if index == build:
            if state.resource_units < 1100 or len(state.escorts) >= 12:
                note = "Insufficient RU." if state.resource_units < 1100 else "Fleet full."
                continue
            state.resource_units -= 1100
            state.escorts.append({"ship": "Earthling", "crew": 1})
            picture = shipyard_picture(game, background)
        note = ""
        action = 0
        while True:
            ship = state.escorts[index - 1] if index else None
            crew = ship["crew"] if ship else state.crew
            scrap = ship and crew == 1
            dismiss = (f"Scrap ship    +{SHIP_COST[ship['ship']]} RU" if scrap
                       else f"Dismiss one    +{crew_cost(state, -1)} RU")
            title = (ship.get("captain", ship["ship"]) if ship else "Vindicator") + f"    Crew {crew}"
            action = choose(game, title, [f"Hire one    {crew_cost(state, 1)} RU", dismiss, "Back"],
                            stats(state, note), first=action, picture=picture)
            if action is None or action == 2:
                break
            note = change_crew(state, index, 1 if action == 0 else -1)
            if scrap and action == 1:
                note = "Ship scrapped."
                break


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
        for i, line in enumerate((f"{state.resource_units} RU", f"Crew {state.crew}",
                                  f"Fuel {state.fuel / 100:.2f}", f"Landers {state.landers}",
                                  f"Escorts {len(state.escorts)}", f"Minerals {sum(state.cargo)}")):
            view.text(line, (1217, 235 + i * 67), 28, MINT, 226)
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
            service(game, "outfit", outfit)
        elif selected == 2:
            service(game, "shipyard", shipyard)
        elif selected == 3:
            if game.pause(state):
                return True
        else:
            state.starbase_visited = False
            state.stage = ""
            game.resume()
            return False
