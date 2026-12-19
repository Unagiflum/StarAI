"""Opening Sol conversations from spathic.c, ilwrathc.c and comandr.c."""

from .state import DAY_TICKS


ILWRATH = {"where_you_come_from": "CAME_FROM", "it_will_be_a_pleasure": "WHO_BLASTS_WHO",
           "surrender": "NO_SURRENDER", "be_reasonable": "NOT_REASONABLE"}
GOALS = {"cook_their_butts": "COOK_BUTTS", "overthrow_evil_aliens": "OVERTHROW_ALIENS",
         "annihilate_those_monsters": "KILL_MONSTERS"}
NAMES = {"name_1": "OK_THE_NAFS", "name_2": "OK_THE_CAN", "name_3": "OK_THE_UFW",
         "name_4": "OK_THE_NAME_IS_EMPIRE0"}


def challenge(state, say):
    if state.stage != "ilwrath":
        return
    answer = say("SEND_MESSAGE", ILWRATH)
    if answer:
        say(ILWRATH[answer])
        state.stage = "defend"


def alliance(state, say):
    if state.stage != "alliance":
        return
    answer = say("VERY_IMPRESSIVE", GOALS)
    if not answer:
        return
    say(GOALS[answer])
    name = say("THIS_MAY_SEEM_SILLY", NAMES)
    if not name:
        return
    say(NAMES[name])
    say("STARBASE_WILL_BE_READY")
    state.alliance = name
    state.advance(14 * DAY_TICKS)
    # MoveGameClockDays resets the countdown to a full day after processing events.
    state.ticks = 0
    state.stage = "ready"


GROVEL = {
    "identify": ("I_FWIFFO", ("do_cultural", "youre_forgiven", "die_slugboy")),
    "do_cultural": ("WEZZY_WEZZAH", ("begin_ritual", "you_wont_die_yet", "we_fight_2")),
    "begin_ritual": ("MUST_DO_RITUAL_AT_HOME", ("you_may_live", "pay_for_crimes", "what_are_coordinates")),
    "what_are_coordinates": ("COORDINATES_ARE", ("youve_got_me_all_wrong", "tell_me_coordinates")),
}
HOSTILE = {"die_slugboy", "we_fight_1", "we_fight_2", "pay_for_crimes", "tell_me_coordinates", "changed_mind"}
GREETINGS = {"hi_there": "ARE_YOU_SURE", "dont_kill": "OK_WONT", "youre_forgiven": "THANKS_FOR_FORGIVENESS",
             "you_wont_die_yet": "ETERNAL_GRATITUDE", "you_may_live": "GEE_THANKS",
             "youve_got_me_all_wrong": "SORRY_NO_COORDS"}
HISTORY = {"what_doing_on_pluto_1": "ABOUT_20_YEARS_AGO", "what_doing_on_pluto_2": "WHEN_URQUAN_ARRIVED",
           "what_doing_on_pluto_3": "STATIONED_ON_EARTH_MOON"}
GUARDS = {"what_about_ilwrath": "ABOUT_ILWRATH", "when_ilwrath": "THEN_ILWRATH"}
MOON = {"what_about_moonbase": "SET_UP_BASE", "what_about_other_spathi": "SPATHI_ARE"}
CREW = {"how_many_crew": "THOUSANDS", "really_thousands": "JUST_ME", "full_of_monsters": "HOW_TRUE"}
ENEMY = {"what_enemy": "ENEMY_IS", "why_you_here": "DREW_SHORT_STRAW"}
OTHERS = {"where_are_urquan": "URQUAN_LEFT", "what_about_other_races": "ABOUT_OTHER_RACES",
          "what_blaze_of_glory": "BLAZE_IS", "what_about_yourself": "ABOUT_MYSELF"}
REPLIES = GREETINGS | HISTORY | GUARDS | MOON | CREW | ENEMY | OTHERS


def topics(used):
    stacks = [HISTORY]
    if "what_doing_on_pluto_3" in used:
        stacks = [GUARDS, MOON] if "what_about_other_spathi" not in used else [GUARDS, CREW, ENEMY]
    for stack in (*stacks, OTHERS):
        for key in stack:
            if key not in used:
                yield key
                break
    yield "join_us"
    yield "changed_mind"


def fwiffo(state, say):
    if state.stage != "fwiffo":
        return
    used = set()
    refusals = 0
    answer = say("SORRY_ABOUT_THAT", ("identify", "hi_there", "dont_kill", "we_fight_1"))
    while answer:
        if answer in HOSTILE:
            if answer == "tell_me_coordinates":
                say("FAKE_COORDINATES")
            say("OK_WE_FIGHT_AT_PLUTO")
            state.stage = "spathi"
            return
        if answer in GROVEL:
            answer = say(*GROVEL[answer])
            continue
        if answer == "join_us":
            if "full_of_monsters" in used:
                if len(state.escorts) < 12:
                    say("WILL_JOIN")
                    occupied = {ship["bay"] for ship in state.escorts}
                    bay = next(i for i in range(12) if i not in occupied)
                    state.escorts.append({"ship": "Spathi", "crew": 1, "captain": "Fwiffo", "bay": bay})
                else:
                    say("TOO_SCARY")
                state.stage = ""
                return
            refusals = min(3, refusals + 1)
            phrase = f"WONT_JOIN_{refusals}"
        else:
            used.add(answer)
            phrase = REPLIES[answer]
        answer = say(phrase, tuple(topics(used)))
