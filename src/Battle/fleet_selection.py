"""Choose a living fleet ship using only public match information."""

from collections.abc import Mapping
from functools import cache
import math
import statistics

import src.const as const
from src.persistence import EXPECTED_READ_ERRORS, read_json
from src.training.harm import HARM_VERSION, harm_profile_for_name


# Leave small differences to a cost-weighted draw. On a blind pick, penalize
# a spread of one harm by a quarter harm to favor consistent matchups.
NEAR_TIE = 0.10
SPREAD_PENALTY = 0.25


@cache
def matchup_tables():
    """Offline checks for coded ships and older pilots without saved scores."""
    try:
        data = read_json(const.source_path("Config/fleet_matchups.json"))
    except EXPECTED_READ_ERRORS:
        return {}, {}
    if not isinstance(data, Mapping) or data.get("harm") != HARM_VERSION:
        return {}, {}
    coded, pilots = data.get("coded"), data.get("pilots")
    return (
        coded if isinstance(coded, Mapping) else {},
        pilots if isinstance(pilots, Mapping) else {},
    )


def _pair(row, opponent):
    pair = row.get(opponent) if isinstance(row, Mapping) else None
    if isinstance(pair, (tuple, list)) and len(pair) == 2 and all(
        type(value) in (int, float) and math.isfinite(value) for value in pair
    ):
        return pair
    return None


def _pilot_row(loaded, pilots):
    if loaded is None:
        return None
    training = loaded.metadata.get("training")
    if isinstance(training, Mapping) and training.get("harm") == HARM_VERSION:
        playable = training.get("playable")
        if isinstance(playable, Mapping) and playable.get("matchups"):
            return playable["matchups"]
    return pilots.get(loaded.matchup_key)


def _weakness(survivor):
    """Interpolate the arena's full and quarter-crew starts. A weak Chmmr
    also has just one satellite. A fresh opponent always uses the full row."""
    from src.training.baseline import arena

    start = getattr(survivor, "start_hp", 0)
    if start <= 1:
        return 0.0
    weak_crew = arena.spawn_crew(survivor, arena.WEAK)
    lost = (start - survivor.current_hp) / (start - weak_crew)
    lost = max(0.0, min(1.0, lost))
    profile = harm_profile_for_name(survivor.name)
    if profile and profile.has_satellites and hasattr(survivor, "satellites"):
        remaining = sum(s.is_alive() and s.current_hp > 0 for s in survivor.satellites)
        satellite_loss = (profile.satellite_count - remaining) / max(
            1, profile.satellite_count - arena.WEAK_SATELLITES
        )
        lost = (lost + max(0.0, min(1.0, satellite_loss))) / 2
    return lost


def choose_ship(state, player, rng, ai_manager=None):
    """Return an index into this player's compact fleet, never a display slot."""
    alive = state.alive_indices(player)
    other = 3 - player
    visible = state.public_lock(other)
    weakness = 0.0
    if visible is not None:
        opponents = [visible.name]
        if other in state.survivor_locked_players:
            weakness = _weakness(visible.ship)
    else:
        opponents = [state.ship_names[other][i] for i in state.alive_indices(other)]

    coded, pilots = matchup_tables()
    names = state.ship_names[player]
    scores = {}
    for name in dict.fromkeys(names[index] for index in alive):
        loaded = ai_manager.resolve_pilot(player, name)[0] if ai_manager else None
        row = _pilot_row(loaded, pilots)
        results = []
        for opponent in opponents:
            pair = _pair(row, opponent) or _pair(coded.get(name), opponent)
            if pair is None:
                break
            full, weak = pair
            results.append(full + weakness * (weak - full))
        # Only compare candidates on the same set of enemy slots.
        if results and len(results) == len(opponents):
            scores[name] = statistics.fmean(results) - SPREAD_PENALTY * statistics.pstdev(results)

    if not scores:
        return rng.choice(alive)
    best = max(scores.values())
    close = [i for i in alive if names[i] in scores and best - scores[names[i]] <= NEAR_TIE]
    if len(close) == 1:
        return close[0]
    # Twice the cost gets half the weight. A ship never enters this draw
    # merely because it is cheap.
    weights = [1 / max(1, getattr(state.fleets[player][i], "cost", 1)) for i in close]
    return rng.choices(close, weights=weights, k=1)[0]
