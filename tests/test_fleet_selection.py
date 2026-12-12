import math
import random
import unittest
from types import SimpleNamespace
from unittest import mock

from src.Battle import fleet_selection
from src.Battle.battle_ai import BattleAIManager
from src.Menus.pick_ship import ShipSelectionAutomation
from src.menu_state import ShipSelectionState
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER
from src.training.harm import HARM_VERSION


def ship(name, cost=10, alive=True):
    return SimpleNamespace(name=name, cost=cost, currently_alive=alive,
                           start_hp=20, current_hp=20 if alive else 0)


def state_for(mine, theirs, **kwargs):
    fleets = {1: mine, 2: theirs}
    return ShipSelectionState(
        fleets, {p: [s.name for s in fleet] for p, fleet in fleets.items()}, **kwargs
    )


class FleetSelectionTests(unittest.TestCase):
    def setUp(self):
        self.mine = [ship("Generalist", 8), ship("Specialist", 24)]
        self.theirs = [ship("X"), ship("Y")]
        self.coded = {
            "Generalist": {"X": [0.4, 1.2], "Y": [0.4, 0.4]},
            "Specialist": {"X": [1.8, 0.2], "Y": [-0.8, -0.8]},
        }
        self.pilots = {}
        patch = mock.patch.object(fleet_selection, "matchup_tables", return_value=(self.coded, self.pilots))
        patch.start()
        self.addCleanup(patch.stop)

    def choose(self, state, manager=None, rng=None):
        return fleet_selection.choose_ship(state, 1, rng or random.Random(3), manager)

    def test_strong_survivor_and_visible_first_pick_get_the_best_counter(self):
        survivor = state_for(self.mine, self.theirs, preselected={2: self.theirs[0]})
        self.assertEqual(self.choose(survivor), 1)
        first = state_for(self.mine, self.theirs, choose_second_player=1)
        first.select_index(2, 0)
        self.assertEqual(self.choose(first), 1)
        self.mine[1].currently_alive = False
        self.assertEqual(self.choose(first), 0)

    def test_a_weakened_survivor_changes_the_preferred_counter(self):
        enemy = self.theirs[0]
        state = state_for(self.mine, self.theirs, preselected={2: enemy})
        enemy.current_hp = 5
        self.assertEqual(self.choose(state), 0)
        enemy.current_hp = 18
        self.assertEqual(self.choose(state), 1)

    def test_chmmr_lost_satellites_count_toward_the_weak_start(self):
        enemy = ship("Chmmr")
        enemy.satellites = [SimpleNamespace(is_alive=lambda: True, current_hp=1)] * 3
        self.assertEqual(fleet_selection._weakness(enemy), 0)
        enemy.satellites = enemy.satellites[:1]
        self.assertEqual(fleet_selection._weakness(enemy), 0.5)
        enemy.current_hp = 2
        self.assertEqual(fleet_selection._weakness(enemy), 1)

    def test_blind_picks_favor_consistency_even_when_the_specialists_mean_is_higher(self):
        state = state_for(self.mine, self.theirs)
        self.assertEqual(self.choose(state), 0)
        for index in (0, 1):
            state.select_index(2, index)
            self.assertEqual(self.choose(state), 0)
            hidden = state_for(self.mine, self.theirs, choose_second_player=1)
            hidden.select_hidden_index(2, index)
            self.assertIsNone(hidden.public_lock(2))
            self.assertEqual(self.choose(hidden), 0)

    def test_remaining_enemy_slots_count_duplicates_and_ignore_casualties(self):
        state = state_for(self.mine, self.theirs + [ship("X"), ship("Y", alive=False)])
        self.assertEqual(self.choose(state), 1)
        self.theirs[0].currently_alive = False
        self.assertEqual(self.choose(state), 0)

    def test_close_results_favor_the_cheaper_ship_but_both_can_fly(self):
        self.coded["Specialist"]["X"] = [0.45, 0.45]
        state = state_for(self.mine, self.theirs[:1])
        rng = random.Random(42)
        picks = [self.choose(state, rng=rng) for _ in range(200)]
        self.assertGreater(picks.count(0), picks.count(1))
        self.assertGreater(picks.count(1), 0)

    def test_unavailable_scores_fall_back_to_random_living_slots(self):
        self.coded["Specialist"]["X"] = [math.nan, 0]
        self.mine[0].currently_alive = False
        rng = mock.Mock()
        self.choose(state_for(self.mine, self.theirs), rng=rng)
        rng.choice.assert_called_once_with((1,))

    def test_cached_pilot_and_controller_fallback_determine_the_row(self):
        cache = mock.Mock()
        entries = {}
        cache.entry_for.side_effect = lambda name, source: entries.get((name, source))
        cache.error_for.return_value = None
        manager = BattleAIManager({1: "user"}, model_cache=cache)
        state = state_for(self.mine, self.theirs[:1])
        self.assertEqual(self.choose(state, manager), 1)
        self.pilots["old"] = {"X": [-1, -1]}
        entries["Specialist", "default"] = SimpleNamespace(metadata={}, matchup_key="old")
        self.assertEqual(self.choose(state, manager), 0)
        training = {"harm": HARM_VERSION, "playable": {"matchups": {"X": [2, 0]}}}
        entries["Specialist", "user"] = SimpleNamespace(
            metadata={"training": training}, matchup_key="new"
        )
        self.assertEqual(self.choose(state, manager), 1)
        training["playable"]["matchups"]["X"] = [-1, -1]
        self.assertEqual(self.choose(state, manager), 0)
        training["harm"] -= 1
        self.assertEqual(self.choose(state, manager), 1)
        cache.refresh.assert_not_called()

    def test_second_ai_waits_a_full_delay_and_cannot_see_the_first_ai_pick(self):
        state = state_for(self.theirs, self.mine, choose_second_player=2)
        automation = ShipSelectionAutomation({1: "coded", 2: "coded"}, rng=random.Random(1))
        self.assertFalse(automation.update(state, 0.5))
        self.assertEqual(state.selection(1).name, "X")
        self.assertIsNone(state.selection(2))
        self.assertFalse(automation.update(state, 0.49))
        self.assertIsNone(state.selection(2))
        self.assertFalse(automation.update(state, 0.01))
        self.assertEqual(state.selection(2).name, "Generalist")
        self.assertEqual(state.hidden_locked_players, {1, 2})
        self.assertTrue(automation.update(state, 0.5))


class MatchupDataTests(unittest.TestCase):
    def test_measured_rows_cover_all_opponents_and_both_starting_conditions(self):
        coded, pilots = fleet_selection.matchup_tables()
        self.assertEqual(set(coded), set(SHIP_TYPE_CATALOG_ORDER))
        for row in (*coded.values(), *pilots.values()):
            self.assertEqual(set(row), set(SHIP_TYPE_CATALOG_ORDER))
            self.assertTrue(all(fleet_selection._pair(row, name) for name in row))

    def test_missing_corrupt_or_old_table_is_not_used(self):
        for data in (None, {"harm": HARM_VERSION - 1, "coded": {"ship": {}}}):
            with mock.patch.object(fleet_selection, "read_json", return_value=data):
                self.assertEqual(fleet_selection.matchup_tables.__wrapped__(), ({}, {}))
        with mock.patch.object(fleet_selection, "read_json", side_effect=FileNotFoundError):
            self.assertEqual(fleet_selection.matchup_tables.__wrapped__(), ({}, {}))
