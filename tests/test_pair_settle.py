"""Pair settling: turn order, settling, cycles, the cap and mirrors, with
a stand-in screen (no fights are flown)."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from src.training.baseline import deployment_screen as screen
import src.const as const
from src.training.baseline import deployment, pair_settle


def fake_candidates(ship, opponent, current=None):
    current = current if current is not None else pair_settle.table_entry(ship, opponent)
    return {
        screen.INCUMBENT: (None, None),
        "up": (replace(current, harm_taken_weight=current.harm_taken_weight + 1.0), {}),
        "down": (replace(current, harm_taken_weight=current.harm_taken_weight - 1.0), {}),
    }


class ScriptedScreen:
    """Return each side's next scripted result; record what was flown."""

    def __init__(self, script):
        self.script = {ship: list(results) for ship, results in script.items()}
        self.calls = []

    def __call__(self, ship, opponent, block, out_dir, workers, *, current=None, opponent_entry=None, mirror=False):
        self.calls.append({"ship": ship, "block": block, "current": current,
                           "opponent_entry": opponent_entry, "mirror": mirror})
        name = self.script[ship].pop(0) if self.script[ship] else None
        if name is None:
            return {"result": "keep", "selected": None}
        return {"result": "promote", "selected": name}


def fake_profile(paces, harms=None, slow=None):
    """Each profile's P90 and harm by index. With ``slow``, only that ship
    flies the given P90s; the other side's is 4 s."""

    calls = []

    def fly(ship, opponent, entry, opponent_entry, block, out_dir, workers, tag):
        calls.append((ship, tag, block))
        index = int(tag.removeprefix("profile"))
        pace = paces[index] if slow is None or ship == slow else 4.0
        return {"p90_gap_s": pace, "harm": harms[index] if harms else 1.0}

    fly.calls = calls
    return fly


class PairSettleTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(screen, "candidates", fake_candidates)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.out = Path(tempfile.mkdtemp())

    def settle(self, script, profile=None, ship="Pkunk", opponent="Spathi"):
        fake = ScriptedScreen(script)
        state = pair_settle.settle(ship, opponent, 50, self.out, 1, screen_fn=fake,
                                   profile_fn=profile or fake_profile([1.0] * 10))
        return state, fake

    def test_both_keep_settles_after_one_screen_each(self):
        state, fake = self.settle({"Pkunk": [], "Spathi": []})
        self.assertEqual(state.status, pair_settle.SETTLED)
        self.assertEqual([c["ship"] for c in fake.calls], ["Pkunk", "Spathi"])
        self.assertEqual([c["block"] for c in fake.calls], [50, 51])
        self.assertEqual(pair_settle.report_for(state)["changes"], {"Pkunk": {}, "Spathi": {}})

    def test_a_promotion_is_flown_against_and_rescreened(self):
        state, fake = self.settle({"Pkunk": ["up"], "Spathi": []})
        self.assertEqual(state.status, pair_settle.SETTLED)
        self.assertEqual([c["ship"] for c in fake.calls], ["Pkunk", "Spathi", "Pkunk"])
        promoted = state.entries["Pkunk"]
        self.assertEqual(promoted.harm_taken_weight, pair_settle.table_entry("Pkunk", "Spathi").harm_taken_weight + 1)
        # The Spathi was screened against the promoted Pkunk setting, and the
        # Pkunk's second screen started from it.
        self.assertIs(fake.calls[1]["opponent_entry"], promoted)
        self.assertIs(fake.calls[2]["current"], promoted)
        changes = pair_settle.report_for(state)["changes"]
        self.assertEqual(list(changes["Pkunk"]), ["harm_taken_weight"])
        self.assertEqual(changes["Spathi"], {})

    def test_a_recurring_pair_of_settings_is_a_cycle_settled_on_pace(self):
        # Up, then down again: the pairing is back where it started.
        profile = fake_profile([12.0, 8.0])
        state, fake = self.settle({"Pkunk": ["up", "down"], "Spathi": []}, profile)
        self.assertEqual(state.status, pair_settle.CYCLE)
        self.assertEqual(len(fake.calls), 3)
        # Both sides of both settings flown, on one block after the screens.
        self.assertEqual(sorted(profile.calls), [("Pkunk", "profile0", 53), ("Pkunk", "profile1", 53),
                                                 ("Spathi", "profile0", 53), ("Spathi", "profile1", 53)])
        # Profile 1 (the Pkunk's "up" setting) had the quicker pace.
        self.assertEqual(state.entries["Pkunk"].harm_taken_weight,
                         pair_settle.table_entry("Pkunk", "Spathi").harm_taken_weight + 1)
        self.assertEqual(state.profiles[-1], {"chosen": 1})

    def test_the_cap_stops_a_side_that_keeps_promoting(self):
        profile = fake_profile([20.0, 19.0, 18.0, 30.0, 25.0])
        state, fake = self.settle({"Pkunk": ["up"] * 10, "Spathi": []}, profile)
        self.assertEqual(state.status, pair_settle.CAP)
        self.assertEqual([c["ship"] for c in fake.calls], ["Pkunk", "Spathi"] * pair_settle.MAX_ROUNDS)
        # Five settings visited, all over the pace limit; the third (two
        # promotions) is quickest.
        self.assertEqual(state.profiles[-1], {"chosen": 2})
        self.assertLessEqual(max(block for _, _, block in profile.calls), 50 + pair_settle.BLOCKS_PER_PAIR - 1)

    def test_the_most_harm_within_the_pace_limit_wins(self):
        # Profile 3 deals the most but misses the limit; of the rest,
        # profile 1 deals the most, though profile 0 is quicker.
        profile = fake_profile([4.0, 9.0, 5.0, 20.0, 6.0], harms=[1.0, 3.0, 2.0, 9.0, 1.5])
        state, _ = self.settle({"Pkunk": ["up"] * 10, "Spathi": []}, profile)
        self.assertEqual(state.status, pair_settle.CAP)
        self.assertEqual(state.profiles[-1], {"chosen": 1})

    @mock.patch.dict(deployment.PACE_LIMITS, {"Mycon": 30 * const.FPS})
    def test_each_side_is_held_to_its_own_pace_limit(self):
        # A Mycon given 30 s: profile 1's 20 s is within its limit.
        paces, harms = [4.0, 20.0, 5.0, 6.0, 7.0], [1.0, 3.0, 2.0, 1.0, 1.0]
        profile = fake_profile(paces, harms, slow="Mycon")
        state, _ = self.settle({"Mycon": ["up"] * 10, "Spathi": []}, profile, ship="Mycon")
        self.assertEqual(state.profiles[-1], {"chosen": 1})
        # The Spathi's own limit stays 15 s.
        profile = fake_profile(paces, harms, slow="Spathi")
        state, _ = self.settle({"Spathi": ["up"] * 10, "Mycon": []}, profile, ship="Spathi", opponent="Mycon")
        self.assertEqual(state.profiles[-1], {"chosen": 2})

    def test_a_mirror_flies_each_setting_on_both_sides_until_it_keeps(self):
        state, fake = self.settle({"Arilou": ["up"]}, ship="Arilou", opponent="Arilou")
        self.assertEqual(state.status, pair_settle.SETTLED)
        self.assertEqual(len(fake.calls), 2)
        self.assertTrue(all(c["mirror"] for c in fake.calls))
        self.assertIs(fake.calls[1]["current"], state.entries["Arilou"])
        self.assertEqual(list(pair_settle.report_for(state)["changes"]), ["Arilou"])

    def test_a_pairing_and_its_reverse_are_one_pairing(self):
        with self.assertRaises(SystemExit):
            pair_settle.main(["--out", str(self.out), "--first-block", "0", "Pkunk:Spathi", "Spathi:Pkunk"])


if __name__ == "__main__":
    unittest.main()
