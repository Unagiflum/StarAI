"""Specials and mode switches named in the shared behaviour table: each runs
in real fights, late specials run after the band, and whole-rule specials
fly exactly as the ship's own strategy."""

import dataclasses
import unittest
from unittest import mock

from src.training.baseline import strategies
from src.training.baseline.arena import ArenaMatch, run_match
from src.training.baseline.behaviours import PAIR_SETTLED, SHIP_BEHAVIOURS, Band, ShipBehaviour, ship_behaviour

# Every special and mode switch, with the ship that uses it, an opponent
# that exercises it, and whether it runs late.
SPECIALS = {
    "Androsynth": ("Chmmr", ("androsynth_chmmr", "androsynth_saved_ram"), (), "androsynth_blazer"),
    "Arilou": ("Chmmr", ("arilou_chmmr",), (), None),
    "Chenjesu": ("Mycon", ("chenjesu_dogi", "chenjesu_crystal"), (), None),
    "Chmmr": ("Mycon", ("chmmr_tractor",), (), None),
    "Druuge": ("Chenjesu", ("druuge_recoil_escape", "druuge_dogi_targets", "druuge_crew_battery"), (), None),
    "Earthling": ("Mycon", ("earthling_point_defense", "earthling_nuke", "earthling_whip"), (), None),
    "Ilwrath": ("Mycon", ("ilwrath_flame_cloak", "ilwrath_hang_back", "ilwrath_follow"), (), None),
    "KohrAh": ("Spathi", ("kohr_ah_gas", "kohr_ah_saw"), (), None),
    "KzerZa": ("Mycon", ("kzer_za_fighters", "kzer_za_fighters_always"), (), None),
    "Mmrnmrhm": ("Mycon", ("mmrnmrhm_attack",), ("face_opponent",), "mmrnmrhm_forms"),
    "Melnorme": ("Mycon", ("melnorme_charge",), ("melnorme_aim",), None),
    "Mycon": (
        "Spathi",
        (
            "mycon_regenerate",
            "mycon_save_regenerate",
            "mycon_save_regenerate_8",
            "mycon_save_regenerate_out_of_reach",
            "mycon_retreat_regenerate",
            "mycon_retreat_regenerate_firing",
            "mycon_retreat_regenerate_below_8",
            "mycon_retreat_regenerate_firing_below_8",
            "mycon_retreat_regenerate_firing_below_12",
            "mycon_save_regenerate_out_of_reach_below_8",
            "mycon_save_regenerate_out_of_reach_below_12",
        ),
        ("gravity_whip_when_slow", "mycon_plasmoid"),
        None,
    ),
    "Orz": ("Chmmr", ("orz_chmmr_dash", "orz_marines", "orz_marines_uncounted"), ("orz_turret",), None),
    "Pkunk": ("Mycon", ("pkunk_insult", "pkunk_pass"), ("pkunk_gun",), None),
    "Shofixti": ("Mycon", ("shofixti_glory",), (), None),
    "Slylandro": ("Chmmr", ("slylandro_harvest", "slylandro_low_harvest"), (), None),
    "Spathi": ("Utwig", ("spathi_return_to_gun_range",), (), None),
    "Supox": ("Chmmr", ("supox_slides",), (), None),
    "Syreen": ("Chmmr", ("syreen_song", "syreen_pods", "syreen_close_in", "syreen_chmmr"), ("syreen_gun",), None),
    "Utwig": ("Chmmr", ("utwig_chmmr",), (), None),
    "Yehat": ("Shofixti", ("shield_glory", "yehat_chmmr"), (), None),
    "ZoqFotPik": ("Mycon", ("zoq_fot_pik_tongue", "zoq_fot_pik_lunge"), ("zoq_fot_pik_gun",), None),
    "Thraddash": ("Chmmr", ("thraddash_dodge_burn", "thraddash_trail", "thraddash_chmmr"), (), None),
    "Umgah": ("Spathi", ("umgah_rules", "umgah_close_in_800", "umgah_close_in_1000"), (), None),
    "Vux": ("Chmmr", ("vux_rules",), (), None),
}
# Further specials, each flown by a ship (with its own mode switch)
# against an opponent that exercises it: ship, opponent and specials.
GENERIC_SPECIALS = (
    ("Chmmr", "Spathi", ("chmmr_lead", "chmmr_tractor")),
    ("Yehat", "Mycon", ("yehat_range_intercept",)),
    ("Vux", "Thraddash", ("vux_intercept", "vux_rules")),
    ("KohrAh", "Thraddash", ("kohr_ah_pursuit", "kohr_ah_gas", "kohr_ah_saw")),
    ("Mycon", "Yehat", ("mycon_crossing", "mycon_follow_up", "mycon_save_regenerate_out_of_reach_below_12")),
    ("Spathi", "Syreen", ("collect_crew_pods", "collect_near_crew_pods")),
    ("Androsynth", "KzerZa", ("androsynth_escort_blaze",)),
    ("Androsynth", "KzerZa", ("androsynth_escort_sweep",)),
    ("Androsynth", "Mmrnmrhm", ("androsynth_return", "androsynth_saved_ram")),
    ("Druuge", "Orz", ("druuge_recoil_escape_any", "druuge_recoil_escape_close")),
    ("Umgah", "Spathi", ("umgah_hop_from_shots", "umgah_hop_off_hull", "umgah_rules")),
)
LATE_SPECIALS = (
    ("Melnorme", "Arilou", ("melnorme_precise_release",)),
    ("Spathi", "Chmmr", ("spathi_escort_fire",)),
)


class SpecialRuleTests(unittest.TestCase):
    def test_every_special_and_mode_switch_is_covered(self):
        specials = {name for _, early, late, _ in SPECIALS.values() for name in early + late}
        specials |= {name for *_, early in GENERIC_SPECIALS for name in early}
        specials |= {name for *_, late in LATE_SPECIALS for name in late}
        switches = {switch for *_, switch in SPECIALS.values() if switch}
        self.assertEqual(specials, set(strategies.SPECIAL_RULES))
        self.assertEqual(switches, set(strategies.FORM_SWITCHES))

    def test_every_special_flies_in_a_real_fight(self):
        flights = [(ship, *rules) for ship, rules in SPECIALS.items()]
        flights += [
            (ship, opponent, early, (), SPECIALS[ship][3]) for ship, opponent, early in GENERIC_SPECIALS
        ]
        flights += [
            (ship, opponent, (), late, SPECIALS[ship][3]) for ship, opponent, late in LATE_SPECIALS
        ]
        for ship, opponent, early, late, switch in flights:
            with self.subTest(ship=ship, specials=early):
                entry = dataclasses.replace(
                    ship_behaviour(ship),
                    specials=early,
                    late_specials=late,
                    form_switch=switch,
                    band=Band(500.0, 1000.0),
                    opponents={},
                )
                result = run_match(ArenaMatch(ship, opponent, 0, "specials", entry=entry), frames=90)
                self.assertEqual(result.frames, 90)

    def test_whole_rule_specials_fly_as_the_ship_strategy(self):
        # The Umgah and Vux run from their table entries, each a whole-rule
        # special, fight for fight as their earlier rules; the Thraddash,
        # split into the schema, still does where it keeps the earlier band
        # (against the Orz it holds none since the recheck after the user
        # notes, so the Mmrnmrhm stands in).
        for ship in ("Thraddash", "Umgah", "Vux"):
            self.assertIs(strategies.STRATEGIES[ship], strategies.shared)
            for opponent in ("Chmmr", "Mmrnmrhm" if ship == "Thraddash" else "Orz"):
                with self.subTest(ship=ship, opponent=opponent):
                    earlier = run_match(ArenaMatch(ship, opponent, 1, "earlier"), frames=240)
                    moved = run_match(ArenaMatch(ship, opponent, 1), frames=240)
                    self.assertEqual(dataclasses.replace(earlier, variant="default"), moved)


class MovedShipTests(unittest.TestCase):
    def test_the_druuge_entry_flies_as_its_earlier_rules(self):
        # Pair settling dropped its Chenjesu rule, so the Arilou stands in.
        for opponent in ("Arilou", "KzerZa", "Mycon"):
            with self.subTest(opponent=opponent):
                earlier = run_match(ArenaMatch("Druuge", opponent, 2, "earlier"), frames=240)
                moved = run_match(ArenaMatch("Druuge", opponent, 2), frames=240)
                self.assertEqual(dataclasses.replace(earlier, variant="default"), moved)

    def test_the_slylandro_syreen_and_earthling_fly_their_entries_against_the_chmmr(self):
        # The recheck after the tolerance check dropped their Chmmr rules;
        # pair settling gave the Slylandro and Syreen a band against it.
        for ship in ("Earthling", "Slylandro", "Syreen"):
            with self.subTest(ship=ship):
                self.assertIs(strategies.STRATEGIES[ship], strategies.shared)
                if ship == "Earthling":
                    self.assertNotIn("Chmmr", SHIP_BEHAVIOURS[ship].opponents)
                    self.assertEqual(ship_behaviour(ship, "Chmmr").band, ship_behaviour(ship).band)
                else:
                    self.assertEqual(SHIP_BEHAVIOURS[ship].opponents["Chmmr"], PAIR_SETTLED[ship]["Chmmr"])
                earlier = run_match(ArenaMatch(ship, "Chmmr", 1, "earlier"), frames=240)
                moved = run_match(ArenaMatch(ship, "Chmmr", 1), frames=240)
                self.assertNotEqual(dataclasses.replace(earlier, variant="default"), moved)

    def test_crew_pods_are_collected_where_the_pod_screen_promoted_it(self):
        # Play-test notes (2026-11-28): every other pairing kept its rules.
        promoted = {
            ("Syreen", "Utwig"): "collect_crew_pods",
            ("Syreen", "Syreen"): "collect_near_crew_pods",
            ("Ilwrath", "Syreen"): "collect_crew_pods",
            ("Melnorme", "Syreen"): "collect_crew_pods",
            ("Mycon", "Syreen"): "collect_near_crew_pods",
        }
        pods = {"collect_crew_pods", "collect_near_crew_pods"}
        for ship in SHIP_BEHAVIOURS:
            for opponent in SHIP_BEHAVIOURS:
                with self.subTest(ship=ship, opponent=opponent):
                    specials = ship_behaviour(ship, opponent).specials
                    expected = promoted.get((ship, opponent))
                    self.assertEqual(pods.intersection(specials), {expected} if expected else set())
                    if expected:
                        self.assertEqual(specials[0], expected)

    def test_escapes_are_flown_where_the_escape_screen_promoted_them(self):
        # Play-test notes (2026-11-28): every other pairing kept its rules.
        promoted = {
            ("Androsynth", "Chmmr"): "androsynth_escort_blaze",
            ("Androsynth", "Melnorme"): "androsynth_escort_blaze",
            # Accepted by the user over the pace limit.
            ("Androsynth", "KzerZa"): "androsynth_escort_blaze",
            ("Androsynth", "Orz"): "androsynth_escort_blaze",
            ("Androsynth", "Vux"): "androsynth_escort_blaze",
            ("Druuge", "Chmmr"): "druuge_recoil_escape_any",
            **{("Druuge", o): "druuge_recoil_escape_close"
               for o in ("Orz", "Pkunk", "Slylandro", "Spathi", "ZoqFotPik")},
        }
        escapes = {"androsynth_escort_blaze", "androsynth_escort_sweep",
                   "druuge_recoil_escape_any", "druuge_recoil_escape_close"}
        for ship in SHIP_BEHAVIOURS:
            for opponent in SHIP_BEHAVIOURS:
                with self.subTest(ship=ship, opponent=opponent):
                    specials = ship_behaviour(ship, opponent).specials
                    expected = promoted.get((ship, opponent))
                    self.assertEqual(escapes.intersection(specials), {expected} if expected else set())
                    if expected:
                        self.assertEqual(specials[0], expected)
                        self.assertNotIn("druuge_recoil_escape", specials)

    def test_umgah_hops_are_flown_where_the_hop_screen_promoted_them(self):
        # Play-test notes (2026-11-28): every other opponent kept its rules.
        promoted = {
            "Androsynth": ("umgah_hop_off_hull",),
            "Supox": ("umgah_hop_off_hull",),
            "Utwig": ("umgah_hop_off_hull",),
            "Ilwrath": ("umgah_hop_from_shots", "umgah_hop_off_hull"),
            "Slylandro": ("umgah_hop_from_shots", "umgah_hop_off_hull"),
        }
        for opponent in SHIP_BEHAVIOURS:
            with self.subTest(opponent=opponent):
                specials = ship_behaviour("Umgah", opponent).specials
                hops = promoted.get(opponent, ())
                self.assertEqual(specials[: len(hops)], hops)
                self.assertEqual(len(specials) - len(hops), 1)
                self.assertTrue(specials[-1].startswith("umgah_rules") or specials[-1].startswith("umgah_close_in"))

    def test_the_syreen_recharges_below_the_songs_cost(self):
        behaviour = ship_behaviour("Syreen", "Mycon")
        self.assertEqual(behaviour.recharge_battery, 5.0)
        self.assertEqual((behaviour.band.near, behaviour.band.far), (200.0, 600.0))
        self.assertEqual(ship_behaviour("Syreen", "Chmmr").specials, ("syreen_song",))

    def test_the_utwig_entry_flies_its_earlier_rule_against_the_chmmr(self):
        # Its Chmmr rule is a whole-rule special.
        self.assertIs(strategies.STRATEGIES["Utwig"], strategies.shared)
        earlier = run_match(ArenaMatch("Utwig", "Chmmr", 1, "earlier"), frames=240)
        moved = run_match(ArenaMatch("Utwig", "Chmmr", 1), frames=240)
        self.assertEqual(dataclasses.replace(earlier, variant="default"), moved)

    def test_the_utwig_holds_inside_its_bolts_reach(self):
        band = ship_behaviour("Utwig", "Mycon").band
        self.assertEqual((band.near, band.far, band.back_off), (500.0, 900.0, True))
        self.assertEqual(ship_behaviour("Utwig", "Vux").band, ship_behaviour("Utwig", "Earthling").band)
        self.assertEqual(ship_behaviour("Utwig", "Shofixti").specials, ("shield_glory",))

    def test_the_yehat_flies_its_table_defaults_against_the_chmmr(self):
        # Pass 3 dropped the earlier Chmmr rule.
        self.assertIs(strategies.STRATEGIES["Yehat"], strategies.shared)
        chmmr = ship_behaviour("Yehat", "Chmmr")
        self.assertEqual(chmmr.specials, ())
        # Pair settling gave it a band against the Chmmr.
        self.assertEqual(chmmr.band, PAIR_SETTLED["Yehat"]["Chmmr"]["band"])
        earlier = run_match(ArenaMatch("Yehat", "Chmmr", 1, "earlier"), frames=240)
        moved = run_match(ArenaMatch("Yehat", "Chmmr", 1), frames=240)
        self.assertNotEqual(dataclasses.replace(earlier, variant="default"), moved)

    def test_the_yehat_closes_to_its_guns_and_shields_against_the_shofixti(self):
        band = ship_behaviour("Yehat", "Androsynth").band
        self.assertEqual((band.near, band.far, band.back_off), (100.0, 700.0, True))
        self.assertIsNone(ship_behaviour("Yehat", "Melnorme").band)
        shofixti = ship_behaviour("Yehat", "Shofixti")
        # Pair settling: it holds 130-910 and intercepts the Shofixti.
        self.assertEqual(shofixti.band, dataclasses.replace(band, near=130.0, far=910.0, intercept=True))
        self.assertEqual(shofixti.specials, ("shield_glory",))

    def test_the_zoq_fot_pik_closes_to_its_gun_except_against_the_orz(self):
        self.assertIs(strategies.STRATEGIES["ZoqFotPik"], strategies.shared)
        behaviour = ship_behaviour("ZoqFotPik", "Mycon")
        self.assertEqual((behaviour.band.near, behaviour.band.far), (100.0, 864.0))
        self.assertEqual(behaviour.recharge_battery, 3.0)
        # It holds back to 605-864 against the Orz (pair settling kept it).
        self.assertEqual(ship_behaviour("ZoqFotPik", "Orz").band.near, 604.8)
        # It doesn't lunge into the Arilou's laser.
        self.assertEqual(ship_behaviour("ZoqFotPik", "Arilou").specials, ("zoq_fot_pik_tongue",))
        self.assertIn("zoq_fot_pik_lunge", ship_behaviour("ZoqFotPik", "Mycon").specials)
        # It chases the Spathi, with no recharging.
        spathi = ship_behaviour("ZoqFotPik", "Spathi")
        self.assertEqual((spathi.band.far, spathi.band.inside), (600.0, "chase"))
        self.assertIsNone(spathi.recharge_battery)

    def test_the_thraddash_holds_a_predictive_band_except_where_the_earlier_one_paid(self):
        # The re-settle under the pace-gain rule dropped its band against the
        # Druuge, so the Yehat shows the predictive band.
        band = ship_behaviour("Thraddash", "Yehat").band
        self.assertEqual((band.near, band.far, band.back_off), (700.0, 1200.0, False))
        self.assertIsNone(ship_behaviour("Thraddash", "Druuge").band)
        # Pair settling moved its bands against the Spathi, Vux and Zoq-Fot-Pik.
        for opponent in ("Mmrnmrhm", "Thraddash"):
            with self.subTest(opponent=opponent):
                earlier = ship_behaviour("Thraddash", opponent)
                band = earlier.band
                self.assertEqual((band.near, band.far, band.back_off), (900.0, 1400.0, True))
                self.assertEqual(earlier.weapons[0].range_fraction, 1400.0 / 1620.0)
        # Against the Orz no band, with the same weapons (the recheck after
        # the user notes).
        orz = ship_behaviour("Thraddash", "Orz")
        self.assertIsNone(orz.band)
        self.assertEqual(orz.weapons[0].range_fraction, 1400.0 / 1620.0)

    def test_the_slylandro_closes_inside_the_lightnings_reach(self):
        band = ship_behaviour("Slylandro", "Spathi").band
        self.assertEqual((band.near, band.far, band.back_off), (150.0, 300.0, True))


class PerOpponentOverrideTests(unittest.TestCase):
    def test_every_override_names_a_ship_and_a_table_field(self):
        from src.training.baseline.arena import SHIP_TYPE_CATALOG_ORDER
        from src.training.baseline.behaviours import SHIP_BEHAVIOURS

        fields = {field.name for field in dataclasses.fields(ShipBehaviour)} - {"opponents"}
        for ship, entry in SHIP_BEHAVIOURS.items():
            for opponent, overrides in entry.opponents.items():
                with self.subTest(ship=ship, opponent=opponent):
                    self.assertIn(opponent, SHIP_TYPE_CATALOG_ORDER)
                    self.assertTrue(overrides)
                    self.assertLessEqual(set(overrides), fields)

    def test_pair_settled_fields_merge_over_the_opponents_overrides(self):
        fields = {field.name for field in dataclasses.fields(ShipBehaviour)} - {"opponents"}
        for ship, against in PAIR_SETTLED.items():
            for opponent, changes in against.items():
                with self.subTest(ship=ship, opponent=opponent):
                    self.assertTrue(changes)
                    self.assertLessEqual(set(changes), fields)
                    entry = ship_behaviour(ship, opponent)
                    for name, value in changes.items():
                        self.assertEqual(getattr(entry, name), value)
        # The Arilou dodges unseen shots against the Utwig and keeps its
        # earlier band there; the Orz keeps its marine rule against the Arilou.
        utwig = ship_behaviour("Arilou", "Utwig")
        self.assertTrue(utwig.dodge_unseen)
        self.assertEqual((utwig.band.near, utwig.band.far), (140.0, 280.0))
        self.assertEqual(ship_behaviour("Orz", "Arilou").specials, ("orz_marines",))
        # Ships and opponents without an entry are untouched.
        self.assertIs(ship_behaviour("Spathi", "Thraddash"), ship_behaviour("Spathi"))

    def test_the_kzer_za_holds_its_face_band_against_six_opponents(self):
        from src.training.baseline.arena import SHIP_TYPE_CATALOG_ORDER

        # The recheck after the tolerance check dropped the Yehat. Pair
        # settling chases the Ilwrath within 700 and holds the mirror within
        # 1,152.
        banded = {"Arilou", "Chenjesu", "Earthling", "KohrAh", "Umgah", "Vux"}
        ilwrath = ship_behaviour("KzerZa", "Ilwrath").band
        self.assertEqual((ilwrath.near, ilwrath.far, ilwrath.inside), (0.0, 700.0, "chase"))
        self.assertEqual(ship_behaviour("KzerZa", "KzerZa").band.far, 1152.0)
        for opponent in set(SHIP_TYPE_CATALOG_ORDER) - {"Ilwrath", "KzerZa"}:
            with self.subTest(opponent=opponent):
                band = ship_behaviour("KzerZa", opponent).band
                if opponent in banded:
                    self.assertEqual((band.near, band.far, band.inside), (0.0, 1000.0, "face"))
                else:
                    self.assertIsNone(band)

    def test_the_umgah_caps_its_runs_against_ten_opponents(self):
        # Pair settling dropped the cap against the Earthling.
        caps = {
            **dict.fromkeys(("Pkunk", "Slylandro", "Umgah", "Vux"), ("umgah_close_in_800",)),
            **dict.fromkeys(
                ("Melnorme", "Mycon", "Spathi", "Syreen", "Thraddash", "Utwig"),
                ("umgah_close_in_1000",),
            ),
        }
        # The run rule comes last, after any hop escape (the hop screen).
        for opponent in ("Chmmr", "Earthling", "Supox", *caps):
            with self.subTest(opponent=opponent):
                specials = ship_behaviour("Umgah", opponent).specials
                self.assertEqual(specials[-1:], caps.get(opponent, ("umgah_rules",)))

    def test_the_kzer_za_launches_fighters_at_the_thraddash_but_not_the_earthling(self):
        from tests.test_baseline_strategy import _rule_context, _seen

        def launches(opponent):
            context = _rule_context("KzerZa", enemy=_seen(0.0, 1500.0), enemy_name=opponent, battery=42.0)
            context.view.me.kzer_za_fighters = 0
            context.view.me.crew = 42
            strategies.shared(context)
            return bool(context.plan.a2)

        self.assertEqual(ship_behaviour("KzerZa", "Thraddash").specials, ("kzer_za_fighters_always",))
        self.assertTrue(launches("Thraddash"))
        self.assertFalse(launches("Earthling"))
        self.assertTrue(launches("Mycon"))

    def test_the_pkunk_band_moves_per_opponent_and_keeps_its_wide_aim(self):
        edges = lambda opponent: (lambda b: (b.near, b.far))(ship_behaviour("Pkunk", opponent).band)
        self.assertEqual(edges("Mycon"), (150.0, 350.0))
        self.assertEqual(edges("Spathi"), (195.0, 455.0))
        # Pair settling took it back to the base band against the Syreen.
        self.assertEqual(edges("Syreen"), (150.0, 350.0))
        self.assertEqual(ship_behaviour("Pkunk", "Syreen").weapons[0].tolerance, 45.0)
        # The Arilou flies its base band against the retuned Pkunk.
        self.assertIs(ship_behaviour("Arilou", "Pkunk").band, ship_behaviour("Arilou").band)

    def test_the_tolerance_check_widens_the_aim_of_five_ships(self):
        tolerances = {"Chmmr": 45.0, "KzerZa": 15.0, "Utwig": 15.0, "Yehat": 30.0, "ZoqFotPik": 30.0}
        for ship, tolerance in tolerances.items():
            with self.subTest(ship=ship):
                self.assertEqual(ship_behaviour(ship, "Mycon").weapons[0].tolerance, tolerance)
        # The Chmmr's laser keeps half a turn step against the Yehat, and
        # fires within 30 degrees against the Mmrnmrhm.
        self.assertIsNone(ship_behaviour("Chmmr", "Yehat").weapons[0].tolerance)
        self.assertEqual(ship_behaviour("Chmmr", "Yehat").band.far, 1318.2)  # pair settling
        self.assertEqual(ship_behaviour("Chmmr", "Mmrnmrhm").weapons[0].tolerance, 30.0)
        # The Zoq-Fot-Pik's gun is a table weapon keeping the tongue's battery.
        zoq = ship_behaviour("ZoqFotPik", "Mycon")
        self.assertEqual(zoq.late_specials, ())
        self.assertEqual(zoq.weapons[0].reserve, 7.0)
        # Ships the check left alone keep half a turn step.
        for ship in ("Druuge", "Shofixti", "Spathi", "Thraddash"):
            with self.subTest(ship=ship):
                self.assertIsNone(ship_behaviour(ship, "Mycon").weapons[0].tolerance)

    def test_the_orz_stands_off_a_chmmr_while_it_has_satellites(self):
        # The user's choice over the harm ranking (Phase 6, after the
        # tolerance check): far less harm taken for a little less dealt.
        chmmr = ship_behaviour("Orz", "Chmmr")
        self.assertEqual((chmmr.satellite_band.near, chmmr.satellite_band.far), (1250.0, 1450.0))
        self.assertEqual((chmmr.band.near, chmmr.band.far, chmmr.band.back_off), (1085.0, 1260.0, False))
        self.assertEqual(chmmr.specials, ("orz_marines_uncounted",))
        self.assertIsNone(ship_behaviour("Orz", "Mycon").satellite_band)

    def test_a_band_override_keeps_the_opponents_other_overrides(self):
        arilou = ship_behaviour("Arilou", "Chmmr")
        self.assertEqual(arilou.specials, ("arilou_chmmr",))
        self.assertEqual((arilou.band.near, arilou.band.far), (140.0, 280.0))
        utwig = ship_behaviour("Utwig", "Shofixti")
        self.assertEqual(utwig.specials, ("shield_glory",))
        self.assertIsNone(utwig.band)

    def test_ships_without_a_band_hold_one_at_their_reach_against_some(self):
        self.assertIsNone(ship_behaviour("Mycon", "Androsynth").band)
        mycon = ship_behaviour("Mycon", "Shofixti").band
        self.assertEqual((mycon.near, mycon.far, mycon.back_off), (2882.88, 4118.4, False))
        druuge = ship_behaviour("Druuge", "Earthling").band
        self.assertEqual((druuge.near, druuge.far, druuge.back_off), (1512.0, 2160.0, True))
        self.assertEqual(ship_behaviour("Supox", "Spathi").band.reach_cap, 0.95)
        self.assertEqual(ship_behaviour("Supox", "Pkunk").band.far, 1080.0)

    def test_a_band_override_changes_the_fight(self):
        # Against the Slylandro the Utwig drops its band (pass 2): it deals
        # more in the opening seconds than with the band.
        without = run_match(ArenaMatch("Utwig", "Slylandro", 1), frames=240)
        base = dataclasses.replace(ship_behaviour("Utwig"), opponents={})
        banded = run_match(ArenaMatch("Utwig", "Slylandro", 1, entry=base), frames=240)
        self.assertGreater(without.damage_dealt, banded.damage_dealt)


class MovementTakenTests(unittest.TestCase):
    def test_a_special_that_takes_the_movement_skips_the_band(self):
        from tests.test_baseline_strategy import _rule_context, _seen

        def run(taken):
            context = _rule_context("Thraddash", enemy=_seen(0.0, 400.0))
            context.behaviour = dataclasses.replace(
                context.behaviour,
                specials=(),
                band=Band(900.0, 1400.0, back_off=True),
                weapons=(),
                opponents={},
            )
            context.movement_taken = taken
            strategies.shared(context)
            return context

        self.assertIn("band_near", run(False).memory.touched_sides)
        skipped = run(True)
        self.assertNotIn("band_near", skipped.memory.touched_sides)
        self.assertIsNone(skipped.plan.turn)


class FireShareTests(unittest.TestCase):
    def test_the_gate_is_always_open_at_a_full_share(self):
        from src.training.baseline.engine import fire_gate_open

        self.assertTrue(all(fire_gate_open(d, b, 1.0) for d in range(0, 2000, 37) for b in (-90.0, 0.0, 33.3)))

    def test_the_gate_opens_on_about_its_share_and_repeats(self):
        from src.training.baseline.engine import fire_gate_open

        points = [(300.0 + d * 0.7, (d * 7.31) % 360.0 - 180.0) for d in range(4000)]
        for share in (0.33, 0.5, 0.75):
            with self.subTest(share=share):
                opened = [fire_gate_open(d, b, share) for d, b in points]
                self.assertAlmostEqual(sum(opened) / len(opened), share, delta=0.03)
                self.assertEqual(opened, [fire_gate_open(d, b, share) for d, b in points])

    def test_a_fire_share_must_be_a_share(self):
        from src.training.baseline.behaviours import WeaponUse

        for share in (0.0, -0.5, 1.5):
            with self.subTest(share=share):
                with self.assertRaises(ValueError):
                    WeaponUse(fire_share=share)

    def test_a_closed_gate_holds_a_shot_that_would_fire(self):
        from src.training.baseline.behaviours import FIRE_LAUNCH, WeaponUse
        from tests.test_baseline_strategy import _rule_context, _seen

        fired = {}
        for share in (1.0, 1e-9):
            context = _rule_context("Slylandro", enemy=_seen(0.0, 500.0), battery=20.0)
            fired[share] = context.fire_weapon(1, WeaponUse(FIRE_LAUNCH, fire_share=share))
        self.assertEqual(fired, {1.0: True, 1e-9: False})


class LateSpecialTests(unittest.TestCase):
    def test_late_specials_run_after_the_band_and_before_the_weapons(self):
        seen = {}

        def record(ctx):
            seen["steering"] = ctx.plan.steering_claimed
            seen["a1"] = ctx.plan.a1

        from tests.test_baseline_strategy import _rule_context, _seen

        entry = ShipBehaviour(
            band=Band(500.0, 1000.0),
            late_specials=("record",),
            weapons=(None, None),
        )
        with mock.patch.dict(strategies.SPECIAL_RULES, {"record": record}):
            context = _rule_context("Spathi", enemy=_seen(10.0, 3000.0), enemy_name="Mycon")
            context.behaviour = entry
            strategies.shared(context)

        # The band closed in from beyond its far edge before the late rule.
        self.assertTrue(seen["steering"])
        self.assertIsNone(seen["a1"])


if __name__ == "__main__":
    unittest.main()
