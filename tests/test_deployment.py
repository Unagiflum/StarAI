"""Source-level tests of the fleet-deployment measurement (no builds)."""

import csv
import math
import random
import tempfile
import unittest
from dataclasses import asdict, fields
from pathlib import Path
from types import SimpleNamespace

import src.const as const
from src.training.baseline import arena, deployment, deployment_survey as survey


def obj(name, type_="projectile", damage=1, tracking=False, position=(100.0, 100.0),
        velocity=(0.0, 0.0), size=(4, 4), expiration=10, parent=None, **extra):
    return SimpleNamespace(name=name, type=type_, current_damage=damage, tracking=tracking,
                           position=position, velocity=velocity, size=size,
                           expiration_timer=expiration, parent=parent, currently_alive=True,
                           **extra)


def ship(name="Spathi", position=(500.0, 100.0), velocity=(0.0, 0.0), **extra):
    return SimpleNamespace(name=name, position=position, velocity=velocity, size=(20, 20),
                           currently_alive=True, current_hp=10, limpets_attached=0, **extra)


def row(cell="SS", seed=0, harm=0.0, gap=0, pressure=0, frames=1200, variant="current",
        ship_name="Spathi", opponent="Utwig", full=True):
    return deployment.DeploymentResult(
        ship=ship_name, opponent=opponent, variant=variant, seed=seed, cell=cell,
        legacy_harm=harm if full else math.nan, legacy_score=harm if full else math.nan,
        deployment_harm=harm, deployment_kills=0, frames=frames, active_frames=frames,
        pressure_frames=pressure, longest_gap=gap, survived_cap=frames >= 1200, full_fight=full,
    )


class AttackKindTests(unittest.TestCase):
    def test_every_weapon_kind_is_classified(self):
        kinds = {
            "SpathiA1": obj("SpathiA1"),
            "SpathiA2": obj("SpathiA2", tracking=True),
            "VuxA2": obj("VuxA2", "special_object", damage=0, tracking=True),
            "OrzA3": obj("OrzA3", "special_object", damage=0),
            "KzerZaA2": obj("KzerZaA2", "special_object", damage=0, tracking=True),
            "ThraddashA2": obj("ThraddashA2"),
            "ChmmrA1": obj("ChmmrA1", "laser", damage=2),
            "SyreenA2": obj("SyreenA2", "area", damage=8),
            "ChenjesuA2": obj("ChenjesuA2", "special_object", damage=0),
            "UtwigA2": obj("UtwigA2", "shield", damage=0),
        }
        expected = {
            "SpathiA1": deployment.AIMED, "SpathiA2": deployment.HOMING, "VuxA2": deployment.HOMING,
            "OrzA3": deployment.BOARDING, "KzerZaA2": deployment.FIGHTER,
            "ThraddashA2": deployment.AIMED, "ChmmrA1": None, "SyreenA2": None,
            "ChenjesuA2": None, "UtwigA2": None,
        }
        self.assertEqual({name: deployment.attack_kind(o) for name, o in kinds.items()}, expected)

    def test_homing_reach_needs_speed_and_remaining_life(self):
        target = ship(position=(600.0, 100.0))
        missile = obj("SpathiA2", tracking=True, velocity=(0.0, 32.0), speed=32, expiration=30)
        # 500 apart, radii 2 + 10: 488 to close; 32 x 12 = 384 is short.
        self.assertFalse(deployment.within_reach(missile, target))
        missile.position = (300.0, 100.0)
        self.assertTrue(deployment.within_reach(missile, target))
        missile.expiration_timer = 5
        self.assertFalse(deployment.within_reach(missile, target))
        # Reach is wrapped.
        missile.position = (const.ARENA_SIZE - 100.0, 100.0)
        missile.expiration_timer = 30
        target.position = (100.0, 100.0)
        self.assertTrue(deployment.within_reach(missile, target))


class ThreatTests(unittest.TestCase):
    def world(self, *objects):
        return SimpleNamespace(objects=list(objects))

    def test_aimed_shot_on_course_threatens_hull_or_live_satellite(self):
        me, enemy = ship(), ship("Chmmr", position=(2000.0, 2000.0))
        satellite = obj("ChmmrSatellite", "special_object", damage=0, position=(500.0, 500.0),
                        parent=enemy, current_hp=10)
        shot = obj("OrzA1", position=(500.0, 200.0), velocity=(0.0, 30.0), parent=me)
        self.assertTrue(deployment.threatens(self.world(shot, satellite), me, enemy))
        satellite.current_hp = 0
        self.assertFalse(deployment.threatens(self.world(shot, satellite), me, enemy))

    def test_fighters_threaten_only_when_attacking_in_laser_range(self):
        me, enemy = ship("KzerZa"), ship(position=(400.0, 100.0))
        fighter = obj("KzerZaA2", "special_object", damage=0, tracking=True, parent=me,
                      position=(250.0, 100.0), mode="attacking", RETURNING="returning",
                      laser_range=176)
        self.assertTrue(deployment.threatens(self.world(fighter), me, enemy))
        fighter.mode = "returning"
        self.assertFalse(deployment.threatens(self.world(fighter), me, enemy))
        fighter.mode = "attacking"
        fighter.position = (100.0, 100.0)
        self.assertFalse(deployment.threatens(self.world(fighter), me, enemy))

    def test_marines_threaten_aboard_or_outbound_on_course(self):
        me, enemy = ship("Orz"), ship(position=(300.0, 100.0))
        marine = obj("OrzA3", "special_object", damage=0, parent=me, position=(100.0, 100.0),
                     velocity=(30.0, 0.0), is_boarded=False, is_returning=False, boarded_ship=None,
                     expiration=math.inf)
        self.assertTrue(deployment.threatens(self.world(marine), me, enemy))
        marine.is_returning = True
        self.assertFalse(deployment.threatens(self.world(marine), me, enemy))
        marine.is_boarded, marine.boarded_ship = True, enemy
        self.assertTrue(deployment.threatens(self.world(marine), me, enemy))

    def test_blazer_rams_on_course(self):
        me = ship("Androsynth", position=(100.0, 100.0), velocity=(40.0, 0.0), is_blazer=True)
        enemy = ship(position=(400.0, 100.0))
        self.assertTrue(deployment.threatens(self.world(), me, enemy))
        me.is_blazer = False
        self.assertFalse(deployment.threatens(self.world(), me, enemy))

    def test_lasers_and_other_ships_objects_do_not_threaten(self):
        me, enemy = ship(), ship(position=(300.0, 100.0))
        laser = obj("ChmmrA1", "laser", parent=me, position=(290.0, 100.0))
        theirs = obj("SpathiA1", parent=enemy, position=(290.0, 100.0))
        self.assertFalse(deployment.threatens(self.world(laser, theirs), me, enemy))


class ObserverTests(unittest.TestCase):
    def sim(self, me, enemy):
        return SimpleNamespace(player1=me, player2=enemy, world=SimpleNamespace(objects=[]),
                               training_event_ledger=SimpleNamespace(events=[]), entry=None,
                               training_episode_deaths=(), training_episode_kills=(),
                               training_ship_absent=lambda player: False)

    def test_a_hit_a_defence_takes_to_nothing_is_pressure(self):
        me = ship()
        enemy = ship("Utwig", position=(5000.0, 5000.0))
        enemy.take_damage = lambda damage, **kwargs: 0
        sim = self.sim(me, enemy)
        observer = deployment.Deployment()
        observer.on_step(sim)
        enemy.take_damage(2, source=obj("SpathiA1", parent=enemy))
        observer.on_step(sim)
        self.assertEqual(observer.pace.pressure, 0)
        enemy.take_damage(2, source=obj("SpathiA1", parent=me))
        observer.on_step(sim)
        self.assertEqual(observer.pace.pressure, 1)
        enemy.take_damage(2, source=me)  # A ram counts too.
        observer.on_step(sim)
        self.assertEqual(observer.pace.pressure, 2)

    def test_quiet_clock_pauses_while_a_side_is_out_of_play(self):
        me, enemy = ship(), ship(position=(5000.0, 5000.0))
        sim = self.sim(me, enemy)
        absent = {2}
        sim.training_ship_absent = lambda player: player in absent
        observer = deployment.Deployment()
        for _ in range(4):
            observer.on_step(sim)
        self.assertEqual(observer.pace.active, 0)
        absent.clear()
        for _ in range(4):
            observer.on_step(sim)
        self.assertEqual((observer.pace.active, observer.pace.longest), (3, 3))


class RebirthArenaTests(unittest.TestCase):
    # Fights run under the process's current game settings: applying the
    # arena's 64 directions here would leak into later tests.

    def test_keyed_rebirth_roll_repeats_and_leaves_the_battle_stream(self):
        match = arena.ArenaMatch("Pkunk", "Chmmr", 3, ship_condition="weak")
        outcomes = []
        for _ in range(2):
            simulation, _ = arena.new_arena_battle(match, rebirth=True)
            pkunk = simulation.player1
            state = simulation.rng.getstate()
            rolls = []
            for _ in range(6):
                rolls.append(simulation._attempt_rebirth(pkunk))
            self.assertEqual(simulation.rng.getstate(), state)
            self.assertIs(pkunk.rng, simulation.rng)
            outcomes.append(rolls)
        self.assertEqual(outcomes[0], outcomes[1])
        self.assertTrue(simulation.training_rebirth_enabled)
        self.assertFalse(arena.new_arena_battle(match)[0].training_rebirth_enabled)

    def test_rebirth_is_one_deployment_and_early_stop_changes_nothing(self):
        match = arena.ArenaMatch("Pkunk", "Chmmr", 0, ship_condition="weak")
        full = deployment.measure(match)
        early = deployment.measure(match, full=False)
        self.assertGreaterEqual(full.rebirths, 1)
        self.assertFalse(full.survived_cap)
        self.assertEqual(full.lingering, 0)
        same = ("deployment_harm", "deployment_kills", "frames", "active_frames",
                "pressure_frames", "longest_gap", "rebirths", "survived_cap")
        self.assertEqual([getattr(full, f) for f in same], [getattr(early, f) for f in same])
        self.assertTrue(full.full_fight)
        self.assertFalse(early.full_fight)
        self.assertTrue(math.isnan(early.legacy_harm))
        self.assertLess(early.frames, arena.DEFAULT_FRAMES)

    def test_observer_and_rebirth_keep_the_arena_result(self):
        match = arena.ArenaMatch("Pkunk", "Chmmr", 0, ship_condition="weak")
        observer = deployment.Deployment()
        watched = arena.run_match(match, frames=400, on_step=observer.on_step, rebirth=True)
        self.assertEqual(watched, arena.run_match(match, frames=400, rebirth=True))
        self.assertEqual(arena.run_match(match, frames=5, stop=lambda: True).frames, 1)


class StatisticsTests(unittest.TestCase):
    def test_p90_weighs_cells_equally(self):
        rows = [row("SS", s, gap=10) for s in range(10)] + [row("SW", s, gap=1) for s in range(40)]
        # Unweighted, 80% of the rows have a 1-frame gap and P90 would be 10;
        # weighted, half the weight is at 10.
        self.assertEqual(deployment.p90_gap(rows), 10)
        rows = [row("SS", s, gap=g) for s, g in enumerate(range(1, 11))]
        self.assertEqual(deployment.p90_gap(rows), 9)

    def test_pooled_mean_weighs_cells_equally(self):
        rows = [row("SS", s, harm=1.0) for s in range(5)] + [row("SW", s, harm=0.0) for s in range(40)]
        self.assertAlmostEqual(deployment.mean_harm(rows), 0.5)

    def test_near_zero_cells_are_decided_by_pressure(self):
        incumbent = [row("SS", s, harm=0.01, pressure=200 + s, gap=400) for s in range(10)]
        quick_death = [row("SS", s, harm=0.012, pressure=20 + s, gap=60, frames=80) for s in range(10)]
        verdict = deployment.compare(incumbent, quick_death)
        self.assertTrue(verdict.cells[0].near_zero)
        self.assertEqual(verdict.outcome, "worse")
        # The incumbent misses the pace limit, but dying fast cannot replace it.
        self.assertEqual(deployment.decide(incumbent, quick_death), "keep")
        attacker = [row("SS", s, harm=0.012, pressure=400 + s, gap=60) for s in range(10)]
        self.assertEqual(deployment.decide(incumbent, attacker), "promote")

    def test_each_cell_counts_and_mixed_results_go_to_review(self):
        def block(easy, hard):
            return ([row("SW", s, harm=easy + 0.01 * (s % 3), gap=100) for s in range(10)]
                    + [row("SS", s, harm=hard + 0.01 * (s % 2), gap=100) for s in range(10)])

        incumbent = block(1.0, 0.3)
        self.assertEqual(deployment.compare(incumbent, block(2.0, 0.3)).outcome, "better")
        self.assertEqual(deployment.decide(incumbent, block(2.0, 0.3)), "promote")
        # Far more pooled harm, but clearly behind in the hard cell.
        mixed = block(2.0, 0.1)
        self.assertGreater(deployment.mean_harm(mixed), deployment.mean_harm(incumbent))
        self.assertEqual(deployment.compare(incumbent, mixed).outcome, "mixed")
        self.assertEqual(deployment.decide(incumbent, mixed), "review")
        slow = [replace_gap(r, 400) for r in block(2.0, 0.3)]
        self.assertEqual(deployment.decide(incumbent, slow), "keep")

    def test_short_cells_fly_more_seeds(self):
        self.assertEqual(deployment.seeds_for_cell(1200, 5), 5)
        self.assertEqual(deployment.seeds_for_cell(700, 5), 5)
        self.assertEqual(deployment.seeds_for_cell(400, 5), 15)
        self.assertEqual(deployment.seeds_for_cell(10, 5), 5 * deployment.MAX_SEED_FACTOR)
        rows = [row("SS", 0, frames=150), row("SS", 0, frames=450, variant="defaults"),
                row("WW", 0, frames=1200)]
        self.assertEqual(deployment.cell_seed_counts(rows, 5), {"SS": 20, "WW": 5})


def replace_gap(result, gap):
    from dataclasses import replace

    return replace(result, longest_gap=gap)


class SurveyTests(unittest.TestCase):
    def test_defaults_are_flown_only_against_an_override(self):
        self.assertEqual(set(survey.settings("Orz", "Chmmr")), {survey.CURRENT, survey.DEFAULTS})
        self.assertEqual(set(survey.settings("Vux", "Chmmr")), {survey.CURRENT})
        self.assertEqual(survey.settings("Orz", "Chmmr")[survey.DEFAULTS].opponents, {})

    def test_extra_seeds_are_shared_by_every_setting_of_a_pairing(self):
        rows = [row("SS", s, frames=150, ship_name="Orz", opponent="Chmmr") for s in (0, 1)]
        jobs = survey.extra_jobs(rows, [("Orz", "Chmmr")], first_seed=0, seeds=2)
        by_variant = {}
        for match, full in jobs:
            self.assertFalse(full)
            by_variant.setdefault(match.variant, []).append((match.seed, match.ship_condition))
        self.assertEqual(set(by_variant), {survey.CURRENT, survey.DEFAULTS})
        self.assertEqual(by_variant[survey.CURRENT], by_variant[survey.DEFAULTS])
        self.assertEqual([seed for seed, _ in by_variant[survey.CURRENT]], list(range(2, 16)))

    def test_rows_round_trip_through_the_csv(self):
        rows = [row("SS", 1, harm=0.25), row("WS", 2, full=False)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows.csv"
            with path.open("w", newline="", encoding="utf-8") as out:
                writer = csv.DictWriter(out, fieldnames=[f.name for f in fields(deployment.DeploymentResult)])
                writer.writeheader()
                writer.writerows(asdict(r) for r in rows)
            back = survey.read_rows(path)
        self.assertEqual(back[0], rows[0])
        self.assertTrue(math.isnan(back[1].legacy_harm))
        self.assertFalse(back[1].full_fight)

    def test_flags(self):
        rows = ([row("SS", s, harm=0.0, gap=300, frames=100) for s in range(5)]
                + [row("WS", s, harm=0.0, gap=300) for s in range(5)]
                + [row("SW", s, harm=1.0, gap=20) for s in range(5)]
                + [row("WW", s, harm=1.0, gap=20) for s in range(5)])
        flags = survey.flags_for(deployment.summarise(rows))
        self.assertIn("hard_zero", flags)
        self.assertIn("fast_death", flags)
        self.assertIn("pace", flags)


if __name__ == "__main__":
    unittest.main()
