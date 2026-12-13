"""Source-level tests of the fleet-deployment measurement (no builds)."""

import csv
import math
import random
import tempfile
import unittest
from dataclasses import asdict, fields, replace
from pathlib import Path
from types import SimpleNamespace

import src.const as const
from unittest import mock

from src.training.baseline import arena, deployment, deployment_screen as screen, deployment_survey as survey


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


class LaunchJudgementTests(unittest.TestCase):
    def world(self, *objects):
        return SimpleNamespace(objects=list(objects))

    def test_aimed_shot_counts_from_launch_to_predicted_contact(self):
        me, enemy = ship(), ship(position=(600.0, 100.0))
        shot = obj("SpathiA1", position=(100.0, 100.0), velocity=(50.0, 0.0), expiration=20, parent=me)
        # Reach 2 + 10: the shot touches once past 588, in its tenth frame.
        self.assertEqual(deployment.attack_frames(shot, me, enemy, self.world()), 10)
        shot.expiration_timer = 9
        self.assertIsNone(deployment.attack_frames(shot, me, enemy, self.world()))
        # The opponent's launch-time course decides: crossing into the
        # line counts, leaving it does not.
        shot.expiration_timer = 20
        enemy.position, enemy.velocity = (600.0, 400.0), (0.0, -30.0)
        self.assertIsNotNone(deployment.attack_frames(shot, me, enemy, self.world()))
        enemy.velocity = (0.0, 30.0)
        self.assertIsNone(deployment.attack_frames(shot, me, enemy, self.world()))

    def test_a_shot_that_never_expires_is_judged_over_one_pass(self):
        me = ship("Chenjesu")
        crystal = obj("ChenjesuA1", position=(100.0, 100.0), velocity=(64.0, 0.0),
                      expiration=math.inf, life_time=100, speed=64, parent=me)
        self.assertEqual(deployment.flight_frames(crystal), 62)
        ahead = ship(position=(3000.0, 100.0))
        self.assertIsNotNone(deployment.attack_frames(crystal, me, ahead, self.world()))
        # Reachable only by wrapping around: not on course.
        behind = ship(position=(4600.0, 100.0))
        self.assertIsNone(deployment.attack_frames(crystal, me, behind, self.world()))

    def test_satellites_are_judged_on_their_orbits(self):
        me = ship("Orz")
        chmmr = ship("Chmmr", position=(2000.0, 2000.0))
        satellite = obj("ChmmrSatellite", "special_object", damage=0, position=(2000.0, 1744.0),
                        parent=chmmr, current_hp=10, size=(10, 10), orbit_phase=0,
                        orbit_direction=1, orbit_period=40, orbit_distance=256)
        # Aimed where the satellite will be in ten frames, not where it is.
        shot = obj("OrzA1", position=(2256.0, 2500.0), velocity=(0.0, -50.0), expiration=20, parent=me)
        frames = deployment.attack_frames(shot, me, chmmr, self.world(satellite))
        self.assertIsNotNone(frames)
        self.assertLessEqual(abs(frames - 10), 1)
        satellite.current_hp = 0
        self.assertIsNone(deployment.attack_frames(shot, me, chmmr, self.world(satellite)))

    def homing(self, heading_velocity, turn_wait):
        return obj("SpathiA2", tracking=True, damage=2, position=(1000.0, 1000.0),
                   velocity=heading_velocity, speed=32, expiration=30, turn_wait=turn_wait)

    def test_homing_launch_off_angle_needs_a_nearer_opponent(self):
        me = ship()
        ahead = ship(position=(1000.0, 100.0))  # 900 ahead.
        behind = ship(position=(1000.0, 1900.0))  # 900 behind.
        near_behind = ship(position=(1000.0, 1300.0))  # 300 behind.
        missile = self.homing((0.0, -32.0), turn_wait=1)
        self.assertIsNotNone(deployment.attack_frames(missile, me, ahead, self.world()))
        self.assertIsNone(deployment.attack_frames(missile, me, behind, self.world()))
        self.assertIsNotNone(deployment.attack_frames(missile, me, near_behind, self.world()))

    def test_homing_reach_depends_on_turn_rate_and_tracking(self):
        me = ship()
        beside = ship(position=(1400.0, 1000.0))  # 400 to the side.
        quick = self.homing((0.0, -32.0), turn_wait=1)
        slow = self.homing((0.0, -32.0), turn_wait=5)
        self.assertGreater(deployment.turn_rate(quick), deployment.turn_rate(slow))
        self.assertIsNotNone(deployment.attack_frames(quick, me, beside, self.world()))
        self.assertIsNone(deployment.attack_frames(slow, me, beside, self.world()))
        beside.trackable = False  # A cloaked Ilwrath: the missile flies straight.
        self.assertIsNone(deployment.attack_frames(quick, me, beside, self.world()))

    def test_marines_and_fighters_count_for_a_few_seconds(self):
        me, enemy = ship("Orz"), ship(position=(7000.0, 7000.0))
        marine = obj("OrzA3", "special_object", damage=0, parent=me, expiration=math.inf)
        fighter = obj("KzerZaA2", "special_object", damage=0, tracking=True, parent=me)
        for unit in (marine, fighter):
            self.assertEqual(deployment.attack_frames(unit, me, enemy, self.world()),
                             deployment.LAUNCH_CREDIT_FRAMES)
        enemy.trackable = False  # A cloaked Ilwrath: they can't steer for it.
        for unit in (marine, fighter):
            self.assertIsNone(deployment.attack_frames(unit, me, enemy, self.world()))

    def test_blazer_rams_on_course(self):
        me = ship("Androsynth", position=(100.0, 100.0), velocity=(40.0, 0.0), is_blazer=True)
        enemy = ship(position=(400.0, 100.0))
        self.assertTrue(deployment.rams(self.world(), me, enemy))
        me.is_blazer = False
        self.assertFalse(deployment.rams(self.world(), me, enemy))

    def test_lasers_and_area_weapons_are_not_judged_at_launch(self):
        me, enemy = ship(), ship(position=(300.0, 100.0))
        for weapon in (obj("ChmmrA1", "laser", parent=me), obj("SyreenA2", "area", damage=8, parent=me)):
            self.assertIsNone(deployment.attack_frames(weapon, me, enemy, self.world()))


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

    def test_a_launch_counts_until_predicted_contact_even_if_dodged(self):
        me, enemy = ship(), ship(position=(600.0, 100.0))
        sim = self.sim(me, enemy)
        observer = deployment.Deployment()
        observer.on_step(sim)
        theirs = obj("SpathiA1", position=(500.0, 100.0), velocity=(-50.0, 0.0), parent=enemy)
        sim.world.objects.append(theirs)
        observer.on_step(sim)
        self.assertEqual(observer.attempts, 0)
        shot = obj("SpathiA1", position=(100.0, 100.0), velocity=(50.0, 0.0), expiration=20, parent=me)
        sim.world.objects.append(shot)
        observer.on_step(sim)  # Step 2: launched, contact predicted in 10.
        sim.world.objects.remove(shot)  # The opponent teleports; the shot is gone.
        for _ in range(18):
            observer.on_step(sim)
        self.assertEqual(observer.attempts, 1)
        self.assertEqual(observer.pace.pressure, 11)
        self.assertEqual(observer.pace.longest, 20 - 12)

    def test_melnorme_pressure_begins_once_when_the_charge_is_released(self):
        from src.training.baseline import arena

        sim, _ = arena.new_arena_battle(arena.ArenaMatch("Melnorme", "Chenjesu", seed=1))
        sim.world.objects[:] = [sim.player1, sim.player2]
        for i, target in enumerate(sim.world.objects):
            target.position = [3000.0, 3000.0 - 800 * i]
            target.previous_position = target.position.copy()
            target.velocity = [0.0, 0.0]
            target.planet = None
            target.heading = target.rotation = 0
            target.current_energy = target.max_energy
        watch = deployment.PressureWatch()
        watch.on_step(sim)
        for held in (True, True, False, False):
            sim.step(actions={1: {"action1": held}})
            watch.on_step(sim)
            self.assertEqual(watch.attempts, 0 if held else 1)
            self.assertEqual(watch.quiet_frame, held)
        self.assertEqual(watch.pace.quiet, 0)

    def test_a_launch_while_the_opponent_is_away_earns_nothing(self):
        me, enemy = ship(), ship(position=(600.0, 100.0))
        sim = self.sim(me, enemy)
        sim.training_ship_absent = lambda player: player == 2
        observer = deployment.Deployment()
        observer.on_step(sim)
        sim.world.objects.append(obj("SpathiA1", position=(100.0, 100.0), velocity=(50.0, 0.0),
                                     expiration=20, parent=me))
        observer.on_step(sim)
        self.assertEqual((observer.attempts, observer.pace.active), (0, 0))

    def test_mycon_regeneration_is_pressure(self):
        for name, expected in (("Mycon", 1), ("Spathi", 0)):
            me, enemy = ship(name), ship(position=(5000.0, 5000.0))
            sim = self.sim(me, enemy)
            observer = deployment.Deployment()
            observer.on_step(sim)
            observer.on_step(sim)
            me.current_hp += 4
            observer.on_step(sim)
            observer.on_step(sim)
            self.assertEqual(observer.pace.pressure, expected, name)

    def test_only_its_own_crew_pickup_is_pressure(self):
        from src.training.event_ledger import BattleEventLedger

        class SyreenCrew:
            pass

        class SpathiA1:
            pass

        for picker, source, expected in (
            ("me", SyreenCrew, 1),
            ("enemy", SyreenCrew, 0),  # The opponent's gain is not.
            ("me", SpathiA1, 0),  # Crew from anything else is not.
        ):
            with self.subTest(picker=picker, source=source.__name__):
                me, enemy = ship("Spathi"), ship("Syreen", position=(5000.0, 5000.0))
                sim = self.sim(me, enemy)
                ledger = BattleEventLedger()
                sim.training_event_ledger = ledger
                observer = deployment.Deployment()
                observer.on_step(sim)
                observer.on_step(sim)
                target = me if picker == "me" else enemy
                ledger.record_crew_changed(target, 1, actor=enemy, source=source())
                observer.on_step(sim)
                observer.on_step(sim)
                self.assertEqual(observer.pace.pressure, expected)

    def test_taking_regained_crew_is_pressure(self):
        from src.training.event_ledger import BattleEventLedger

        me, enemy = ship(), ship("Mycon", position=(5000.0, 5000.0))
        sim = self.sim(me, enemy)
        ledger = BattleEventLedger()
        sim.training_event_ledger = ledger
        observer = deployment.Deployment()
        observer.on_step(sim)
        ledger.record_crew_changed(enemy, -4, actor=me, source=obj("SpathiA1", parent=me))
        enemy.current_hp -= 4
        observer.on_step(sim)  # A new low: harm.
        ledger.record_crew_changed(enemy, 4, actor=enemy, source=enemy)
        enemy.current_hp += 4
        observer.on_step(sim)  # Its regeneration reverses the credit without pressure.
        self.assertEqual(observer.pace.without_progress, 1)
        ledger.record_crew_changed(enemy, -2, actor=me, source=obj("SpathiA1", parent=me))
        enemy.current_hp -= 2
        observer.on_step(sim)  # Credited again but below the previous peak.
        self.assertEqual(observer.pace.without_progress, 2)
        ledger.record_crew_changed(enemy, -2, actor=enemy, source=obj("Planet"))
        enemy.current_hp -= 2
        observer.on_step(sim)  # A loss I didn't cause is not.
        self.assertEqual(observer.pace.pressure, 2)
        self.assertEqual(observer.pace.without_progress, 3)
        ledger.record_crew_changed(enemy, -3, actor=me, source=obj("SpathiA1", parent=me))
        enemy.current_hp -= 3
        observer.on_step(sim)
        self.assertEqual(observer.pace.without_progress, 0)
        self.assertEqual(observer.pace.longest_without_progress, 3)

    def test_a_falling_utwig_battery_is_pressure(self):
        from src.training.event_ledger import BattleEventLedger

        for name, changes, expected in (
            ("Utwig", (-1,), 1),  # Shield upkeep.
            ("Utwig", (-1, 3), 0),  # Upkeep outweighed by a hit absorbed.
            ("Utwig", (2,), 0),
            ("Yehat", (-1,), 0),  # Other ships regenerate.
        ):
            with self.subTest(name=name, changes=changes):
                me, enemy = ship(), ship(name, position=(5000.0, 5000.0))
                sim = self.sim(me, enemy)
                ledger = BattleEventLedger()
                sim.training_event_ledger = ledger
                observer = deployment.Deployment()
                observer.on_step(sim)
                for change in changes:
                    ledger.record_battery_changed(enemy, change, actor=enemy)
                observer.on_step(sim)
                self.assertEqual(observer.pace.pressure, expected)

    def test_a_watch_keeps_either_sides_quiet_clock_on_its_ship(self):
        from src.training.observation import QUIET_CLOCK_ATTRIBUTE

        me, enemy = ship(), ship(position=(5000.0, 5000.0))
        sim = self.sim(me, enemy)
        watch = deployment.PressureWatch(2)
        watch.on_step(sim)
        self.assertEqual(getattr(enemy, QUIET_CLOCK_ATTRIBUTE), 0)
        for _ in range(5):
            watch.on_step(sim)
        self.assertTrue(watch.quiet_frame)
        self.assertEqual(getattr(enemy, QUIET_CLOCK_ATTRIBUTE), 5)
        self.assertFalse(hasattr(me, QUIET_CLOCK_ATTRIBUTE))
        # Its regeneration is pressure for the side it watches.
        enemy.name = "Mycon"
        enemy.current_hp += 1
        watch.on_step(sim)
        self.assertFalse(watch.quiet_frame)
        self.assertEqual(getattr(enemy, QUIET_CLOCK_ATTRIBUTE), 0)
        watch.on_step(sim)
        self.assertEqual(watch.pace.without_progress, 7)
        # A new ship starts its clock afresh; the battle's gap between ships
        # is nothing to watch.
        sim.player2 = None
        watch.on_step(sim)
        sim.player2 = replacement = ship(position=(5000.0, 5000.0))
        watch.on_step(sim)
        watch.on_step(sim)
        self.assertEqual(getattr(replacement, QUIET_CLOCK_ATTRIBUTE), 1)
        self.assertEqual(watch.pace.without_progress, 1)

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
        self.assertEqual(observer.pace.without_progress, 3)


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

    def test_neither_pace_nor_pressure_alone_can_win(self):
        incumbent = [row("SS", s, harm=0.01, pressure=200 + s, gap=600) for s in range(10)]
        for harm in (0, 0.01):
            for pressure in (20, 400):
                quicker = [row("SS", s, harm=harm, pressure=pressure, gap=10) for s in range(10)]
                self.assertTrue(deployment.compare(incumbent, quicker).cells[0].near_zero)
                self.assertEqual(deployment.decide(incumbent, quicker), "keep")

    def test_a_gain_that_costs_a_starting_cell_needs_review(self):
        def block(easy, hard):
            return ([row("SW", s, harm=easy + 0.01 * (s % 3), gap=100) for s in range(10)]
                    + [row("SS", s, harm=hard + 0.01 * (s % 2), gap=100) for s in range(10)])

        incumbent = block(1.0, 0.3)
        self.assertEqual(deployment.decide(incumbent, block(2.0, 0.3)), "promote")
        mixed = block(2.0, 0.1)
        self.assertGreater(deployment.compare(incumbent, mixed).pooled.low, 0.0)
        self.assertEqual(deployment.compare(incumbent, mixed).outcome, "mixed")
        self.assertEqual(deployment.decide(incumbent, mixed), "review")
        self.assertEqual(deployment.decide(incumbent, block(1.1, 0.1)), "keep")
        slower = [replace_gap(r, 800) for r in block(2.0, 0.3)]
        self.assertEqual(deployment.decide(incumbent, slower), "promote")

    def test_a_harm_gain_with_many_more_early_empty_losses_needs_review(self):
        base = [row(seed=s, harm=0.5) for s in range(40)]
        candidate = [row(seed=s, frames=30) if s % 2 else row(seed=s, harm=4.0) for s in range(40)]
        self.assertGreater(deployment.pooled_difference(base, candidate).low, 0)
        self.assertEqual(deployment.decide(base, candidate), "review")

    def test_an_uncertain_gain_or_one_start_does_not_promote(self):
        base = [row(seed=s, harm=1.0, gap=800) for s in range(8)]
        candidate = [row(seed=s, harm=1.01 + (-1) ** s, gap=10) for s in range(8)]
        self.assertEqual(deployment.decide(base, candidate), "keep")
        self.assertEqual(deployment.decide(base[:1], candidate[:1]), "review")

    def test_only_matching_starts_horizons_and_scores_can_be_compared(self):
        original = row()
        for altered in (replace(original, harm_version=original.harm_version - 1),
                        replace(original, frame_limit=2 * original.frame_limit),
                        replace(original, opponent="Mycon"), replace(original, seed=7)):
            with self.assertRaises(ValueError):
                deployment.compare([original], [altered])
        with self.assertRaises(ValueError):
            deployment.compare([original, original], [original, original])

    def test_progress_and_competence_diagnostics_use_equal_cell_weights(self):
        limit = deployment.PROGRESS_LIMIT
        rows = [replace(row("SS", s, frames=360), longest_without_progress=360) for s in range(8)]
        rows += [replace(row("WS", 0), longest_without_progress=limit + 1),
                 replace(row("WS", 1, harm=1), longest_without_progress=limit, harm_taken=2.0)]
        summary = deployment.summarise(rows)
        self.assertEqual(summary.empty, 0.75)
        self.assertEqual(summary.early_empty_loss, 0.5)
        self.assertEqual(summary.empty_survivor, 0.25)
        self.assertEqual(summary.over_progress, 0.25)
        self.assertEqual(summary.p90_progress_gap_seconds, (limit + 1) / const.FPS)
        self.assertEqual(summary.harm_taken, 0.5)
        self.assertIn("progress", survey.flags_for(summary))
        self.assertEqual(screen.describe(summary)["early_empty_loss"], 0.5)


    def test_every_ship_has_the_same_window(self):
        # The Mycon's longer one ended on 2026-12-05.
        for name in ("Spathi", "Mycon"):
            self.assertEqual(deployment.pace_limit(name), deployment.PACE_LIMIT)
            self.assertEqual(deployment.deployment_frames(name), arena.DEFAULT_FRAMES)

    @mock.patch.dict(deployment.PACE_LIMITS, {"Mycon": 30 * const.FPS})
    @mock.patch.dict(deployment.DEPLOYMENT_FRAMES, {"Mycon": 2 * arena.DEFAULT_FRAMES})
    def test_a_ship_can_have_a_longer_window(self):
        self.assertEqual(deployment.pace_limit("Spathi"), deployment.PACE_LIMIT)
        self.assertGreater(deployment.pace_limit("Mycon"), deployment.PACE_LIMIT)
        self.assertEqual(deployment.deployment_frames("Spathi"), arena.DEFAULT_FRAMES)
        self.assertGreater(deployment.deployment_frames("Mycon"), arena.DEFAULT_FRAMES)
        # A longer pressure gap is diagnostic for either ship.
        gap = deployment.PACE_LIMIT + 100
        self.assertLess(gap, deployment.pace_limit("Mycon"))
        for name, expected in (("Mycon", "promote"), ("Spathi", "promote")):
            incumbent = [row("SS", s, harm=1.0 + 0.01 * (s % 3), ship_name=name) for s in range(10)]
            challenger = [row("SS", s, harm=2.0 + 0.01 * (s % 3), gap=gap, ship_name=name) for s in range(10)]
            self.assertEqual(deployment.decide(incumbent, challenger), expected, name)
        # Short-cell seeds scale to the Mycon's cap.
        cap = deployment.deployment_frames("Mycon")
        self.assertEqual(deployment.cell_seed_counts([row("SS", 0, frames=cap, ship_name="Mycon")], 5), {"SS": 5})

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

    def test_every_survey_setting_builds_a_controller(self):
        from src.training.baseline.controller import BaselineController

        for match, full in survey.base_jobs([("Androsynth", "Chmmr"), ("Vux", "Spathi")], 0, 1):
            self.assertTrue(full)
            BaselineController(match.ship, match.variant, entry=match.entry)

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

    def test_resume_rejects_legacy_and_stale_rows_and_separates_horizons(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows.csv"
            path.write_text("ship,opponent\nSpathi,Utwig\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "new file"):
                survey.read_rows(path)
            r = row(variant=survey.CURRENT)
            with path.open("w", newline="", encoding="utf-8") as out:
                writer = csv.DictWriter(out, fieldnames=list(asdict(r)))
                writer.writeheader()
                writer.writerow(asdict(replace(r, harm_version=r.harm_version - 1)))
            with self.assertRaisesRegex(ValueError, "Stale"):
                survey.read_rows(path)
            job = (arena.ArenaMatch(r.ship, r.opponent, r.seed), False)
            self.assertEqual(survey.row_key(r), survey.job_key(job))
            self.assertNotEqual(survey.row_key(r), survey.job_key(job, deployment.CONFIRMATION_FRAMES))

    def test_a_longer_measurement_keeps_the_same_start_and_harm_components(self):
        match = arena.ArenaMatch("Androsynth", "Androsynth", 40800)
        short = deployment.measure(match, full=False, frames=24)
        long = deployment.measure(match, full=False, frames=48)
        self.assertEqual((short.frames, long.frames), (24, 48))
        self.assertEqual((short.frame_limit, long.frame_limit), (24, 48))
        self.assertGreaterEqual(long.longest_without_progress, short.longest_without_progress)
        reference = arena.run_match(match, frames=48, rebirth=True)
        self.assertAlmostEqual(long.harm_taken, reference.harm_taken)
        self.assertAlmostEqual(long.deployment_harm, reference.harm_dealt)

    def test_flags(self):
        rows = ([row("SS", s, harm=0.0, gap=deployment.PACE_LIMIT + 60, frames=100) for s in range(5)]
                + [row("WS", s, harm=0.0, gap=deployment.PACE_LIMIT + 60) for s in range(5)]
                + [row("SW", s, harm=1.0, gap=20) for s in range(5)]
                + [row("WW", s, harm=1.0, gap=20) for s in range(5)])
        flags = survey.flags_for(deployment.summarise(rows))
        self.assertIn("hard_zero", flags)
        self.assertIn("fast_death", flags)
        self.assertIn("pace", flags)


class ScreenTests(unittest.TestCase):
    def test_challengers_are_changes_against_one_opponent(self):
        from dataclasses import replace

        from src.training.baseline.behaviours import ship_behaviour

        group = screen.candidates("Orz", "Chmmr")
        current = replace(ship_behaviour("Orz", "Chmmr"), opponents={})
        self.assertEqual(group[screen.INCUMBENT], (None, None))
        self.assertEqual(group[screen.DEFAULTS][1], {})
        for name, (entry, change) in group.items():
            if change:
                self.assertEqual(entry, replace(current, **change))
            if entry is not None:
                self.assertNotEqual(entry, current, name)

    def test_challengers_can_start_from_another_setting(self):
        from dataclasses import replace

        from src.training.baseline.behaviours import Band, ship_behaviour

        start = replace(ship_behaviour("Spathi", "Mycon"), opponents={}, band=Band(500.0, 900.0, back_off=True))
        group = screen.candidates("Spathi", "Mycon", start)
        for name, (entry, change) in group.items():
            if change:
                self.assertEqual(entry, replace(start, **change), name)
        # The table's own rule is a challenger to a setting that left it.
        self.assertEqual(group[screen.DEFAULTS][0], replace(ship_behaviour("Spathi"), opponents={}))
        self.assertEqual(group["predictive"][0].band, Band(500.0, 900.0, approach_speed=60.0))
        self.assertEqual(group["chase_inside"][0].band.inside, "chase")
        self.assertNotIn("back_off", group)

    def test_a_mirror_requires_a_gain_against_each_fixed_opponent(self):
        from dataclasses import replace

        from src.training.baseline.behaviours import ship_behaviour

        current = replace(ship_behaviour("Arilou", "Arilou"), opponents={})
        other = replace(current, evade=not current.evade)
        group = {screen.INCUMBENT: (current, None), "no_band": (other, {"band": None})}
        jobs = screen._jobs("Arilou", "Arilou", group, list(group), 0, 1, opponent_entry=current)
        self.assertTrue(jobs)
        for match, _ in jobs:
            self.assertIs(match.opponent_entry, current)

        calls = []

        def fly(ship, opponent, settings, names, first, seeds, path, workers, done,
                opponent_entry=None, *, frames=None):
            calls.append((opponent_entry, frames, first, path))
            return {name: [row(cell, s, harm=1.0 + (name != screen.INCUMBENT and opponent_entry is current))
                           for cell in deployment.CELL_ORDER for s in range(5)] for name in names}

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(screen, "fly_phase", fly), \
                mock.patch.object(screen, "candidates", return_value=group), mock.patch.object(screen, "_print"):
            report = screen.screen("Arilou", "Arilou", 3, Path(folder), current=current)
        self.assertEqual([c[0] for c in calls], [current, current, other])
        self.assertEqual([c[1] for c in calls], [None, 2400, 2400])
        self.assertEqual(calls[1][2], calls[2][2])
        self.assertNotEqual(calls[1][3], calls[2][3])
        self.assertEqual(report["confirmation"]["no_band"]["decision"], "promote")
        self.assertEqual(report["mirror_reply"]["no_band"]["decision"], "keep")
        self.assertEqual(report["result"], "review")

    def test_blocks_and_phases_never_share_seeds(self):
        spans = []
        for block in (0, 1):
            select, confirm = screen.block_seeds(block)
            spans.append(range(select, select + screen.SELECTION_SEEDS * deployment.MAX_SEED_FACTOR))
            spans.append(range(confirm, confirm + screen.CONFIRMATION_SEEDS * deployment.MAX_SEED_FACTOR))
        seeds = [seed for span in spans for seed in span]
        self.assertEqual(len(seeds), len(set(seeds)))

    def test_confirm_only_flies_the_confirmation_seeds_and_promotes_nothing(self):
        calls = []

        def fly_phase(ship, opponent, group, names, first, seeds, path, workers, done, *, frames):
            self.assertEqual(frames, 100 * const.FPS)
            calls.append((names, first, seeds))
            return {name: [row(cell, s, harm=1.0 + (name != "default")) for cell in deployment.CELL_ORDER
                           for s in range(5)] for name in names}

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(screen, "fly_phase", fly_phase):
            report = screen.confirm_only("Orz", "Chmmr", 3, "defaults", Path(folder))
            self.assertTrue((Path(folder) / "Orz_vs_Chmmr_b3_confirm_defaults.json").exists())
        self.assertEqual(calls, [([screen.INCUMBENT, "defaults"], screen.block_seeds(3)[1],
                                  screen.CONFIRMATION_SEEDS)])
        self.assertEqual(report["confirmation"]["defaults"]["decision"], "promote")
        self.assertNotIn("result", report)

    def test_a_phase_adds_the_short_cells_seeds_for_every_setting(self):
        flown = []

        def fly(jobs, path, workers, done, *, frames):
            self.assertEqual(frames, arena.DEFAULT_FRAMES)
            for match, full in jobs:
                cell = arena.CELL_CODES[(match.ship_condition, match.opponent_condition)]
                flown.append(row(cell, match.seed, frames=150 if cell == "SS" else 1200,
                                 variant=match.variant, ship_name=match.ship, opponent=match.opponent))
            return []

        group = {"default": (None, None), "other": (None, {})}
        with mock.patch.object(survey, "fly", fly), mock.patch.object(survey, "read_rows", lambda path: list(flown)):
            by_name = screen.fly_phase("Spathi", "Utwig", group, ["default", "other"], 500, 4, None, 1, set())
        for name in ("default", "other"):
            cells = deployment.by_cell(by_name[name])
            self.assertEqual(len(cells["SS"]), 4 * deployment.MAX_SEED_FACTOR)
            self.assertEqual({len(cells[c]) for c in ("SW", "WS", "WW")}, {4})


class CheckpointTests(unittest.TestCase):
    def test_both_horizons_share_a_flight_and_match_independent_caps(self):
        from work.ppo.deployment_checkpoints import measure_both

        match = arena.ArenaMatch("Mycon", "Yehat", 65100, ship_condition=arena.WEAK)
        for short, long in ((75, 160), (180, 200)):
            with mock.patch.object(arena, "DEFAULT_FRAMES", short), mock.patch.object(
                deployment, "CONFIRMATION_FRAMES", long
            ), mock.patch.object(arena, "run_match", wraps=arena.run_match) as run:
                pair = measure_both(match)
                self.assertEqual(run.call_count, 1)
            for cap, actual in zip((short, long), pair):
                expected = deployment.measure(match, full=False, frames=cap)
                for field in fields(actual):
                    if field.name not in ("full_fight", "legacy_score", "legacy_harm"):
                        self.assertEqual(getattr(actual, field.name), getattr(expected, field.name), field.name)

    def test_report_pairs_seeds_and_rejects_incomplete_samples(self):
        from work.ppo.deployment_report import comparison

        old = [row(seed=1, harm=2), row(seed=2, harm=3)]
        trial = [row(seed=2, harm=4), row(seed=1, harm=3)]
        result = comparison(old, trial)
        self.assertEqual((result["dealt_low"], result["dealt_high"]), (1, 1))
        self.assertEqual(result["old_dealt"], 2.5)
        for a, b in ((old[:1], trial[1:]), (old, trial[:1]), (old, trial[:1] * 2)):
            with self.assertRaises(ValueError):
                comparison(a, b)

    def test_continuation_counts_late_output_and_excludes_early_losses(self):
        from work.ppo.deployment_report import continuation

        short = [row(seed=i) for i in range(3)] + [row(seed=3, frames=99)]
        long = [
            row(seed=0, harm=1, frames=2400),
            row(seed=1, frames=2400),
            replace(row(seed=2, frames=1400), survived_cap=False),
            short[-1],
        ]
        self.assertEqual(
            continuation(short, long),
            dict(empty_then_scored=1, no_further_gain=2, stayed_empty=1),
        )


class ChaseProbeTests(unittest.TestCase):
    def sim(self, me, enemy):
        return SimpleNamespace(player1=me, player2=enemy,
                               training_event_ledger=SimpleNamespace(events=[]),
                               training_ship_absent=lambda player: False)

    def test_a_steady_parallel_run_is_one_run(self):
        from src.training.baseline import chase_probe
        from src.training.baseline.ship_specs import ship_spec

        speed = ship_spec("Spathi").max_thrust
        me = ship(position=(1000.0, 1000.0), velocity=(speed, 0.0))
        enemy = ship(position=(2000.0, 1000.0), velocity=(speed, 0.0))
        probe = chase_probe.Probe()
        sim = self.sim(me, enemy)
        for _ in range(chase_probe.PARALLEL_MIN_FRAMES + 10):
            probe.on_step(sim)
        enemy.velocity = (0.0, speed)  # It turns away: the run ends.
        probe.on_step(sim)
        self.assertEqual((probe.parallel_runs, probe.parallel_frames),
                         (1, chase_probe.PARALLEL_MIN_FRAMES + 10))
        # Flying straight at the opponent the whole time.
        self.assertGreater(probe.chasing_frames, 0)

    def test_probe_counts_are_consistent_in_a_real_fight(self):
        from src.training.baseline import chase_probe

        result = chase_probe.probe(arena.ArenaMatch("Spathi", "Utwig", 0))
        self.assertLessEqual(result.chasing_straight_hits, result.straight_hits)
        self.assertLessEqual(result.chasing_straight_frames, result.active_frames)
        self.assertLessEqual(result.parallel_frames, result.active_frames)


if __name__ == "__main__":
    unittest.main()
