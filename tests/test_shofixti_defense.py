"""Stage 13 decisions, same-tick detonation and deployment accounting."""

import math
import unittest

from src import const
from src.Battle.computer_control import computer_action2_allowed
from src.Objects.Ships.Shofixti.A2.ShofixtiA2 import ShofixtiA2
from src.training.baseline import arena, deployment
from src.training.baseline.behaviours import ship_behaviour
from src.training.baseline.engine import BaselineContext, BaselineMemory
from src.training.baseline.observation_view import ObservationView
from src.training.baseline.ship_specs import shofixti_blast_damage, shofixti_kill_distance
from src.training.contracts import TrainingAction, action_for_index
from src.training.ppo.rollout import observe
from tests.test_shield_timing import battle, step
from work.ppo import blast_trials as blast, defense_trials


SHIPS = (*blast.RULES, "Utwig", "Yehat", "Druuge")


def approach(name, distance, *, player=1, closing=0, angle=0):
    sim, me, enemy, ledger = battle(name, player=player, opponent="Shofixti", delay=5)
    x, y = math.sin(math.radians(angle)), -math.cos(math.radians(angle))
    enemy.position = [3000 + distance * x, 3000 + distance * y]
    enemy.velocity = [-closing * x, -closing * y]
    enemy.rotation = enemy.heading = 180
    return sim, me, enemy, ledger


def command(pilot, sim, player=1):
    return action_for_index(pilot.decide(observe(sim, player)))


def context(sim):
    return BaselineContext(ship_name=sim.player1.name, view=ObservationView(observe(sim)),
                           memory=BaselineMemory())


def detonate(sim, action, player=1):
    sim.step(actions={player: action, 3 - player: TrainingAction.from_mask(16)})


class BlastTests(unittest.TestCase):
    def test_full_reach_mounted_origin_and_crew_thresholds(self):
        sim, me, enemy, _ = approach("Utwig", 720)
        for heading in (0, 90, 225):
            enemy.rotation = heading
            obj = ShofixtiA2(enemy)
            self.assertEqual(obj.position, enemy.position)
            for distance in (0, 199, 201, 359, 360, 361, 520, 680, 720, 721):
                self.assertEqual(shofixti_blast_damage(distance), obj.damage_at_distance(distance))
        self.assertTrue(computer_action2_allowed(enemy, me))
        self.assertEqual(blast.danger(context(sim)).lethal, -math.inf)
        me.current_hp = 1
        self.assertEqual(blast.danger(context(sim)).lethal, 720)
        enemy.position[1] -= 1
        self.assertFalse(computer_action2_allowed(enemy, me))
        enemy.position[1] += 1
        detonate(sim, TrainingAction.from_mask(0))
        self.assertEqual(me.current_hp, 0)

    def test_wrapped_moving_target_but_stationary_blast_origin(self):
        sim, me, enemy, ledger = approach("Utwig", 400)
        me.position = [3000., 100.]
        enemy.position = [3000., const.ARENA_SIZE - 300.]
        enemy.velocity = [0., 35.]
        me.velocity = [0., 30.]
        threat = blast.danger(context(sim))
        self.assertAlmostEqual(threat.now, 430, places=3)
        self.assertAlmostEqual(threat.next_pass, 425, places=3)
        detonate(sim, TrainingAction.from_mask(0))
        self.assertEqual(20 - me.current_hp, shofixti_blast_damage(430))
        hit = next(e for e in ledger.events if e.target is me and e.event_type == "crew_changed")
        self.assertEqual(hit.obj.position, [3000., const.ARENA_SIZE - 300.])

    def test_teleport_cancels_laser_and_escapes_without_visible_projectiles(self):
        for player in (1, 2):
            for rule in ("control", "escape"):
                sim, me, enemy, _ = approach("Arilou", 400, player=player)
                self.assertFalse(ObservationView(observe(sim, player)).enemy_objects)
                action = command(blast.pilot("Arilou", rule), sim, player)
                self.assertEqual(action.a2, rule == "escape")
                self.assertNotEqual(action.a1, action.a2)
                detonate(sim, action, player)
                self.assertEqual(me.current_hp, 6 if rule == "escape" else 0)
                self.assertEqual(enemy.current_hp, 0)

    def test_reserve_recovery_and_follow_up_uses_observed_jump(self):
        sim, me, enemy, _ = approach("Arilou", 400)
        pilot = blast.pilot(me.name, "follow")
        me.current_energy = 3
        jump = command(pilot, sim)
        self.assertTrue(jump.a2)
        self.assertFalse(jump.a1)
        step(sim, jump.mask)
        while me.teleport_frame:
            step(sim, command(pilot, sim).mask)
        self.assertFalse(command(pilot, sim).a1)
        me.current_energy = 5
        enemy.position = [me.position[0], (me.position[1] - 300) % const.ARENA_SIZE]
        shot = command(pilot, sim)
        self.assertTrue(shot.a1)
        self.assertFalse(shot.a2)
        step(sim, shot.mask)
        self.assertEqual(enemy.current_hp, 5)
        self.assertGreaterEqual(me.current_energy, 3)

    def test_spit_launch_segment_reserve_and_lunge_ablations(self):
        sim, me, _, _ = approach("ZoqFotPik", 900, closing=25)
        me.current_energy = 7
        self.assertEqual(ship_behaviour(me.name, "Shofixti").weapons[0].reserve, 0)
        actions = {r: command(blast.pilot(me.name, r), sim) for r in blast.variants(me.name)}
        self.assertTrue(actions["range"].thrust)
        self.assertFalse(actions["no_lunge"].thrust)
        self.assertFalse(actions["ranged"].a1)
        self.assertFalse(actions["saved"].a1)
        self.assertTrue(actions["lead"].a1)
        step(sim, actions["lead"].mask)
        shot = next(o for o in sim.world.objects if o.name == "ZoqFotPikA1")
        self.assertEqual(shot.previous_position, [3000., 2969.])
        self.assertEqual(me.current_energy, 6)

    def test_song_safety_and_action_order(self):
        for crew, closing, sing in ((12, 0, True), (3, 0, False), (12, 34, False)):
            sim, me, enemy, _ = approach("Syreen", 700, closing=closing)
            me.current_hp = crew
            me.current_energy = 5
            action = command(blast.pilot(me.name, "song"), sim)
            self.assertEqual(action.a2, sing)
            if sing:
                self.assertFalse(action.a1)
                step(sim, action.mask)
                self.assertLessEqual(enemy.current_hp, 4)

    def test_crossing_turn_and_early_side_fire_keep_insult_available(self):
        sim, me, _, _ = approach("Pkunk", 850, angle=90, closing=30)
        self.assertTrue(command(blast.pilot(me.name, "control"), sim).turn_right)
        self.assertTrue(command(blast.pilot(me.name, "cross"), sim).turn_left)
        sim, me, _, ledger = approach("Pkunk", 504, angle=90, closing=30)
        self.assertFalse(command(blast.pilot(me.name, "cross"), sim).a1)
        action = command(blast.pilot(me.name, "side"), sim)
        self.assertTrue(action.a1 and action.a2)
        step(sim, action.mask)
        self.assertEqual(sum(e.event_type == "object_spawned" and e.ability_name == "PkunkA1"
                             for e in ledger.events), 3)

    def test_consecutive_zips_pause_for_thrust_and_escape_a_lethal_blast(self):
        sim, me, enemy, _ = approach("Umgah", 280)
        pilot = blast.pilot(me.name, "zip")
        me.thrust_timer = 2
        self.assertFalse(command(pilot, sim).a2)
        step(sim, 0)
        for tick in (1, 2):
            action = command(pilot, sim)
            self.assertEqual(action.mask, 16)
            step(sim, action.mask)
            self.assertEqual(me.position[1], 3000 + 160 * tick)
            self.assertEqual(me.velocity, [0, 0])
        sim, me, enemy, _ = approach("Umgah", 260, closing=20)
        self.assertGreaterEqual(shofixti_kill_distance(me.current_hp), 260)
        detonate(sim, command(blast.pilot(me.name, "cone"), sim))
        self.assertEqual(me.current_hp, 2)
        sim, me, _, _ = approach("Umgah", 150)
        self.assertEqual(command(blast.pilot(me.name, "cone"), sim).mask, 24)

    def test_druuge_oblique_displacement(self):
        sim, me, enemy, _ = approach("Druuge", 190, angle=30)
        self.assertFalse(command(blast.pilot(me.name, "control"), sim).a1)
        action = command(blast.pilot(me.name, "guard"), sim)
        self.assertEqual(action.mask, 8)
        detonate(sim, action)
        self.assertEqual((me.current_hp, me.current_energy), (1, 28))

    def test_fatal_incoming_volley_can_trigger_a_nonlethal_blast(self):
        for ship in ("Yehat", "Utwig"):
            sim, me, enemy, _ = approach(ship, 660)
            enemy.current_hp = 1
            step(sim, 8)
            for obj in sim.world.objects:
                if obj.name == ship + "A1":
                    obj.position = [3000., 2500.]
                    obj.previous_position = obj.position.copy()
            sim._update_tracking_lists()
            self.assertTrue(blast.fatal_attack(context(sim)))
            self.assertFalse(command(blast.pilot(ship, "control"), sim).a2)
            action = command(blast.pilot(ship, "guard"), sim)
            self.assertTrue(action.a2)
            detonate(sim, action)
            self.assertEqual(me.current_hp, 20)

    def test_hidden_scout_and_unrelated_opponents_use_the_teacher(self):
        for ship in SHIPS:
            for opponent in ("Shofixti", "Druuge"):
                sim, _, enemy, _ = battle(ship, opponent=opponent)
                if opponent == "Shofixti":
                    enemy.entry_frames_left = const.ENTRY_REVEAL_FRAMES_LEFT + 1
                reference = command(blast.pilot(ship, "control"), sim)
                self.assertEqual(command(blast.pilot(ship, blast.variants(ship)[1]), sim), reference)

    def test_rebirth_repeated_blast_and_uncredited_sacrifice(self):
        for ship, rule, seed in (("Pkunk", "side", 86101), ("Arilou", "escape", 86100)):
            match = arena.ArenaMatch(ship, "Shofixti", seed, rule)
            pilot = blast.pilot(ship, rule)
            watch = blast.BlastWatch(pilot)
            result = deployment.measure(match, full=False, controllers={1: pilot},
                                        tracker=watch.tracker, on_step=watch.step)
            self.assertGreaterEqual(watch.counts["blasts"], 2)
            self.assertEqual((result.deployment_harm, result.deployment_kills), (0, 0))
            if ship == "Pkunk":
                self.assertEqual(result.rebirths, 1)
                self.assertFalse(result.survived_cap)
            else:
                self.assertTrue(result.survived_cap)
                self.assertEqual(watch.counts["survived_blast"], watch.counts["blasts"])

    def test_one_blast_hits_the_hull_and_deployed_crew_separately(self):
        for ship, mask, units in (("KzerZa", 16, 2), ("Orz", 24, 1)):
            sim, me, _, ledger = approach(ship, 350)
            watch = blast.BlastWatch(blast.pilot(ship, "control"))
            detonate(sim, TrainingAction.from_mask(mask))
            watch.measure(me, ledger.events)
            self.assertEqual(watch.counts["blasts"], 1)
            self.assertEqual(watch.counts["blast_hits"], 1)
            self.assertEqual(watch.counts["blast_crew"], 10)
            self.assertEqual(watch.counts["blast_unit_crew"], units)

    def test_sacrifice_allows_a_different_successor_without_a_kill(self):
        match = arena.ArenaMatch("Arilou", "Shofixti", 86801, "escape")
        result, counts = defense_trials.fly(
            (match, 15, "rotate", "rotate", None, blast.pilot, blast.BlastWatch)
        )
        self.assertEqual(counts["survived_blast"], 1)
        self.assertEqual(counts["new_types"], 1)
        self.assertEqual(result.deployment_kills, 0)
