"""Stage 14 predictions against executed controls and live collision masks."""

from collections import Counter
from itertools import product
import math
from types import SimpleNamespace
import unittest

from src import const
from src.Objects.Ships.registry import get_ability_class
from src.Objects.Space.space_obj import Asteroid
from src.toroidal import wrapped_delta
from src.training import event_ledger as events
from src.training.baseline import arena
from src.training.baseline.engine import BaselineContext, BaselineMemory
from src.training.baseline.observation_view import ObservationView
from src.training.baseline.threats import first_contact, fly_move, judge_move, threat_path, threat_tracks
from src.training.contracts import OMITTED_ATTACK_INDEX, STATUS_INPUTS_INDEX, action_for_index
from src.training.ppo.rollout import observe
from tests.test_shield_timing import battle, fighter, step
from tests.test_utwig_decisions import cannon, command
from work.ppo import defense_trials, interception as guns
from work.ppo.intercept_trials import InterceptWatch, pilot


def approach(name="Utwig", *, player=1, across=0, ahead=260, timer=3, home=False, delay=0):
    sim, me, enemy, ledger = battle(name, player=player, delay=delay)
    enemy.position = [4500., 1500.]
    unit = fighter(sim, enemy, timer=timer, x=3000. + across)
    unit.position[1] -= ahead
    unit.velocity = [0., 32.]
    if home:
        enemy.position = [unit.position[0], 4000.]
        unit.mode = unit.RETURNING
        unit.expiration_timer = 100
    return sim, me, enemy, unit, ledger


def forecast(sim, me):
    ctx = BaselineContext(ship_name=me.name, view=ObservationView(observe(sim, me.player)),
                          memory=BaselineMemory())
    velocity = ctx.me.velocity_forward, ctx.me.velocity_right
    track, = threat_tracks(ctx.view.enemy_objects, velocity, enemy_name=ctx.enemy_name,
                           enemy_form=ctx.enemy_form)
    hull, _ = fly_move(ctx.spec, velocity, guns.HORIZON, lambda f: (None, False, False),
                       planet=None, timing=ctx.timing)
    return ctx, track, hull, guns.target_path(ctx, track, hull, None)


def accuracy(name, lateral=range(-160, 161, 20)):
    """Compare the two forecasts with a paired no-fire and fire-once replay."""
    counts = Counter()
    for ahead, across, timer in product((140, 200, 260, 320), lateral, (0, 3, 8)):
        def start():
            sim, me, _, unit, ledger = approach(name, across=across, ahead=ahead, timer=timer)
            unit.formation_index = (across // 20 + ahead // 20 + timer) % 13
            unit.expiration_timer = 200
            return sim, me, unit, ledger

        sim, me, unit, _ = start()
        ctx, track, hull, target = forecast(sim, me)
        xs, ys = threat_path(track, hull, planet=None)
        early, _ = first_contact(xs, ys, hull, track.contact(ctx.spec.shot_reach))
        old = judge_move([track], hull, ctx.spec.shot_reach, planet=None, shot=(0, ctx.weapon(1), 0, 0))
        new = guns.choose(ctx, False)
        for tick in range(1, guns.HORIZON + 1):
            step(sim, 0)
            if unit.weapon_timer == unit.weapon_wait:
                break
        else:
            counts["beyond"] += 1
            continue
        counts["attacks"] += 1
        counts["old_time"] += int(early == tick)
        counts["new_time"] += int(target.attack == tick)
        counts["near"] += int(abs(target.attack - tick) <= 1)
        sim, me, unit, ledger = start()
        kill = math.inf
        for i in range(1, tick):
            step(sim, 8 if i == 1 else 0)
            if unit.weapon_timer == unit.weapon_wait:
                break
            if not unit.currently_alive:
                if any(e.metadata.get("launched_crew_loss") and e.ability_name == name + "A1"
                       for e in ledger.events):
                    kill = i
                break
        counts["actual"] += int(math.isfinite(kill))
        for key, predicted in (("old", old.removed is not None), ("new", new is not None)):
            if predicted:
                counts[key + ("_true" if math.isfinite(kill) else "_false")] += 1
        counts["exact"] += int(new is not None and new.first == kill)
    return counts


class InterceptionTests(unittest.TestCase):
    def test_sample_of_formation_and_reload_grid(self):
        for name in ("Yehat", "Utwig"):
            counts = accuracy(name, (-40, 0, 40))
            self.assertEqual(counts["attacks"] + counts["beyond"], 36)
            self.assertGreater(counts["new_time"], counts["old_time"])
            self.assertGreater(counts["new_true"], counts["old_true"])

    def test_review_case_and_standoff_failure(self):
        sim, me, _, unit, _ = approach("Yehat")
        ctx, track, hull, target = forecast(sim, me)
        legacy = judge_move([track], hull, ctx.spec.shot_reach, planet=None, shot=(0, ctx.weapon(1), 0, 0))
        self.assertEqual(legacy.damage, 1)
        self.assertIsNone(legacy.removed)
        self.assertEqual(target.attack, 6)
        for tick in range(1, 7):
            step(sim, 0)
            self.assertEqual(unit.weapon_timer == 8, tick == 6)
        self.assertEqual(me.current_hp, 19)

    def test_save_the_payment_until_a_miss_in_either_slot(self):
        for name, kill, energy in (("Yehat", 3, 10), ("Utwig", 2, 1)):
            for player in (1, 2):
                with self.subTest(ship=name, player=player):
                    sim, me, _, unit, ledger = approach(name, player=player)
                    me.current_energy = energy
                    self.assertEqual(command(pilot(name, "control"), sim, player).mask & 24, 16)
                    p = pilot(name, "cover")
                    for tick in range(1, kill + 1):
                        ctx, _, _, target = forecast(sim, me)
                        plan = guns.choose(ctx, False)
                        self.assertEqual(plan.first, kill - tick + 1)
                        self.assertLess(plan.first, target.attack)
                        if tick == 2 and name == "Utwig":
                            self.assertEqual(len(ctx.view.friendly_a1_objects), 5)
                            self.assertEqual(len(list(guns.flying(ctx, None))), 6)
                        action = command(p, sim, player)
                        self.assertEqual(action.mask, 8 if tick == 1 else 0)
                        step(sim, action.mask, player)
                        self.assertEqual(unit.currently_alive, tick < kill)
                    self.assertEqual(me.current_energy, energy - me.a1_cost)
                    self.assertEqual([e.ability_name for e in ledger.events
                                      if e.metadata.get("launched_crew_loss")], [name + "A1"])

    def test_every_muzzle_after_a_turn_and_across_the_wrap(self):
        for name, count in (("Yehat", 2), ("Utwig", 6)):
            for heading in (0, 7, 31, 63):
                sim, me, _, _, ledger = approach(name)
                me.position = [2., 1.]
                me.heading, me.rotation = heading, heading * const.TURN_ANGLE
                me.velocity = [12., 9.]
                ctx, _, _, _ = forecast(sim, me)
                hull, _ = fly_move(ctx.spec, (ctx.me.velocity_forward, ctx.me.velocity_right), 1,
                                   lambda f: (const.TURN_ANGLE, False, True), planet=None, timing=ctx.timing)
                bolts = list(guns.volley(ctx, hull, 1))
                step(sim, 12)
                shots = [e.obj for e in ledger.events if e.event_type == events.EVENT_OBJECT_SPAWNED
                         and e.ability_name == name + "A1"]
                self.assertEqual((len(shots), len(bolts)), (count, count))
                for shot, bolt in zip(shots, bolts):
                    body = bolt.body(1, ctx.me.heading)
                    for actual, predicted in ((shot.previous_position, body.previous_position),
                                              (shot.position, body.position)):
                        for a, b in zip(wrapped_delta((2., 1.), actual), predicted):
                            self.assertAlmostEqual(a, b, places=4)

    def test_crossing_requires_reachable_turn_before_firing(self):
        # Keep the crossing five units inside the Yehat's left barrel.
        for name, across, fire, kill in (("Yehat", -29, 1, 3), ("Utwig", -110, 2, 3)):
            sim, me, _, unit, _ = approach(name, across=across)
            ctx, *_ = forecast(sim, me)
            self.assertIsNone(guns.choose(ctx, False))
            choice = guns.choose(ctx, True)
            self.assertEqual((choice.fire, choice.first), (fire, kill))
            p = pilot(name, "turn")
            for tick in range(1, kill + 1):
                action = command(p, sim)
                self.assertEqual(action.a1, tick == fire)
                step(sim, action.mask)
                if tick == fire:
                    self.assertEqual(me.rotation % 360, choice.nose % 360)
                self.assertEqual(unit.currently_alive, tick < kill)
            sim, me, *_ = approach(name, across=across)
            me.turn_timer = 4
            ctx, *_ = forecast(sim, me)
            self.assertIsNone(guns.choose(ctx, True))

    def test_reload_station_and_off_station_wait(self):
        for across, ahead, timer, expected in ((171, 0, 8, 8), (171, 0, 0, 1), (0, 140, 0, 3),
                                              (0, 140, 3, 5)):
            sim, me, _, unit, _ = approach(across=across, ahead=ahead, timer=timer)
            for tick in range(1, expected + 1):
                _, _, _, target = forecast(sim, me)
                self.assertEqual(target.attack, expected - tick + 1)
                step(sim, 0)
                self.assertEqual(unit.weapon_timer == 8, tick == expected)

    def test_retreat_changes_reach_even_with_same_stationary_estimate(self):
        for speed, expected in ((-30, 5), (30, math.inf)):
            sim, me, _, unit, _ = approach(ahead=200)
            me.velocity = [0., speed]
            _, track, _, target = forecast(sim, me)
            self.assertAlmostEqual(track.source.unit_attack_seconds * const.FPS, 5)
            self.assertEqual(target.attack, expected)
            for tick in range(1, guns.HORIZON + 1):
                step(sim, 0)
                if unit.weapon_timer == 8:
                    self.assertEqual(tick, expected)
                    break
            else:
                self.assertTrue(math.isinf(expected))

    def test_two_fighters_in_different_lanes(self):
        sim, me, enemy, first, ledger = approach()
        second = fighter(sim, enemy, x=3045.)
        second.position[1] = 2740.
        second.velocity = [0., 32.]
        p = pilot(me.name, "cover")
        self.assertEqual(command(p, sim).mask, 8)
        self.assertEqual(len(p.memory.values["intercept"].stopped), 2)
        step(sim, 8)
        step(sim, command(p, sim).mask)
        self.assertFalse(first.currently_alive or second.currently_alive)
        self.assertEqual(sum(bool(e.metadata.get("launched_crew_loss")) for e in ledger.events), 2)

    def test_passing_between_guns_and_return_with_no_laser(self):
        for name in ("Yehat", "Utwig"):
            sim, me, _, unit, _ = approach(name, home=True, timer=0)
            ctx, _, hull, target = forecast(sim, me)
            self.assertEqual(target.attack, 3)
            self.assertTrue(all(math.isinf(guns.contact(s, target, 0)) for s in guns.volley(ctx, hull, 1)))
            self.assertIsNone(guns.choose(ctx, False))
            for mask in (8, 0, 0):
                step(sim, mask)
            self.assertTrue(unit.currently_alive)
            self.assertEqual(me.current_hp, 19)
            # Use a clean observation without the previous laser and its
            # crew-loss fallback.
            sim, me, _, unit, _ = approach(name, home=True, timer=8)
            unit.expiration_timer = 2
            ctx = BaselineContext(ship_name=name, view=ObservationView(observe(sim)), memory=BaselineMemory())
            self.assertTrue(ctx.view.objects("enemy_non_a1")[0].heading_home)
            self.assertFalse(ctx.threats())
            self.assertIsNone(guns.choose(ctx, True))
            self.assertFalse(command(pilot(name, "cover"), sim).a2)

    def test_interception_on_attack_tick_is_too_late(self):
        sim, me, _, unit, ledger = approach(home=True, timer=0, ahead=190, across=16)
        ctx, _, hull, target = forecast(sim, me)
        self.assertEqual(min(guns.contact(s, target, 0) for s in guns.volley(ctx, hull, 1)), 1)
        self.assertEqual(target.attack, 1)
        self.assertIsNone(guns.choose(ctx, True))
        self.assertEqual(command(pilot("Utwig", "cover"), sim).mask & 24, 16)
        step(sim, 8)
        self.assertFalse(unit.currently_alive)
        self.assertEqual(me.current_hp, 19)
        self.assertTrue(any(e.ability_name == "KzerZaA2Laser" and e.target is me for e in ledger.events))

    def test_in_flight_expiry_and_launch_timer(self):
        for name, x in (("Yehat", 32), ("Utwig", 16)):
            for left in (1, 2):
                sim, me, _, unit, _ = approach(name, home=True, timer=4, ahead=200, across=x)
                me.action1_timer = 2
                shot = get_ability_class(name + "A1")(me)
                shot.position = [unit.position[0], 2890.]
                shot.velocity = [0., -shot.speed]
                shot.expiration_timer = left
                sim.world.add(shot)
                ctx, _, _, target = forecast(sim, me)
                bolt, = guns.flying(ctx, None)
                self.assertEqual(guns.contact(bolt, target, 0), 1 if left == 2 else math.inf)
                self.assertEqual(guns.choose(ctx, False) is None, left == 1)
                step(sim, 0)
                self.assertEqual(unit.currently_alive, left == 1)
            sim, me, *_ = approach(name)
            me.action1_timer = 1
            self.assertTrue(command(pilot(name, "cover"), sim).a1)

    def test_obstacle_and_failed_kill_fallback(self):
        for name in ("Yehat", "Utwig"):
            sim, me, _, unit, _ = approach(name)
            rock = Asteroid(me.resources, rng=me.rng)
            rock.position, rock.velocity = [3000., 2840.], [0., 0.]
            sim.world.add(rock)
            ctx, *_ = forecast(sim, me)
            self.assertIsNone(guns.choose(ctx, False))
            for mask in (8, 0, 0):
                step(sim, mask)
            self.assertTrue(unit.currently_alive)
            sim, me, _, unit, _ = approach(name)
            p = pilot(name, "cover")
            step(sim, command(p, sim).mask)
            unit.position, unit.weapon_timer = [3171., 3000.], 1
            action = command(p, sim)
            self.assertTrue(action.a2)
            step(sim, action.mask)
            self.assertEqual((unit.weapon_timer, me.current_hp), (8, 20))

    def test_other_fighter_cannon_and_legal_combinations(self):
        for name, battery, expected in (("Utwig", 1, 16), ("Yehat", 3, 16), ("Yehat", 4, 24)):
            for threat in ("fighter", "blast"):
                sim, me, enemy, _, ledger = approach(name)
                me.current_energy = battery
                if threat == "fighter":
                    fighter(sim, enemy, timer=1)
                else:
                    cannon(sim, enemy)
                action = command(pilot(name, "turn"), sim)
                self.assertEqual(action.mask & 24, expected)
                step(sim, action.mask)
                self.assertEqual(me.current_hp, 20)
                commits = [e.action for e in ledger.events if e.event_type == events.EVENT_ACTION_USED]
                self.assertEqual(commits, ["A1", "A2"] if expected == 24 else ["A2"])

    def test_omitted_attack_confusion_and_perception_delay(self):
        sim, me, *_ = approach(delay=2)
        for _ in range(2):
            self.assertFalse(command(pilot(me.name, "turn"), sim).mask & 24)
            step(sim, 0)
        self.assertTrue(ObservationView(observe(sim)).enemy_objects)
        sim, me, *_ = approach()
        for index in (OMITTED_ATTACK_INDEX, STATUS_INPUTS_INDEX):
            values = observe(sim).copy()
            values[index] = 2 / const.FPS
            action = action_for_index(pilot(me.name, "cover").decide(values))
            self.assertEqual(action.mask & 24, 16)

    def test_free_volley_before_second_fighter_and_paid_empty_shield(self):
        sim, me, enemy, _, _ = approach()
        fighter(sim, enemy, timer=3)
        me.current_energy = 1
        self.assertEqual(command(pilot("Utwig", "turn"), sim).mask & 24, 16)
        p = pilot("Utwig", "window")
        self.assertEqual(command(p, sim).mask, 8)
        step(sim, 8)
        for _ in range(2):
            action = command(p, sim)
            self.assertEqual(action.mask & 24, 16)
            step(sim, action.mask)
        self.assertEqual((me.current_hp, me.current_energy, me._pending_shield_energy), (20, 0, 1))


class TransferTests(unittest.TestCase):
    @staticmethod
    def unit(sim, enemy, name, position, speed):
        obj = get_ability_class(name)(enemy)
        obj.position, obj.velocity = list(position), [0., speed]
        obj.rotation = 180.
        if name == "OrzA3":
            obj.mode = obj.OUTBOUND
        if name == "KzerZaA2":
            obj.mode = obj.RETURNING
            obj.expiration_timer = 100
        sim.world.add(obj)
        sim._update_tracking_lists()
        return obj

    def test_bolts_do_not_assume_one_hit_always_stops_a_unit(self):
        for enemy_name, name, speed, hp in (("Orz", "OrzA3", 32, 2), ("Chenjesu", "ChenjesuA2", 32, 1),
                                            ("Vux", "VuxA2", 25, 0), ("Earthling", "EarthlingA1", 40, 0)):
            sim, me, enemy, _ = battle("Utwig", opponent=enemy_name)
            obj = self.unit(sim, enemy, name, (3016., 2740.), speed)
            ctx, *_ = forecast(sim, me)
            choice = guns.choose(ctx, False)
            self.assertEqual(choice.fire, 1)
            if name == "OrzA3":
                self.assertEqual((choice.hits, choice.stopped), (1, ()))
            # Exercise the real volley, independent of the shield decision.
            step(sim, 8)
            step(sim, 0)
            self.assertEqual(obj.current_hp, hp)
            self.assertEqual(obj.currently_alive, hp > 0)

    def test_limpet_selection_follows_opponent_and_drops_the_old_plan(self):
        sim, me, enemy, _ = battle("Utwig", opponent="Vux")
        self.unit(sim, enemy, "VuxA2", (3016., 2740.), 25)
        p = pilot(me.name, "limpets")
        self.assertEqual(command(p, sim).mask, 8)
        self.assertIn("intercept", p.memory.values)
        self.assertFalse(command(pilot(me.name, "control"), sim).a1)
        sim, *_ = approach()
        self.assertEqual(command(p, sim), command(pilot(me.name, "control"), sim))
        self.assertNotIn("intercept", p.memory.values)
        self.assertEqual(command(pilot(me.name, "turn"), sim).mask, 8)

    def test_point_defense_against_units_and_destroyable_projectile(self):
        for enemy_name, name in (("Orz", "OrzA3"), ("Chenjesu", "ChenjesuA2"), ("Vux", "VuxA2"),
                                 ("KzerZa", "KzerZaA2"), ("Earthling", "EarthlingA1")):
            sim, me, enemy, ledger = battle("Earthling", opponent=enemy_name)
            obj = self.unit(sim, enemy, name, (3000., 2650.), 0)
            hp = obj.current_hp
            self.assertFalse(command(pilot(me.name, "control"), sim).a2)
            action = command(pilot(me.name, "point"), sim)
            self.assertTrue(action.a2)
            step(sim, action.mask)
            self.assertEqual(obj.current_hp, hp - 1)
            self.assertEqual([e.action for e in ledger.events if e.event_type == events.EVENT_ACTION_USED],
                             ["A2"])

    def test_ledger_separates_each_fate_once(self):
        fates = ("intercepted", "recovered", "expired", "friendly_fire", "carrier_loss")
        for fate in fates:
            with self.subTest(fate=fate):
                sim, me, enemy, unit, _ = approach()
                watch = InterceptWatch(pilot(me.name, "control"))
                watch.tracker.on_step(sim)
                watch.step(sim)
                enemy.current_hp -= 1
                if fate == "expired":
                    unit.expiration_timer = 0
                elif fate == "recovered":
                    unit.mode = unit.RETURNING
                    unit.expiration_timer = 20
                    unit.position = [enemy.position[0], enemy.position[1]-75]
                elif fate == "friendly_fire":
                    self.unit(sim, enemy, "KzerZaA1", (2980., 2700.), 80)
                elif fate == "carrier_loss":
                    events.record_launched_crew_deployed(unit)
                    enemy.take_damage(100, source=get_ability_class("UtwigA1")(me))
                for mask in (8 if fate == "intercepted" else 0, 0):
                    step(sim, mask)
                    watch.tracker.on_step(sim)
                    watch.step(sim)
                self.assertEqual(watch.counts["deployed"], 1)
                self.assertEqual(watch.counts["still_away"], 0)
                self.assertEqual(watch.counts[fate], 1)
                self.assertEqual(sum(watch.counts[k] for k in fates), 1)
                self.assertEqual(enemy.current_hp == enemy.max_hp, fate == "recovered")

    def test_one_point_profile_keeps_paired_geometry_and_strength(self):
        for mine, theirs in arena.CELLS:
            def start(profile):
                match = defense_trials.match_for(SimpleNamespace(profile=profile), "Utwig", "KzerZa",
                                                 87110, "control", mine, theirs)
                return arena.new_arena_battle(match)[0]
            base, one = start("standard"), start("one")
            self.assertEqual((base.player1.current_energy, one.player1.current_energy), (10, 1))
            for x, y in ((base.player1, one.player1), (base.player2, one.player2)):
                self.assertEqual((x.current_hp, x.position, x.velocity, x.rotation),
                                 (y.current_hp, y.position, y.velocity, y.rotation))
