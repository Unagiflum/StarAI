import math
import unittest
from types import SimpleNamespace

from src.training.event_ledger import (
    DEBUFF_LIMPET,
    EVENT_BATTERY_CHANGED,
    EVENT_CREW_CHANGED,
    EVENT_DEBUFF_APPLIED,
    EVENT_OBJECT_HP_CHANGED,
    EVENT_OBJECT_REMOVED,
    EVENT_REBIRTH_COMPLETED,
    EVENT_SHIP_DIED,
    SURVIVING_SATELLITE_HP_KEY,
    BattleEventLedger,
    TrainingBattleEvent,
)
from src.training.harm import (
    HARM_DAMAGE_ENEMY,
    HARM_DAMAGE_TAKEN,
    HARM_KILL_ENEMY,
    HARM_OWN_DEATH,
    HarmTracker,
    harm_profile_for_name,
)


class FakeUtwig:
    """A Utwig whose shield is up, down or refilling as a test sets it."""

    name = "Utwig"

    def __init__(self, crew=20, energy=10):
        self.current_hp = crew
        self.limpets_attached = 0
        self.current_energy = energy
        self.shield_up = False
        self.pending = 0
        self.currently_alive = True

    def shield_lost_for_good(self):
        return self.current_energy < 1 and not self.shield_up and self.pending <= 0


def drain(target, delta, source=None):
    target.current_energy += delta
    return TrainingBattleEvent(
        frame_id=0,
        event_type=EVENT_BATTERY_CHANGED,
        owner=target,
        target=target,
        obj=source,
        magnitude=float(delta),
        metadata={"source": source} if source is not None else {},
    )


def ship(name, crew, *, limpets=0):
    return SimpleNamespace(name=name, current_hp=crew, limpets_attached=limpets)


def weapon(owner, name="Weapon"):
    return SimpleNamespace(name=name, parent=owner, type="projectile")


def crew_event(target, delta, source=None, **metadata):
    return TrainingBattleEvent(
        frame_id=0,
        event_type=EVENT_CREW_CHANGED,
        owner=target,
        target=target,
        obj=source,
        magnitude=float(delta),
        metadata={"source": source, **metadata} if source is not None else metadata,
    )


def died(target, source=None, *, satellites=()):
    metadata = {"source": source} if source is not None else {}
    if satellites:
        metadata[SURVIVING_SATELLITE_HP_KEY] = tuple(satellites)
    return TrainingBattleEvent(
        frame_id=0,
        event_type=EVENT_SHIP_DIED,
        owner=target,
        target=target,
        obj=source,
        metadata=metadata,
    )


def limpet(target, source):
    return TrainingBattleEvent(
        frame_id=0,
        event_type=EVENT_DEBUFF_APPLIED,
        owner=target,
        target=target,
        obj=source,
        metadata={"source": source, "debuff_type": DEBUFF_LIMPET},
    )


def satellite_damage(owner, damage, source):
    satellite = SimpleNamespace(name="ChmmrSatellite", parent=owner)
    return TrainingBattleEvent(
        frame_id=0,
        event_type=EVENT_OBJECT_HP_CHANGED,
        owner=owner,
        target=satellite,
        obj=source,
        magnitude=-float(damage),
        metadata={"source": source},
    )


def satellite_destroyed(owner, source):
    satellite = SimpleNamespace(name="ChmmrSatellite", parent=owner)
    return TrainingBattleEvent(
        frame_id=0,
        event_type=EVENT_OBJECT_REMOVED,
        owner=owner,
        obj=satellite,
        destroyed=True,
        metadata={"source": source},
    )


class Fight:
    """Feeds frames of events to a tracker for one trainee and opponent."""

    def __init__(self, trainee, enemy):
        self.trainee = trainee
        self.enemy = enemy
        self.tracker = HarmTracker()
        self.frame = 0

    def frame_of(self, *events):
        self.frame += 1
        # The tracker reads these attributes, as the arena supplies them.
        decision = SimpleNamespace(
            frame_id=self.frame,
            self_ship=self.trainee,
            enemy_ship=self.enemy,
            self_crew=self.trainee.current_hp,
            enemy_crew=self.enemy.current_hp,
            self_limpets=self.trainee.limpets_attached,
            enemy_limpets=self.enemy.limpets_attached,
        )
        for event in events:
            if event.event_type == EVENT_CREW_CHANGED:
                event.target.current_hp += event.magnitude
        return self.tracker.contributions(decision, SimpleNamespace(events=tuple(events)))

    def total(self, component):
        return self.tracker.totals[component]


class HarmFormulaTests(unittest.TestCase):
    def test_full_crew_damage_is_half_and_a_kill_is_whole_at_the_ship_scale(self):
        for name, crew in (("Arilou", 6), ("KohrAh", 42)):
            with self.subTest(name=name):
                profile = harm_profile_for_name(name)
                trainee = ship("Earthling", 18)
                enemy = ship(name, crew)
                fight = Fight(trainee, enemy)
                shot = weapon(trainee)
                fight.frame_of(crew_event(enemy, -crew, shot), died(enemy, shot))
                self.assertAlmostEqual(
                    fight.total(HARM_DAMAGE_ENEMY), 0.5 * profile.scale
                )
                self.assertAlmostEqual(fight.total(HARM_KILL_ENEMY), profile.scale)
        self.assertAlmostEqual(harm_profile_for_name("KohrAh").scale, 1.0)
        self.assertAlmostEqual(
            harm_profile_for_name("Arilou").scale, math.sqrt(16 / 30)
        )

    def test_chmmr_with_satellites(self):
        trainee = ship("Earthling", 18)
        enemy = ship("Chmmr", 42)
        fight = Fight(trainee, enemy)
        shot = weapon(trainee)
        fight.frame_of(
            satellite_damage(enemy, 30, shot),
            *(satellite_destroyed(enemy, shot) for _ in range(3)),
        )
        fight.frame_of(crew_event(enemy, -42, shot), died(enemy, shot))

        # (0.5 crew + 0.5 satellites) / 2, and (1 ship + 3/3 satellites) / 2.
        self.assertAlmostEqual(fight.total(HARM_DAMAGE_ENEMY), 0.5)
        self.assertAlmostEqual(fight.total(HARM_KILL_ENEMY), 1.0)

    def test_a_chmmr_kill_is_worth_a_kohrah_kill_by_any_route(self):
        kohrah = harm_profile_for_name("KohrAh")
        kohrah_total = kohrah.crew_damage(kohrah.normal_crew) + kohrah.ship_kill()
        routes = {
            "satellites untouched": ((), (10, 10, 10)),
            "satellites first": (
                (
                    lambda enemy, shot: satellite_damage(enemy, 30, shot),
                    *(lambda enemy, shot: satellite_destroyed(enemy, shot),) * 3,
                ),
                (),
            ),
            "one destroyed, one damaged": (
                (
                    lambda enemy, shot: satellite_damage(enemy, 14, shot),
                    lambda enemy, shot: satellite_destroyed(enemy, shot),
                ),
                (6, 10),
            ),
        }
        for route, (before, surviving) in routes.items():
            with self.subTest(route=route):
                trainee = ship("Earthling", 18)
                enemy = ship("Chmmr", 42)
                fight = Fight(trainee, enemy)
                shot = weapon(trainee)
                fight.frame_of(*(make(enemy, shot) for make in before))
                found = fight.frame_of(
                    crew_event(enemy, -42, shot),
                    died(enemy, shot, satellites=surviving),
                )
                self.assertAlmostEqual(fight.total(HARM_DAMAGE_ENEMY), 0.5)
                self.assertAlmostEqual(fight.total(HARM_KILL_ENEMY), 1.0)
                self.assertAlmostEqual(
                    fight.total(HARM_DAMAGE_ENEMY) + fight.total(HARM_KILL_ENEMY),
                    kohrah_total,
                )
                self.assertTrue(all(effect.relocate for effect in found))

    def test_satellite_events_after_the_chmmr_dies_count_for_nothing(self):
        trainee = ship("Earthling", 18)
        enemy = ship("Chmmr", 42)
        fight = Fight(trainee, enemy)
        shot = weapon(trainee)
        fight.frame_of(
            crew_event(enemy, -42, shot),
            died(enemy, shot, satellites=(10, 10, 10)),
            satellite_damage(enemy, 10, shot),
            satellite_destroyed(enemy, shot),
        )
        fight.frame_of(satellite_damage(enemy, 20, shot))

        self.assertAlmostEqual(fight.total(HARM_DAMAGE_ENEMY), 0.5)
        self.assertAlmostEqual(fight.total(HARM_KILL_ENEMY), 1.0)

    def test_a_chmmr_death_the_trainee_did_not_cause_credits_no_satellites(self):
        trainee = ship("Earthling", 18)
        enemy = ship("Chmmr", 42)
        fight = Fight(trainee, enemy)
        planet = SimpleNamespace(name="Planet")
        fight.frame_of(
            crew_event(enemy, -42, planet),
            died(enemy, planet, satellites=(10, 10, 10)),
        )
        fight.frame_of(satellite_destroyed(enemy, weapon(trainee)))

        self.assertAlmostEqual(fight.total(HARM_DAMAGE_ENEMY), 0.0)
        self.assertAlmostEqual(fight.total(HARM_KILL_ENEMY), 0.0)

    def test_a_limpet_on_a_chmmr_is_worth_a_limpet_on_a_kohrah(self):
        totals = {}
        for name in ("Chmmr", "KohrAh"):
            vux = ship("Vux", 20)
            enemy = ship(name, 42)
            fight = Fight(vux, enemy)
            fight.frame_of(limpet(enemy, weapon(vux)))
            totals[name] = fight.total(HARM_DAMAGE_ENEMY)
        self.assertAlmostEqual(totals["Chmmr"], 0.25)
        self.assertAlmostEqual(totals["KohrAh"], 0.25)

    def test_vux_limpets_prepay_the_chmmr_hull_without_reducing_satellites(self):
        vux = ship("Vux", 20)
        enemy = ship("Chmmr", 42)
        fight = Fight(vux, enemy)
        shot = weapon(vux)
        fight.frame_of(
            satellite_damage(enemy, 30, shot),
            *(satellite_destroyed(enemy, shot) for _ in range(3)),
            *(limpet(enemy, shot) for _ in range(3)),
        )
        fight.frame_of(crew_event(enemy, -42, shot), died(enemy, shot))

        self.assertAlmostEqual(fight.total(HARM_DAMAGE_ENEMY), 1.0 / 2 + 0.4375)
        self.assertAlmostEqual(fight.total(HARM_KILL_ENEMY), 1.0 - 0.4375)

    def test_limpet_series_continues_from_limpets_already_attached(self):
        vux = ship("Vux", 20)
        enemy = ship("KohrAh", 42, limpets=2)
        fight = Fight(vux, enemy)
        fight.frame_of(limpet(enemy, weapon(vux)))

        self.assertAlmostEqual(fight.total(HARM_DAMAGE_ENEMY), 0.25 * 0.5**2)
        fight.frame_of(died(enemy, weapon(vux)))
        self.assertAlmostEqual(fight.total(HARM_KILL_ENEMY), 1 - 0.4375)

    def test_limpet_advances_are_settled_on_both_sides_even_with_disarm_or_rebirth(self):
        for name in ("Spathi", "Utwig", "Pkunk"):
            with self.subTest(name=name):
                vux = ship("Vux", 20)
                profile = harm_profile_for_name(name)
                enemy = FakeUtwig() if name == "Utwig" else ship(name, profile.normal_crew)
                shot = weapon(vux)
                for mine in (True, False):
                    fight = Fight(enemy, vux) if mine else Fight(vux, enemy)
                    damage = HARM_DAMAGE_TAKEN if mine else HARM_DAMAGE_ENEMY
                    kill = HARM_OWN_DEATH if mine else HARM_KILL_ENEMY
                    fight.frame_of(*(limpet(enemy, shot) for _ in range(6)))
                    if name == "Utwig":
                        fight.frame_of(drain(enemy, -enemy.current_energy))
                    fight.frame_of(died(enemy, shot))
                    self.assertGreaterEqual(fight.total(kill), 0)
                    self.assertAlmostEqual(fight.total(damage) + fight.total(kill),
                                           profile.scale * profile.life_factor)
                    if name == "Pkunk":
                        fight.frame_of(TrainingBattleEvent(
                            frame_id=0, event_type=EVENT_REBIRTH_COMPLETED, owner=enemy, target=enemy
                        ))
                        fight.frame_of(died(enemy, shot))
                        self.assertAlmostEqual(fight.total(damage) + fight.total(kill), profile.scale)
                    if name == "Utwig":
                        enemy = FakeUtwig()

    def test_pkunk_damage_and_deaths_are_halved_and_each_life_counts_afresh(self):
        trainee = ship("Earthling", 18)
        enemy = ship("Pkunk", 8)
        scale = harm_profile_for_name("Pkunk").scale
        fight = Fight(trainee, enemy)
        shot = weapon(trainee)
        fight.frame_of(crew_event(enemy, -8, shot), died(enemy, shot))
        self.assertAlmostEqual(fight.total(HARM_DAMAGE_ENEMY), 0.25 * scale)
        self.assertAlmostEqual(fight.total(HARM_KILL_ENEMY), 0.5 * scale)

        enemy.current_hp = 8
        rebirth = TrainingBattleEvent(
            frame_id=0, event_type=EVENT_REBIRTH_COMPLETED, owner=enemy, target=enemy
        )
        fight.frame_of(rebirth)
        fight.frame_of(crew_event(enemy, -8, shot), died(enemy, shot))
        self.assertAlmostEqual(fight.total(HARM_DAMAGE_ENEMY), 0.5 * scale)
        self.assertAlmostEqual(fight.total(HARM_KILL_ENEMY), 1.0 * scale)

    def test_trainee_pkunk_is_tracked_per_life(self):
        trainee = ship("Pkunk", 8)
        enemy = ship("Earthling", 18)
        scale = harm_profile_for_name("Pkunk").scale
        fight = Fight(trainee, enemy)
        hit = weapon(enemy)
        fight.frame_of(crew_event(trainee, -8, hit), died(trainee, hit))
        trainee.current_hp = 8
        fight.frame_of(
            TrainingBattleEvent(
                frame_id=0,
                event_type=EVENT_REBIRTH_COMPLETED,
                owner=trainee,
                target=trainee,
            )
        )
        fight.frame_of(crew_event(trainee, -4, hit))

        # The refill is not a gain: 8 + 4 crew lost, halved.
        self.assertAlmostEqual(
            fight.total(HARM_DAMAGE_TAKEN), 0.5 * 0.5 * 12 / 8 * scale
        )
        self.assertAlmostEqual(fight.total(HARM_OWN_DEATH), 0.5 * scale)


class UtwigDisarmTests(unittest.TestCase):
    def setUp(self):
        self.scale = harm_profile_for_name("Utwig").scale

    def test_only_the_utwig_can_be_disarmed(self):
        for name in ("Yehat", "Chmmr", "Druuge"):
            self.assertEqual(harm_profile_for_name(name).disarm(), 0.0, name)
        profile = harm_profile_for_name("Utwig")
        self.assertAlmostEqual(profile.disarm(), 0.5 * self.scale)
        self.assertAlmostEqual(profile.ship_kill(), 0.5 * self.scale)

    def test_disarm_counts_once_from_any_cause_when_the_shield_cannot_recover(self):
        trainee, enemy = ship("Spathi", 30), FakeUtwig()
        fight = Fight(trainee, enemy)
        enemy.shield_up = True
        fight.frame_of(drain(enemy, -10, enemy))  # Its own shield's upkeep.
        self.assertEqual(fight.total(HARM_DAMAGE_ENEMY), 0.0)  # Shield still up.
        enemy.shield_up, enemy.pending = False, 3
        fight.frame_of()
        self.assertEqual(fight.total(HARM_DAMAGE_ENEMY), 0.0)  # Energy to come.
        enemy.pending = 0
        found = fight.frame_of()
        self.assertAlmostEqual(fight.total(HARM_DAMAGE_ENEMY), 0.5 * self.scale)
        self.assertEqual([c.relocate for c in found], [False])
        fight.frame_of()
        self.assertAlmostEqual(fight.total(HARM_DAMAGE_ENEMY), 0.5 * self.scale)
        shot = weapon(trainee)
        fight.frame_of(died(enemy, shot))
        # The kill pays its other half: s in all.
        self.assertAlmostEqual(fight.total(HARM_KILL_ENEMY), 0.5 * self.scale)

    def test_a_dogi_drain_goes_on_the_trainees_action(self):
        trainee, enemy = ship("Chenjesu", 36), FakeUtwig()
        fight = Fight(trainee, enemy)
        fight.frame_of()  # The tracker meets it armed.
        found = fight.frame_of(drain(enemy, -10, weapon(trainee, "ChenjesuA2")))
        self.assertEqual([(c.component, c.relocate) for c in found], [(HARM_DAMAGE_ENEMY, True)])

    def test_killing_an_armed_utwig_pays_the_whole_kill(self):
        trainee, enemy = ship("Spathi", 30), FakeUtwig()
        fight = Fight(trainee, enemy)
        fight.frame_of()
        fight.frame_of(died(enemy, weapon(trainee)))
        enemy.currently_alive, enemy.current_energy = False, 0
        fight.frame_of()
        self.assertAlmostEqual(fight.total(HARM_KILL_ENEMY), self.scale)
        self.assertEqual(fight.total(HARM_DAMAGE_ENEMY), 0.0)

    def test_a_death_the_trainee_did_not_cause_pays_no_disarm(self):
        trainee, enemy = ship("Spathi", 30), FakeUtwig()
        fight = Fight(trainee, enemy)
        fight.frame_of(died(enemy, SimpleNamespace(name="Planet", parent=None)))
        enemy.current_energy = 0
        fight.frame_of()
        self.assertEqual(fight.total(HARM_KILL_ENEMY) + fight.total(HARM_DAMAGE_ENEMY), 0.0)

    def test_a_utwig_disarmed_before_it_was_tracked_pays_nothing(self):
        trainee, enemy = ship("Spathi", 30), FakeUtwig(energy=0)
        fight = Fight(trainee, enemy)
        fight.frame_of()
        fight.frame_of(died(enemy, weapon(trainee)))
        self.assertEqual(fight.total(HARM_DAMAGE_ENEMY), 0.0)
        self.assertAlmostEqual(fight.total(HARM_KILL_ENEMY), 0.5 * self.scale)

    def test_a_utwig_trainee_takes_its_disarm(self):
        trainee, enemy = FakeUtwig(), ship("Spathi", 30)
        fight = Fight(trainee, enemy)
        fight.frame_of()  # The tracker meets it armed.
        found = fight.frame_of(drain(trainee, -10, weapon(trainee, "UtwigA2")))
        self.assertEqual([(c.component, c.relocate) for c in found], [(HARM_DAMAGE_TAKEN, True)])
        self.assertAlmostEqual(fight.total(HARM_DAMAGE_TAKEN), 0.5 * self.scale)
        fight.frame_of(died(trainee, weapon(enemy)))
        self.assertAlmostEqual(fight.total(HARM_OWN_DEATH), 0.5 * self.scale)

        armed = Fight(FakeUtwig(), ship("Spathi", 30))
        armed.frame_of(died(armed.trainee, weapon(armed.enemy)))
        self.assertAlmostEqual(armed.total(HARM_OWN_DEATH), self.scale)


class OpponentCrewTests(unittest.TestCase):
    def test_mycon_healing_reverses_credit_and_later_hits_can_earn_it_again(self):
        trainee = ship("Earthling", 18)
        mycon = ship("Mycon", 20)
        scale = harm_profile_for_name("Mycon").scale
        fight = Fight(trainee, mycon)
        shot = weapon(trainee)
        planet = SimpleNamespace(name="Planet")
        per_crew = 0.5 * scale / 20

        steps = (
            (crew_event(mycon, -8, shot), 8),
            (crew_event(mycon, 6, weapon(mycon, "MyconHeal")), -6),
            (crew_event(mycon, -10, shot), 10),
            (crew_event(mycon, -3, planet), 0),
            (crew_event(mycon, -5, shot), 5),
        )
        for event, credited in steps:
            found = fight.frame_of(event)
            self.assertAlmostEqual(
                sum(item.amount for item in found), credited * per_crew
            )
        self.assertAlmostEqual(fight.total(HARM_DAMAGE_ENEMY), 17 * per_crew)

    def test_healing_restores_latest_levels_and_never_transfers_credit_to_a_planet(self):
        trainee, enemy = ship("Earthling", 18), ship("Mycon", 20)
        fight = Fight(trainee, enemy)
        shot, planet = weapon(trainee), SimpleNamespace(name="Planet")
        one = harm_profile_for_name("Mycon").crew_damage(1)
        fight.frame_of(crew_event(enemy, -4, shot), crew_event(enemy, -3, planet))
        self.assertEqual(fight.frame_of(crew_event(enemy, 2)), [])
        refund, = fight.frame_of(crew_event(enemy, 3))
        self.assertFalse(refund.relocate)
        self.assertAlmostEqual(refund.amount, -2 * one)
        fight.frame_of(crew_event(enemy, 2), crew_event(enemy, -5, planet))
        self.assertAlmostEqual(fight.total(HARM_DAMAGE_ENEMY), 0)
        fight.frame_of(crew_event(enemy, -3, shot), crew_event(enemy, 2))
        self.assertAlmostEqual(fight.total(HARM_DAMAGE_ENEMY), one)

    def test_repeated_pod_pickups_and_losses_above_entry_do_not_pay(self):
        trainee, enemy = ship("Earthling", 18), ship("Syreen", 3)
        fight = Fight(trainee, enemy)
        shot = weapon(trainee)
        for _ in range(4):
            fight.frame_of(crew_event(enemy, 4), crew_event(enemy, -6, shot))
            self.assertAlmostEqual(fight.total(HARM_DAMAGE_ENEMY),
                                   harm_profile_for_name("Syreen").crew_damage(2))
            fight.frame_of(crew_event(enemy, 2))
            self.assertAlmostEqual(fight.total(HARM_DAMAGE_ENEMY), 0.0)

    def test_replacement_is_not_charged_for_a_previous_attackers_recovered_damage(self):
        trainee, enemy = ship("Earthling", 18), ship("Mycon", 20)
        fight = Fight(trainee, enemy)
        fight.frame_of(crew_event(enemy, -6, weapon(trainee)))
        fight.trainee = ship("Earthling", 18)
        self.assertEqual(fight.frame_of(crew_event(enemy, 6)), [])
        fight.frame_of(crew_event(enemy, -1, weapon(fight.trainee)))
        self.assertAlmostEqual(fight.total(HARM_DAMAGE_ENEMY),
                               harm_profile_for_name("Mycon").crew_damage(7))

    def test_ship_that_cannot_gain_crew_is_credited_its_plain_damage(self):
        trainee = ship("Earthling", 18)
        enemy = ship("Spathi", 30)
        fight = Fight(trainee, enemy)
        shot = weapon(trainee)
        for damage in (3, 7, 5):
            fight.frame_of(crew_event(enemy, -damage, shot))
        scale = harm_profile_for_name("Spathi").scale
        self.assertAlmostEqual(
            fight.total(HARM_DAMAGE_ENEMY), 0.5 * scale * 15 / 30
        )

    def test_losses_the_trainee_did_not_cause_earn_nothing(self):
        trainee = ship("Earthling", 18)
        enemy = ship("Druuge", 14)
        fight = Fight(trainee, enemy)
        planet = SimpleNamespace(name="Planet")
        burn = weapon(enemy, "DruugeA2")
        fight.frame_of(crew_event(enemy, -2, planet), crew_event(enemy, -1, burn))
        fight.frame_of(crew_event(enemy, -11, planet), died(enemy, planet))

        self.assertEqual(fight.total(HARM_DAMAGE_ENEMY), 0.0)
        self.assertEqual(fight.total(HARM_KILL_ENEMY), 0.0)

    def test_no_kill_credit_for_druuge_or_shofixti_self_harm(self):
        trainee = ship("Earthling", 18)
        for name, ability in (("Druuge", "DruugeA2"), ("Shofixti", "ShofixtiA2")):
            with self.subTest(name=name):
                enemy = ship(name, 6)
                fight = Fight(trainee, enemy)
                own = weapon(enemy, ability)
                fight.frame_of(crew_event(enemy, -6, own), died(enemy, own))
                self.assertEqual(fight.total(HARM_KILL_ENEMY), 0.0)

    def test_trainee_destroyed_enemy_fighters_count_as_crew_damage(self):
        trainee = ship("Earthling", 18)
        kzer = ship("KzerZa", 42)
        fight = Fight(trainee, kzer)
        fighter = weapon(kzer, "KzerZaA2")
        # Launching moves crew aboard into the fighter without an event.
        kzer.current_hp -= 2
        fight.frame_of(
            crew_event(kzer, -1, weapon(trainee), launched_crew_loss=True,
                       launched_unit=fighter),
        )
        scale = harm_profile_for_name("KzerZa").scale
        self.assertAlmostEqual(fight.total(HARM_DAMAGE_ENEMY), 0.5 * scale / 42)


class CarrierDeathTests(unittest.TestCase):
    def test_blast_and_parent_cleanup_settle_each_unit_once(self):
        from src.training.baseline import arena, deployment

        for name in ("KzerZa", "Orz"):
            for side in (1, 2):
                for outside in (True, False):
                    with self.subTest(name=name, side=side, outside=outside):
                        names = (name, "Shofixti") if side == 1 else ("Shofixti", name)
                        sim, ledger = arena.new_arena_battle(arena.ArenaMatch(*names, seed=1))
                        ships = [sim.player1, sim.player2]
                        ship, foe = ships[side - 1], ships[2 - side]
                        sim.world.objects[:] = ships
                        for i, target in enumerate(ships):
                            target.position = [3000.0 + i * 140, 3000.0]
                            target.previous_position = target.position.copy()
                            target.velocity = [0.0, 0.0]
                            target.planet = None
                        ship.current_hp = 5
                        ship.current_energy = ship.max_energy
                        foe.shofixti_arming_stage = foe.ARMED
                        watch = deployment.PressureWatch()
                        watch.snapshot(sim)
                        plan = ship.plan_action2() if name == "KzerZa" else ship.plan_action3()
                        units = ship.commit_action(plan).spawned_objects
                        self.assertEqual(len(units), 2 if name == "KzerZa" else 1)
                        for i, unit in enumerate(units):
                            unit.position = [3050.0, (4000.0 if outside else 3100.0) + i * 60]
                            unit.previous_position = unit.position.copy()
                            sim.world.add(unit)
                        sim.step(actions={3 - side: {"action2": True}})
                        watch.observe(sim)
                        deaths = [e for e in ledger.events
                                  if e.target is ship and e.event_type == EVENT_SHIP_DIED]
                        self.assertEqual(len(deaths), 1)
                        profile = harm_profile_for_name(name)
                        totals = watch.harm.totals
                        kill = HARM_OWN_DEATH if side == 1 else HARM_KILL_ENEMY
                        damage = HARM_DAMAGE_TAKEN if side == 1 else HARM_DAMAGE_ENEMY
                        self.assertAlmostEqual(totals[kill], profile.ship_kill())
                        self.assertAlmostEqual(totals[damage], profile.crew_damage(5))


class TraineeCrewLevelTests(unittest.TestCase):
    def test_syreen_example_nets_to_the_real_crew_change(self):
        syreen = ship("Syreen", 12)
        enemy = ship("Earthling", 18)
        fight = Fight(syreen, enemy)
        pod = weapon(enemy, "SyreenCrew")
        hit = weapon(enemy)
        for delta in (8, -5, 5, 2, -9):
            fight.frame_of(crew_event(syreen, delta, pod if delta > 0 else hit))
        scale = harm_profile_for_name("Syreen").scale

        # Net gain of 1 crew: a credit of 1 crew.
        self.assertAlmostEqual(fight.total(HARM_DAMAGE_TAKEN), -0.5 * scale / 12)

    def test_launched_crew_costs_nothing_until_lost_for_good(self):
        kzer = ship("KzerZa", 42)
        enemy = ship("Earthling", 18)
        fight = Fight(kzer, enemy)
        fighter = weapon(kzer, "KzerZaA2")
        asteroid = SimpleNamespace(name="Asteroid")
        fight.frame_of(
            crew_event(kzer, -1, fighter, launched_crew_escrow_debit=True)
        )
        fight.frame_of(
            crew_event(kzer, 1, fighter, launched_crew_escrow_refund=True)
        )
        self.assertEqual(fight.total(HARM_DAMAGE_TAKEN), 0.0)

        found = fight.frame_of(
            crew_event(kzer, -1, asteroid, launched_crew_loss=True,
                       launched_unit=fighter)
        )
        scale = harm_profile_for_name("KzerZa").scale
        self.assertAlmostEqual(fight.total(HARM_DAMAGE_TAKEN), 0.5 * scale / 42)
        self.assertFalse(found[0].relocate)

    def test_self_inflicted_losses_are_penalised_at_their_origin(self):
        druuge = ship("Druuge", 14)
        enemy = ship("Earthling", 18)
        fight = Fight(druuge, enemy)
        found = fight.frame_of(crew_event(druuge, -1, weapon(druuge, "DruugeA2")))

        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].component, HARM_DAMAGE_TAKEN)
        self.assertGreater(found[0].amount, 0.0)
        self.assertTrue(found[0].relocate)

    def test_own_satellites_and_death_count_toward_the_penalties(self):
        chmmr = ship("Chmmr", 42)
        enemy = ship("Earthling", 18)
        fight = Fight(chmmr, enemy)
        hit = weapon(enemy)
        fight.frame_of(
            satellite_damage(chmmr, 30, hit),
            *(satellite_destroyed(chmmr, hit) for _ in range(3)),
        )
        fight.frame_of(crew_event(chmmr, -42, hit), died(chmmr, hit))

        self.assertAlmostEqual(fight.total(HARM_DAMAGE_TAKEN), 0.5)
        self.assertAlmostEqual(fight.total(HARM_OWN_DEATH), 1.0)

    def test_own_surviving_satellites_are_lost_with_the_chmmr(self):
        chmmr = ship("Chmmr", 42)
        enemy = ship("Earthling", 18)
        fight = Fight(chmmr, enemy)
        hit = weapon(enemy)
        fight.frame_of(satellite_destroyed(chmmr, hit))
        fight.frame_of(
            crew_event(chmmr, -42, hit),
            died(chmmr, hit, satellites=(10, 10)),
        )

        # Crew 0.25, the two survivors' 20 of 30 HP, and all three kills.
        self.assertAlmostEqual(
            fight.total(HARM_DAMAGE_TAKEN), 0.25 + 0.25 * 20 / 30
        )
        self.assertAlmostEqual(fight.total(HARM_OWN_DEATH), 1.0)

    def test_the_ledger_records_surviving_satellite_hp_on_a_death(self):
        satellites = (
            SimpleNamespace(name="ChmmrSatellite", current_hp=7, currently_alive=True),
            SimpleNamespace(name="ChmmrSatellite", current_hp=0, currently_alive=False),
            SimpleNamespace(name="ChmmrSatellite", current_hp=10, currently_alive=True),
        )
        chmmr = SimpleNamespace(name="Chmmr", current_hp=0, satellites=satellites)
        ledger = BattleEventLedger()
        ledger.record_crew_changed(chmmr, -3, source=weapon(ship("Earthling", 18)))

        deaths = [e for e in ledger.events if e.event_type == EVENT_SHIP_DIED]
        self.assertEqual(len(deaths), 1)
        self.assertEqual(
            deaths[0].metadata[SURVIVING_SATELLITE_HP_KEY], (7.0, 10.0)
        )


if __name__ == "__main__":
    unittest.main()
