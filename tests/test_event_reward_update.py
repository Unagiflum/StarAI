import os
import unittest
from types import SimpleNamespace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

pygame.init()
pygame.display.set_mode((1, 1))

import src.const as const
from src.Battle import collision_responses
from src.Objects.Ships.Chenjesu.A1.ChenjesuA1 import ChenjesuA1Shard
from src.Objects.Ships.Chmmr.A3.ChmmrSatellite import ChmmrSatellite
from src.Objects.Ships.Chmmr.A3.ChmmrSatelliteLaser import ChmmrSatelliteLaser
from src.Objects.Ships.KzerZa.A2.KzerZaA2 import KzerZaA2
from src.Objects.Ships.registry import create_ship
from src.Objects.Ships.registry import create_ability
from src.Objects.Ships.catalog import ABILITIES_DATA
from src.audio import NullAudioService
from src.training import event_ledger
from src.training.causal_credit import (
    AbilityRewardCredit,
    ORIGIN_KIND_AUTONOMOUS_FIRE,
    ORIGIN_KIND_BOARDING,
    ORIGIN_KIND_LAUNCH,
    ORIGIN_KIND_PRESS,
    ORIGIN_KIND_RELEASE,
    RewardOrigin,
    boarding_reward_credit_for,
    full_weight_credit,
    reward_credit_for,
)


class CausalCreditContractTests(unittest.TestCase):

    def test_weighted_origins_validate_identity_and_sum(self):
        credit = AbilityRewardCredit(
            "trajectory",
            (
                RewardOrigin("trajectory", 5, 0.5, "press"),
                RewardOrigin("trajectory", 8, 0.5, "release"),
            ),
        )
        self.assertEqual([origin.frame_index for origin in credit.origins], [5, 8])
        with self.assertRaises(ValueError):
            AbilityRewardCredit(
                "trajectory",
                (RewardOrigin("trajectory", 5, 0.75, "press"),),
            )
        with self.assertRaises(ValueError):
            RewardOrigin("trajectory", 5, float("nan"), "press")

    def test_committed_trainee_action_binds_origin_but_opponent_action_does_not(self):
        trainee = SimpleNamespace()
        opponent = SimpleNamespace()
        trainee_obj = SimpleNamespace()
        opponent_obj = SimpleNamespace()
        ledger = event_ledger.BattleEventLedger()
        ledger.start_reward_trajectory(trainee, trajectory_id="trajectory")
        ledger.begin_decision(trainee, 17, 9)

        ledger.bind_committed_action(trainee, 1, (trainee_obj,))
        ledger.bind_committed_action(opponent, 1, (opponent_obj,))

        credit = reward_credit_for(trainee_obj)
        self.assertEqual(credit.trajectory_id, "trajectory")
        self.assertEqual(credit.origins[0].frame_index, 17)
        self.assertEqual(credit.origins[0].kind, ORIGIN_KIND_PRESS)
        self.assertIsNone(reward_credit_for(opponent_obj))

    def test_detached_derived_object_retains_inherited_credit(self):
        source = SimpleNamespace()
        child = SimpleNamespace(parent=source)
        credit = full_weight_credit("trajectory", 4, kind=ORIGIN_KIND_LAUNCH)
        event_ledger.bind_reward_credit(source, credit)
        event_ledger.inherit_credit(child, source)
        child.parent = None
        self.assertIs(reward_credit_for(child), credit)

    def test_credited_derived_object_gets_its_own_later_spawn_stamp(self):
        trainee = SimpleNamespace()
        fighter = SimpleNamespace(parent=trainee)
        child = SimpleNamespace(
            name="KzerZaA2Laser",
            type="laser",
            parent=fighter,
        )
        ledger = event_ledger.BattleEventLedger()
        ledger.start_reward_trajectory(trainee, trajectory_id="trajectory")
        ledger.begin_decision(trainee, 1, 0)
        ledger.bind_committed_action(trainee, 2, (fighter,))
        event_ledger.inherit_credit(child, fighter)

        ledger.current_frame = 2
        ledger.record_object_spawned(child)

        self.assertEqual(event_ledger.spawn_stamp_for(fighter), (1, 1))
        self.assertEqual(event_ledger.spawn_stamp_for(child), (2, 2))

    def test_closed_origin_is_rejected_and_diagnosed(self):
        trainee = SimpleNamespace()
        source = SimpleNamespace(name="TestAbility")
        ledger = event_ledger.BattleEventLedger()
        ledger.start_reward_trajectory(trainee, trajectory_id="trajectory")
        event_ledger.bind_reward_credit(
            source,
            full_weight_credit("trajectory", 1),
        )
        event = ledger.record_debuff_applied(
            SimpleNamespace(),
            event_ledger.DEBUFF_DOGI_DRAIN,
            source=source,
        )
        ledger.close_reward_trajectory()
        self.assertIsNone(
            ledger.resolve_event_credit(event, component="Debuff enemy", expected=True)
        )
        self.assertEqual(ledger.diagnostics.closed_trajectory_rejections["TestAbility"], 1)


class BuiltInProvenanceTests(unittest.TestCase):
    def make_ship(self, name, player=1):
        ship = create_ship(name, player, audio_service=NullAudioService())
        ship.position = [1000.0, 1000.0]
        ship.previous_position = ship.position.copy()
        ship.velocity = [0.0, 0.0]
        ship.rotation = 0.0
        ship.heading = 0
        return ship

    def test_chenjesu_shards_inherit_crystal_press_origin(self):
        ship = self.make_ship("Chenjesu")
        ledger = event_ledger.BattleEventLedger()
        event_ledger.bind_ledger(ship, ledger)
        ledger.begin_decision(ship, 5, 8)
        crystal = ship.perform_action1()
        crystal.fragment()
        shards = crystal.drain_spawned_objects()

        self.assertTrue(shards)
        self.assertTrue(all(isinstance(shard, ChenjesuA1Shard) for shard in shards))
        self.assertTrue(all(reward_credit_for(shard) == reward_credit_for(crystal) for shard in shards))
        self.assertEqual(reward_credit_for(shards[0]).origins[0].kind, ORIGIN_KIND_PRESS)

    def test_real_launched_crew_actions_debit_and_recovery_refunds_escrow(self):
        for ship_name, action_number, expected_units in (
            ("KzerZa", 2, 2),
            ("Orz", 3, 1),
        ):
            with self.subTest(ship=ship_name):
                ship = self.make_ship(ship_name)
                ship.opponent = self.make_ship("Earthling", 2)
                ledger = event_ledger.BattleEventLedger()
                event_ledger.bind_ledger(ship, ledger)
                ledger.start_reward_trajectory(
                    ship,
                    trajectory_id="trajectory",
                )
                ledger.current_frame = 5
                ledger.begin_decision(
                    ship,
                    5,
                    8,
                    reward_mode="causal",
                )

                result = ship.commit_action(
                    ship._select_action_plan(action_number)
                )

                self.assertTrue(result.valid)
                self.assertEqual(len(result.spawned_objects), expected_units)
                debits = [
                    event
                    for event in ledger.events
                    if event.metadata.get("launched_crew_escrow_debit")
                ]
                self.assertEqual(len(debits), expected_units)
                self.assertTrue(all(event.magnitude == -1.0 for event in debits))

                unit = result.spawned_objects[0]
                unit.mode = unit.RETURNING
                ledger.current_frame = 6
                ledger.begin_decision(
                    ship,
                    6,
                    9,
                    reward_mode="causal",
                )
                unit.recover_with_parent()

                refund = ledger.events[-1]
                self.assertTrue(
                    refund.metadata.get("launched_crew_escrow_refund")
                )
                self.assertEqual(refund.magnitude, 1.0)

    def test_real_kzerza_fighter_marks_timer_expiration_loss(self):
        ship = self.make_ship("KzerZa")
        fighter = create_ability("KzerZaA2", ship)
        ledger = event_ledger.BattleEventLedger()
        for obj in (ship, fighter):
            event_ledger.bind_ledger(obj, ledger)
        ledger.current_frame = 6
        fighter.expiration_timer = 0

        self.assertFalse(fighter.update())

        crew_loss = next(
            event
            for event in ledger.events
            if event.event_type == event_ledger.EVENT_CREW_CHANGED
        )
        self.assertEqual(
            crew_loss.metadata["launched_crew_loss_reason"],
            event_ledger.LAUNCHED_CREW_LOSS_TIMER_EXPIRATION,
        )

    def test_real_hostile_marine_death_records_half_crew_credit(self):
        trainee = self.make_ship("Earthling", player=1)
        enemy = self.make_ship("Orz", player=2)
        trainee.opponent = enemy
        enemy.opponent = trainee
        marine = create_ability("OrzA3", enemy)
        marine.mode = marine.OUTBOUND
        ledger = event_ledger.BattleEventLedger()
        for obj in (trainee, enemy, marine):
            event_ledger.bind_ledger(obj, ledger)
        ledger.start_reward_trajectory(trainee, trajectory_id="trajectory")
        ledger.current_frame = 7
        ledger.begin_decision(trainee, 7, 0, reward_mode="causal")

        marine.handle_ship_contact(trainee)

        credit = boarding_reward_credit_for(marine)
        self.assertIsNotNone(credit)
        self.assertEqual(
            [(origin.frame_index, origin.kind) for origin in credit.origins],
            [(7, ORIGIN_KIND_BOARDING)],
        )

        ledger.current_frame = 8
        ledger.begin_decision(trainee, 8, 0, reward_mode="causal")
        marine.rng = SimpleNamespace(randrange=lambda _limit: 0)
        marine.boarding_timer = 1
        self.assertFalse(marine.update())

        crew_losses = [
            event
            for event in ledger.events
            if event.event_type == event_ledger.EVENT_CREW_CHANGED
            and event.target is enemy
        ]
        self.assertEqual(len(crew_losses), 1)
        self.assertEqual(
            crew_losses[0].metadata["source_credit"],
            const.HOSTILE_BOARDED_MARINE_CREW_LOSS_REWARD_FACTOR,
        )
        self.assertIs(crew_losses[0].metadata["reward_credit"], credit)

    def test_chenjesu_and_melnorme_release_hooks_report_only_live_abilities(self):
        for ship_name in ("Chenjesu", "Melnorme"):
            with self.subTest(ship=ship_name):
                ship = self.make_ship(ship_name)
                ledger = event_ledger.BattleEventLedger()
                event_ledger.bind_ledger(ship, ledger)
                ledger.begin_decision(ship, 5, 1, reward_mode="causal")
                projectile = ship.perform_action1()

                ledger.begin_decision(ship, 8, 13, reward_mode="causal")
                affected = ship.perform_action1_release()
                release = ledger.record_action_released(ship, affected)
                credit = reward_credit_for(projectile)

                self.assertEqual(affected, (projectile,))
                self.assertEqual(release.metadata["action_index"], 13)
                self.assertEqual(
                    [
                        (origin.frame_index, origin.weight, origin.kind)
                        for origin in credit.origins
                    ],
                    [
                        (5, 0.5, ORIGIN_KIND_PRESS),
                        (8, 0.5, ORIGIN_KIND_RELEASE),
                    ],
                )
                self.assertEqual(ship.perform_action1_release(), ())

    def test_kohr_ah_release_updates_every_live_saw_independently(self):
        ship = self.make_ship("KohrAh")
        ledger = event_ledger.BattleEventLedger()
        event_ledger.bind_ledger(ship, ledger)
        first = create_ability("KohrAhA1", ship)
        second = create_ability("KohrAhA1", ship)
        event_ledger.bind_reward_credit(
            first,
            full_weight_credit("trajectory", 2, kind=ORIGIN_KIND_PRESS),
        )
        event_ledger.bind_reward_credit(
            second,
            full_weight_credit("trajectory", 4, kind=ORIGIN_KIND_PRESS),
        )
        ledger.start_reward_trajectory(ship, trajectory_id="trajectory")
        ledger.begin_decision(ship, 7, 6, reward_mode="causal")
        ship.friendly_objects = [first, second]

        affected = ship.perform_action1_release()
        ledger.record_action_released(ship, affected)

        self.assertEqual(affected, (first, second))
        self.assertEqual(
            [origin.frame_index for origin in reward_credit_for(first).origins],
            [2, 7],
        )
        self.assertEqual(
            [origin.frame_index for origin in reward_credit_for(second).origins],
            [4, 7],
        )

    def test_dogi_and_marine_credit_survives_enemy_replacement(self):
        for ship_name, action_number in (("Chenjesu", 2), ("Orz", 3)):
            with self.subTest(ship=ship_name):
                ship = self.make_ship(ship_name)
                ship.opponent = self.make_ship("Earthling", 2)
                ledger = event_ledger.BattleEventLedger()
                event_ledger.bind_ledger(ship, ledger)
                ledger.begin_decision(ship, 11, 3)
                result = ship.commit_action(ship._select_action_plan(action_number))
                self.assertTrue(result.valid)
                self.assertTrue(result.spawned_objects)
                ability = result.spawned_objects[0]
                original_credit = reward_credit_for(ability)
                ship.opponent = self.make_ship("Earthling", 2)
                ability.opponent = ship.opponent
                self.assertIs(reward_credit_for(ability), original_credit)

    def test_chmmr_laser_uses_fresh_parent_firing_frame_origin(self):
        ship = self.make_ship("Chmmr")
        ledger = event_ledger.BattleEventLedger()
        event_ledger.bind_ledger(ship, ledger)
        satellite = ChmmrSatellite(ship)
        event_ledger.bind_ledger(satellite, ledger)

        ledger.begin_decision(ship, 23, 14)
        first = ChmmrSatelliteLaser(satellite)
        ledger.begin_decision(ship, 24, 2)
        second = ChmmrSatelliteLaser(satellite)

        first_origin = reward_credit_for(first).origins[0]
        second_origin = reward_credit_for(second).origins[0]
        self.assertEqual((first_origin.frame_index, first_origin.kind), (23, ORIGIN_KIND_AUTONOMOUS_FIRE))
        self.assertEqual(second_origin.frame_index, 24)
        self.assertNotEqual(first_origin, second_origin)

    def test_fighter_removal_and_permanent_crew_loss_share_destroying_source(self):
        trainee = self.make_ship("Earthling", 1)
        enemy = self.make_ship("KzerZa", 2)
        source = SimpleNamespace(
            name="EarthlingA1",
            projectile_name="EarthlingA1",
            type="projectile",
            parent=trainee,
        )
        fighter = KzerZaA2(enemy)
        ledger = event_ledger.BattleEventLedger()
        for obj in (trainee, enemy, source, fighter):
            event_ledger.bind_ledger(obj, ledger)
        ledger.start_reward_trajectory(trainee, trajectory_id="trajectory")
        event_ledger.bind_reward_credit(source, full_weight_credit("trajectory", 7))

        collision_responses.set_projectile_hp(fighter, 0, source=source)
        ledger.record_object_removed(
            fighter,
            destroyed=True,
            reason="destruction",
            source=source,
        )
        fighter.on_destroyed()
        removal = next(event for event in ledger.events if event.event_type == event_ledger.EVENT_OBJECT_REMOVED)
        crew = next(event for event in ledger.events if event.event_type == event_ledger.EVENT_CREW_CHANGED)
        self.assertIs(removal.metadata["source"], source)
        self.assertIs(crew.obj, source)
        self.assertEqual(removal.metadata["reward_credit"], crew.metadata["reward_credit"])

    def test_every_cataloged_controlled_ability_accepts_committed_origin_credit(self):
        excluded_autonomous_or_derived = {
            "ChmmrSatellite",
            "ChmmrSatelliteLaser",
            "ChenjesuA1Shard",
            "KzerZaA2Laser",
            "SyreenCrew",
        }
        for ability_name, ability_data in ABILITIES_DATA.items():
            if ability_name in excluded_autonomous_or_derived:
                continue
            ship_name = ability_data.get("ship_name")
            if not ship_name:
                continue
            with self.subTest(ability=ability_name):
                ship = self.make_ship(ship_name)
                ledger = event_ledger.BattleEventLedger()
                event_ledger.bind_ledger(ship, ledger)
                ledger.begin_decision(ship, 3, 0)
                ability = create_ability(ability_name, ship)
                action_number = 1 if "A1" in ability_name else 2 if "A2" in ability_name else 3
                ledger.bind_committed_action(ship, action_number, (ability,))
                credit = reward_credit_for(ability)
                self.assertIsNotNone(credit)
                self.assertEqual(credit.origins[0].frame_index, 3)


if __name__ == "__main__":
    unittest.main()
