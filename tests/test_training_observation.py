import math
import unittest
from collections import UserList
from unittest import mock
from types import SimpleNamespace


import src.const as const
from src.training import observation
from src.training.contracts import (
    ENEMY_SHIP_BLOCK_OFFSET,
    OBJECT_SLOT_FIELDS,
    OBJECT_SLOT_GROUPS,
    CONTEXT_OFFSET,
    OBJECT_SLOT_OFFSET,
    PERCEPTION_DELAY_INDEX,
    OBSERVATION_FIELD_NAMES,
    OBSERVATION_INPUT_SIZE,
    SELF_SHIP_BLOCK_OFFSET,
    SHIP_BLOCK_FIELDS,
    SHIP_TYPE_CATALOG_ORDER,
)
from src.training.observation import build_observation_context, encode_observation


def _field(prefix, name):
    return OBSERVATION_FIELD_NAMES.index(f"{prefix}.{name}")


def _object_field(group, slot, name):
    return OBSERVATION_FIELD_NAMES.index(f"object.{group}.{slot}.{name}")


def _ship(name="Earthling", **overrides):
    values = {
        "name": name,
        "max_hp": 18,
        "max_energy": 18,
        "current_hp": 12,
        "current_energy": 9,
        "thrust_wait": 4,
        "thrust_timer": 3,
        "turn_wait": 2,
        "turn_timer": 1,
        "max_thrust": 40,
        "thrust_increment": 5,
        "a1_wait": 6,
        "action1_timer": 5,
        "a2_wait": 7,
        "action2_timer": 4,
        "a3_wait": 8,
        "action3_timer": 3,
        "energy_timer": 2,
        "rotation": 90,
        "velocity": [30.0, -40.0],
        "trackable": True,
        "thrust_active": False,
        "turn_left_active": False,
        "turn_right_active": False,
        "action1_active": False,
        "action2_active": False,
        "input_pressed_frames": {},
        "newly_pressed_controls": set(),
        "limpets_attached": 0,
        "boarded_marines": [],
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _obj(name, **overrides):
    values = {
        "name": name,
        "position": [0.0, 0.0],
        "velocity": [0.0, 0.0],
        "currently_alive": True,
        "current_hp": 1,
        "current_damage": 0,
        "can_expire": False,
        "expiration_timer": 0,
        "type": "projectile",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class TrainingObservationTests(unittest.TestCase):
    def test_numeric_fields_keep_float_values_and_defaults(self):
        class Score(float):
            pass

        for value, expected in ((-0.0, -0.0), (2**54 + 1, float(2**54 + 1)), (False, 0.0),
                                (True, 1.0), (Score(2.5), 2.5), (math.nan, -3.0),
                                (math.inf, -3.0), ("4", -3.0), (None, -3.0)):
            with self.subTest(value=value):
                result = observation._number(SimpleNamespace(hp=value), "hp", -3)
                self.assertIs(type(result), float)
                self.assertEqual(result.hex(), expected.hex())
        self.assertEqual(observation._number(None, "hp", 2), 2.0)
        with self.assertRaises(OverflowError):
            observation._number(SimpleNamespace(hp=10**500), "hp")

    def test_vector_reads_do_not_cache_mutable_positions_or_skip_component_checks(self):
        for value, present, expected in (
            ([1.5, -0.0], True, (1.5, -0.0)), ((2.0, 3.0, 4.0), True, (2.0, 3.0)),
            ([math.inf, -2.5], True, (0.0, -2.5)), ((3.5, math.nan), True, (3.5, 0.0)),
            (UserList([True, 4]), True, (1.0, 4.0)), (range(2), True, (0.0, 1.0)),
            (["1", None], True, (0.0, 0.0)), (None, False, (0.0, 0.0)),
            ([1.0], False, (0.0, 0.0)), ({0: 2, 1: 3}, False, (0.0, 0.0)),
        ):
            with self.subTest(value=value):
                obj = SimpleNamespace(position=value)
                self.assertIs(observation._has_position(obj), present)
                vector = observation._vector(obj, "position")
                self.assertIs(type(vector), tuple)
                self.assertEqual(tuple(map(float.hex, vector)), tuple(map(float.hex, expected)))
        obj = SimpleNamespace(position=[1.0, 2.0])
        saved = observation._vector(obj, "position")
        obj.position[0] = 4.0
        self.assertEqual(saved, (1.0, 2.0))
        self.assertEqual(observation._vector(obj, "position"), (4.0, 2.0))

    def test_the_ships_are_in_alphabetical_order(self):
        # The enemy ship type inputs follow this order: changing it needs a
        # new observation schema (contracts.OBSERVATION_SCHEMA_VERSION).
        self.assertEqual(list(SHIP_TYPE_CATALOG_ORDER), sorted(SHIP_TYPE_CATALOG_ORDER, key=str.lower))
        self.assertEqual(SHIP_TYPE_CATALOG_ORDER.index("Melnorme") + 1, SHIP_TYPE_CATALOG_ORDER.index("Mmrnmrhm"))

    def test_next_turn_distinguishes_identical_legacy_observations(self):
        from tests.test_baseline_strategy import _simulation

        snapshots = []
        for early in (True, False):
            sim = _simulation("Chenjesu", "Utwig")
            me, them = sim.player1, sim.player2
            sim.world.objects[:] = [me, them]
            for i, ship in enumerate((me, them)):
                ship.position = [3000.0, 3000.0 + 2000 * i]
                ship.previous_position = ship.position.copy()
                ship.planet = None
                ship.velocity = [0.0, 0.0]
                ship.input_repeat_delay_frames = 0
                ship.rotation = ship.heading = 0
            for left in (early, True):
                sim.step(actions={1: {"turn_left": left}})
            values = encode_observation(me, them, frame_id=sim.frame_id, game_objects=sim.world)
            snapshots.append(values)
            self.assertEqual(me.heading, 63)
            sim.step(actions={1: {"turn_left": True}})
            steps = values[_field("context", "self_turn_steps_next_frame")]
            self.assertEqual(steps * const.DIRECTIONS_MULTIPLIER, 63 - me.heading)
        self.assertEqual(snapshots[0][:655], snapshots[1][:655])
        self.assertNotEqual(snapshots[0], snapshots[1])

    def test_readiness_and_protection_use_ship_perspective(self):
        me = _ship("Utwig", _pending_shield_energy=6, entry_frames_left=3)
        enemy = _ship("Arilou", teleport_frames_left=2)
        values = encode_observation(me, enemy)
        self.assertEqual(values[_field("context", "self_pending_shield_energy")], 6 / 50)
        self.assertEqual(values[_field("context", "self_entry_time_left")], 3 / const.FPS)
        self.assertEqual(values[_field("context", "enemy_teleport_time_left")], 2 / const.FPS)

    def test_utwig_a2_timer_field_exposes_shield_drain_phase(self):
        utwig = _ship(
            "Utwig",
            action2_timer=0,
            _shield_drain_timer=6,
        )
        enemy = _ship("Earthling")

        observation = encode_observation(utwig, enemy)

        self.assertEqual(
            observation[_field("self", "a2_timer")],
            6 / const.FPS,
        )


    def test_shared_frame_context_matches_independent_perspective_encoding(self):
        trainee = _ship("Earthling", player=1, position=[100.0, 150.0])
        enemy = _ship("Mycon", player=2, position=[450.0, 500.0])
        objects = [
            trainee,
            enemy,
            _obj("EarthlingA1", parent=trainee, player=1, position=[120.0, 150.0]),
            _obj("MyconA1", parent=enemy, player=2, position=[430.0, 500.0]),
            _obj("Asteroid", type="space", position=[300.0, 300.0]),
        ]
        context = build_observation_context(trainee, enemy, objects)

        trainee_shared = encode_observation(
            trainee,
            enemy,
            frame_id=7,
            game_objects=objects,
            context=context,
        )
        enemy_shared = encode_observation(
            enemy,
            trainee,
            frame_id=7,
            game_objects=objects,
            context=context,
        )

        self.assertEqual(
            trainee_shared,
            encode_observation(trainee, enemy, frame_id=7, game_objects=objects),
        )
        self.assertEqual(
            enemy_shared,
            encode_observation(enemy, trainee, frame_id=7, game_objects=objects),
        )

    def test_encoder_produces_finite_values_with_zero_filled_objects(self):
        trainee = _ship("Earthling")
        enemy = _ship("Mycon")

        observation = encode_observation(trainee, enemy, frame_id=100)

        self.assertEqual(len(observation), OBSERVATION_INPUT_SIZE)
        self.assertTrue(all(math.isfinite(value) for value in observation))
        self.assertEqual(
            observation[SHIP_TYPE_CATALOG_ORDER.index("Mycon")],
            1.0,
        )
        self.assertEqual(sum(observation[: len(SHIP_TYPE_CATALOG_ORDER)]), 1.0)
        self.assertTrue(
            all(value == 0.0 for value in observation[OBJECT_SLOT_OFFSET:CONTEXT_OFFSET])
        )

    def test_the_context_inputs_are_the_viewers_perception_delay_then_quiet_clock(self):
        trainee = _ship("Earthling")
        enemy = _ship("Mycon")

        with mock.patch.object(const, "PERCEPTION_DELAY_FRAMES", 5):
            setting = encode_observation(trainee, enemy, frame_id=100)
            trainee.perception_delay_frames = 10
            own = encode_observation(trainee, enemy, frame_id=100)
            trainee.perception_delay_frames = 0
            none = encode_observation(trainee, enemy, frame_id=100)

        self.assertEqual(PERCEPTION_DELAY_INDEX, CONTEXT_OFFSET)
        self.assertEqual(setting[PERCEPTION_DELAY_INDEX], 0.5)
        self.assertEqual(own[PERCEPTION_DELAY_INDEX], 1.0)
        self.assertEqual(none[PERCEPTION_DELAY_INDEX], 0.0)

    def test_the_quiet_clock_follows_the_delay_in_units_of_the_pace_limit(self):
        from src.training.contracts import QUIET_CLOCK_INDEX
        from src.training.observation import QUIET_CLOCK_ATTRIBUTE, QUIET_CLOCK_CAP, QUIET_CLOCK_UNIT_FRAMES

        trainee = _ship("Earthling")
        enemy = _ship("Mycon")
        self.assertEqual(QUIET_CLOCK_INDEX, CONTEXT_OFFSET + 1)
        # No watch keeps a clock: 0.
        self.assertEqual(encode_observation(trainee, enemy, frame_id=100)[QUIET_CLOCK_INDEX], 0.0)
        for frames, expected in (
            (QUIET_CLOCK_UNIT_FRAMES // 2, 0.5),
            (QUIET_CLOCK_UNIT_FRAMES, 1.0),
            (10 * QUIET_CLOCK_UNIT_FRAMES, QUIET_CLOCK_CAP),
        ):
            setattr(trainee, QUIET_CLOCK_ATTRIBUTE, frames)
            self.assertEqual(encode_observation(trainee, enemy, frame_id=100)[QUIET_CLOCK_INDEX], expected)

    def test_the_planet_inputs_follow_the_quiet_clock(self):
        from src.training.contracts import PLANET_INPUT_COUNT, PLANET_INPUTS_INDEX

        self.assertEqual(PLANET_INPUTS_INDEX, CONTEXT_OFFSET + 2)
        planet_end = PLANET_INPUTS_INDEX + PLANET_INPUT_COUNT
        centre = list(const.PLANET_POSITION)
        trainee = _ship(
            "Earthling",
            position=[centre[0] + 400.0, centre[1]],
            velocity=[-20.0, 0.0],
            current_hp=12,
        )
        enemy = _ship("Mycon", position=[100.0, 100.0])
        planet = _obj("Planet", position=centre, gravity=1, diameter=300)

        observation = encode_observation(trainee, enemy, game_objects=[trainee, enemy, planet])
        without = encode_observation(trainee, enemy, game_objects=[trainee, enemy])

        from src.training.observation import planet_inputs

        self.assertEqual(
            observation[PLANET_INPUTS_INDEX:planet_end],
            planet_inputs(trainee, planet),
        )
        self.assertEqual(without[PLANET_INPUTS_INDEX:planet_end], [0.0] * PLANET_INPUT_COUNT)

    def test_each_ships_status_inputs_follow_the_planet_inputs(self):
        from src.training.contracts import (
            PLANET_INPUT_COUNT,
            PLANET_INPUTS_INDEX,
            SHIELD_BYPASS_LOSS_INDEX,
            STATUS_INPUTS_INDEX,
            STATUS_INPUTS_PER_SHIP,
        )

        self.assertEqual(STATUS_INPUTS_INDEX, PLANET_INPUTS_INDEX + PLANET_INPUT_COUNT)
        self.assertEqual(STATUS_INPUTS_INDEX + 2 * STATUS_INPUTS_PER_SHIP, SHIELD_BYPASS_LOSS_INDEX)
        status = slice(STATUS_INPUTS_INDEX, SHIELD_BYPASS_LOSS_INDEX)
        self.assertEqual(
            OBSERVATION_FIELD_NAMES[status],
            tuple(
                f"context.{side}_{name}"
                for side in ("self", "enemy")
                for name in ("confusion_time_left", "confusion_turn", "rebirth_chance")
            ),
        )
        # Confused for half a Melnorme's confusion, turning left.
        trainee = _ship("Earthling", confused_timer=200, confused_turn_direction=-1)
        enemy = _ship("Pkunk", current_rebirth_chance=0.35)

        mine = encode_observation(trainee, enemy, frame_id=100)
        theirs = encode_observation(enemy, trainee, frame_id=100)

        self.assertEqual(mine[status], [0.5, -1.0, 0.0, 0.0, 0.0, 0.35])
        self.assertEqual(theirs[status], [0.0, 0.0, 0.35, 0.5, -1.0, 0.0])
        # A turn direction left over without confusion means nothing.
        trainee.confused_timer = 0
        self.assertEqual(
            encode_observation(trainee, enemy, frame_id=100)[STATUS_INPUTS_INDEX],
            0.0,
        )
        self.assertEqual(
            encode_observation(trainee, enemy, frame_id=100)[STATUS_INPUTS_INDEX + 1],
            0.0,
        )
        # A dead enemy shows nothing.
        enemy.currently_alive = False
        enemy.current_hp = 0
        self.assertEqual(
            encode_observation(trainee, enemy, frame_id=100)[status][STATUS_INPUTS_PER_SHIP:],
            [0.0] * STATUS_INPUTS_PER_SHIP,
        )

    def test_planet_inputs_read_the_coasting_path_the_well_and_a_hits_cost(self):
        from src.training.observation import planet_inputs

        centre = list(const.PLANET_POSITION)
        planet = _obj("Planet", position=centre, gravity=1, diameter=300)

        def inputs(offset, velocity, name="Earthling", **overrides):
            ship = _ship(
                name,
                position=[centre[0] + offset[0], centre[1] + offset[1]],
                velocity=list(velocity),
                **overrides,
            )
            return planet_inputs(ship, planet)

        urgency, closeness, depth, hit = inputs((400.0, 0.0), (-20.0, 0.0), current_hp=12)
        self.assertGreater(urgency, 0.5)
        self.assertEqual(closeness, 1.0)
        self.assertAlmostEqual(depth, 1.0 - 400.0 / const.GRAVITY_RANGE)
        # A quarter of 12 crew.
        self.assertAlmostEqual(hit, -0.3)

        # Closer in, on the same course: sooner.
        self.assertGreater(inputs((250.0, 0.0), (-20.0, 0.0))[0], urgency)
        # Fast across the planet's bearing: no hit, a near pass.
        urgency, closeness, _, _ = inputs((400.0, 0.0), (0.0, 20.0))
        self.assertEqual(urgency, 0.0)
        self.assertGreater(closeness, 0.0)
        self.assertLess(closeness, 1.0)
        # Rotation doesn't change the path.
        self.assertEqual(
            inputs((400.0, 0.0), (0.0, 20.0), rotation=0),
            inputs((400.0, 0.0), (0.0, 20.0), rotation=135),
        )
        # Far outside the well and still: nothing but a hit's cost.
        self.assertEqual(
            inputs((3000.0, 0.0), (0.0, 0.0), current_hp=2),
            [0.0, 0.0, 0.0, -0.1],
        )
        # A ship that stops dead feels no pull.
        self.assertEqual(inputs((900.0, 0.0), (0.0, 0.0), name="Arilou")[0], 0.0)
        self.assertGreater(inputs((900.0, 0.0), (0.0, 0.0))[0], 0.0)
        # A ship the catalog doesn't know still gets the well and the hit.
        self.assertEqual(
            inputs((400.0, 0.0), (-20.0, 0.0), name="Unknown", current_hp=8)[:2],
            [0.0, 0.0],
        )

    def test_ship_block_encodes_general_runtime_values(self):
        trainee = _ship(
            max_hp=50,
            max_energy=40,
            current_hp=25,
            current_energy=10,
            thrust_wait=6,
            thrust_timer=12,
            turn_wait=3,
            turn_timer=9,
            max_thrust=50,
            thrust_increment=7,
            rotation=450,
            velocity=[60, 80],
            trackable=False,
        )
        enemy = _ship("Mycon")

        observation = encode_observation(trainee, enemy)

        self.assertEqual(observation[_field("self", "maximum_crew")], 1.0)
        self.assertEqual(observation[_field("self", "maximum_battery")], 0.8)
        self.assertEqual(observation[_field("self", "current_crew")], 0.5)
        self.assertEqual(observation[_field("self", "current_battery")], 0.2)
        self.assertEqual(observation[_field("self", "thrust_wait")], 6 / const.FPS)
        self.assertEqual(observation[_field("self", "thrust_timer")], 12 / const.FPS)
        self.assertEqual(observation[_field("self", "turn_wait")], 3 / const.FPS)
        self.assertEqual(observation[_field("self", "turn_timer")], 9 / const.FPS)
        self.assertEqual(
            observation[_field("self", "maximum_thrust")],
            50 / const.SPEED_LIMIT,
        )
        self.assertEqual(observation[_field("self", "thrust_increment")], 0.7)
        self.assertEqual(observation[_field("self", "absolute_heading_sine")], 1.0)
        self.assertAlmostEqual(
            observation[_field("self", "absolute_heading_cosine")],
            0.0,
            places=12,
        )
        self.assertEqual(
            observation[_field("self", "absolute_speed")],
            100 / const.SPEED_LIMIT,
        )
        self.assertEqual(
            observation[_field("self", "absolute_x_velocity")],
            60 / const.SPEED_LIMIT,
        )
        self.assertEqual(
            observation[_field("self", "absolute_y_velocity")],
            80 / const.SPEED_LIMIT,
        )
        self.assertAlmostEqual(
            observation[_field("self", "local_forward_velocity")],
            60 / const.SPEED_LIMIT,
        )
        self.assertAlmostEqual(
            observation[_field("self", "local_right_velocity")],
            80 / const.SPEED_LIMIT,
        )
        self.assertEqual(observation[_field("self", "trackable")], 0.0)

    def test_held_flags_disambiguate_zero_repeat_countdown(self):
        trainee = _ship(
            thrust_active=False,
            action1_active=True,
            action2_active=True,
            input_pressed_frames={"action1": 10, "action2": 10},
            newly_pressed_controls={"action2"},
        )
        enemy = _ship("Mycon")

        observation = encode_observation(trainee, enemy, frame_id=11)

        self.assertEqual(observation[_field("self", "thrust_repeat_countdown")], 0.0)
        self.assertEqual(observation[_field("self", "thrust_held")], 0.0)
        self.assertEqual(
            observation[_field("self", "a1_repeat_countdown")],
            const.INPUT_REPEAT_DELAY_FRAMES - 1,
        )
        self.assertEqual(observation[_field("self", "a1_held")], 1.0)
        self.assertEqual(observation[_field("self", "a2_repeat_countdown")], 0.0)
        self.assertEqual(observation[_field("self", "a2_held")], 1.0)

    def test_limpet_and_form_adjusted_movement_values_are_read_from_ship(self):
        trainee = _ship(
            "Androsynth",
            form="A2",
            limpets_attached=3,
            thrust_wait=11,
            turn_wait=9,
            thrust_increment=4,
        )
        enemy = _ship("Mmrnmrhm", form="YWing")

        observation = encode_observation(trainee, enemy)

        self.assertEqual(observation[_field("self", "thrust_wait")], 11 / const.FPS)
        self.assertEqual(observation[_field("self", "turn_wait")], 9 / const.FPS)
        self.assertEqual(observation[_field("self", "thrust_increment")], 0.4)
        self.assertEqual(observation[_field("self", "androsynth_blazer_form")], 1.0)
        self.assertEqual(observation[_field("self", "limpet_count")], 3 / 64)
        self.assertEqual(observation[_field("enemy", "mmrnmrhm_alternate_form")], 1.0)

    def test_missing_optional_state_defaults_to_zero(self):
        trainee = SimpleNamespace(name="Earthling")
        enemy = SimpleNamespace(name="Unknown")

        observation = encode_observation(trainee, enemy)

        self.assertEqual(sum(observation[: len(SHIP_TYPE_CATALOG_ORDER)]), 0.0)
        self.assertEqual(len(observation[SELF_SHIP_BLOCK_OFFSET:ENEMY_SHIP_BLOCK_OFFSET]), len(SHIP_BLOCK_FIELDS))
        self.assertEqual(len(observation[ENEMY_SHIP_BLOCK_OFFSET:OBJECT_SLOT_OFFSET]), len(SHIP_BLOCK_FIELDS))
        self.assertEqual(observation[_field("self", "maximum_crew")], 0.0)
        self.assertEqual(observation[_field("self", "trackable")], 1.0)
        self.assertEqual(observation[_field("self", "orz_turret_relative_cosine")], 0.0)

    def test_object_slots_encode_enemy_planet_and_toroidal_geometry(self):
        trainee = _ship(
            "Earthling",
            position=[const.ARENA_SIZE - 10.0, 500.0],
            rotation=90,
            velocity=[2.0, 0.0],
        )
        enemy = _ship("Mycon", position=[10.0, 500.0], velocity=[2.0, 5.0])
        planet = _obj(
            "Planet",
            position=[const.ARENA_SIZE - 10.0, 480.0],
            gravity=1,
            diameter=100,
        )

        observation = encode_observation(
            trainee,
            enemy,
            game_objects=[trainee, enemy, planet],
        )

        self.assertEqual(observation[_object_field("enemy_ship", 0, "present")], 1.0)
        self.assertAlmostEqual(
            observation[_object_field("enemy_ship", 0, "relative_bearing_sine")],
            0.0,
        )
        self.assertAlmostEqual(
            observation[_object_field("enemy_ship", 0, "relative_bearing_cosine")],
            1.0,
        )
        self.assertEqual(observation[_object_field("enemy_ship", 0, "inverse_distance")], 5.0)
        self.assertAlmostEqual(
            observation[_object_field("enemy_ship", 0, "relative_forward_velocity")],
            0.0,
        )
        self.assertAlmostEqual(
            observation[_object_field("enemy_ship", 0, "relative_right_velocity")],
            5 / const.SPEED_LIMIT,
        )
        self.assertAlmostEqual(
            observation[_object_field("enemy_ship", 0, "relative_closing_speed")],
            0.0,
        )
        self.assertAlmostEqual(
            observation[_object_field("enemy_ship", 0, "relative_lateral_velocity")],
            5 / const.SPEED_LIMIT,
        )
        self.assertAlmostEqual(
            observation[_field("self", "opponent_bearing_sine")],
            0.0,
        )
        self.assertAlmostEqual(
            observation[_field("self", "opponent_bearing_cosine")],
            1.0,
        )
        self.assertAlmostEqual(
            observation[_field("enemy", "opponent_bearing_sine")],
            0.0,
            places=12,
        )
        self.assertAlmostEqual(
            observation[_field("enemy", "opponent_bearing_cosine")],
            -1.0,
        )
        self.assertEqual(observation[_object_field("planet", 0, "present")], 1.0)
        self.assertEqual(observation[_object_field("planet", 0, "remaining_timer")], 5.0)

    def test_dead_enemy_has_no_identity_state_bearing_or_position(self):
        trainee = _ship(
            "Earthling",
            player=1,
            position=[100.0, 100.0],
            rotation=90.0,
        )
        enemy = _ship(
            "Mycon",
            player=2,
            position=[150.0, 100.0],
            currently_alive=False,
            current_hp=0,
        )
        lingering_projectile = _obj(
            "MyconA1",
            parent=enemy,
            player=2,
            position=[125.0, 100.0],
        )

        observation = encode_observation(
            trainee,
            enemy,
            game_objects=[trainee, enemy, lingering_projectile],
        )

        self.assertEqual(sum(observation[: len(SHIP_TYPE_CATALOG_ORDER)]), 0.0)
        self.assertEqual(
            observation[_field("self", "opponent_bearing_sine")],
            0.0,
        )
        self.assertEqual(
            observation[_field("self", "opponent_bearing_cosine")],
            0.0,
        )
        self.assertTrue(
            all(
                value == 0.0
                for value in observation[
                    ENEMY_SHIP_BLOCK_OFFSET:OBJECT_SLOT_OFFSET
                ]
            )
        )
        self.assertTrue(
            all(
                observation[_object_field("enemy_ship", 0, field)] == 0.0
                for field in OBJECT_SLOT_FIELDS
            )
        )
        self.assertEqual(
            observation[_object_field("enemy_a1", 0, "present")],
            1.0,
        )

    def test_object_slot_groups_order_and_zero_masking_are_stable(self):
        trainee = _ship(
            "Earthling",
            player=1,
            position=[const.ARENA_SIZE - 10.0, 500.0],
            rotation=90,
        )
        enemy = _ship("Mycon", player=2, position=[500.0, 500.0])
        beta = _obj(
            "BetaA1",
            parent=enemy,
            player=2,
            position=[const.ARENA_SIZE - 20.0, 500.0],
        )
        alpha = _obj("AlphaA1", parent=enemy, player=2, position=[0.0, 500.0])
        friendly = _obj(
            "FriendlyA1",
            parent=trainee,
            player=1,
            position=[const.ARENA_SIZE - 10.0, 520.0],
            current_damage=3,
            can_expire=True,
            expiration_timer=30,
        )

        observation = encode_observation(
            trainee,
            enemy,
            game_objects=[trainee, enemy, beta, alpha, friendly],
        )

        self.assertEqual(observation[_object_field("enemy_a1", 0, "present")], 1.0)
        self.assertAlmostEqual(
            observation[_object_field("enemy_a1", 0, "relative_bearing_cosine")],
            1.0,
        )
        self.assertEqual(observation[_object_field("enemy_a1", 1, "present")], 1.0)
        self.assertAlmostEqual(
            observation[_object_field("enemy_a1", 1, "relative_bearing_cosine")],
            -1.0,
        )
        self.assertEqual(observation[_object_field("friendly_a1", 0, "expires")], 1.0)
        self.assertEqual(
            observation[_object_field("friendly_a1", 0, "remaining_timer")],
            30 / const.FPS,
        )
        self.assertEqual(observation[_object_field("friendly_a1", 0, "expected_crew_effect")], -0.3)
        self.assertTrue(
            all(
                observation[_object_field("friendly_a1", 1, field)] == 0.0
                for field in OBJECT_SLOT_FIELDS
            )
        )

    def test_equal_slot_keys_keep_world_order_across_the_seam(self):
        trainee = _ship(player=1, position=[const.ARENA_SIZE - 10, 0])
        enemy = _ship("Mycon", player=2, position=[500, 500])
        shots = [
            _obj("MyconA1", parent=enemy, player=2, position=[30, 0], current_damage=damage)
            for damage in (3, 1, 2)
        ]
        observation = encode_observation(trainee, enemy, game_objects=shots)
        for index, damage in enumerate((3, 1, 2)):
            self.assertEqual(observation[_object_field("enemy_a1", index, "expected_crew_effect")], -damage / 10)
            self.assertEqual(observation[_object_field("enemy_a1", index, "inverse_distance")], 2.5)

    def test_special_object_classification_tracks_satellites_and_laser(self):
        trainee = _ship(
            "Earthling",
            player=1,
            position=[100.0, 100.0],
            velocity=[0.0, 0.0],
        )
        enemy = _ship("Chmmr", player=2, position=[500.0, 500.0])
        enemy_satellite = _obj(
            "ChmmrSatellite",
            parent=enemy,
            player=2,
            type="special_object",
            position=[110.0, 100.0],
            previous_position=[107.0, 96.0],
            velocity=[99.0, 99.0],
            current_hp=7,
        )
        friendly_satellite = _obj(
            "ChmmrSatellite",
            parent=trainee,
            player=1,
            type="special_object",
            position=[100.0, 90.0],
            previous_position=[103.0, 86.0],
            velocity=[99.0, 99.0],
            current_hp=4,
        )
        satellite_laser = _obj(
            "ChmmrSatelliteLaser",
            parent=enemy_satellite,
            player=2,
            type="laser",
            position=[120.0, 100.0],
            current_damage=2,
        )
        syreen_crew = _obj(
            "SyreenCrew",
            parent=enemy,
            player=2,
            type="special_object",
            position=[130.0, 100.0],
        )

        observation = encode_observation(
            trainee,
            enemy,
            game_objects=[
                trainee,
                enemy,
                enemy_satellite,
                friendly_satellite,
                satellite_laser,
                syreen_crew,
            ],
        )

        self.assertEqual(observation[_object_field("enemy_non_a1", 0, "present")], 1.0)
        self.assertAlmostEqual(
            observation[_object_field("enemy_non_a1", 0, "relative_forward_velocity")],
            3 / const.SPEED_LIMIT,
        )
        self.assertAlmostEqual(
            observation[_object_field("enemy_non_a1", 0, "relative_right_velocity")],
            4 / const.SPEED_LIMIT,
        )
        self.assertAlmostEqual(
            observation[_object_field("enemy_non_a1", 0, "relative_closing_speed")],
            -3 / const.SPEED_LIMIT,
        )
        self.assertAlmostEqual(
            observation[_object_field("enemy_non_a1", 0, "relative_lateral_velocity")],
            4 / const.SPEED_LIMIT,
        )
        self.assertEqual(observation[_object_field("enemy_non_a1", 0, "current_hit_points")], 0.14)
        self.assertEqual(observation[_object_field("enemy_non_a1", 1, "present")], 1.0)
        self.assertEqual(observation[_object_field("enemy_non_a1", 1, "expected_crew_effect")], -0.2)
        self.assertEqual(observation[_object_field("enemy_non_a1", 2, "present")], 0.0)
        self.assertEqual(observation[_object_field("friendly_non_a1", 0, "present")], 1.0)
        self.assertAlmostEqual(
            observation[_object_field("friendly_non_a1", 0, "relative_forward_velocity")],
            -3 / const.SPEED_LIMIT,
        )
        self.assertAlmostEqual(
            observation[_object_field("friendly_non_a1", 0, "relative_right_velocity")],
            4 / const.SPEED_LIMIT,
        )
        self.assertAlmostEqual(
            observation[_object_field("friendly_non_a1", 0, "relative_closing_speed")],
            4 / const.SPEED_LIMIT,
        )
        self.assertAlmostEqual(
            observation[_object_field("friendly_non_a1", 0, "relative_lateral_velocity")],
            -3 / const.SPEED_LIMIT,
        )
        self.assertEqual(observation[_object_field("friendly_non_a1", 0, "current_hit_points")], 0.08)
        self.assertEqual(observation[_object_field("syreen_crew", 0, "present")], 1.0)
        self.assertEqual(observation[_object_field("syreen_crew", 0, "expected_crew_effect")], 0.1)

    def test_satellite_frame_velocity_uses_wrapped_displacement(self):
        trainee = _ship(
            "Earthling",
            player=1,
            position=[0.0, 100.0],
            velocity=[0.0, 0.0],
        )
        enemy = _ship("Chmmr", player=2, position=[500.0, 500.0])
        satellite = _obj(
            "ChmmrSatellite",
            parent=enemy,
            player=2,
            type="special_object",
            position=[3.0, 100.0],
            previous_position=[const.ARENA_SIZE - 2.0, 100.0],
            velocity=[-99.0, 0.0],
        )

        observation = encode_observation(
            trainee,
            enemy,
            game_objects=[trainee, enemy, satellite],
        )

        self.assertAlmostEqual(
            observation[_object_field("enemy_non_a1", 0, "relative_forward_velocity")],
            5 / const.SPEED_LIMIT,
        )
        self.assertAlmostEqual(
            observation[_object_field("enemy_non_a1", 0, "relative_right_velocity")],
            0.0,
            places=12,
        )
        self.assertAlmostEqual(
            observation[_object_field("enemy_non_a1", 0, "relative_closing_speed")],
            -5 / const.SPEED_LIMIT,
        )
        self.assertAlmostEqual(
            observation[_object_field("enemy_non_a1", 0, "relative_lateral_velocity")],
            0.0,
            places=12,
        )

    def test_ship_specific_live_counts_use_world_objects(self):
        trainee = _ship(
            "Orz",
            player=1,
            position=[100.0, 100.0],
            rotation=0,
            # A quarter turn clockwise, in ship directions.
            turret_heading=const.SHIP_DIRECTIONS // 4,
        )
        enemy = _ship("Mycon", player=2, position=[200.0, 100.0], boarded_marines=[])
        floating_marine = _obj("OrzA3", parent=trainee, player=1, mode="outbound")
        boarded_marine = _obj("OrzA3", parent=trainee, player=1, mode="boarded")
        enemy.boarded_marines.append(boarded_marine)
        objects = [
            trainee,
            enemy,
            floating_marine,
            boarded_marine,
            _obj("KzerZaA2", parent=trainee, player=1),
            _obj("ChmmrSatellite", parent=trainee, player=1),
            _obj("ChenjesuA2", parent=trainee, player=1),
            _obj("KohrAhA1", parent=trainee, player=1),
        ]

        observation = encode_observation(trainee, enemy, game_objects=objects)

        self.assertAlmostEqual(observation[_field("self", "orz_turret_relative_sine")], 1.0)
        self.assertAlmostEqual(observation[_field("self", "orz_turret_relative_cosine")], 0.0)
        self.assertEqual(observation[_field("self", "orz_marines_floating")], 1 / 8)
        self.assertEqual(observation[_field("self", "orz_marines_boarded_on_enemy")], 1 / 8)
        self.assertEqual(observation[_field("self", "ur_quan_fighters")], 1 / 25)
        self.assertEqual(observation[_field("self", "chmmr_satellites")], 1 / 3)
        self.assertEqual(observation[_field("self", "chenjesu_dogis")], 1 / 4)
        self.assertEqual(observation[_field("self", "kohr_ah_saws")], 1 / 8)

    def test_object_slot_group_contract_still_totals_38_slots(self):
        self.assertEqual(sum(count for _, count in OBJECT_SLOT_GROUPS), 38)


if __name__ == "__main__":
    unittest.main()
