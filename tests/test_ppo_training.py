"""PPO training pieces (spec D2, D5, D6, D10), without long runs."""

import os
import tempfile
import unittest
import warnings
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np

import src.const as const
from src.training import torch_backend
from src.training.baseline import arena, deployment
from src.training.contracts import OBSERVATION_INPUT_SIZE
from src.training.harm import HARM_DAMAGE_ENEMY, HARM_DAMAGE_TAKEN, HARM_KILL_ENEMY, HARM_OWN_DEATH
from src.persistence import atomic_write_json
from src.training.model_registry import (
    PilotRepository,
    metadata_from_state,
    model_paths,
    pilot_training_state_path,
)
from src.training.pilot_network import INPUT_CLIP
from src.training.ppo import rollout
from src.training.ppo.damage_rewards import DamageRewards
from src.training.ppo.rollout import Fight, RecordingPilot, net_harm, with_training_delays

from test_pilot_network import random_pilot


def fight(rewards, ends):
    count = len(rewards)
    return Fight(
        observations=np.zeros((count, OBSERVATION_INPUT_SIZE), np.float16),
        actions=np.zeros(count, np.int64),
        rewards=np.asarray(rewards, np.float32),
        ends=np.asarray(ends, np.float32),
    )


class RewardTests(unittest.TestCase):
    def test_training_replaces_each_damaged_ships_cost_scale(self):
        from src.training.harm import harm_profile_for_name

        ship, enemy = "Shofixti", "Androsynth"
        self.assertEqual(DamageRewards().factors(ship, enemy), (1.0, 1.0))
        for exponent in (0, 0.25, 0.5, 1):
            for loss in (0, 0.75, 2):
                dealt, taken = DamageRewards(loss, exponent).factors(ship, enemy)
                self.assertAlmostEqual(dealt * harm_profile_for_name(enemy).scale, (15 / 30) ** exponent)
                self.assertAlmostEqual(taken * harm_profile_for_name(ship).scale, loss * (5 / 30) ** exponent)

    def test_weighted_rollout_changes_learning_only_and_leaves_quiet_cost_alone(self):
        from types import SimpleNamespace
        from unittest import mock
        from src.training.ppo.learner import advantages

        match = arena.ArenaMatch("Shofixti", "Androsynth", 100_000)
        job = rollout.RolloutJob(match, "pilot", damage_rewards=DamageRewards(2, 1))
        effects = [
            SimpleNamespace(component=HARM_KILL_ENEMY, amount=1.0),
            SimpleNamespace(component=HARM_DAMAGE_ENEMY, amount=-0.25),
            SimpleNamespace(component=HARM_OWN_DEATH, amount=0.5),
            SimpleNamespace(component=HARM_DAMAGE_TAKEN, amount=-0.125),
        ]

        def run_match(match, *, controllers, on_step, **options):
            pilot = controllers[1]
            pilot.in_play = True
            pilot.decide(np.zeros(OBSERVATION_INPUT_SIZE, np.float32))
            pilot.watch = mock.Mock(effects=effects, quiet_frame=True)
            pilot.watch.pace.quiet = deployment.PACE_LIMIT + 1
            on_step(SimpleNamespace(player1=None))

        with mock.patch.object(rollout, "load_pilot", side_effect=lambda path: random_pilot() if path else None), \
                mock.patch.object(rollout.arena, "run_match", run_match):
            result = rollout.rollout(job)
        expected = 0.75 * (15 / 30) ** 0.5 - 2 * 0.375 * (5 / 30) ** 0.5 - rollout.QUIET_COST_PER_FRAME
        self.assertAlmostEqual(result.quiet_cost, rollout.QUIET_COST_PER_FRAME)
        self.assertAlmostEqual(result.net_harm, 0.375)
        self.assertAlmostEqual(float(advantages([result], np.zeros(1))[0]), expected)

    def test_net_harm_is_dealt_minus_taken(self):
        totals = {HARM_DAMAGE_ENEMY: 1.0, HARM_KILL_ENEMY: 0.5, HARM_DAMAGE_TAKEN: 0.25, HARM_OWN_DEATH: 1.0}
        self.assertAlmostEqual(net_harm(totals), 0.25)

    def test_training_delays_are_drawn_per_fight_within_the_range(self):
        matches = arena.build_matches(["Yehat"], ["Spathi", "Vux"], [100_000, 100_001])
        drawn = [with_training_delays(match) for match in matches]

        delays = {d.ship_perception_delay for d in drawn} | {d.opponent_perception_delay for d in drawn}
        self.assertTrue(delays <= set(range(0, const.PERCEPTION_DELAY_MAX_FRAMES + 1)))
        self.assertGreater(len(delays), 1)
        # The same fight always draws the same delays.
        self.assertEqual(drawn, [with_training_delays(match) for match in matches])

    def test_a_recorded_fight_credits_its_net_harm(self):
        arena.apply_arena_settings()
        pilot = random_pilot(width=32)
        match = with_training_delays(arena.ArenaMatch("Yehat", "Spathi", 100_000))
        recorder = RecordingPilot(pilot, seed=match.seed)

        arena.run_match(match, frames=240, on_step=recorder.on_step, rebirth=True, controllers={1: recorder})
        recorded = recorder.fight()

        self.assertGreater(len(recorded), 0)
        self.assertEqual(recorded.observations.shape, (len(recorded), OBSERVATION_INPUT_SIZE))
        self.assertTrue(np.all(np.abs(recorded.observations.astype(np.float32)) <= INPUT_CLIP))
        self.assertTrue(set(recorded.ends.tolist()) <= {0.0, 1.0})
        # Cut off at its length, the fight keeps the observation after its
        # last frame for the learner to bootstrap from.
        if recorded.ends[-1]:
            self.assertIsNone(recorded.final_observation)
        else:
            self.assertEqual(recorded.final_observation.shape, (OBSERVATION_INPUT_SIZE,))
        if not recorded.ends.any():
            self.assertAlmostEqual(recorded.net_harm, net_harm(recorder.watch.harm.totals), places=4)
            self.assertAlmostEqual(
                float(recorded.rewards.sum()), recorded.net_harm - recorded.quiet_cost, places=4
            )


class RecordingTests(unittest.TestCase):
    def sim(self, entering=(), pending=()):
        from types import SimpleNamespace

        player1 = SimpleNamespace(name="Yehat", currently_alive=True)
        player2 = SimpleNamespace(name="Pkunk", currently_alive=True)
        ships = {1: player1, 2: player2}
        entry = SimpleNamespace(entering_ships=tuple(ships[player] for player in entering)) if entering else None
        return SimpleNamespace(
            player1=player1, player2=player2, entry=entry,
            training_ship_absent=lambda player: player in pending or player in entering,
        )

    def test_a_survivor_is_flown_while_its_opponent_reenters(self):
        # The battle takes the survivor's controls while a reborn Pkunk
        # enters, so its decisions are recorded (they used not to be).
        self.assertTrue(rollout.flies(self.sim(entering=(2,)), 1))
        self.assertTrue(rollout.flies(self.sim(pending=(2,)), 1))
        self.assertFalse(rollout.flies(self.sim(entering=(1,)), 1))
        self.assertFalse(rollout.flies(self.sim(pending=(1,)), 1))
        dead = self.sim()
        dead.player1.currently_alive = False
        self.assertFalse(rollout.flies(dead, 1))
        # Without the training hook, the entry itself says who enters.
        plain = self.sim(entering=(2,))
        del plain.training_ship_absent
        self.assertTrue(rollout.flies(plain, 1))
        self.assertFalse(rollout.flies(plain, 2))

    def test_a_training_fight_lasts_its_jobs_length(self):
        from unittest import mock

        (match,) = arena.build_matches(["Yehat"], ["Spathi"], [100_000])[:1]
        lengths = []

        def run_match(match, *, frames=arena.DEFAULT_FRAMES, **options):
            lengths.append(frames)

        with mock.patch.object(rollout, "load_pilot", return_value=random_pilot(width=16)), \
                mock.patch.object(rollout.arena, "run_match", run_match):
            rollout.rollout(rollout.RolloutJob(match, "pilot"))
            rollout.rollout(rollout.RolloutJob(match, "pilot", frames=150 * const.FPS))

        self.assertEqual(lengths, [arena.DEFAULT_FRAMES, 150 * const.FPS])

    def test_fights_that_share_a_seed_draw_their_own_actions(self):
        matches = arena.build_matches(["Yehat"], ["Spathi", "Vux"], [100_000])
        keys = {rollout.battle_key(match) for match in matches}
        self.assertEqual(len(keys), len(matches))

        pilot = random_pilot(width=16)
        draws = {rollout.PilotController(pilot, seed=key, greedy=False).rng.random() for key in keys}
        self.assertEqual(len(draws), len(keys))


class QuietCostTests(unittest.TestCase):
    def test_staying_quiet_past_the_pace_limit_costs_each_frame(self):
        from types import SimpleNamespace

        from src.training.baseline import deployment

        def ship(position):
            return SimpleNamespace(name="Spathi", position=position, velocity=(0.0, 0.0), size=(20, 20),
                                   currently_alive=True, current_hp=10, limpets_attached=0)

        sim = SimpleNamespace(player1=ship((100.0, 100.0)), player2=ship((5000.0, 5000.0)),
                              world=SimpleNamespace(objects=[]), training_event_ledger=SimpleNamespace(events=[]),
                              entry=None, training_episode_deaths=(), training_episode_kills=())
        recorder = RecordingPilot(random_pilot(width=16), seed=0)
        recorder.on_step(sim)
        extra = 30
        for _ in range(deployment.PACE_LIMIT + extra):
            recorder.rewards.append(0.0)
            recorder.ends.append(0)
            recorder.on_step(sim)
        recorded = recorder.fight()

        self.assertAlmostEqual(recorded.quiet_cost, extra * rollout.QUIET_COST_PER_FRAME, places=6)
        self.assertAlmostEqual(float(recorded.rewards.sum()), -recorded.quiet_cost, places=5)
        self.assertAlmostEqual(recorded.net_harm, 0.0, places=5)
        # The cost starts after the limit: nothing before it.
        self.assertEqual(float(recorded.rewards[: deployment.PACE_LIMIT].sum()), 0.0)

    def quiet_fight(self, frames, pace):
        """A fight ``frames`` long in which the pilot never presses, under ``pace``."""

        from types import SimpleNamespace

        def ship(position):
            return SimpleNamespace(name="Spathi", position=position, velocity=(0.0, 0.0), size=(20, 20),
                                   currently_alive=True, current_hp=10, limpets_attached=0)

        sim = SimpleNamespace(player1=ship((100.0, 100.0)), player2=ship((5000.0, 5000.0)),
                              world=SimpleNamespace(objects=[]), training_event_ledger=SimpleNamespace(events=[]),
                              entry=None, training_episode_deaths=(), training_episode_kills=())
        recorder = RecordingPilot(random_pilot(width=16), seed=0, pace=pace)
        recorder.on_step(sim)
        for _ in range(frames):
            recorder.rewards.append(0.0)
            recorder.ends.append(0)
            recorder.on_step(sim)
        return recorder.fight()

    def test_the_pace_rule_sets_where_the_quiet_cost_starts_and_its_rate(self):
        from src.training.ppo.pace import PaceRule

        pace = PaceRule(limit_seconds=10, cost_per_10_seconds=0.5)
        extra = 30
        recorded = self.quiet_fight(10 * const.FPS + extra, pace)

        self.assertAlmostEqual(pace.cost_per_frame, 0.05 / const.FPS)
        self.assertAlmostEqual(recorded.quiet_cost, extra * pace.cost_per_frame, places=6)
        self.assertEqual(float(recorded.rewards[: 10 * const.FPS].sum()), 0.0)
        # The default rule is the one training used before the screen set it.
        self.assertAlmostEqual(PaceRule().cost_per_frame, rollout.QUIET_COST_PER_FRAME)
        self.assertEqual(PaceRule().limit_frames, deployment.PACE_LIMIT)

    def test_with_the_pace_rule_off_staying_quiet_costs_nothing(self):
        from src.training.ppo.pace import PaceRule

        recorded = self.quiet_fight(40 * const.FPS, PaceRule(on=False, cost_per_10_seconds=1.0))

        self.assertEqual(recorded.quiet_cost, 0.0)
        self.assertEqual(float(recorded.rewards.sum()), 0.0)

    def test_opponent_scores_count_harm_without_the_quiet_cost(self):
        from src.training.ppo import league

        scores = {}
        quiet = Fight(np.zeros((1, OBSERVATION_INPUT_SIZE), np.float16), np.zeros(1, np.int64),
                      np.asarray([0.5 - 0.2], np.float32), np.zeros(1, np.float32), quiet_cost=0.2)
        league.update_scores(scores, ["Vux"], [quiet])
        self.assertAlmostEqual(scores["Vux"], 0.5, places=6)


class AdvantageTests(unittest.TestCase):
    def test_batched_advantages_match_individual_fights_byte_for_byte(self):
        from dataclasses import replace
        from unittest.mock import patch

        from src.training.ppo import learner

        rng = np.random.default_rng(2139)
        fights, values, finals = [], [], []
        for n in [0, 1, 2, *range(87, 120)]:
            rewards = rng.standard_normal(n, dtype=np.float32)
            ends = (rng.random(n) < 0.12).astype(np.float32)
            if n:
                ends[-1] = int(n % 3 == 0)
            if n > 6:
                ends[3:5] = 1
                rewards[4] = -0.0
            weights = None if n % 2 else rewards * 0.75
            fights.append(replace(fight(rewards, ends), weighted=weights))
            value = rng.standard_normal(n, dtype=np.float32)
            if n > 6:
                value[4] = 0.
            values.append(value)
            finals.append(float(rng.random()) if n % 3 == 1 else None)
        for gamma in (learner.GAMMA, 0.95):
            expected = np.concatenate([
                learner.advantages([f], v, [last], gamma=gamma)
                for f, v, last in zip(fights, values, finals, strict=True)
            ])
            with patch.object(learner, "_individual_advantages", side_effect=AssertionError("unbatched")):
                actual = learner.advantages(fights, np.concatenate(values), finals, gamma=gamma)
            self.assertEqual(expected.tobytes(), actual.tobytes())

    def test_advantages_avoid_excess_padding_and_preserve_wider_inputs(self):
        from unittest.mock import patch

        from src.training.ppo import learner

        short = fight([1.0, 0.5], [0, 1])
        long = fight([0.25] * 100, [0] * 99 + [1])
        with patch.object(learner, "_batched_advantages", side_effect=AssertionError("unexpected batching")):
            for fights, dtype in (([short] * 16 + [long], np.float32), ([short] * 16, np.float64)):
                values = np.linspace(0., 1., sum(map(len, fights)), dtype=dtype)
                expected = learner._individual_advantages(fights, values, None, gamma=learner.GAMMA, own_loss=1.)
                self.assertEqual(learner.advantages(fights, values).tobytes(), expected.tobytes())

    def test_a_life_that_ends_is_terminal_and_a_cut_off_fight_bootstraps(self):
        from src.training.ppo.learner import GAMMA, LAMBDA, advantages, trainable_samples

        ended = fight([0.0, 1.0], [0, 1])
        cut = fight([0.0, 0.0], [0, 0])
        values = np.array([0.5, 0.25, 0.1, 0.2], np.float32)

        result = advantages([ended, cut], values)

        last = 1.0 - 0.25
        self.assertAlmostEqual(result[1], last)
        self.assertAlmostEqual(result[0], 0.0 + GAMMA * 0.25 - 0.5 + GAMMA * LAMBDA * last, places=6)
        # The cut-off fight's last sample has no successor: not trained on.
        self.assertEqual(result[3], 0.0)
        self.assertEqual(trainable_samples([ended, cut]).tolist(), [0, 1, 2])

    def test_a_cut_off_fight_bootstraps_from_the_observation_after_it(self):
        from dataclasses import replace

        from src.training.ppo.learner import GAMMA, LAMBDA, advantages, trainable_samples

        # The reviewer's case: rewards [0, 1], zero values. The last reward
        # used to be dropped and neither action credited.
        cut = replace(fight([0.0, 1.0], [0, 0]), final_observation=np.zeros(OBSERVATION_INPUT_SIZE, np.float16))
        values = np.zeros(2, np.float32)

        result = advantages([cut], values, [0.5])

        last = 1.0 + GAMMA * 0.5
        self.assertAlmostEqual(result[1], last, places=6)
        self.assertAlmostEqual(result[0], GAMMA * LAMBDA * last, places=6)
        self.assertEqual(trainable_samples([cut]).tolist(), [0, 1])
        # A life that ended there is terminal whatever was kept.
        ended = replace(fight([0.0, 1.0], [0, 1]), final_observation=np.zeros(OBSERVATION_INPUT_SIZE, np.float16))
        self.assertAlmostEqual(advantages([ended], values, [5.0])[1], 1.0)

    def test_the_straying_penalty_halves_then_stops(self):
        from src.training.ppo import learner

        self.assertEqual(learner.stray_weight(0), learner.STRAY_WEIGHT)
        self.assertEqual(learner.stray_weight(learner.WARMUP_ITERATIONS), learner.STRAY_WEIGHT)
        self.assertAlmostEqual(
            learner.stray_weight(learner.WARMUP_ITERATIONS + learner.STRAY_HALF_LIFE),
            learner.STRAY_WEIGHT / 2,
        )
        last = learner.WARMUP_ITERATIONS + learner.STRAY_HALF_LIVES * learner.STRAY_HALF_LIFE
        self.assertGreater(learner.stray_weight(last), 0.0)
        self.assertEqual(learner.stray_weight(last + 1), 0.0)


@unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
class LearnerTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(warnings.catch_warnings())
        warnings.filterwarnings("error", message="Converting a tensor with requires_grad=True")

    def synthetic_fights(self, count=3, length=40, seed=0):
        rng = np.random.default_rng(seed)
        fights = []
        for _ in range(count):
            ends = np.zeros(length, np.float32)
            ends[length // 2] = 1
            fights.append(
                Fight(
                    observations=rng.normal(0, 1, (length, OBSERVATION_INPUT_SIZE)).astype(np.float16),
                    actions=rng.integers(0, 24, length).astype(np.int64),
                    rewards=rng.normal(0, 1, length).astype(np.float32),
                    ends=ends,
                )
            )
        return fights

    def test_copy_and_critic_use_private_reproducible_streams(self):
        from src.training.ppo import learner

        torch = torch_backend.require_torch()
        sample = self.synthetic_fights(count=1)[0]
        with torch.random.fork_rng(devices=[]):
            def fresh():
                before = torch.get_rng_state()
                pilot, loss = learner.fit_copy(sample.observations, sample.actions, device="cpu", seed=31)
                model = learner.PPOLearner(pilot, device="cpu", seed=42)
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
                return loss, model

            loss, first = fresh()
            torch.rand(91)
            repeated, second = fresh()
            self.assertEqual(loss, repeated)
            torch.testing.assert_close(first.state_dict(), second.state_dict(), rtol=0, atol=0)
            other = learner.PPOLearner(first.pilot(), device="cpu", seed=43)
            self.assertFalse(torch.equal(first.critic[0].weight, other.critic[0].weight))

    def test_minibatches_repeat_after_both_optimizers_are_restored(self):
        from copy import deepcopy
        from unittest.mock import patch
        from src.training.ppo import learner

        torch = torch_backend.require_torch()
        pilot = random_pilot(width=512)
        fights = self.synthetic_fights(count=2, length=24)
        with torch.random.fork_rng(devices=[]), patch.object(learner, "MINIBATCH", 23):
            first = learner.PPOLearner(pilot, device="cpu", seed=53)
            first.update(fights, 0)
            first.update(fights, learner.WARMUP_ITERATIONS)
            saved = deepcopy(first.state_dict())
            before = torch.get_rng_state()
            expected = first.update(fights, learner.WARMUP_ITERATIONS + 1, progress=lambda done, total: None)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            torch.rand(125)
            second = learner.PPOLearner(pilot, device="cpu")
            second.load_state_dict(saved)
            self.assertEqual(second.update(fights, learner.WARMUP_ITERATIONS + 1), expected)
            torch.testing.assert_close(first.state_dict(), second.state_dict(), rtol=0, atol=0)

    def test_cuda_progress_does_not_count_batches_still_queued(self):
        from unittest.mock import Mock
        from src.training.ppo import learner

        stream = Mock()
        events = [Mock() for _ in range(3)]
        events[0].query.side_effect = [False, True]
        events[1].query.return_value = False
        stream.record_event.side_effect = events
        counts = []
        progress = learner._cuda_progress(stream, lambda done, total: counts.append(done))
        progress(0, 3)
        progress(1, 3)
        self.assertEqual(counts, [0])
        progress(2, 3)
        self.assertEqual(counts, [0, 1])
        for event in events:
            event.synchronize.assert_not_called()
        progress(3, 3)
        self.assertEqual(counts, [0, 1, 2, 3])
        events[-1].synchronize.assert_called_once()

    def test_zero_penalty_preserves_the_final_teacher_distance_through_kl_stop(self):
        from unittest.mock import patch
        from src.training.ppo import learner

        model = learner.PPOLearner(random_pilot(), policy=random_pilot(seed=1), device="cpu", seed=17)
        fights = self.synthetic_fights(count=1, length=19)
        # Eighteen trainable rows split into 8 + 8 + 2. The first epoch
        # stops the policy, while the critic continues for all three.
        i = learner.WARMUP_ITERATIONS + learner.STRAY_HALF_LIVES * learner.STRAY_HALF_LIFE + 1
        last = []
        original = model.teacher.logits_from_standardized

        def read_teacher(rows):
            raw = original(rows)
            log_teacher = raw.log_softmax(1)
            log_policy = model.policy.logits_from_standardized(rows).log_softmax(1)
            last.append((len(rows), (log_teacher.exp() * (log_teacher - log_policy)).sum(1).mean().item()))
            return raw

        with patch.multiple(learner, MINIBATCH=8, EPOCHS=3, KL_STOP=-1.0), \
                patch.object(model.teacher, "logits_from_standardized", read_teacher):
            batches = []
            stats = model.update(fights, i, progress=lambda done, total: batches.append((done, total)))
        self.assertEqual(batches, [(i, 9) for i in range(10)])
        self.assertEqual(last, [(2, stats.strayed)])
        self.assertGreater(stats.strayed, 0.0)
        self.assertEqual(stats.stray_weight, 0.0)
        self.assertTrue(all(step["step"] == 3 for step in model.policy_optimizer.state.values()))
        self.assertTrue(all(step["step"] == 9 for step in model.critic_optimizer.state.values()))

    def test_the_policy_waits_for_the_critic_then_learns(self):
        from src.training.ppo.learner import PPOLearner, WARMUP_ITERATIONS

        copy = random_pilot(width=512)
        learner = PPOLearner(copy, device="cpu")
        fights = self.synthetic_fights()

        warm = learner.update(fights, 0)
        np.testing.assert_array_equal(learner.pilot().layers[-1][0], copy.layers[-1][0])
        trained = learner.update(fights, WARMUP_ITERATIONS)

        self.assertFalse(warm.policy_updated)
        self.assertTrue(trained.policy_updated)
        self.assertFalse(np.array_equal(learner.pilot().layers[-1][0], copy.layers[-1][0]))
        self.assertEqual(trained.fights, 3)
        self.assertEqual(trained.lives, 6)

    def test_the_critic_values_the_observation_after_a_cut_off_fight(self):
        from dataclasses import replace

        from src.training.ppo.learner import PPOLearner

        learner = PPOLearner(random_pilot(width=512), device="cpu")
        rng = np.random.default_rng(3)
        fights = [
            replace(fight, ends=np.zeros(len(fight), np.float32),
                    final_observation=rng.normal(0, 1, OBSERVATION_INPUT_SIZE).astype(np.float16))
            for fight in self.synthetic_fights()
        ]
        fights.append(self.synthetic_fights(count=1, seed=1)[0])

        values = learner._final_values(fights)

        self.assertTrue(all(isinstance(value, float) for value in values[:3]))
        self.assertIsNone(values[3])
        self.assertTrue(learner.update(fights, 0).samples > 0)

    def test_copy_agreement_reads_every_opponent_and_the_weapon_frames(self):
        from src.training.contracts import ACTION_INDEX_TABLE
        from src.training.ppo import trainer

        self.assertEqual(trainer.sample_evenly(5, 10).tolist(), [0, 1, 2, 3, 4])
        spread = trainer.sample_evenly(1000, 4)
        self.assertEqual((spread[0], spread[-1], len(spread)), (0, 999, 4))

        # A fixed width, so the random pilot's choices don't move each time
        # the observation grows: copy_agreement reads any width.
        inputs = 64
        pilot = random_pilot(input_size=inputs, width=16)
        observations = np.random.default_rng(4).normal(0, 1, (200, inputs)).astype(np.float32)
        chosen = pilot.logits(observations).argmax(1)
        firing = next(i for i, action in enumerate(ACTION_INDEX_TABLE) if action.a1)
        idle = next(i for i, action in enumerate(ACTION_INDEX_TABLE) if not (action.a1 or action.a2))
        # The baseline agrees everywhere but where it fires.
        labels = np.where(np.arange(200) < 20, firing, chosen)
        labels[:20][chosen[:20] == firing] = idle

        every, weapon = trainer.copy_agreement(pilot, observations, labels)

        firing_frames = np.array([ACTION_INDEX_TABLE[label].a1 or ACTION_INDEX_TABLE[label].a2 for label in labels])
        self.assertAlmostEqual(every, float(np.mean(labels == chosen)))
        self.assertAlmostEqual(weapon, float(np.mean((labels == chosen)[firing_frames])))
        # The 20 missed shots weigh far more among the weapon frames.
        self.assertLess(weapon, every)

    def test_a_copy_learns_the_labels_rescaling(self):
        from src.training.ppo import learner

        rng = np.random.default_rng(1)
        observations = rng.normal(3.0, 2.0, (4096, OBSERVATION_INPUT_SIZE)).astype(np.float16)
        labels = rng.integers(0, 24, 4096)

        pilot, loss = learner.fit_copy(observations, labels, device="cpu", mirror=False)

        self.assertIsInstance(loss, float)
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(pilot.input_size, OBSERVATION_INPUT_SIZE)
        np.testing.assert_allclose(pilot.mean, 3.0, atol=0.2)
        np.testing.assert_allclose(pilot.scale, 2.0 + learner.SCALE_FLOOR, atol=0.2)


@unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
class StateWideningTests(unittest.TestCase):
    """Training state from before the planet inputs (schema 9) carries on."""

    def old_fights(self, size, seed=0):
        rng = np.random.default_rng(seed)
        ends = np.zeros(30, np.float32)
        ends[-1] = 1
        return [
            Fight(
                observations=rng.normal(0, 1, (30, size)).astype(np.float16),
                actions=rng.integers(0, 24, 30).astype(np.int64),
                rewards=rng.normal(0, 1, 30).astype(np.float32),
                ends=ends,
            )
        ]

    def test_older_state_gains_the_new_inputs_and_plays_as_before(self):
        from src.training.contracts import PLANET_INPUT_COUNT
        from src.training.ppo import trainer
        from src.training.ppo.learner import PPOLearner, WARMUP_ITERATIONS

        old = OBSERVATION_INPUT_SIZE - PLANET_INPUT_COUNT
        copy = random_pilot(input_size=old)
        champion = random_pilot(seed=1, input_size=old)
        learner = PPOLearner(copy, device="cpu")
        # Both optimizers hold moments once the policy has learned too.
        learner.update(self.old_fights(old), WARMUP_ITERATIONS)
        policy = learner.pilot()
        state = {
            "format": trainer.STATE_FORMAT,
            "version": trainer.STATE_VERSION,
            "copy": trainer.pilot_arrays(copy),
            "champion": {"iteration": 3, "pilot": trainer.pilot_arrays(champion)},
            "learner": learner.state_dict(),
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "Yehat-01.ppo.pth"
            trainer._write_state(path, state)
            widened = trainer._read_state(path)

        self.assertIsNone(trainer.widen_state_inputs(widened))
        observation = np.random.default_rng(5).normal(0, 1, old).astype(np.float32)
        longer = np.append(observation, [0.7, 1.0, 0.4, -0.3]).astype(np.float32)
        restored = PPOLearner(trainer.pilot_from_arrays(widened["copy"]), device="cpu")
        restored.load_state_dict(widened["learner"])
        for before, after in (
            (copy, trainer.pilot_from_arrays(widened["copy"])),
            (champion, trainer.pilot_from_arrays(widened["champion"]["pilot"])),
            (policy, restored.pilot()),
        ):
            self.assertEqual(after.input_size, OBSERVATION_INPUT_SIZE)
            np.testing.assert_allclose(after.logits(longer), before.logits(observation), rtol=1e-5, atol=1e-5)
        # The critic values it as before, and training goes on.
        torch = torch_backend.require_torch()
        with torch.no_grad():
            np.testing.assert_allclose(
                restored.critic(torch.from_numpy(longer[None])).numpy(),
                learner.critic(torch.from_numpy(observation[None])).numpy(),
                rtol=1e-5,
                atol=1e-5,
            )
        stats = restored.update(self.old_fights(OBSERVATION_INPUT_SIZE), WARMUP_ITERATIONS + 1)
        self.assertTrue(stats.policy_updated)

    def test_state_for_more_inputs_is_left_alone(self):
        from src.training.ppo import trainer

        copy = random_pilot(input_size=OBSERVATION_INPUT_SIZE + 1)
        state = {"copy": trainer.pilot_arrays(copy)}
        self.assertIsNone(trainer.widen_state_inputs(state))
        self.assertEqual(np.asarray(state["copy"]["mean"]).shape[0], OBSERVATION_INPUT_SIZE + 1)


@unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
@unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
class LearnerThreadTests(unittest.TestCase):
    def test_training_rejects_cuda_initialized_before_workspace_setup(self):
        from unittest.mock import patch
        from src.training.ppo import learner

        torch = torch_backend.require_torch()
        with patch.dict(os.environ), patch.object(torch.cuda, "is_initialized", return_value=True):
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
            with self.assertRaisesRegex(RuntimeError, "already initialized"):
                learner.configure_training("cuda")
            self.assertNotIn("CUBLAS_WORKSPACE_CONFIG", os.environ)
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
            with self.assertRaisesRegex(RuntimeError, "CUBLAS_WORKSPACE_CONFIG"):
                learner.configure_training("cuda")

    def test_opening_the_fight_workers_leaves_the_learner_every_core(self):
        """The workers run one thread each; the process that learns must not
        inherit that, or the copy runs on one core (seen in the packaged game,
        whose training process opens the workers before it needs torch)."""

        import subprocess
        import sys

        root = Path(__file__).resolve().parents[1]
        code = "\n".join(
            (
                "import multiprocessing, os, sys",
                "multiprocessing.set_start_method('spawn')",
                "from src.training.ppo import trainer",
                "assert 'torch' not in sys.modules",
                "with trainer.open_pool(1) as pool:",
                "    parent = trainer.identity.loaded()",
                "    assert parent.simulation['backend'] == 'python'",
                "    assert not parent.simulation['overrides']",
                "    os.environ['STARAI_DATA_DIR'] = os.path.join(os.environ['STARAI_DATA_DIR'], 'worker')",
                "    child = pool.executor.submit(trainer.identity.loaded).result(timeout=60)",
                "    assert child.fingerprint == parent.fingerprint",
                "    assert child.simulation == parent.simulation",
                "import torch",
                "print(torch.get_num_threads())",
            )
        )
        environment = {
            name: value
            for name, value in os.environ.items()
            if name not in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        }
        expected = subprocess.run(
            [sys.executable, "-c", "import torch; print(torch.get_num_threads())"],
            cwd=root, env=environment, capture_output=True, text=True, check=True,
        )
        with tempfile.TemporaryDirectory() as data:
            environment["STARAI_DATA_DIR"] = data
            found = subprocess.run(
                [sys.executable, "-B", "-c", code], cwd=root, env=environment, capture_output=True, text=True
            )

        self.assertEqual(found.returncode, 0, found.stderr)
        self.assertEqual(found.stdout.split()[-1], expected.stdout.split()[-1])


class UserPilotTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.repository = PilotRepository(root / "release", root / "models")

    def old_network(self, ship="Yehat"):
        pth_path, metadata_path = model_paths(self.repository.user_dir, ship)
        pth_path.parent.mkdir(parents=True, exist_ok=True)
        pth_path.write_bytes(b"old network")
        atomic_write_json(
            metadata_path,
            metadata_from_state(
                ship=ship,
                description="old",
                architecture={"hidden_layer_width": 8, "hidden_layer_count": 1},
                training={},
            ),
        )

    def test_training_leaves_another_model_alone_unless_told(self):
        from src.training.ppo import trainer

        self.old_network()
        with self.assertRaises(trainer.PilotInUseError):
            trainer.ShipTraining("Yehat", repository=self.repository, device="cpu", log=lambda _: None)

        training = trainer.ShipTraining(
            "Yehat", repository=self.repository, device="cpu", log=lambda _: None, replace_existing=True
        )
        self.addCleanup(training.close)

        backups = list((self.repository.user_dir.parent / "models_backup").glob("Yehat-01_*/Yehat-01.json"))
        self.assertEqual(len(backups), 1)
        self.assertFalse(self.repository.user_pilot("Yehat").exists)

    def test_training_moves_a_hand_installed_pilot_aside_rather_than_overwrite_it(self):
        from src.training.ppo import trainer

        trainer.install_pilot("Yehat", random_pilot(width=16), repository=self.repository)
        with self.assertRaises(trainer.PilotInUseError):
            trainer.ShipTraining("Yehat", repository=self.repository, device="cpu", log=lambda _: None)

        lines = []
        training = trainer.ShipTraining(
            "Yehat", repository=self.repository, device="cpu", log=lines.append, replace_existing=True
        )
        self.addCleanup(training.close)

        backups = list((self.repository.user_dir.parent / "models_backup").glob("Yehat-01_*/Yehat-01.json"))
        self.assertEqual(len(backups), 1)
        # The log names the backup from the data folder: the full path
        # doesn't fit the training screen.
        self.assertEqual(lines[0], f"Moved the old Yehat-01 to {Path('models_backup') / backups[0].parent.name}")
        self.assertEqual(training.stage, trainer.STAGE_COPY)

    def test_a_saved_pilot_plays_in_the_game_and_training_resumes_where_it_stopped(self):
        from src.training.model_loader import load_inference_model
        from src.training.ppo import learner as ppo_learner
        from src.training.ppo import trainer
        from src.training.pilot_network import PilotWeights

        copy = random_pilot(width=512)
        training = trainer.ShipTraining("Yehat", repository=self.repository, device="cpu", log=lambda _: None)
        self.addCleanup(training.close)
        training.state["copy"] = trainer.pilot_arrays(copy)
        training.state["stage"] = trainer.STAGE_PPO
        training.learner = ppo_learner.PPOLearner(copy, device="cpu")
        training.learner.update(LearnerTests().synthetic_fights(), ppo_learner.WARMUP_ITERATIONS)
        training.state["iteration"] = 7
        pilot = training.learner.pilot()
        training._save(pilot, note="test")

        stored = self.repository.user_pilot("Yehat")
        self.assertTrue(trainer.is_pilot(stored))
        self.assertTrue(pilot_training_state_path(stored.pth_path).exists())
        loaded = load_inference_model(stored, device_choice="cpu")
        played = PilotWeights.from_network(loaded.model)
        np.testing.assert_array_equal(played.layers[-1][0], pilot.layers[-1][0])

        resumed = trainer.ShipTraining("Yehat", repository=self.repository, device="cpu", log=lambda _: None)
        self.addCleanup(resumed.close)
        resumed._ensure_learner()
        self.assertEqual(resumed.iteration, 7)
        self.assertEqual(resumed.stage, trainer.STAGE_PPO)
        np.testing.assert_array_equal(resumed.learner.pilot().layers[0][0], pilot.layers[0][0])
        np.testing.assert_array_equal(
            trainer.pilot_from_arrays(resumed.state["copy"]).layers[0][0], copy.layers[0][0]
        )

    def test_training_state_for_more_inputs_is_refused_by_name(self):
        from src.training.ppo import trainer

        training = trainer.ShipTraining("Yehat", repository=self.repository, device="cpu", log=lambda _: None)
        self.addCleanup(training.close)
        training.state["copy"] = trainer.pilot_arrays(random_pilot(input_size=OBSERVATION_INPUT_SIZE + 1, width=8))
        training.state["stage"] = trainer.STAGE_PPO
        trainer._write_state(training.state_path, training.state)

        with self.assertRaisesRegex(RuntimeError, "delete it to start Yehat afresh"):
            trainer.ShipTraining("Yehat", repository=self.repository, device="cpu", log=lambda _: None)

    def test_training_state_for_fewer_inputs_resumes_with_them_added(self):
        from src.training.ppo import trainer

        training = trainer.ShipTraining("Yehat", repository=self.repository, device="cpu", log=lambda _: None)
        self.addCleanup(training.close)
        training.state["copy"] = trainer.pilot_arrays(random_pilot(input_size=OBSERVATION_INPUT_SIZE - 1, width=8))
        training.state["stage"] = trainer.STAGE_PPO
        trainer._write_state(training.state_path, training.state)

        resumed = trainer.ShipTraining("Yehat", repository=self.repository, device="cpu", log=lambda _: None)
        self.addCleanup(resumed.close)
        self.assertEqual(
            trainer.pilot_from_arrays(resumed.state["copy"]).input_size, OBSERVATION_INPUT_SIZE
        )

    def test_the_time_spent_on_a_ship_reaches_the_training_screen(self):
        from src.training.ppo import trainer
        from src.training.ppo.schedule import read_progress

        training = trainer.ShipTraining("Yehat", repository=self.repository, device="cpu", log=lambda _: None)
        self.addCleanup(training.close)
        training.state.update(stage=trainer.STAGE_PPO, iteration=4, seconds=900.0, copy_seconds=500.0)
        training._save(random_pilot(width=8), note="test")

        progress = read_progress("Yehat", self.repository.user_dir)
        self.assertEqual((progress.seconds, progress.copy_seconds), (900.0, 500.0))
        self.assertEqual(progress.seconds_per_iteration, 100.0)

    def test_clear_history_keeps_training_and_retains_the_old_champion_after_promotion(self):
        from src.training.harm import HARM_VERSION
        from src.training.ppo import pilot_files, trainer
        from src.training.ppo.schedule import read_progress

        def open_training():
            training = trainer.ShipTraining("Yehat", repository=self.repository, device="cpu", log=lambda _: None)
            self.addCleanup(training.close)
            return training

        directory = self.repository.user_dir
        training = open_training()
        pilot = random_pilot(width=8)
        champion = {
            "iteration": 110, "harm": HARM_VERSION, "seeds": list(trainer.EVALUATION_SEEDS),
            "panel_key": trainer.evaluation_fingerprint("Yehat"), "outputs": [1.0, 3.0],
            "dealt_difference": 0.5, "dealt_half_width": 0.1,
        }
        latest = dict(champion, iteration=140, outputs=[1.0, 2.0], dealt_difference=0.0, pace={"pilot_p90": 7})
        panel = {"iteration": 140, "harm": HARM_VERSION, "pool_newer": 0.2}
        training.state.update(stage=trainer.STAGE_PPO, iteration=140, seconds=900, copy_seconds=100,
                              evaluations=[champion, latest], panels=[panel], last_snapshot=140)
        self.assertTrue(training.consider_playable(champion, pilot))
        training._save(pilot, note="test")
        files = {path: path.read_bytes() for path in (training.model_path, training.state_path)}
        pilot_files.clear_history(directory, "Yehat")
        for path, original in files.items():
            self.assertEqual(path.read_bytes(), original)
        progress = read_progress("Yehat", directory)
        self.assertEqual((progress.iteration, progress.history_start, progress.playable_iteration), (0, 140, 0))
        margin = progress.dealt_history[0][2]
        self.assertAlmostEqual(margin, 1.96)
        self.assertEqual(progress.dealt_history, ((0, 2.0, margin),))
        self.assertFalse(progress.check_history or progress.panel_history or progress.panel)
        self.assertIsNone(progress.dealt_mean)
        self.assertIsNone(progress.pace_p90)
        self.assertEqual((progress.seconds, progress.copy_seconds), (0, 0))
        self.assertIsNone(progress.seconds_per_iteration)

        resumed = open_training()
        self.assertEqual((resumed.iteration, resumed.state["last_snapshot"]), (140, 140))
        self.assertEqual(len(resumed.state["evaluations"]), 2)
        self.assertIsNone(resumed.panel_iteration())
        resumed.state.update(iteration=141, seconds=905)
        resumed._save(pilot, note="before the next check")
        self.assertEqual(read_progress("Yehat", directory).dealt_history, progress.dealt_history)
        self.assertIsNone(read_progress("Yehat", directory).pace_p90)

        resumed = open_training()
        better = dict(champion, iteration=150, outputs=[2.0, 4.0], dealt_difference=1.5)
        resumed.state.update(iteration=150, seconds=950)
        resumed.state["evaluations"].append(better)
        self.assertTrue(resumed.panel_due(30))
        resumed.state["panels"].append(dict(panel, iteration=150))
        self.assertEqual((resumed.panel_iteration(), resumed.next_panel_iteration(30)), (10, 30))
        self.assertTrue(resumed.consider_playable(better, pilot))
        resumed._save(pilot, note="new champion")
        progress = read_progress("Yehat", directory)
        self.assertEqual(progress.dealt_history, ((0, 2.0, margin), (10, 3.0, margin)))
        self.assertEqual(progress.panel_history, ((10, 0.2),))
        self.assertEqual(progress.panel["iteration"], 10)
        self.assertEqual((progress.checked_iteration, progress.playable_iteration), (10, 10))
        self.assertEqual(progress.seconds_per_iteration, 5)
        resumed.state["iteration"] = 169
        self.assertFalse(resumed.panel_due(30))
        resumed.state["iteration"] = 170
        self.assertTrue(resumed.panel_due(30))
        pilot_files.clear_history(directory, "Yehat")
        progress = read_progress("Yehat", directory)
        self.assertEqual(progress.dealt_history, ((0, 3.0, margin),))
        self.assertEqual((progress.history_start, progress.seconds), (150, 0))

    def test_reset_at_143_runs_one_ten_iteration_turn_even_across_a_pause(self):
        import queue
        import threading
        from unittest import mock

        from src.training.ppo import learner, pilot_files, service, trainer
        from src.training.ppo.schedule import Schedule, load_schedule, read_progress, save_schedule

        directory = self.repository.user_dir
        path = directory.parent / "schedule.json"
        pilot = random_pilot(width=8)
        training = trainer.ShipTraining("Yehat", repository=self.repository, device="cpu", log=lambda _: None)
        self.addCleanup(training.close)
        training.state.update(stage=trainer.STAGE_PPO, iteration=143)
        training._save(pilot, note="test")
        pilot_files.clear_history(directory, "Yehat")
        save_schedule(Schedule(ships=("Yehat",), run_iterations=10, turn_iterations=10), path)
        updates = []
        messages = queue.Queue()
        stop = threading.Event()

        def iterate(ship, pool, *, check):
            ship.state["iteration"] += 1
            updates.append((ship.iteration, check))
            ship.on_update(ship.iteration)
            ship._save(pilot, note="test")
            if ship.iteration == 146:
                stop.set()

        def run():
            service._run(path, self.repository.default_dir, directory, messages, stop, 1, lambda _: None)

        with (
            mock.patch.object(learner, "configure_training", return_value=(training.device, training.runtime)),
            mock.patch.object(trainer, "open_pool"),
            mock.patch.object(trainer.ShipTraining, "iterate", iterate),
            mock.patch.object(trainer.ShipTraining, "end_turn") as end_turn,
            mock.patch("src.training.windows_qos.request_current_process_below_normal_priority") as lower,
            mock.patch("src.training.windows_qos.training_high_qos") as qos,
        ):
            run()
            qos.return_value.__exit__.assert_called_once_with(None, None, None)
            self.assertEqual(read_progress("Yehat", directory).iteration, 3)
            self.assertEqual(load_schedule(path).turn_end("Yehat"), 10)
            stop.clear()
            run()
        self.assertEqual(lower.call_count, 2)
        self.assertEqual(qos.return_value.__enter__.call_count, 2)
        self.assertEqual(qos.return_value.__exit__.call_count, 2)
        self.assertTrue(load_schedule(path).finished)
        self.assertEqual(read_progress("Yehat", directory).iteration, 10)
        self.assertEqual(updates, [(i, i == 153) for i in range(144, 154)])
        self.assertEqual([m["iteration"] for m in messages.queue if m["kind"] == "trained"], list(range(1, 11)))
        end_turn.assert_called_once()

    def test_every_check_and_panel_reaches_the_training_screen_under_its_harm(self):
        from src.training.harm import HARM_VERSION
        from src.training.ppo import trainer
        from src.training.ppo.schedule import read_progress

        training = trainer.ShipTraining("Yehat", repository=self.repository, device="cpu", log=lambda _: None)
        self.addCleanup(training.close)
        # Two checks from before checks recorded their harm, then two under
        # the current one; the panels recorded none until now, so each takes
        # its turn's check's.
        training.state.update(stage=trainer.STAGE_PPO, iteration=40)
        training.state["evaluations"] = [
            {"iteration": 0, "net_difference": -0.1, "net_half_width": 0.2, "nets": [1.0]},
            {"iteration": 10, "net_difference": 0.0, "net_half_width": 0.2},
            {"iteration": 20, "harm": HARM_VERSION, "dealt_difference": 0.3, "dealt_half_width": 0.25},
            {"iteration": 30, "harm": HARM_VERSION, "dealt_difference": 0.4, "dealt_half_width": 0.2,
             "net_difference": -0.3, "net_half_width": 0.1},
        ]
        training.state["panels"] = [
            {"iteration": 10, "pool_newer": 0.2, "results": {}},
            {"iteration": 20, "pool_newer": 0.15},
            {"iteration": 30, "pool_newer": None},
            {"iteration": 40, "harm": HARM_VERSION, "pool_newer": 0.1},
        ]
        pilot = random_pilot(width=8)
        training.state["champion"] = {"iteration": 20, "harm": HARM_VERSION, "pilot": trainer.pilot_arrays(pilot)}
        training._save(pilot, note="test")

        progress = read_progress("Yehat", self.repository.user_dir)
        self.assertEqual(progress.check_history, ((20, 0.3, 0.25), (30, 0.4, 0.2)))
        self.assertEqual(progress.dealt_difference, 0.4)
        self.assertEqual(progress.net_difference, -0.3)
        self.assertEqual(progress.older_checks, 2)
        self.assertEqual(progress.panel_history, ((20, 0.15), (40, 0.1)))
        self.assertEqual(progress.older_panels, 1)
        self.assertEqual(progress.playable_iteration, 20)

    def test_dealt_history_recovers_absolute_margins_from_prior_fights(self):
        from src.persistence import read_json
        from src.training.harm import HARM_VERSION
        from src.training.ppo import trainer
        from src.training.ppo.schedule import read_progress

        training = trainer.ShipTraining("Yehat", repository=self.repository, device="cpu", log=lambda _: None)
        self.addCleanup(training.close)
        pilot = random_pilot(width=8)
        check = {
            "iteration": 0, "harm": HARM_VERSION, "seeds": list(trainer.EVALUATION_SEEDS),
            "panel_key": trainer.evaluation_fingerprint("Yehat"),
            "outputs": [1.0, 3.0], "pilot": {"dealt": 2.0}, "baseline": {"dealt": 1.5},
            "dealt_difference": 0.5, "dealt_half_width": 0.1,
        }
        latest = dict(check, iteration=10, outputs=[1.0, 2.0], pilot={"dealt": 1.5}, dealt_difference=0.0)
        training.state.update(stage=trainer.STAGE_PPO, iteration=12, evaluations=[check, latest])
        training.consider_playable(check, pilot)
        training._save(pilot, note="test")
        progress = read_progress("Yehat", self.repository.user_dir)
        self.assertEqual((progress.checked_iteration, progress.playable_iteration), (10, 0))
        self.assertEqual((progress.dealt_mean, progress.coded_mean, progress.playable_mean), (1.5, 1.5, 2.0))
        self.assertEqual([point[:2] for point in progress.dealt_history], [(0, 2.0), (10, 1.5)])
        self.assertAlmostEqual(progress.dealt_history[0][2], 1.96)
        self.assertAlmostEqual(progress.dealt_history[1][2], 0.98)
        self.assertEqual(progress.check_history, ((0, 0.5, 0.1), (10, 0.0, 0.1)))

        # Legacy compact histories have only differences. Recover known
        # means without pretending the paired margins apply to them.
        metadata = read_json(training.metadata_path)
        saved = metadata["training"]
        # Recreate the inline history from before the SQLite migration.
        saved.pop("history_ref")
        saved["state_version"] = trainer.STATE_VERSION
        saved["history"] = trainer.result_history([check, latest], [])
        for entry in [*saved["history"]["checks"], saved["latest_evaluation"], saved["playable"]]:
            self.assertNotIn("outputs", entry)
            entry.pop("dealt_mean", None)
            entry.pop("dealt_mean_half_width", None)
        atomic_write_json(training.metadata_path, metadata)
        progress = read_progress("Yehat", self.repository.user_dir)
        self.assertEqual(progress.dealt_history, ((0, 2.0), (10, 1.5)))
        # A missing difference can be recovered from the same check's
        # full-precision means, independently of the selected pilot.
        saved["latest_evaluation"].pop("dealt_difference")
        saved["latest_evaluation"]["baseline"]["dealt"] = 2.057
        atomic_write_json(training.metadata_path, metadata)
        self.assertAlmostEqual(read_progress("Yehat", self.repository.user_dir).dealt_difference, -0.557)
        saved["playable"]["fingerprint"] = "older-build"
        saved["latest_evaluation"]["fingerprint"] = "newer-build"
        saved["latest_evaluation"]["baseline"]["dealt"] = 1.5
        atomic_write_json(training.metadata_path, metadata)
        self.assertEqual(read_progress("Yehat", self.repository.user_dir).dealt_history, ((0, 2.0), (10, 1.5)))
        saved["latest_evaluation"]["harm"] = HARM_VERSION - 1
        atomic_write_json(training.metadata_path, metadata)
        progress = read_progress("Yehat", self.repository.user_dir)
        self.assertIsNone(progress.dealt_mean)
        self.assertIsNone(progress.dealt_difference)
        self.assertIsNone(progress.coded_mean)
        self.assertEqual(progress.dealt_history, ())

    def test_rechecked_selected_pilot_uses_its_new_score_in_history(self):
        from src.training.harm import HARM_VERSION
        from src.training.ppo.trainer import result_history

        old = dict(iteration=10, harm=HARM_VERSION, outputs=[1.0, 2.0], dealt_difference=0.5, dealt_half_width=0.1)
        latest = dict(old, iteration=20, outputs=[1.0, 1.0], dealt_difference=0.0)
        selected = dict(old, outputs=[1.5, 2.0], dealt_difference=0.75, dealt_half_width=0.2)
        rows = result_history([old, latest], [], champion=selected)["checks"]
        self.assertEqual([row["iteration"] for row in rows], [10, 20])
        self.assertEqual(rows[0]["dealt_mean"], 1.75)
        self.assertAlmostEqual(rows[0]["dealt_mean_half_width"], 0.49)
        self.assertEqual((rows[0]["dealt_difference"], rows[0]["dealt_half_width"]), (0.75, 0.2))
        self.assertEqual(old["outputs"], [1.0, 2.0])

    def test_install_widens_a_schema_13_pilot_with_zero_weights(self):
        from src.training.model_loader import load_inference_model
        from src.training.ppo import trainer
        from src.training.pilot_network import PilotWeights

        old = random_pilot(input_size=655, width=16)
        self.old_network()
        with self.assertRaises(trainer.PilotInUseError):
            trainer.install_pilot("Yehat", old, repository=self.repository)
        trainer.install_pilot("Yehat", old, repository=self.repository, replace_existing=True, log=lambda _: None)

        loaded = load_inference_model(self.repository.user_pilot("Yehat"), device_choice="cpu")
        played = PilotWeights.from_network(loaded.model)
        self.assertEqual(played.input_size, OBSERVATION_INPUT_SIZE)
        np.testing.assert_array_equal(played.layers[0][0][:, :old.input_size], old.layers[0][0])
        np.testing.assert_array_equal(played.layers[0][0][:, old.input_size:], 0)
        observation = np.random.default_rng(2).normal(0, 1, OBSERVATION_INPUT_SIZE)
        # Float32 summation order can change when adding columns.
        np.testing.assert_allclose(
            played.logits(observation), old.logits(observation[:old.input_size]), rtol=1e-5, atol=1e-5
        )


if __name__ == "__main__":
    unittest.main()
