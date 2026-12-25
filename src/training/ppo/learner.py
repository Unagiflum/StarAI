"""PPO learning on the GPU (or CPU): the copy, the critic and the policy update.

The schedule supplies the exploiter's penalty half-life (spec D5).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import os
from typing import Any, Callable, Sequence

import numpy as np

from src.training import torch_backend
from src.training.pilot_network import (
    PILOT_HIDDEN_WIDTH,
    PilotWeights,
    build_pilot_network,
    pilot_architecture_metadata,
)
from src.training.ppo import reflection
from src.training.ppo.rollout import Fight, stable_seed


# Discount per frame and GAE lambda.
GAMMA = 0.998
LAMBDA = 0.97
POLICY_LEARNING_RATE = 2e-4
CRITIC_LEARNING_RATE = 3e-4
MINIBATCH = 8192
EPOCHS = 8
CLIP_LOW, CLIP_HIGH = 0.8, 1.2
# An update stops early once the policy has moved this far (approximate KL).
KL_STOP = 0.02
ENTROPY_WEIGHT = 1e-3
POLICY_GRADIENT_CLIP = 0.5
CRITIC_GRADIENT_CLIP = 1.0
# The first iterations train only the critic.
WARMUP_ITERATIONS = 3
# The penalty for straying from the copy decays after warmup. Shorter
# exploiter training gives the policy less time to specialize.
STRAY_WEIGHT = 0.3
STRAY_HALF_LIFE = 15
STRAY_HALF_LIVES = 6
# Copying: rescaling spreads get this floor, so constant inputs stay finite.
SCALE_FLOOR = 1e-2
COPY_EPOCHS = 12
# Original draws per update. Each contributes two supervised examples.
COPY_BATCH = 2048
COPY_LEARNING_RATE = 1e-3
COPY_WEIGHT_DECAY = 1e-4

# Change the checkpoint version when changing this recipe. Each draw depends
# on its logical step, never on how many modules a restart reconstructed.
SEED_VERSION = "ppo-v1"
CUBLAS_WORKSPACE = ":4096:8"


def configure_training(device=None):
    """Set up the learner process before CUDA or the worker pool starts."""
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if workspace is None and device != "cpu":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE
    torch = torch_backend.require_torch()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    target = torch.device(device)
    if target.type == "cuda":
        if workspace is None and torch.cuda.is_initialized():
            del os.environ["CUBLAS_WORKSPACE_CONFIG"]
            raise RuntimeError("CUDA already initialized without deterministic training settings")
        if workspace not in (None, CUBLAS_WORKSPACE):
            raise RuntimeError(f"Start training with CUBLAS_WORKSPACE_CONFIG={CUBLAS_WORKSPACE} before CUDA loads")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA training requested but unavailable")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    settings = dict(seeds=SEED_VERSION, torch=str(torch.__version__), threads=torch.get_num_threads(),
                    device=target.type)
    if target.type == "cuda":
        settings.update(gpu=torch.cuda.get_device_name(target), workspace=CUBLAS_WORKSPACE)
    return str(target), settings


def stream_seed(*parts):
    return stable_seed(SEED_VERSION, *parts)


def stray_weight(iteration: int, half_life: int = STRAY_HALF_LIFE) -> float:
    """The straying penalty's weight for the update at ``iteration`` (from 0)."""

    after = int(iteration) - WARMUP_ITERATIONS
    if after > STRAY_HALF_LIVES * half_life:
        return 0.0
    return STRAY_WEIGHT * 0.5 ** (max(0, after) / half_life)


def _batched_advantages(fights, values, final_values, gamma, own_loss, lengths):
    """Vectorize independent fights. Keep the backward recurrence in time order."""
    shape = (max(lengths), len(fights))
    result = np.zeros(shape, np.float32)
    continues = np.zeros(shape, bool)
    start = 0
    for i, (fight, n) in enumerate(zip(fights, lengths, strict=True)):
        if not n:
            continue
        reward = fight.learning_rewards(own_loss)
        value = values[start:start + n]
        start += n
        # The final row of a fight never takes a value from the padding.
        col = result[:n, i]
        if fight.ends[-1]:
            col[-1] = reward[-1] - value[-1]
        elif final_values is not None and final_values[i] is not None:
            col[-1] = reward[-1] + gamma * final_values[i] - value[-1]
        alive = continues[:n - 1, i]
        np.logical_not(fight.ends[:-1], out=alive)
        # Preserve terminal subtraction (including signed zero) and round
        # after each float32 operation, just as in the single-fight path.
        col[:-1] = reward[:-1]
        np.add(col[:-1], gamma * value[1:], out=col[:-1], where=alive)
        col[:-1] -= value[:-1]
    decay = gamma * LAMBDA
    for t in range(len(result) - 2, -1, -1):
        np.add(result[t], decay * result[t + 1], out=result[t], where=continues[t])
    return np.concatenate([result[:n, i] for i, n in enumerate(lengths)])


def advantages(
    fights: Sequence[Fight], values: np.ndarray, final_values: Sequence[float | None] | None = None,
    *, gamma: float = GAMMA, own_loss: float = 1.0,
) -> np.ndarray:
    """GAE for every sample, fight by fight.

    A life's end is terminal. A fight cut off at its length is not: the
    battle has no time limit, and the pilot can't see the fight's clock. Its
    last sample bootstraps from the critic's value of the observation after
    the last frame (``final_values``, one per fight, None where there is
    none). Without that value its advantage is left at 0 and the sample is
    not trained on (``trainable_samples``).
    """

    if len(fights) >= 16 and own_loss == 1.0 and type(gamma) is float and getattr(values, "dtype", None) == np.float32:
        lengths = list(map(len, fights))
        # Bound padding for mixed lengths. Keep unusual input dtypes on
        # the scalar path, where NumPy promotion may use double precision.
        if (max(lengths) * len(lengths) <= 2 * sum(lengths)
                and all(f.learning_rewards(own_loss).dtype == np.float32 for f in fights)
                and (final_values is None or all(v is None or type(v) is float for v in final_values))):
            return _batched_advantages(fights, values, final_values, gamma, own_loss, lengths)

    return _individual_advantages(fights, values, final_values, gamma=gamma, own_loss=own_loss)


def _individual_advantages(fights, values, final_values, *, gamma, own_loss):
    out_all = []
    start = 0
    for index, fight in enumerate(fights):
        rewards, ends = fight.learning_rewards(own_loss), fight.ends
        count = len(rewards)
        value = values[start:start + count]
        start += count
        out = np.zeros(count, np.float32)
        if count == 0:
            out_all.append(out)
            continue
        final = None if final_values is None else final_values[index]
        if ends[-1]:
            last = rewards[-1] - value[-1]
        elif final is not None:
            last = rewards[-1] + gamma * final - value[-1]
        else:
            last = 0.0
        out[-1] = last
        for t in range(count - 2, -1, -1):
            if ends[t]:
                last = rewards[t] - value[t]
            else:
                last = rewards[t] + gamma * value[t + 1] - value[t] + gamma * LAMBDA * last
            out[t] = last
        out_all.append(out)
    return np.concatenate(out_all) if out_all else np.zeros(0, np.float32)


def trainable_samples(fights: Sequence[Fight]) -> np.ndarray:
    """Indices of samples with a known successor: all but a fight's last,
    unless its life ended there or the fight kept the observation after
    it."""

    keep = []
    start = 0
    for fight in fights:
        count = len(fight)
        if count:
            keep.append(np.arange(start, start + count - 1))
            if fight.ends[-1] or getattr(fight, "final_observation", None) is not None:
                keep.append(np.array([start + count - 1]))
        start += count
    return np.concatenate(keep) if keep else np.zeros(0, np.int64)


def _critic(torch, input_size: int, device, *, enforce_symmetry: bool):
    width = PILOT_HIDDEN_WIDTH
    layers = [
        torch.nn.Linear(input_size, width),
        torch.nn.ReLU(),
        torch.nn.Linear(width, width),
        torch.nn.ReLU(),
        torch.nn.Linear(width, 1),
    ]
    if enforce_symmetry:
        return reflection.averaged_layers(torch, layers, policy=False).to(device)
    return torch.nn.Sequential(*layers).to(device)


def input_rescaling(observations: np.ndarray, chunk: int = 65536, *, mirror: bool = False):
    """Each input's mean and spread (plus ``SCALE_FLOOR``), in float64."""

    total = np.zeros(observations.shape[1])
    squares = np.zeros(observations.shape[1])
    for start in range(0, len(observations), chunk):
        part = np.asarray(observations[start:start + chunk], dtype=np.float64)
        total += part.sum(0)
        squares += (part * part).sum(0)
    count = max(1, len(observations))
    if mirror:
        # Pool both orientations exactly without duplicating the dataset.
        total = (total + total[reflection.COLUMNS] * reflection.SIGNS) / 2
        squares = (squares + squares[reflection.COLUMNS]) / 2
    mean = total / count
    spread = np.sqrt(np.maximum(squares / count - mean * mean, 0.0))
    return mean.astype(np.float32), (spread + SCALE_FLOOR).astype(np.float32)


def fit_copy(observations: np.ndarray, labels: np.ndarray, *, device, seed: int = 0,
             mirror: bool = True) -> tuple[PilotWeights, float]:
    """Train a pilot to choose the baseline's actions; return it and its last
    loss. Pair every draw with its reflection. The offline control can
    disable mirroring without changing initialization or sampled rows."""

    torch = torch_backend.require_torch()
    mean, scale = input_rescaling(observations, mirror=mirror)
    # Linear layers initialize on CPU before moving to the learner device.
    # Seed only that generator, and restore it even if construction fails.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(stream_seed("copy network", seed))
        network = build_pilot_network(
            pilot_architecture_metadata(input_size=observations.shape[1]), device=device
        )
    generator = torch.Generator().manual_seed(stream_seed("copy rows", seed))
    if mirror:
        transform = reflection.Reflection(torch, device)
    with torch.no_grad():
        network.input_mean.copy_(torch.as_tensor(mean))
        network.input_scale.copy_(torch.as_tensor(scale))
    # Kept as stored (float16) and widened a batch at a time.
    inputs = torch.from_numpy(np.asarray(observations))
    targets = torch.from_numpy(np.asarray(labels, np.int64))
    count = len(inputs)
    steps = max(1, COPY_EPOCHS * (count // COPY_BATCH))
    optimizer = torch.optim.AdamW(
        network.parameters(), COPY_LEARNING_RATE, weight_decay=COPY_WEIGHT_DECAY
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, COPY_LEARNING_RATE, total_steps=steps + 1
    )
    loss = torch.zeros(())
    network.train()
    for _ in range(steps):
        rows = torch.randint(0, count, (min(COPY_BATCH, count),), generator=generator)
        batch = inputs[rows].to(device).float()
        actions = targets[rows].to(device)
        if mirror:
            # One mean loss and optimizer step over both orientations.
            batch = torch.cat((batch, transform.observations(batch)))
            actions = torch.cat((actions, transform.actions[actions]))
        logits = network(batch)
        loss = torch.nn.functional.cross_entropy(logits, actions)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    network.eval()
    return PilotWeights.from_network(network), loss.item()


@dataclass(frozen=True)
class UpdateStats:
    samples: int
    lives: int
    fights: int
    reward: float
    explained_variance: float
    entropy: float
    approximate_kl: float
    strayed: float
    stray_weight: float
    policy_updated: bool

    # The reward's quiet cost (spec D11), included in ``reward``.
    quiet_cost: float = 0.0

    @property
    def reward_per_life(self) -> float:
        return self.reward / max(1, self.lives)

    @property
    def net_harm_per_life(self) -> float:
        """Harm dealt minus harm taken, without the quiet cost."""

        return (self.reward + self.quiet_cost) / max(1, self.lives)

    @property
    def quiet_cost_per_fight(self) -> float:
        return self.quiet_cost / max(1, self.fights)


def _cuda_progress(stream, report):
    """Count finished GPU work even when the host queues batches ahead.
    Enqueue at most 100 markers, and only wait after all work is queued."""
    pending = deque()

    def progress(done, total):
        if not done:
            report(done, total)
            return
        if done != total and done % ((total + 99) // 100):
            return
        pending.append((done, stream.record_event()))
        while pending:
            count, event = pending[0]
            if done == total:
                event.synchronize()
            elif not event.query():
                break
            pending.popleft()
            report(count, total)

    return progress


class PPOLearner:
    """The policy, its copy (to stray from), the critic, and their optimizers."""

    def __init__(self, copy: PilotWeights, *, device, policy: PilotWeights | None = None, seed: int = 0):
        torch = self.torch = torch_backend.require_torch()
        self.device = device
        self.seed = seed
        if policy is not None and policy.enforce_symmetry != copy.enforce_symmetry:
            raise ValueError("Policy and frozen copy must use the same reflection mode")
        with torch.random.fork_rng(devices=[]):
            self.policy = (policy or copy).to_network(device)
            self.teacher = copy.to_network(device)
            torch.random.default_generator.manual_seed(stream_seed("critic", seed))
            # All value calls, including warmup and bootstrap, use the same
            # averaging rule. Each real action still supplies a single ratio.
            self.critic = _critic(torch, copy.input_size, device, enforce_symmetry=copy.enforce_symmetry)
        self.teacher.eval()
        for parameter in self.teacher.parameters():
            parameter.requires_grad_(False)
        self.policy_optimizer = torch.optim.Adam(
            self.policy.parameters(), POLICY_LEARNING_RATE, eps=1e-5
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), CRITIC_LEARNING_RATE, eps=1e-5
        )

    # ----- persistence ----------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "policy": self.policy.state_dict(),
            "teacher": self.teacher.state_dict(),
            "critic": self.critic.state_dict(),
            "policy_optimizer": self.policy_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
        }

    def load_state_dict(self, state) -> None:
        self.seed = state["seed"]
        self.policy.load_state_dict(state["policy"])
        # New checkpoints reconstruct the frozen teacher from the baseline copy.
        if "teacher" in state:
            self.teacher.load_state_dict(state["teacher"])
        self.critic.load_state_dict(state["critic"])
        self.policy_optimizer.load_state_dict(state["policy_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])

    def pilot(self) -> PilotWeights:
        return PilotWeights.from_network(self.policy)

    # ----- the update -----------------------------------------------------

    def _final_values(self, fights: Sequence[Fight]) -> list[float | None]:
        """The critic's value of each cut-off fight's observation after its
        last frame (None where the fight has none)."""

        torch = self.torch
        found = [
            index
            for index, fight in enumerate(fights)
            if not fight.ends[-1] and getattr(fight, "final_observation", None) is not None
        ]
        out: list[float | None] = [None] * len(fights)
        if not found:
            return out
        stacked = np.stack([np.asarray(fights[index].final_observation, np.float32) for index in found])
        with torch.no_grad():
            computed = self.critic(torch.from_numpy(stacked).to(self.device)).squeeze(1).cpu().numpy()
        for index, value in zip(found, computed):
            out[index] = float(value)
        return out

    def _can_cache_teacher(self, inputs):
        torch = self.torch
        return (inputs.is_cuda and torch.are_deterministic_algorithms_enabled()
                and torch.get_float32_matmul_precision() == "highest"
                and not torch.is_autocast_enabled())

    def _teacher_cache(self, inputs, storage, check_rows):
        """Use full-size batches throughout. Check row reordering before any reuse."""
        if len(check_rows) < MINIBATCH:
            return None
        torch = self.torch

        def scores(x):
            logits = self.teacher.logits_from_standardized(x.float())
            return torch.nn.functional.log_softmax(logits, 1)

        with torch.no_grad():
            # The last window overlaps its predecessor so the matrix shape
            # stays fixed. A short training batch always gets a direct call.
            for start in range(0, len(inputs), MINIBATCH):
                end = min(start + MINIBATCH, len(inputs))
                storage[end - MINIBATCH:end] = scores(inputs[end - MINIBATCH:end])
            # Some kernels round differently at different row positions.
            # Compare the first real shuffle, including both orientations
            # for marked pilots, before taking any optimizer steps.
            direct = scores(inputs[check_rows])
            if torch.equal(direct.view(torch.int32), storage[check_rows].view(torch.int32)):
                return storage
        return None

    def update(
        self,
        fights: Sequence[Fight],
        iteration: int,
        *,
        generator=None,
        gamma: float = GAMMA,
        own_loss: float = 1.0,
        symmetry: float = 0.0,
        stray_half_life: int = STRAY_HALF_LIFE,
        progress: Callable[[int, int], None] | None = None,
    ) -> UpdateStats:
        """Update on ``fights``, the fights of ``iteration``. Before
        ``WARMUP_ITERATIONS`` only the critic learns."""
        torch = self.torch
        functional = torch.nn.functional
        device = self.device
        if symmetry:
            transform = reflection.Reflection(torch, device)
            if not transform.compatible(torch, self.policy):
                raise ValueError("PPO reflection needs a copy with symmetric input normalization")
        if generator is None:
            generator = torch.Generator(device=device).manual_seed(stream_seed("minibatches", self.seed, iteration))
        fights = [fight for fight in fights if len(fight)]
        inputs = torch.from_numpy(np.concatenate([f.observations for f in fights])).to(device)
        actions = torch.from_numpy(np.concatenate([f.actions for f in fights])).to(device)
        count = len(inputs)
        stopped = iteration < WARMUP_ITERATIONS
        stray = stray_weight(iteration, stray_half_life)
        with torch.no_grad():
            values = torch.cat(
                [self.critic(chunk.float()).squeeze(1) for chunk in inputs.split(65536)]
            )
            old_log = torch.cat(
                [
                    functional.log_softmax(self.policy.logits_from_standardized(chunk.float()), 1)
                    for chunk in inputs.split(65536)
                ]
            )
            old_log_prob = old_log.gather(1, actions[:, None]).squeeze(1)
            entropy = float(-(old_log.exp() * old_log).sum(1).mean())
            # gather has copied the chosen actions. The full probability
            # buffer can now hold the frozen copy's scores for this update.
            cache = None
            if not stopped and stray and EPOCHS > 1 and self._can_cache_teacher(inputs):
                cache = old_log
            del old_log
            final_values = self._final_values(fights)
        value_array = values.cpu().numpy()
        advantage = advantages(fights, value_array, final_values, gamma=gamma, own_loss=own_loss)
        returns = torch.from_numpy(advantage + value_array).to(device)
        explained = float(1 - np.var(advantage) / max(1e-8, np.var(advantage + value_array)))
        normalized = torch.from_numpy(
            (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        ).to(device)
        keep = torch.from_numpy(trainable_samples(fights)).to(device)
        approximate_kl = strayed = 0.0
        # A reflected policy, critic and frozen copy see exactly the same
        # rows in the same order. Build both orientations once per batch.
        paired = self.policy.enforce_symmetry
        critic = self.critic.forward_paired if paired else self.critic
        policy = self.policy.layers.forward_paired if paired else self.policy.logits_from_standardized
        teacher = self.teacher.layers.forward_paired if paired else self.teacher.logits_from_standardized
        policy_updated = False
        # All epochs update the critic, even after a policy KL stop. Report
        # optimizer steps without adding device reads to the minibatch loop.
        total = EPOCHS * ((len(keep) + MINIBATCH - 1) // MINIBATCH)
        if progress:
            if inputs.is_cuda:
                progress = _cuda_progress(torch.cuda.current_stream(device), progress)
            progress(0, total)
        for epoch in range(EPOCHS):
            order = keep[torch.randperm(len(keep), device=device, generator=generator)]
            if epoch == 0 and cache is not None:
                cache = self._teacher_cache(inputs, cache, order[:MINIBATCH])
            kls = []
            batches = order.split(MINIBATCH)
            for index, rows in enumerate(batches):
                if progress and (index or epoch):
                    progress(epoch * len(batches) + index, total)
                standardized = inputs[rows].float()
                batch = self.critic.pair(standardized) if paired else standardized
                predicted = critic(batch).squeeze(1)
                critic_loss = functional.mse_loss(predicted, returns[rows])
                if symmetry:
                    reflected = transform.observations(standardized)
                    opposite = self.critic(reflected).squeeze(1)
                    critic_loss += symmetry * functional.mse_loss(predicted, opposite)
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), CRITIC_GRADIENT_CLIP)
                self.critic_optimizer.step()
                if stopped:
                    continue
                log_prob_all = functional.log_softmax(policy(batch), 1)
                log_prob = log_prob_all.gather(1, actions[rows, None]).squeeze(1)
                log_ratio = log_prob - old_log_prob[rows]
                ratio = log_ratio.exp()
                weights = normalized[rows]
                gain = torch.min(ratio * weights, ratio.clamp(CLIP_LOW, CLIP_HIGH) * weights).mean()
                # Once the penalty is zero, only the last distance of the
                # last active epoch is reported. Any epoch may trigger KL stop.
                if stray or rows is batches[-1]:
                    with torch.no_grad():
                        teacher_log = (cache[rows] if cache is not None and len(rows) == MINIBATCH
                                       else functional.log_softmax(teacher(batch), 1))
                    distance = (teacher_log.exp() * (teacher_log - log_prob_all)).sum(1).mean()
                policy_entropy = -(log_prob_all.exp() * log_prob_all).sum(1).mean()
                loss = -gain + stray * distance if stray else -gain
                loss = loss - ENTROPY_WEIGHT * policy_entropy
                if symmetry:
                    # Only the real sample supplies a PPO ratio and advantage.
                    other_log = functional.log_softmax(self.policy.logits_from_standardized(reflected), 1)
                    loss += symmetry * transform.policy_distance(log_prob_all, other_log)
                self.policy_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), POLICY_GRADIENT_CLIP)
                self.policy_optimizer.step()
                policy_updated = True
                kls.append((ratio.detach() - 1 - log_ratio.detach()).mean())
            if kls:
                # One host read per active epoch. Keep the original NumPy
                # mean of Python floats, including the short final minibatch.
                values = torch.stack([*kls, distance.detach()]).tolist()
                strayed = values.pop()
                approximate_kl = float(np.mean(values))
                stopped = stopped or approximate_kl > KL_STOP
        if progress:
            progress(total, total)
        lives = int(sum(float(f.ends.sum()) for f in fights)) + len(fights)
        return UpdateStats(
            samples=count,
            lives=lives,
            fights=len(fights),
            reward=float(sum(float(f.rewards.sum()) for f in fights)),
            explained_variance=explained,
            entropy=entropy,
            approximate_kl=approximate_kl,
            strayed=strayed,
            stray_weight=stray,
            policy_updated=policy_updated,
            quiet_cost=float(sum(float(getattr(f, "quiet_cost", 0.0)) for f in fights)),
        )

