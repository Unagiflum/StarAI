"""Left/right reflection across the arena's vertical axis (PPO D21).

An observation transforms by a signed permutation. Use it on raw rows,
or on standardized rows only when their normalization commutes with it.
"""

import numpy as np

from src.training.contracts import ACTION_INDEX_TABLE, OBSERVATION_FIELD_NAMES


def _observation_map():
    odd = {
        "absolute_heading_sine", "absolute_x_velocity", "local_right_velocity",
        "opponent_bearing_sine", "orz_turret_relative_sine",
        "relative_bearing_sine", "relative_right_velocity", "relative_lateral_velocity",
        "self_confusion_turn", "enemy_confusion_turn", "omitted_attack_bearing_sine",
    }
    fields = OBSERVATION_FIELD_NAMES
    columns = np.arange(len(fields), dtype=np.int64)
    signs = np.array([-1 if field.rsplit(".", 1)[-1] in odd else 1 for field in fields],
                     dtype=np.float32)
    for ship in ("self", "enemy"):
        for suffix in ("held", "repeat_countdown"):
            left = fields.index(f"{ship}.left_{suffix}")
            right = fields.index(f"{ship}.right_{suffix}")
            columns[left], columns[right] = right, left
    return columns, signs


def _action_map():
    index = {a.held_controls: i for i, a in enumerate(ACTION_INDEX_TABLE)}
    swap = {"turn_left": "turn_right", "turn_right": "turn_left"}
    # Simultaneous left and right are excluded, so control order is stable.
    return np.array([index[tuple(swap.get(key, key) for key in a.held_controls)]
                     for a in ACTION_INDEX_TABLE], dtype=np.int64)


COLUMNS, SIGNS = _observation_map()
ACTIONS = _action_map()


def averaged_layers(torch, layers, *, policy):
    """Evaluate both orientations in one pass, preserving parameter names.

    The maps follow the network between CPU and GPU. They are derived from
    the observation and action schemas, so checkpoints only need the mode.
    """
    class Average(torch.nn.Sequential):
        def pair(self, rows):
            flipped = rows.index_select(1, self.columns) * self.signs
            return torch.cat((rows, flipped))

        def forward_paired(self, paired):
            """Also accepts pairs prepared once for the three PPO networks."""
            a, b = super().forward(paired).chunk(2)
            if self.actions is not None:
                b = b.index_select(1, self.actions)
            return (a + b) * 0.5

        def forward(self, x):
            values = self.forward_paired(self.pair(x.reshape(-1, x.shape[-1])))
            return values.reshape(*x.shape[:-1], values.shape[-1])

    result = Average(*layers)
    result.register_buffer("columns", torch.as_tensor(COLUMNS), persistent=False)
    result.register_buffer("signs", torch.as_tensor(SIGNS), persistent=False)
    result.register_buffer("actions", torch.as_tensor(ACTIONS) if policy else None, persistent=False)
    return result


class Reflection:
    """Create index tensors once per fit on the learner device."""

    def __init__(self, torch, device):
        self.columns = torch.as_tensor(COLUMNS, device=device)
        self.signs = torch.as_tensor(SIGNS, device=device)
        self.actions = torch.as_tensor(ACTIONS, device=device)

    def observations(self, rows):
        return rows.index_select(1, self.columns) * self.signs

    def compatible(self, torch, policy):
        return (policy.input_mean.shape == self.signs.shape
                and torch.equal(policy.input_mean, policy.input_mean[self.columns] * self.signs)
                and torch.equal(policy.input_scale, policy.input_scale[self.columns]))

    def policy_distance(self, log_p, reflected_log_p):
        """Mean of the two KL directions after restoring the action order."""
        log_q = reflected_log_p.index_select(1, self.actions)
        return 0.5 * ((log_p.exp() - log_q.exp()) * (log_p - log_q)).sum(1).mean()
