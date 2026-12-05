"""Value networks from the Monte Carlo trainer, kept so their models still
play. Nothing trains them any more; PPO pilots are ``pilot_network``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.training import torch_backend
from src.training.contracts import (
    ACTION_OUTPUT_SIZE,
    DEFAULT_NEW_MODEL_VALUE_HEAD,
    LEGACY_OBSERVATION_INPUT_SIZE,
    OBSERVATION_INPUT_SIZE,
    TRAINING_LOSS,
    VALUE_HEAD_DUELING,
    VALUE_HEAD_STANDARD,
    VALUE_HEADS,
)


SUPPORTED_LOSSES = ("mse", "huber")


@dataclass(frozen=True)
class ValueNetworkConfig:
    hidden_layer_width: int
    hidden_layer_count: int
    input_size: int = OBSERVATION_INPUT_SIZE
    output_count: int = ACTION_OUTPUT_SIZE
    optimizer: str = "adam"
    loss: str = TRAINING_LOSS
    head: str = DEFAULT_NEW_MODEL_VALUE_HEAD

    def validate(self) -> None:
        if self.input_size not in (OBSERVATION_INPUT_SIZE, LEGACY_OBSERVATION_INPUT_SIZE):
            raise ValueError(f"input_size must be {OBSERVATION_INPUT_SIZE}")
        if self.output_count != ACTION_OUTPUT_SIZE:
            raise ValueError(f"output_count must be {ACTION_OUTPUT_SIZE}")
        if self.hidden_layer_width <= 0:
            raise ValueError("hidden_layer_width must be positive")
        if self.hidden_layer_count <= 0:
            raise ValueError("hidden_layer_count must be positive")
        if self.optimizer != "adam":
            raise ValueError("only adam optimizer is currently supported")
        if self.loss not in SUPPORTED_LOSSES:
            raise ValueError(f"loss must be one of {SUPPORTED_LOSSES}")
        if self.head not in VALUE_HEADS:
            raise ValueError(f"head must be one of {VALUE_HEADS}")


_DUELING_NETWORK_CLASS = None


def dueling_value_network_class():
    """Return the dueling module class, defined lazily so torch stays optional."""

    global _DUELING_NETWORK_CLASS
    if _DUELING_NETWORK_CLASS is None:
        torch = torch_backend.require_torch()

        class DuelingValueNetwork(torch.nn.Module):
            """Q(s, a) = V(s) + A(s, a) - mean_a A(s, a).

            Every replay sample trains the shared state value, while each
            sample's selected action only has to explain its advantage.
            """

            def __init__(self, trunk, value_head, advantage_head):
                super().__init__()
                self.trunk = trunk
                self.value_head = value_head
                self.advantage_head = advantage_head

            def forward(self, observations):
                features = self.trunk(observations)
                value = self.value_head(features)
                advantage = self.advantage_head(features)
                return value + advantage - advantage.mean(dim=-1, keepdim=True)

        _DUELING_NETWORK_CLASS = DuelingValueNetwork
    return _DUELING_NETWORK_CLASS


def is_dueling_value_network(model) -> bool:
    return (
        _DUELING_NETWORK_CLASS is not None
        and isinstance(model, _DUELING_NETWORK_CLASS)
    )


def build_value_network(config: ValueNetworkConfig, device: Any | None = None):
    """Build a fully connected ReLU network with unrestricted linear outputs."""
    config.validate()
    torch = torch_backend.require_torch()
    layers = []
    input_size = config.input_size
    for _ in range(config.hidden_layer_count):
        layers.append(torch.nn.Linear(input_size, config.hidden_layer_width))
        layers.append(torch.nn.ReLU())
        input_size = config.hidden_layer_width
    if config.head == VALUE_HEAD_DUELING:
        model = dueling_value_network_class()(
            torch.nn.Sequential(*layers),
            torch.nn.Linear(input_size, 1),
            torch.nn.Linear(input_size, config.output_count),
        )
    else:
        layers.append(torch.nn.Linear(input_size, config.output_count))
        model = torch.nn.Sequential(*layers)
    if device is not None:
        model = model.to(device)
    return model


def value_network_config_from_architecture(
    architecture: Mapping[str, Any],
) -> ValueNetworkConfig:
    """Build a network config from normalized architecture metadata."""

    return ValueNetworkConfig(
        hidden_layer_width=int(architecture["hidden_layer_width"]),
        hidden_layer_count=int(architecture["hidden_layer_count"]),
        input_size=int(architecture.get("input_size", OBSERVATION_INPUT_SIZE)),
        head=str(architecture.get("head", VALUE_HEAD_STANDARD)),
    )


def _as_observation_tensor(observations, torch, device=None):
    tensor = observations
    if not torch.is_tensor(tensor):
        # Stack sequences of rows (including tuples of NumPy arrays) once;
        # converting a list of arrays directly is very slow in PyTorch.
        tensor = torch.as_tensor(
            np.asarray(tensor, dtype=np.float32),
            device=device,
        )
    else:
        tensor = tensor.to(device=device, dtype=torch.float32) if device else tensor.float()
    if tensor.ndim != 2 or tensor.shape[1] != OBSERVATION_INPUT_SIZE:
        raise ValueError(f"observations must have shape [batch, {OBSERVATION_INPUT_SIZE}]")
    return tensor


def predict_action_values(model, observations):
    """Return raw action values for a batch of observations."""
    torch = torch_backend.require_torch()
    device = next(model.parameters()).device
    tensor = _as_observation_tensor(observations, torch, device)
    model.eval()
    with torch.no_grad():
        return model(tensor)
