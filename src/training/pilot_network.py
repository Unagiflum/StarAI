"""PPO pilots: the policy network that flies a ship (spec D5, D6).

A pilot rescales each observation input by a mean and spread measured on its
baseline's play, clips the result at +/-``INPUT_CLIP``, and passes it through
ReLU layers to one logit per action. Pilots trained with enforced symmetry
average logits from both orientations. Battles fly the likeliest action.

The game loads a pilot like any slot model: ``<Ship>-NN.pth`` holds the
network (``save_training_checkpoint``), and the metadata's architecture has
``"kind": "pilot"``. The rescaling travels with the weights as buffers.

Training workers fly pilots with numpy alone (``PilotWeights``), so they need
neither PyTorch nor a GPU.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

from src.training import torch_backend
from src.training.contracts import ACTION_OUTPUT_SIZE, OBSERVATION_INPUT_SIZE, OBSERVATION_INPUT_SIZES


PILOT_ARCHITECTURE_KIND = "pilot"
PILOT_HIDDEN_WIDTH = 512
PILOT_HIDDEN_COUNT = 2
INPUT_CLIP = 10.0


def pilot_architecture_metadata(
    *,
    input_size: int = OBSERVATION_INPUT_SIZE,
    hidden_layer_width: int = PILOT_HIDDEN_WIDTH,
    hidden_layer_count: int = PILOT_HIDDEN_COUNT,
    enforce_symmetry: bool = False,
) -> dict[str, Any]:
    architecture = {
        "kind": PILOT_ARCHITECTURE_KIND,
        "input_size": int(input_size),
        "hidden_layer_width": int(hidden_layer_width),
        "hidden_layer_count": int(hidden_layer_count),
        "output_count": ACTION_OUTPUT_SIZE,
        "activation": "relu",
        "input_clip": INPUT_CLIP,
    }
    if enforce_symmetry:
        architecture["enforce_symmetry"] = True
    return architecture


def is_pilot_architecture(architecture: Mapping[str, Any] | None) -> bool:
    return isinstance(architecture, Mapping) and (
        architecture.get("kind") == PILOT_ARCHITECTURE_KIND
    )


def normalize_pilot_architecture(architecture: Mapping[str, Any]) -> dict[str, Any]:
    return pilot_architecture_metadata(
        input_size=int(architecture.get("input_size", OBSERVATION_INPUT_SIZE)),
        hidden_layer_width=int(architecture.get("hidden_layer_width", PILOT_HIDDEN_WIDTH)),
        hidden_layer_count=int(architecture.get("hidden_layer_count", PILOT_HIDDEN_COUNT)),
        enforce_symmetry=architecture.get("enforce_symmetry", False),
    )


_PILOT_NETWORK_CLASS = None


def pilot_network_class():
    """The PyTorch module class, defined lazily so torch stays optional."""

    global _PILOT_NETWORK_CLASS
    if _PILOT_NETWORK_CLASS is None:
        torch = torch_backend.require_torch()

        class PilotNetwork(torch.nn.Module):
            def __init__(self, input_size: int, width: int, count: int, enforce_symmetry: bool = False):
                super().__init__()
                self.register_buffer("input_mean", torch.zeros(input_size))
                self.register_buffer("input_scale", torch.ones(input_size))
                layers = []
                size = input_size
                for _ in range(count):
                    layers += [torch.nn.Linear(size, width), torch.nn.ReLU()]
                    size = width
                layers.append(torch.nn.Linear(size, ACTION_OUTPUT_SIZE))
                self.enforce_symmetry = enforce_symmetry
                if enforce_symmetry:
                    from src.training.ppo import reflection

                    self.layers = reflection.averaged_layers(torch, layers, policy=True)
                else:
                    self.layers = torch.nn.Sequential(*layers)

            def standardize(self, observations):
                return ((observations - self.input_mean) / self.input_scale).clamp(
                    -INPUT_CLIP, INPUT_CLIP
                )

            def forward(self, observations):
                return self.layers(self.standardize(observations))

            def logits_from_standardized(self, standardized):
                return self.layers(standardized)

        _PILOT_NETWORK_CLASS = PilotNetwork
    return _PILOT_NETWORK_CLASS


def build_pilot_network(architecture: Mapping[str, Any], device: Any | None = None):
    architecture = normalize_pilot_architecture(architecture)
    model = pilot_network_class()(
        architecture["input_size"],
        architecture["hidden_layer_width"],
        architecture["hidden_layer_count"],
        architecture.get("enforce_symmetry", False),
    )
    return model.to(device) if device is not None else model


def is_pilot_network(model) -> bool:
    return _PILOT_NETWORK_CLASS is not None and isinstance(model, _PILOT_NETWORK_CLASS)


@dataclass(frozen=True)
class PilotWeights:
    """A pilot as numpy arrays, for flying it without PyTorch.

    ``layers`` holds ``(weight, bias)`` for each hidden layer, then the
    output layer; a weight is ``(outputs, inputs)``, as in PyTorch.
    """

    mean: Any
    scale: Any
    layers: tuple[tuple[Any, Any], ...]
    enforce_symmetry: bool = False

    def __post_init__(self):
        if self.enforce_symmetry:
            import numpy as np
            from src.training.ppo import reflection

            # Workers record standardized observations for PPO. Reflecting
            # these must be equivalent to reflecting before rescaling.
            cols = reflection.COLUMNS
            if (self.mean.shape != cols.shape or self.scale.shape != cols.shape
                    or not np.array_equal(self.mean, self.mean[cols] * reflection.SIGNS)
                    or not np.array_equal(self.scale, self.scale[cols])):
                raise ValueError("Enforced reflection needs symmetric input normalization")

    @property
    def input_size(self) -> int:
        return int(self.mean.shape[0])

    def standardize(self, observations):
        import numpy as np

        values = np.asarray(observations, dtype=np.float32)
        return np.clip((values - self.mean) / self.scale, -INPUT_CLIP, INPUT_CLIP)

    def logits(self, observation):
        """Action logits for one observation (or a batch, one per row)."""

        return self.logits_from_standardized(self.standardize(observation))

    def logits_from_standardized(self, standardized):
        import numpy as np

        hidden = np.asarray(standardized, dtype=np.float32)
        if self.enforce_symmetry:
            from src.training.ppo import reflection

            flipped = hidden[..., reflection.COLUMNS] * reflection.SIGNS
            hidden = np.stack((hidden, flipped))
        for weight, bias in self.layers[:-1]:
            hidden = np.maximum(hidden @ weight.T + bias, 0.0)
        weight, bias = self.layers[-1]
        logits = hidden @ weight.T + bias
        if self.enforce_symmetry:
            return (logits[0] + logits[1][..., reflection.ACTIONS]) * 0.5
        return logits

    def choose_action(self, observation, rng=None) -> int:
        """The likeliest action, or with ``rng`` (a numpy Generator) one
        drawn from the policy."""

        logits = self.logits(observation)
        if rng is not None:
            # Gumbel-max draws from the softmax.
            logits = logits + rng.gumbel(size=logits.shape)
        return int(logits.argmax())

    def with_input_size(self, input_size: int) -> "PilotWeights":
        """The same pilot reading ``input_size`` inputs.

        Added inputs get zero weights (and a mean of 0, spread of 1), so the
        pilot plays as before and can learn to use them (spec D2).
        """

        import numpy as np

        extra = int(input_size) - self.input_size
        if extra < 0:
            raise ValueError("a pilot can gain inputs, not lose them")
        if extra == 0:
            return self
        first_weight, first_bias = self.layers[0]
        widened = np.concatenate(
            [first_weight, np.zeros((first_weight.shape[0], extra), np.float32)], axis=1
        )
        return PilotWeights(
            mean=np.concatenate([self.mean, np.zeros(extra, np.float32)]),
            scale=np.concatenate([self.scale, np.ones(extra, np.float32)]),
            layers=((widened, first_bias), *self.layers[1:]),
            enforce_symmetry=self.enforce_symmetry,
        )

    def architecture(self) -> dict[str, Any]:
        hidden = self.layers[:-1]
        return pilot_architecture_metadata(
            input_size=self.input_size,
            hidden_layer_width=int(hidden[0][0].shape[0]) if hidden else 0,
            hidden_layer_count=len(hidden),
            enforce_symmetry=self.enforce_symmetry,
        )

    def matchup_key(self, ship: str) -> str:
        """Identify the pilot that flew a check, independent of save progress.

        Older pilots fly with zeros for later inputs in evaluation. Use
        the same representation here, including the input normalization.
        """
        # The shipped table uses schema 14. Keep that representation for
        # pilots that still ignore all later inputs, including widened saves.
        size = OBSERVATION_INPUT_SIZES[14]
        pilot = self.with_input_size(max(size, self.input_size))
        first, bias = pilot.layers[0]
        if first[:, size:].any():
            size = pilot.input_size
        digest = hashlib.sha256()
        if self.enforce_symmetry:
            # Same raw weights can fly differently. Keep legacy keys intact.
            digest.update(b"enforced-reflection-v1")
        for pair in (
            (pilot.mean[:size], pilot.scale[:size]),
            (first[:, :size], bias),
            *pilot.layers[1:],
        ):
            for array in pair:
                digest.update(str(array.shape).encode("ascii"))
                digest.update(array.tobytes())
        return f"{ship}-{digest.hexdigest()}"

    # ----- conversion -------------------------------------------------

    @classmethod
    def from_network(cls, network) -> "PilotWeights":
        def array(tensor):
            return tensor.detach().cpu().float().numpy().copy()

        linear = [module for module in network.layers if hasattr(module, "weight")]
        return cls(
            mean=array(network.input_mean),
            scale=array(network.input_scale),
            layers=tuple((array(layer.weight), array(layer.bias)) for layer in linear),
            enforce_symmetry=network.enforce_symmetry,
        )

    def load_into(self, network) -> None:
        torch = torch_backend.require_torch()
        if self.enforce_symmetry != network.enforce_symmetry:
            raise ValueError("Pilot reflection mode differs from the network's")
        linear = [module for module in network.layers if hasattr(module, "weight")]
        if len(linear) != len(self.layers):
            raise ValueError("pilot layer count differs from the network's")
        with torch.no_grad():
            network.input_mean.copy_(torch.as_tensor(self.mean))
            network.input_scale.copy_(torch.as_tensor(self.scale))
            for layer, (weight, bias) in zip(linear, self.layers):
                layer.weight.copy_(torch.as_tensor(weight))
                layer.bias.copy_(torch.as_tensor(bias))

    def to_network(self, device: Any | None = None):
        network = build_pilot_network(self.architecture())
        self.load_into(network)
        return network.to(device) if device is not None else network

    def save(self, path: Path) -> None:
        """Write the arrays to ``path`` (numpy ``.npz``), atomically."""

        import os
        import tempfile

        import numpy as np

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"mean": self.mean, "scale": self.scale}
        if self.enforce_symmetry:
            arrays["enforce_symmetry"] = True
        for index, (weight, bias) in enumerate(self.layers):
            arrays[f"weight{index}"] = weight
            arrays[f"bias{index}"] = bias
        handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(handle, "wb") as file:
                np.savez(file, **arrays)
            os.replace(temporary, path)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise

    @classmethod
    def load(cls, path: Path) -> "PilotWeights":
        import numpy as np

        with np.load(Path(path)) as arrays:
            count = sum(1 for name in arrays.files if name.startswith("weight"))
            return cls(
                mean=arrays["mean"].astype(np.float32),
                scale=arrays["scale"].astype(np.float32),
                enforce_symmetry=bool(arrays.get("enforce_symmetry", False)),
                layers=tuple(
                    (
                        arrays[f"weight{index}"].astype(np.float32),
                        arrays[f"bias{index}"].astype(np.float32),
                    )
                    for index in range(count)
                ),
            )
