"""Write a PPO pilot as an ordinary game model, with no change to the game.

Pilots rescale their inputs, clip((x - mean) / spread, -10, 10), which game
models don't do. An extra first layer does it exactly with ReLUs:
clip(z) = relu(z + 10) - relu(z - 10) - 10.

    python work/ppo/convert_pilot.py Yehat <policy.npz> <output folder> [--slot 1]

Kept as the record of how the Yehat pilot of 2026-12-04 was made. It no
longer runs: spec D12 removed the game model format it writes, and with it
the modules it imports.
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch

from src.persistence import atomic_write_json
from src.training.contracts import ACTION_OUTPUT_SIZE as ACTIONS, OBSERVATION_INPUT_SIZE as INPUTS, VALUE_HEAD_STANDARD
from src.training.model_registry import metadata_from_state, model_architecture_metadata, model_paths
from src.training.replay import save_training_checkpoint
from src.training.value_network import ValueNetworkConfig, build_value_network


def convert(net):
    width = 2 * INPUTS
    model = build_value_network(ValueNetworkConfig(width, 3, head=VALUE_HEAD_STANDARD))
    linear = [layer for layer in model if isinstance(layer, torch.nn.Linear)]
    with torch.no_grad():
        for layer in linear:
            layer.weight.zero_(); layer.bias.zero_()
        scale = torch.tensor(np.diag(1.0 / net["sd"].astype(np.float64)))
        shift = torch.tensor(-net["mu"].astype(np.float64) / net["sd"])
        linear[0].weight[:INPUTS] = scale; linear[0].bias[:INPUTS] = shift + 10
        linear[0].weight[INPUTS:] = scale; linear[0].bias[INPUTS:] = shift - 10
        (w1, b1), (w2, b2) = [(torch.tensor(w), torch.tensor(b)) for w, b in net["hidden"]]
        n1, n2 = len(b1), len(b2)
        linear[1].weight[:n1, :INPUTS] = w1; linear[1].weight[:n1, INPUTS:] = -w1
        linear[1].bias[:n1] = b1 - 10 * w1.sum(1)
        linear[2].weight[:n2, :n1] = w2; linear[2].bias[:n2] = b2
        linear[3].weight[:, :n2] = torch.tensor(net["out"][0]); linear[3].bias[:] = torch.tensor(net["out"][1])
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ship"); parser.add_argument("policy"); parser.add_argument("folder", type=Path)
    parser.add_argument("--slot", type=int, default=1); parser.add_argument("--iterations", type=int, default=200)
    args = parser.parse_args()
    net = np.load(args.policy, allow_pickle=True)["net"].item()
    model = convert(net)
    args.folder.mkdir(parents=True, exist_ok=True)
    weights, info = model_paths(args.folder, args.ship, args.slot)
    save_training_checkpoint(weights, model, extra_state={"completed_batches": args.iterations})
    atomic_write_json(info, metadata_from_state(
        ship=args.ship, slot=args.slot, description="PPO",
        architecture=model_architecture_metadata(2 * INPUTS, 3, head=VALUE_HEAD_STANDARD),
        training={}, progress={"completed_batches": args.iterations},
        game_settings=dict(ship_directions=64, asteroid_count=5, repeat_key_delay=3, perception_delay_frames=5, fps=24)))
    print(f"wrote {weights} ({weights.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
