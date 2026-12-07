"""Prototype: improve a network copy of a ship's baseline with PPO.

The policy starts as the copy (``clone_<ship>_3.npz``) and fights every ship's
scripted baseline. Its reward is the deployment score's harm: damage and kill
harm dealt before its ship is destroyed. A penalty for straying from the copy
fades out, so the copy is a starting point, not a ceiling.

    python work/ppo/ppo_prototype.py train Yehat --iterations 150
    python work/ppo/ppo_prototype.py final Yehat
"""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # One thread per worker: they share the CPUs.
import argparse, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

import src.training.baseline.controller as controller_module
from src.training.baseline import arena, deployment
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER as SHIPS
from src.training.harm import HARM_DAMAGE_ENEMY, HARM_KILL_ENEMY, HarmTracker

def _main_checkout():
    """The main checkout's folder, also when this runs from a worktree."""
    here = Path(__file__).resolve().parents[2]
    try:
        common = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=here, capture_output=True, text=True, check=True,
        ).stdout.strip()
        return Path(common).parent
    except (OSError, subprocess.CalledProcessError):
        return here


OUT = _main_checkout() / "work" / "measurements" / "ppo"  # git-ignored
Baseline = controller_module.BaselineController
GAMMA, LAMBDA = 0.998, 0.97
# Training seeds start at 100,000. Selection and final seeds are never trained on.
TRAIN_SEED = 100_000
SELECT_SEEDS = range(1000, 1002)
FINAL_SEEDS = range(2000, 2010)


# ----- workers: numpy only -------------------------------------------------
_NET = None


def load_net(path):
    """The weights at ``path``, reloaded only when the file name changes."""
    global _NET
    if path is None:
        return None
    if _NET is None or _NET[0] != path:
        _NET = (path, np.load(path, allow_pickle=True)["net"].item())
    return _NET[1]


class Pilot:
    """Flies player 1 from the network, recording samples and rewards."""

    def __init__(self, net, seed, greedy=False, record=False):
        self.net, self.greedy, self.record = net, greedy, record
        self.rng = np.random.default_rng(seed)
        self.X, self.A, self.R, self.D = [], [], [], []
        self.harm, self.before, self.offset = HarmTracker(), None, 0
        self.in_play = False

    def reset(self):
        pass

    def decide(self, observation):
        net = self.net
        x = (np.asarray(observation, dtype=np.float32) - net["mu"]) / net["sd"]
        x = np.clip(x, -10, 10)
        h = x
        for weight, bias in net["hidden"]:
            h = np.maximum(weight @ h + bias, 0)
        logits = net["out"][0] @ h + net["out"][1]
        if self.greedy:
            action = int(logits.argmax())
        else:  # Gumbel-max: samples the softmax.
            action = int((logits + self.rng.gumbel(size=len(logits))).argmax())
        if self.record and self.in_play:
            self.X.append(x.astype(np.float16)); self.A.append(action)
            self.R.append(0.0); self.D.append(0)
        return action

    def on_step(self, simulation):
        """Credit harm as ``deployment.Deployment`` does; a replaced ship ends a life."""
        ledger = simulation.training_event_ledger
        if self.before is not None and self.R:
            events = ledger.events[self.offset:]
            found = self.harm.contributions(self.before, SimpleNamespace(events=events))
            if not self.D[-1]:
                self.R[-1] += sum(c.amount for c in found
                                  if c.component in (HARM_DAMAGE_ENEMY, HARM_KILL_ENEMY))
            if simulation.player1 is not self.before.self_ship:
                self.D[-1] = 1
        ship, enemy = simulation.player1, simulation.player2
        self.offset = len(ledger.events)
        self.before = SimpleNamespace(
            self_ship=ship, enemy_ship=enemy, self_crew=ship.current_hp, enemy_crew=enemy.current_hp,
            self_limpets=ship.limpets_attached, enemy_limpets=enemy.limpets_attached)
        self.in_play = deployment._in_play(simulation, ship, 1)


def with_pilot(pilot, fly):
    """Run ``fly`` with player 1 flown by ``pilot`` and player 2 by its baseline."""
    made = []

    def factory(*args, **kwargs):
        made.append(1)
        return pilot if len(made) == 1 else Baseline(*args, **kwargs)

    controller_module.BaselineController = factory
    try:
        return fly()
    finally:
        controller_module.BaselineController = Baseline


def rollout(job):
    match, path = job
    pilot = Pilot(load_net(path), match.seed, record=True)
    with_pilot(pilot, lambda: arena.run_match(match, on_step=pilot.on_step, rebirth=True))
    return (np.stack(pilot.X), np.asarray(pilot.A, np.int64),
            np.asarray(pilot.R, np.float32), np.asarray(pilot.D, np.float32))


def evaluate_one(job):
    match, path, greedy = job
    if path is None:
        return deployment.measure(match, False)
    return with_pilot(Pilot(load_net(path), match.seed, greedy), lambda: deployment.measure(match, False))


# ----- learner -------------------------------------------------------------
def evaluate(pool, ship, seeds, path=None, greedy=False):
    matches = arena.build_matches([ship], SHIPS, list(seeds))
    return list(pool.map(evaluate_one, [(m, path, greedy) for m in matches]))


def paired(base, other):
    d = np.array([o.deployment_harm - b.deployment_harm for b, o in zip(base, other)])
    return d.mean(), 1.96 * d.std(ddof=1) / len(d) ** 0.5


def describe(rows):
    return (f"harm {np.mean([r.deployment_harm for r in rows]):.3f} "
            f"life {np.mean([r.frames for r in rows]) / 24:.0f}s "
            f"pace {deployment.p90_gap(rows) / 24:.0f}s")


def layers(net, torch, device):
    linear = []
    for weight, bias in [*net["hidden"], net["out"]]:
        layer = torch.nn.Linear(weight.shape[1], weight.shape[0])
        layer.weight.data = torch.tensor(weight); layer.bias.data = torch.tensor(bias)
        linear += [layer, torch.nn.ReLU()]
    return torch.nn.Sequential(*linear[:-1]).to(device)


def save_policy(policy, clone, path):
    get = lambda layer: (layer.weight.detach().cpu().numpy(), layer.bias.detach().cpu().numpy())
    net = dict(kind="clone", mu=clone["mu"], sd=clone["sd"],
               hidden=[get(policy[0]), get(policy[2])], out=get(policy[4]))
    np.savez(path, net=np.array(net, dtype=object))
    return str(path)


def advantages(fights, values):
    """GAE per fight. A death ends a life; a fight cut off at the cap bootstraps."""
    adv, start = [], 0
    for _, _, rewards, dones in fights:
        n = len(rewards); v = values[start:start + n]; start += n
        out = np.zeros(n, np.float32)
        last = out[-1] = rewards[-1] - v[-1] if dones[-1] else 0.0
        for t in range(n - 2, -1, -1):
            if dones[t]:
                last = rewards[t] - v[t]
            else:
                last = rewards[t] + GAMMA * v[t + 1] - v[t] + GAMMA * LAMBDA * last
            out[t] = last
        adv.append(out)
    return np.concatenate(adv)


def train(pool, args):
    import torch
    F = torch.nn.functional
    torch.manual_seed(0)
    device = "cuda"
    ship = args.ship
    run = OUT / f"{ship}_{args.name}"; run.mkdir(exist_ok=True)
    clone = np.load(OUT / f"clone_{ship}_3.npz", allow_pickle=True)["net"].item()
    policy, teacher = layers(clone, torch, device), layers(clone, torch, device)
    width = 512
    critic = torch.nn.Sequential(
        torch.nn.Linear(621, width), torch.nn.ReLU(), torch.nn.Linear(width, width), torch.nn.ReLU(),
        torch.nn.Linear(width, 1)).to(device)
    popt = torch.optim.Adam(policy.parameters(), args.lr, eps=1e-5)
    copt = torch.optim.Adam(critic.parameters(), 3e-4, eps=1e-5)
    first, state_path = 0, run / "state.pt"
    if state_path.exists():
        state = torch.load(state_path, weights_only=False)
        for part, key in ((policy, "policy"), (critic, "critic"), (popt, "popt"), (copt, "copt")):
            part.load_state_dict(state[key])
        first = state["iteration"]
        print(f"resumed at iteration {first}", flush=True)
    base = evaluate(pool, ship, SELECT_SEEDS)
    print(f"baseline  {describe(base)}", flush=True)

    def report(tag, path):
        for mode, greedy in (("sampled", False), ("greedy", True)):
            rows = evaluate(pool, ship, SELECT_SEEDS, path, greedy)
            mean, half = paired(base, rows)
            print(f"  EVAL {tag} {mode:<7} {describe(rows)} | vs baseline {mean:+.3f} ±{half:.3f}", flush=True)

    path = save_policy(policy, clone, run / f"policy_{first:04d}.npz")
    report(first, path)
    for it in range(first, args.iterations):
        began = time.time()
        matches = [m for m in arena.build_matches([ship], SHIPS, [TRAIN_SEED + it * 10 + k for k in range(args.seeds)])]
        fights = list(pool.map(rollout, [(m, path) for m in matches]))
        flown = time.time() - began
        X = torch.from_numpy(np.concatenate([f[0] for f in fights])).to(device)
        A = torch.from_numpy(np.concatenate([f[1] for f in fights])).to(device)
        n = len(X)
        with torch.no_grad():
            V = torch.cat([critic(c.float()).squeeze(1) for c in X.split(65536)])
            old = torch.cat([F.log_softmax(policy(c.float()), 1) for c in X.split(65536)])
            old_lp = old.gather(1, A[:, None]).squeeze(1)
            entropy = float(-(old.exp() * old).sum(1).mean())
            del old
        v = V.cpu().numpy()
        adv = advantages(fights, v)
        ret = torch.from_numpy(adv + v).to(device)
        explained = 1 - np.var(adv) / max(1e-8, np.var(adv + v))
        adv = torch.from_numpy((adv - adv.mean()) / (adv.std() + 1e-8)).to(device)
        # A fight's last sample has no successor unless its life ended there.
        keep = np.ones(n, bool); start = 0
        for f in fights:
            start += len(f[2])
            keep[start - 1] = bool(f[3][-1])
        keep = torch.from_numpy(np.flatnonzero(keep)).to(device)
        stray = args.stray * 0.5 ** (max(0, it - args.warmup) / args.stray_half_life)
        stray = 0.0 if it - args.warmup > 6 * args.stray_half_life else stray
        kl = strayed = 0.0
        stopped = it < args.warmup  # The critic learns first.
        for epoch in range(4):
            order = keep[torch.randperm(len(keep), device=device)]
            kls = []
            for i in order.split(8192):
                x = X[i].float()
                closs = F.mse_loss(critic(x).squeeze(1), ret[i])
                copt.zero_grad(); closs.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0); copt.step()
                if stopped:
                    continue
                logp = F.log_softmax(policy(x), 1)
                lp = logp.gather(1, A[i, None]).squeeze(1)
                ratio = (lp - old_lp[i]).exp()
                gain = torch.min(ratio * adv[i], ratio.clamp(0.85, 1.15) * adv[i]).mean()
                with torch.no_grad():
                    tlog = F.log_softmax(teacher(x), 1)
                distance = (tlog.exp() * (tlog - logp)).sum(1).mean()
                ent = -(logp.exp() * logp).sum(1).mean()
                loss = -gain + stray * distance - args.entropy * ent
                popt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5); popt.step()
                kls.append(float((ratio - 1 - (lp - old_lp[i])).mean())); strayed = float(distance)
            if kls:
                kl = float(np.mean(kls)); stopped = stopped or kl > 0.02
        lives = sum(f[3].sum() for f in fights) + len(fights)
        harm = sum(f[2].sum() for f in fights)
        path = save_policy(policy, clone, run / f"policy_{it + 1:04d}.npz")
        print(f"it {it + 1:4d} harm/life {harm / lives:.3f} harm/fight {harm / len(fights):.3f} frames {n} "
              f"ev {explained:.2f} ent {entropy:.3f} kl {kl:.4f} strayed {strayed:.3f} stray-weight {stray:.3f} "
              f"[{flown:.0f}s + {time.time() - began - flown:.0f}s]", flush=True)
        if (it + 1) % args.every == 0:
            report(it + 1, path)
            torch.save(dict(policy=policy.state_dict(), critic=critic.state_dict(), popt=popt.state_dict(),
                            copt=copt.state_dict(), iteration=it + 1), state_path)
        else:
            path_old = run / f"policy_{it:04d}.npz"
            if it % args.every and path_old.exists():
                path_old.unlink()


def final(pool, args):
    """Compare chosen policies with the baseline on seeds never used before."""
    base = evaluate(pool, args.ship, FINAL_SEEDS)
    print(f"baseline {describe(base)}", flush=True)
    for spec in args.policies:
        # "<path>" samples its actions; "<path>@greedy" takes the likeliest, as battles do.
        path, _, mode = spec.partition("@")
        rows = evaluate(pool, args.ship, FINAL_SEEDS, path, mode == "greedy")
        mean, half = paired(base, rows)
        print(f"{spec}\n  {describe(rows)} | vs baseline {mean:+.3f} ±{half:.3f}", flush=True)
        for opponent in SHIPS:
            b = [r for r in base if r.opponent == opponent]; o = [r for r in rows if r.opponent == opponent]
            mean, half = paired(b, o)
            print(f"    {opponent:<11} {np.mean([r.deployment_harm for r in b]):.2f} -> "
                  f"{np.mean([r.deployment_harm for r in o]):.2f}  {mean:+.2f} ±{half:.2f}", flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("train", "final")); parser.add_argument("ship")
    parser.add_argument("--policies", nargs="*", default=[])
    parser.add_argument("--name", default="a"); parser.add_argument("--iterations", type=int, default=150)
    parser.add_argument("--seeds", type=int, default=3); parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--every", type=int, default=10); parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4); parser.add_argument("--entropy", type=float, default=1e-3)
    parser.add_argument("--stray", type=float, default=0.3)
    parser.add_argument("--stray-half-life", type=float, default=15.0)
    args = parser.parse_args()
    arena.request_current_process_below_normal_priority()
    with ProcessPoolExecutor(args.workers, initializer=arena._worker_init,
                             initargs=(arena.DEFAULT_SHIP_DIRECTIONS, arena.DEFAULT_PERCEPTION_DELAY)) as pool:
        (train if args.mode == "train" else final)(pool, args)


if __name__ == "__main__":
    main()
