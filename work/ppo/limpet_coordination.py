"""Check the Stage 15 parallel-gun exception against the frozen pilots."""

from src import const
from src.training.baseline.controller import BaselineController
from src.training.baseline.engine import ACTION_INDEX_BY_MASK
from src.training.contracts import action_for_index
from work.ppo import coordination, defense_trials, fleet_defense, interception


def resolve_limpets(ctx, proposed, tracks):
    """Rescore the legal masks for a VUX approach with the real bolt lanes.

    Here the beam is instantaneous and every moving threat is a limpet.
    The shield cannot stop one. Compare movement, existing bolts and one
    new volley after the turn, without charging for a shot already in flight.
    """
    trial = coordination.Comparison(ctx, action_for_index(ctx.plan.action_index()), tracks)
    if not trial.can_fire or any(t.source.group != "enemy_non_a1" for t in tracks):
        return proposed
    flying = list(interception.flying(ctx, None))
    choices = {}
    losses = {}
    for action, special, fire, spend in trial.options():
        if action.a2 != proposed.a2:
            continue
        path, _ = trial.exposure(action, special, fire)
        targets = [(t.source, interception.target_path(ctx, t, path, None)) for t in tracks]
        shots = flying
        if fire:
            shots = [*flying, *interception.volley(ctx, path, 1)]
        nose = path.noses[1]
        stopped = interception.resolve(ctx, targets, shots, nose, 1 if fire else None).stopped
        if fire and not proposed.a1 and not stopped:
            continue
        loss = sum(1 - .035 * target.attack for obj, target in targets
                   if target.attack < interception.INF and obj not in stopped)
        losses[action] = loss
        choices[action] = loss + trial.cost(spend, fire, nose, action)
    if proposed not in choices:
        return proposed
    # With no evading path, a second tap can put a bolt across the gap.
    # Price the next volley now but recheck its geometry before firing.
    if min(losses.values()) > 0 and not proposed.a2:
        later = interception.choose(ctx, turns=True)
        if later and later.fire == 2:
            turn = ctx.turn_toward(later.nose)
            for action in choices:
                if not action.a1 and not action.thrust and action.turn_right - action.turn_left == turn:
                    _, hits = trial.exposure(action, None, False)
                    remaining = sum(1 - .035 * tick for tick, t, *_ in hits if t.source not in later.stopped)
                    price = trial.cost(ctx.spec.a1_cost, True, later.nose, action) + 1 / const.FPS
                    choices[action] = min(choices[action], remaining + price)
    best = min(choices, key=choices.get)
    return best if choices[best] + .12 < choices[proposed] else proposed


class Parallel(coordination.Coordinated):
    def decide(self, observation):
        index = super().decide(observation)
        ctx = self.context
        if self.ship_name in ("Utwig", "Yehat") and ctx.enemy_name == "Vux":
            tracks = coordination.hazards(ctx)
            if tracks:
                selected = resolve_limpets(ctx, action_for_index(index), tracks)
                if selected.mask != action_for_index(index).mask:
                    self.choice = "lanes"
                    self.memory.sides.pop("evade", None)
                    self.memory.sides.pop("evade_heading", None)
                    return ACTION_INDEX_BY_MASK[selected.mask]
        return index


def pilot(ship, rule):
    return {"control": BaselineController, "joint": coordination.Coordinated, "lanes": Parallel}[rule](ship)


def main():
    parser = defense_trials.parser(__doc__)
    args = parser.parse_args()
    rules = args.variants or ["control", "joint", "lanes"]
    pairs = [(ship, "Vux", rules) for ship in ("Utwig", "Yehat")]
    defense_trials.run(args, pairs, pilot, fleet_defense.Watch,
                       [__file__, coordination.__file__, interception.__file__, fleet_defense.__file__])


if __name__ == "__main__":
    main()
