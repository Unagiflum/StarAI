"""Paired fighter and transfer panels. Run python -m work.ppo.intercept_trials --help."""

from src import const
from src.training import event_ledger as events
from src.training.baseline.engine import BaselineContext
from src.training.baseline.strategies import _worth_intercepting
from src.training.contracts import OMITTED_ATTACK_INDEX, STATUS_INPUTS_INDEX
from work.ppo import defense_trials as trials, interception
from work.ppo.shield_trials import coded

DEFENDERS = ("Yehat", "Utwig", "Earthling")
OPPONENTS = ("KzerZa", "Orz", "Chenjesu", "Vux", "Earthling", "Yehat", "Utwig")


class Guns(BaselineContext):
    """Hold the nose for a predicted interception. Keep normal shielding."""
    opponents = OPPONENTS
    turns = False
    defer = False
    choice = None

    def avoid_planet(self):
        avoided = super().avoid_planet()
        self.memory.values.pop("intercept", None)
        if (avoided or self.enemy is None or self.enemy_name not in self.opponents
                or self.view.values[STATUS_INPUTS_INDEX] or self.view.readiness("entry_time_left")
                or self.view.readiness("entry_time_left", enemy=True)):
            return avoided
        if self.ship_name == "Earthling":
            # Try all eligible contacts including a passing or homeward unit.
            # Claim before the nuke rule so its battery reserve still applies.
            if (not self._ready_frame(2) and self.shield_battery >= self.spec.a2_cost
                    and any(o.distance <= self.weapon(2).range and _worth_intercepting(self, o)
                            for o in self.view.enemy_objects)):
                self.a2(True)
            return False
        if self.ship_name == "Utwig" and self.me.damage_shield_active and round(self.me.battery) < 1:
            return False
        choice = interception.choose(self, self.turns)
        if choice:
            self.choice = choice
            self.memory.values["intercept"] = choice
            self.steer(choice.nose, thrust=False)
            if choice.fire is not None:
                self.a1(choice.fire == 1)
        return False

    def fighter_due(self, obj, frames):
        if (self.defer and self.choice and self.choice.fire in (None, 1)
                and obj in self.choice.stopped and obj.unit_attack_seconds * const.FPS > 1.00001):
            return False
        return super().fighter_due(obj, frames)

    def shield_needed(self, seconds, *, on_crew_loss):
        if self.choice and self.enemy_name == "KzerZa" and not (
                self.ship_name == "Yehat" and self.yehat_protected):
            omitted = self.view.values[OMITTED_ATTACK_INDEX]
            if (0 < omitted <= seconds + (self.span_frames + 1) / const.FPS + 1e-5
                    or any(self.imminent(o, 1 / const.FPS) for o in self.unseen_shots())):
                return True
        return super().shield_needed(seconds, on_crew_loss=on_crew_loss)


class Cover(Guns):
    """Defer only the payment for fighters predicted to die before firing."""
    defer = True


class Turn(Cover):
    turns = True


class Limpets(Turn):
    """Keep the Utwig gain against VUX isolated across ordinary replacements."""
    opponents = ("Vux",)


class Window(Turn):
    """Release for one free volley during a gap in fighter fire."""

    def fighter_due(self, obj, frames):
        if self.choice and self.choice.fire == 1:
            frames = min(frames, 2)
        return super().fighter_due(obj, frames)


RULES = {"control": BaselineContext, "guns": Guns, "cover": Cover, "turn": Turn,
         "point": Guns, "window": Window, "limpets": Limpets}


def variants(ship):
    if ship == "Earthling":
        return ("control", "point")
    return ("control", "guns", "cover", "turn") + (("window", "limpets") if ship == "Utwig" else ())


def pilot(ship, rule):
    if ship not in DEFENDERS or rule not in variants(ship):
        raise ValueError((ship, rule))
    return coded(ship, RULES[rule])


class InterceptWatch(trials.Watch):
    """Classify the controller's actual commitments and each unit's fate."""

    def __init__(self, controller):
        super().__init__(controller)
        self.away = set()
        self.lost = False

    def measure(self, ship, frame):
        c = self.counts
        actions = set()
        for e in frame:
            if e.event_type == events.EVENT_OBJECT_SPAWNED:
                if e.ability_name in events.LAUNCHED_CREW_NAMES:
                    self.away.add(e.obj)
                    c["deployed"] += 1
                elif e.ability_name == "KzerZaA2Laser":
                    c["lasers"] += 1
            if e.event_type == events.EVENT_CREW_CHANGED and e.metadata.get("launched_crew_loss"):
                unit = e.metadata["launched_unit"]
                self.away.discard(unit)
                if e.metadata.get("launched_crew_loss_reason") == events.LAUNCHED_CREW_LOSS_TIMER_EXPIRATION:
                    c["expired"] += 1
                elif any(d.event_type == events.EVENT_SHIP_DIED and d.target is e.target
                         and d.obj is e.obj for d in frame):
                    c["carrier_loss"] += 1
                elif events.damage_source_owner(e.obj) is ship and e.obj is not ship:
                    c["intercepted"] += 1
                elif events.damage_source_owner(e.obj) is e.target and e.obj is not unit:
                    c["friendly_fire"] += 1
                else:
                    c["other_unit_loss"] += 1
            if (e.event_type == events.EVENT_OBJECT_REMOVED and e.destroyed and e.owner is not ship
                    and e.ability_name not in events.LAUNCHED_CREW_NAMES
                    and e.metadata.get("source_owner") is ship and e.metadata.get("source") is not ship):
                c["destroyed_" + e.ability_name] += 1
            if e.target is not ship:
                continue
            if e.event_type == events.EVENT_ACTION_USED:
                actions.add(e.action)
            elif e.event_type == events.EVENT_BATTERY_CHANGED:
                c["spent" if e.magnitude < 0 else "gained"] += abs(e.magnitude)
            elif (e.event_type == events.EVENT_CREW_CHANGED and e.magnitude < 0
                  and type(e.obj).__name__ != "Planet"):
                c["crew_" + (e.ability_name or type(e.obj).__name__)] -= e.magnitude
            elif e.event_type == events.EVENT_DEBUFF_APPLIED:
                c[e.metadata["debuff_type"]] += 1
        # Recovery need not emit a crew event in harm mode.
        for unit in tuple(self.away):
            if unit._crew_recovered:
                c["recovered"] += 1
                self.away.remove(unit)
        c["still_away"] = len(self.away)
        if ship.name == "Utwig":
            lost = ship.shield_lost_for_good()
            if self.tracker.frames and lost and not self.lost:
                c["disarmed"] += 1
            self.lost = lost
        if {"A1", "A2"} <= actions:
            c["combined"] += 1
        choice = self.pilot.memory.values.get("intercept")
        if choice and self.tracker.frames:
            if choice.fire == 1:
                c["planned"] += 1
                if "A1" in actions:
                    c["volleys"] += 1
            elif choice.fire is None:
                c["in_flight"] += 1
            else:
                c["preparing"] += 1


def main():
    p = trials.parser(__doc__)
    p.add_argument("--ships", nargs="+", choices=DEFENDERS, default=DEFENDERS)
    p.add_argument("--opponents", nargs="+", choices=OPPONENTS, default=["KzerZa"])
    args = p.parse_args()
    pairs = []
    for ship in args.ships:
        rules = args.variants or [v for v in variants(ship) if v != "limpets"]
        if not set(rules) <= set(variants(ship)):
            p.error(f"Choose from {variants(ship)} for {ship}.")
        for opponent in args.opponents:
            changed = set(args.rosters) - {"coded", "user", "rotate"}
            if changed and (opponent not in DEFENDERS or not changed <= set(variants(opponent))):
                p.error("Use a valid fixed opponent rule.")
            pairs.append((ship, opponent, rules))
    trials.run(args, pairs, pilot, InterceptWatch, [__file__, interception.__file__])


if __name__ == "__main__":
    main()
