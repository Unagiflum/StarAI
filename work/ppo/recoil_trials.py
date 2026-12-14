"""Stage 12. Run python -m work.ppo.recoil_trials --help."""

from dataclasses import dataclass
import math

from src import const
from src.Objects.Ships.catalog import ABILITY_DEFINITIONS, SHIP_DEFINITIONS
from src.training import event_ledger as events
from src.training.baseline.engine import BaselineContext, DRUUGE_RECOIL, _lead_bearing, planet_contact_distance
from src.training.baseline.observation_view import wrap_degrees
from src.training.baseline.ship_specs import ship_spec
from src.training.baseline.threats import ThreatTrack, fly_move, judge_move, threat_tracks
from src.training.contracts import OMITTED_ATTACK_INDEX, STATUS_INPUTS_INDEX
from work.ppo import defense_trials as trials
from work.ppo.shield_trials import coded


HORIZON = 15
OPPONENTS = ("KzerZa", "Chenjesu", "Vux", "Mycon", "Druuge", "Earthling", "Androsynth",
             "Orz", "Pkunk", "Slylandro", "Spathi", "ZoqFotPik", "Chmmr")


@dataclass(frozen=True)
class Move:
    kind: str
    nose: float = 0
    fire: int | None = None
    target: int | None = None


class Recoil(BaselineContext):
    """Give the unmodified pilot the decision unless displacement improves it."""

    compare_turns = False

    def dangers(self):
        velocity = self.me.velocity_forward, self.me.velocity_right
        objects = list(self.view.enemy_objects)
        if self.behaviour.dodge_unseen:
            objects.extend(self.unseen_shots())
        tracks = threat_tracks(objects, velocity, enemy_name=self.enemy_name, enemy_form=self.enemy_form)
        # Include a closing hull even without a projectile. Contact is a
        # positioning penalty except for a blazer's damaging ram.
        hull = self.enemy
        if hull and hull.closing_speed > 0 and hull.distance < 300 + HORIZON * hull.relative_speed:
            tracks.append(ThreatTrack(
                hull, hull.forward, hull.right, hull.velocity_forward + velocity[0],
                hull.velocity_right + velocity[1], 3 if self.enemy_block.androsynth_blazer else 1,
                math.inf, math.inf, radius=ship_spec(self.enemy_name, self.enemy_form).shot_reach,
            ))
        return tracks

    def project(self, move, tracks):
        # Turn first and fire on the following decision with the nose fixed.
        # Never mix thrust and recoil in one tick.
        def control(flight):
            error = flight.steering_toward(move.nose) if move.fire is not None and flight.frame < move.fire else None
            return error, move.kind == "thrust", flight.frame == move.fire

        planet = (self.planet.forward, self.planet.right) if self.planet else None
        path, _ = fly_move(self.spec, (self.me.velocity_forward, self.me.velocity_right),
                           HORIZON, control, planet=planet, recoil=DRUUGE_RECOIL, timing=self.timing)
        if planet and any(math.hypot(x - planet[0], y - planet[1]) < planet_contact_distance(self.spec)
                          for x, y in zip(path.xs, path.ys)):
            return path, math.inf
        shot = None if move.target is None else (move.fire, self.weapon(1), move.nose, move.target)
        result = judge_move(tracks, path, self.spec.shot_reach, planet=planet, shot=shot)
        return path, result.damage

    def shots(self, coast, tracks, previous):
        ready = self._ready_frame(1)
        fine = const.TURN_ANGLE
        if not self.compare_turns:
            yield Move("recoil", fire=0)
            return
        if self.in_range(1):
            nose = round(self.aim_bearing(1) / fine) * fine
            yield Move("aim", nose, max(ready, self._turn_frames(nose)))
        for index, track in enumerate(tracks):
            if track.hit_points > self.weapon(1).damage:
                continue
            lead = _lead_bearing(track, coast, self.weapon(1), ready)
            if lead is not None:
                nose = round(lead / fine) * fine
                yield Move("intercept", nose, max(ready, self._turn_frames(nose)), index)
        bearings = [0, -22.5, 22.5, -45, 45]
        if previous is not None:
            bearings.insert(0, wrap_degrees(previous - self.me.heading))
        for bearing in bearings:
            nose = round(bearing / fine) * fine
            yield Move("recoil", nose, max(ready, self._turn_frames(nose)))

    def choose(self, previous=None):
        if (self.plan.steering_claimed or not self.enemy or self.memory.confused
                or self.me.battery + 1e-5 < self.spec.a1_cost
                or (self._ready_frame(1) and not self.compare_turns)):
            return None
        # Neither a forced turn nor the geometry of an omitted strike is
        # under our control. Leave those frames to the regular controller.
        values = self.view.values
        if values[STATUS_INPUTS_INDEX] or 0 < values[OMITTED_ATTACK_INDEX] * const.FPS <= HORIZON + 1:
            return None
        tracks = self.dangers()
        if not tracks:
            return None
        coast, best = self.project(Move("coast"), tracks)
        if best <= 0 or not math.isfinite(best):
            return None
        if self.compare_turns:
            best = min(best, self.project(Move("thrust"), tracks)[1])
            if best == 0:
                return None
        choice = None
        for move in self.shots(coast, tracks, previous):
            if move.fire >= HORIZON:
                continue
            path, loss = self.project(move, tracks)
            if abs(wrap_degrees(path.noses[move.fire] - move.nose)) > 1e-4:
                continue
            if self.compare_turns:
                # Price a round at its share of the next furnace payment.
                # Penalize the last charge more if the furnace cannot refill.
                loss += self.spec.a1_cost / ABILITY_DEFINITIONS["DruugeA2"].energy_gain
                if self.me.battery < 2 * self.spec.a1_cost and self.me.crew < 2:
                    loss += 1
                reload = const.cooldown_frames(SHIP_DEFINITIONS["Druuge"].a1_wait)
                recover = self._turn_frames(wrap_degrees(self.aim_bearing(1) - move.nose))
                loss += (move.fire + max(reload, recover)) / (4 * const.FPS)
            if loss < best:
                choice, best = move, loss
        # A tie or better aimed/interception option keeps the existing rules.
        return choice if choice and choice.kind == "recoil" else None

    def evade_threats(self):
        self.memory.values["displacement"] = False
        previous = self.memory.values.pop("recoil_heading", None)
        move = self.choose(previous)
        if move is None:
            return super().evade_threats()
        self.point_at(move.nose)
        self.plan.claim_thrust(False)
        self.a1(move.fire == 0)
        if move.fire:
            self.memory.values["recoil_heading"] = self.me.heading + move.nose
        else:
            self.memory.values["displacement"] = True
        return True


class Choice(Recoil):
    compare_turns = True


RULES = {"control": BaselineContext, "now": Recoil, "choice": Choice}


def pilot(ship, rule):
    if ship != "Druuge":
        raise ValueError(ship)
    return coded(ship, RULES[rule])


class RecoilWatch(trials.Watch):
    waiting_since = None
    attempts = 0

    def measure(self, ship, frame):
        c = self.counts
        if not self.tracker.frames:
            bounce = ship.on_elastic_bounce

            def count_contact(other):
                if other is self.tracker.watch.before.enemy_ship:
                    c["hull_contacts"] += 1
                return bounce(other)

            ship.on_elastic_bounce = count_contact
        fired = False
        spent = 0
        for e in frame:
            if e.target is not ship:
                continue
            if e.event_type == events.EVENT_BATTERY_CHANGED and e.magnitude < 0:
                spent -= e.magnitude
            if e.event_type == events.EVENT_ACTION_USED and e.action == "A1":
                fired = True
                c["shot_energy"] += ship.a1_cost
                spent -= ship.a1_cost
            if e.event_type == events.EVENT_DEBUFF_APPLIED:
                if e.metadata["debuff_type"] == events.DEBUFF_DOGI_DRAIN:
                    c["dogi_contacts"] += 1
                if e.metadata["debuff_type"] == events.DEBUFF_LIMPET:
                    c["limpets"] += 1
            if e.event_type == events.EVENT_CREW_CHANGED and e.magnitude < 0:
                if e.ability_name == "DruugeA2":
                    c["furnace"] -= e.magnitude
                elif e.ability_name == "KzerZaA2Laser":
                    c["fighter_hits"] += 1
                    c["fighter_crew"] -= e.magnitude
                elif type(e.obj).__name__ != "Planet":
                    c["direct_hits"] += 1
                    c["direct_crew"] -= e.magnitude
        c["drain"] += spent
        clock = self.tracker.pace.active
        if self.tracker.attempts > self.attempts:
            self.attempts = self.tracker.attempts
            c["credible"] = self.attempts
            if self.waiting_since is not None:
                c["returns"] += 1
                c["return_ticks"] += clock - self.waiting_since
                self.waiting_since = None
        if self.pilot.memory.values.get("displacement") and self.tracker.frames:
            c["requested"] += 1
            if fired:
                c["displacements"] += 1
                if self.waiting_since is None:
                    c["escapes"] += 1
                    self.waiting_since = clock


def main():
    p = trials.parser(__doc__)
    p.add_argument("--opponents", nargs="+", choices=OPPONENTS, default=OPPONENTS)
    args = p.parse_args()
    variants = args.variants or list(RULES)
    if not set(variants) <= RULES.keys():
        p.error(f"Choose from {list(RULES)}")
    if not set(args.rosters) <= {"coded", "user"} and (
        args.opponents != ["Druuge"] or not set(args.rosters) <= {"coded", "user", "now", "choice"}
    ):
        p.error("Changed opponents require a Druuge mirror.")
    pairs = [("Druuge", opponent, variants) for opponent in args.opponents]
    trials.run(args, pairs, pilot, RecoilWatch, [__file__])


if __name__ == "__main__":
    main()
