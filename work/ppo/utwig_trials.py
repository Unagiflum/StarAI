"""Observation-only Utwig alternatives and post-step shield diagnostics."""

import math

from src import const
from src.training import event_ledger as events
from src.Objects.Ships.catalog import ABILITY_DEFINITIONS
from src.training.baseline.controller import BaselineController
from src.training.baseline.engine import ACTION_INDEX_BY_MASK, BaselineContext
from src.training.baseline.observation_view import ObservationView
from src.training.baseline.ship_specs import ship_spec
from src.training.baseline.strategies import CHMMR_LASER_RANGE
from src.training.contracts import OMITTED_ATTACK_INDEX, action_for_index


class OldUtwig(BaselineContext):
    """The pre-stage-11 controller, including both-button requests."""

    @property
    def shield_battery(self):
        return self.me.battery

    def utwig_can_shield(self):
        return (super().utwig_can_shield()
                or self.me.battery + self.view.pending_shield_energy >= self.spec.a2_cost)

    def fire_weapon(self, action, use=None):
        if (action == 2 and self.behaviour.weapon_use(2) and self.me.battery < self.spec.a2_cost
                and self.me.damage_shield_active and self.utwig_can_shield()):
            return self.a2(True)
        return super().fire_weapon(action, use)

    def resolve_utwig_controls(self):
        pass


class Late(BaselineContext):
    def fighter_due(self, obj, frames):
        if self.shield_battery <= 2:
            frames = min(2, frames)
        return super().fighter_due(obj, frames)


class Gap(BaselineContext):
    """Try one free volley before holding again. Reassess every tick."""

    def fighter_intercept(self):
        if self.enemy_name != "KzerZa" or self.plan.turn:
            return False
        for obj in self.view.objects("enemy_non_a1"):
            if not math.isfinite(obj.unit_attack_seconds):
                continue
            aim = self.intercept(1, lambda t: (
                obj.forward + t * obj.velocity_forward, obj.right + t * obj.velocity_right
            ))
            if aim and abs(aim[0]) <= 6 and aim[1] < obj.unit_attack_seconds * const.FPS:
                return True
        return False

    def gap(self):
        if self.enemy is None or self._ready_frame(1) or self.shield_battery < self.spec.a2_cost:
            return False
        if self.enemy_name not in ("KzerZa", "Chmmr", "Utwig"):
            return False
        # No release for a possible off-slot attack, a laser in reach,
        # a close unseen launch, or any independent hit within two ticks.
        if self.view.values[OMITTED_ATTACK_INDEX] or self.shield_needed(1 / const.FPS, on_crew_loss=False):
            return False
        if self.enemy_name == "Chmmr":
            if (self.distance <= CHMMR_LASER_RANGE + self.spec.shot_reach
                    and self.enemy_block.battery + 1e-5 >= ship_spec("Chmmr").a1_cost):
                return False
        elif self.distance < 300 or any(self.imminent(o, 1 / const.FPS) for o in self.unseen_shots()):
            return False
        return self.fighter_intercept() or (self.in_range(1) and self.pointing(1, 15))

    def resolve_utwig_controls(self):
        super().resolve_utwig_controls()
        if self.gap():
            self.plan.a1, self.plan.a2 = True, False


class Absorb(BaselineContext):
    """Save the battery for the arrival of a large shot or a live laser."""

    def resolve_utwig_controls(self):
        if self.utwig_can_shield() and self.enemy is not None:
            if self.enemy_name == "KzerZa":
                # A blast pays for six activations. Look for its launch
                # during perception delay too, without reading hidden slots.
                blasts = (*self.view.objects("enemy_a1"), *self.unseen_shots())
                if any(self.imminent(o, 1 / const.FPS) for o in blasts):
                    self.plan.a2 = True
                elif blasts and not self.shield_needed(1 / const.FPS, on_crew_loss=False):
                    self.plan.a2 = False
            elif self.enemy_name == "Chmmr":
                next_range = self.distance - self.enemy.closing_speed
                if (next_range <= CHMMR_LASER_RANGE + self.spec.shot_reach
                        and self.enemy_block.battery + 1e-5 >= ship_spec("Chmmr").a1_cost):
                    self.plan.a2 = True
        super().resolve_utwig_controls()


RULES = {"control": OldUtwig, "teacher": BaselineContext, "late": Late, "gap": Gap, "absorb": Absorb}
NEURAL = ("trained", "override")


class Trace:
    """Record each decision. Both pilots see the same observation on neural flights."""

    def __init__(self, pilot, variant):
        self.pilot = pilot
        self.teacher = BaselineController("Utwig") if variant in NEURAL else None
        self.override = variant == "override"
        self.action = None

    def reset(self):
        self.pilot.reset()
        if self.teacher:
            self.teacher.reset()
        self.action = None

    def decide(self, observation):
        action = self.pilot.decide(observation)
        self.proposed = action_for_index(action)
        self.demonstration = self.proposed
        if self.teacher:
            self.demonstration = action_for_index(self.teacher.decide(observation))
            if self.override and self.demonstration.a2:
                action = ACTION_INDEX_BY_MASK[self.proposed.mask | 16]
        self.action = action_for_index(action)
        self.view = ObservationView(observation)
        return action

    def measure(self, ship, frame, counts):
        """Run only after the step. Classifications can overlap."""
        if self.action is None:
            self.lost = ship.shield_lost_for_good()
            counts["depleted_start"] = int(self.lost)
            return
        view, action = self.view, self.action
        active = view.me.damage_shield_active
        timer = round(view.me.timer_seconds("a2_timer") * const.FPS)
        charge = round(view.me.battery)
        pending = round(view.pending_shield_energy)
        paid = active and timer > 0
        lost = ship.shield_lost_for_good()
        if lost and not self.lost:
            counts["disarmed"] += 1
        self.lost = lost
        counts["paid_empty_frames"] += int(paid and not charge and not pending)
        counts["release"] += int(active and not action.a2)
        counts["teacher_only"] += int(self.demonstration.a2 and not self.proposed.a2)
        counts["pilot_only"] += int(self.proposed.a2 and not self.demonstration.a2)
        # A free volley opportunity ignores the competing shield request.
        # Use the teacher's range and 15 degree tolerance as an aim proxy.
        if view.enemy and round(view.me.timer_seconds("a1_timer") * const.FPS) <= 1:
            ctx = BaselineContext(ship_name="Utwig", view=view, memory=(self.teacher or self.pilot).memory)
            if ctx.in_range(1) and ctx.pointing(1, 15):
                counts["opportunities"] += 1
                counts["shield_in_aim"] += int(action.a2)
        launched = False
        for event in frame:
            if event.event_type == events.EVENT_OBJECT_SPAWNED and event.owner is ship and event.ability_name == "UtwigA1":
                counts["bolts"] += 1
                launched = True
            if event.target is not ship:
                continue
            if event.event_type == events.EVENT_BATTERY_CHANGED and event.magnitude < 0 and event.obj is None:
                phase = "raise" if not active else ("renew" if timer == 0 else "midpoint")
                counts[phase] += 1
            if event.event_type != events.EVENT_CREW_CHANGED or event.magnitude >= 0:
                continue
            source = event.ability_name
            if source not in ("KzerZaA1", "KzerZaA2Laser", "ChmmrA1", "ChmmrSatelliteLaser", "UtwigA1"):
                continue
            prefix = "fighter" if source == "KzerZaA2Laser" else ("cannon" if source == "KzerZaA1" else "other")
            def hit(reason):
                counts[f"{prefix}_{reason}"] += 1

            hit("hits")
            hit("charged" if charge else "pending_only" if pending else "paid" if paid else "empty")
            if pending:
                hit("pending")
            if active and not action.a2:
                hit("released")
            if action.a1:
                hit("fire")
            if (charge or pending or paid) and not action.a2:
                hit("missed")
                if self.demonstration.a2:
                    hit("teacher_shield")
            # Describe exposure at decision time, without assigning intent.
            if prefix == "fighter":
                if any(o.distance <= ABILITY_DEFINITIONS["KzerZaA2Laser"].range for o in view.objects("enemy_non_a1")
                       if math.isfinite(o.unit_attack_seconds)):
                    hit("in_reach")
            elif view.enemy and view.enemy.distance <= 750:
                hit("close")
        if action.a1 and round(view.me.timer_seconds("a1_timer") * const.FPS) <= 1:
            counts["ready_requests"] += 1
            counts["failed_requests"] += int(not launched)
        if launched:
            counts["launches"] += 1
            counts["gap_launches"] += int(active)
