"""Short combat history reconstructed from the schema 14 inputs (D19)."""

from collections import deque

import src.const as const
from src.Objects.Ships.catalog import SHIP_DEFINITIONS
from src.training.contracts import OBSERVATION_FIELD_NAMES, OBJECT_SLOT_SIZE, SHIP_TYPE_COUNT


GAP_FRAMES = 30 * const.FPS
WINDOW_FRAMES = 15 * const.FPS
RECENT_CAP = 8
_index = OBSERVATION_FIELD_NAMES.index
_CREW = _index("enemy.current_crew")
_LIMPETS = _index("enemy.limpet_count")
_TRACKABLE = _index("enemy.trackable")
_ENTRY = _index("context.self_entry_time_left")
_ENEMY_ENTRY = _index("context.enemy_entry_time_left")
_CHMMR = _index("enemy_ship_type.Chmmr")
_SATELLITES = _index("enemy.chmmr_satellites")
_UNIT_HP = _index("object.enemy_non_a1.0.current_hit_points")
_UTWIG = _index("enemy_ship_type.Utwig")
_BATTERY = _index("enemy.current_battery")
_SHIELD = _index("enemy.damage_shield_active")
_PENDING = _index("context.enemy_pending_shield_energy")


class VisibleProgress:
    """One viewer's active decision frames. Frame numbers only deduplicate reads."""

    def __init__(self):
        self.frame = None
        self.target = None
        self.awaiting_arrival = False
        self.active = 0
        self.gap = 0
        self.recent = deque(maxlen=RECENT_CAP)
        self.inputs = (0.0, 0.0)

    def update(self, values, frame):
        if frame is not None and self.frame is not None:
            if frame == self.frame:
                return self.inputs
            if frame < self.frame:
                self.__init__()
        self.frame = frame
        if not values[_CREW] or values[_ENTRY] or values[_ENEMY_ENTRY]:
            # A final hit can remove the opponent between observations.
            # Freeze during its absence. Entry alone and invisibility are
            # insufficient evidence that the previous life ended.
            if self.target is not None and not values[_CREW] and not values[_ENTRY]:
                self.awaiting_arrival = True
            self.target = None
            return self.inputs
        if not values[_TRACKABLE]:
            return self.inputs

        # The type is one-hot. A change establishes a reference even when
        # there was no intermediate observation of an absent opponent.
        target = next((i for i in range(SHIP_TYPE_COUNT) if values[i]), None)
        if target is None:
            return self.inputs
        crew = round(values[_CREW] * 50)
        limpets = round(values[_LIMPETS] * 64)
        disarmed = (
            target == _UTWIG
            and round(values[_BATTERY] * 50) < SHIP_DEFINITIONS["Utwig"].a2_cost
            and not values[_SHIELD] and not values[_PENDING]
        )
        satellites = round(values[_SATELLITES] * 3)
        hp = 0
        if target == _CHMMR and satellites:
            # Chmmr's permanent units occupy the non-primary slots.
            hp = sum(round(values[_UNIT_HP + i * OBJECT_SLOT_SIZE] * 50)
                     for i in range(satellites))

        if self.target != target:
            self.target = target
            self.crew_low, self.limpet_high = crew, limpets
            self.disarmed = disarmed
            self.satellites, self.hp = satellites, hp
            if self.awaiting_arrival:
                self.awaiting_arrival = False
                return self._record(True)
            return self.inputs

        advanced = (
            crew < self.crew_low or limpets > self.limpet_high
            or (disarmed and not self.disarmed)
            or satellites < self.satellites
            or (satellites == self.satellites and hp < self.hp)
        )
        self.crew_low = min(self.crew_low, crew)
        self.limpet_high = max(self.limpet_high, limpets)
        self.disarmed = disarmed
        self.satellites, self.hp = satellites, hp
        return self._record(advanced)

    def _record(self, advanced):
        self.active += 1
        if advanced:
            self.gap = 0
            self.recent.append(self.active)
        else:
            self.gap += 1
        while self.recent and self.active - self.recent[0] >= WINDOW_FRAMES:
            self.recent.popleft()
        self.inputs = (min(self.gap / GAP_FRAMES, 1.0), len(self.recent) / RECENT_CAP)
        return self.inputs
