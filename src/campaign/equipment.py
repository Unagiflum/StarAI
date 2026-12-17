"""The initial SIS and the hardware available at Earth (globdata.c, sis_ship.c)."""

from dataclasses import dataclass, field


STORAGE_BAY_CAPACITY = 500
FUEL_RESERVE = 1000
FUEL_TANK_CAPACITY = 5000
PRICES = {"Crew pod": 2000, "Storage bay": 750, "Fuel tank": 500, "Dynamo": 2000, "Ion bolt gun": 2000}
# Relative headings in StarAI's 64 directions. Each occupied mount costs
# two energy in addition to the one unit charged for the entire volley.
MOUNTS = {15: (0,), 14: (-4, 4), 13: (-16, 16), 0: (32,)}
MOUNT_NAMES = {15: "Bow", 14: "Spread", 13: "Sides", 0: "Stern"}


@dataclass
class Equipment:
    drives: list[int] = field(default_factory=lambda: [5, 6])
    jets: list[int] = field(default_factory=lambda: [0, 6])
    modules: list[str] = field(default_factory=lambda: [
        "", "Fuel tank", "Crew pod", "", "", "", "", "",
        "Storage bay", "", "", "", "", "", "", "Ion bolt gun",
    ])

    def validate(self):
        for slots, count in ((self.drives, 11), (self.jets, 8)):
            if (not isinstance(slots, list) or len(set(slots)) != len(slots)
                    or any(type(i) is not int or i not in range(count) for i in slots)):
                raise ValueError
        if not isinstance(self.modules, list) or len(self.modules) != 16:
            raise ValueError
        for i, part in enumerate(self.modules):
            if part != "" and (part not in PRICES or part == "Ion bolt gun" and i not in MOUNTS):
                raise ValueError

    @property
    def crew_capacity(self):
        return 50 * self.modules.count("Crew pod")

    @property
    def storage(self):
        return STORAGE_BAY_CAPACITY * self.modules.count("Storage bay")

    @property
    def fuel_capacity(self):
        return FUEL_RESERVE + FUEL_TANK_CAPACITY * self.modules.count("Fuel tank")

    @property
    def arcs(self):
        return tuple(angle for slot, angles in MOUNTS.items()
                     if self.modules[slot] == "Ion bolt gun" for angle in angles)

    @property
    def weapon_cost(self):
        return 1 + 2 * self.modules.count("Ion bolt gun")

    @property
    def energy_wait(self):
        return max(4, 10 - 2 * self.modules.count("Dynamo"))

    @property
    def max_thrust(self):
        return ((10 + 2 * len(self.drives)) // 4 + 1) * 4

    @property
    def thrust_wait(self):
        return 6 - len(self.drives) // 2

    @property
    def turn_wait(self):
        return 17 - 2 * len(self.jets)
