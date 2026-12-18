"""Training-only damage weights for a main pilot and its exploiter (D10)."""

from dataclasses import dataclass
import math
from typing import Mapping

from src.training.harm import harm_profile_for_name


@dataclass(frozen=True)
class DamageRewards:
    taken: float = 1.0
    exponent: float = 0.5

    def factors(self, ship: str, opponent: str) -> tuple[float, float]:
        """Multipliers on the ledger's signed harm dealt and taken."""

        def factor(name):
            # The ledger already includes sqrt(cost / max_cost). Replace
            # that scale without changing the shared harm profiles.
            if self.exponent == 0.5:
                return 1.0
            profile = harm_profile_for_name(name)
            if profile is None or not profile.scale:
                return 1.0
            return profile.scale ** (2 * self.exponent - 1)

        return factor(opponent), self.taken * factor(ship)

    def describe(self) -> str:
        return f"damage taken {self.taken:.2f}×, cost exponent {self.exponent:.2f}"

    @classmethod
    def from_json(cls, data) -> "DamageRewards":
        if not isinstance(data, Mapping):
            return cls()
        defaults = cls()

        def setting(key, maximum):
            default = getattr(defaults, key)
            try:
                value = float(data.get(key, default))
            except (ValueError, TypeError, OverflowError):
                return default
            return round(max(0.0, min(maximum, value)), 2) if math.isfinite(value) else default

        return cls(taken=setting("taken", 2.0), exponent=setting("exponent", 1.0))
