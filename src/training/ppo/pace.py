"""The pace rule a pilot trains under (spec D11), set on the training screen.

A pilot that goes longer than the limit without pressing its opponent pays
the quiet cost for every frame past it, in harm (``harm`` module: 1.0 is a
kill of the dearest ship). Off, it pays nothing and its check marks no pace
as over. Either way it reads the quiet clock (``observation``) in the same
15 s units, so the rule never changes what a pilot sees, only what it is
paid: a pilot trained under one rule can fly, or be trained, under another.

The baselines' pace limit is ``deployment.PACE_LIMIT``, fixed: their screens
judge their rules by it, and every pilot's check is against them.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import src.const as const
from src.training.ppo.display import damage

# Seconds a pilot may go without pressing before the quiet cost starts. Up
# to 30 s: the quiet clock input reaches its cap there (``observation``), so
# a pilot sees every limit coming; past it the cost per frame is flat. A
# limit as long as the fight never costs anything: the screen warns of it.
LIMIT_SECONDS_RANGE = (5, 30)
DEFAULT_LIMIT_SECONDS = 15
# The quiet cost in harm per 10 s past the limit, and its steps. The default
# was sized so the baselines would pay little (``work/ppo/quiet_cost.py``,
# 2026-12-05): over 15 s in 18% of training fights, 0.046 a fight on average.
COST_RANGE = (0.0, 1.0)
COST_STEP = 0.05
DEFAULT_COST_PER_10_SECONDS = 0.25


@dataclass(frozen=True)
class PaceRule:
    limit_seconds: int = DEFAULT_LIMIT_SECONDS
    on: bool = True
    cost_per_10_seconds: float = DEFAULT_COST_PER_10_SECONDS

    @property
    def limit_frames(self) -> int | None:
        """The quiet frames allowed, or None when the rule is off."""

        return int(self.limit_seconds) * const.FPS if self.on else None

    @property
    def cost_per_frame(self) -> float:
        return float(self.cost_per_10_seconds) / (10 * const.FPS) if self.on else 0.0

    def quiet_cost(self, watch) -> float:
        """The reward's cost for the frame ``watch`` (a
        ``deployment.PressureWatch``) last judged."""

        limit = self.limit_frames
        if limit is not None and watch.quiet_frame and watch.pace.quiet > limit:
            return self.cost_per_frame
        return 0.0

    def describe(self) -> str:
        if not self.on:
            return "pace limit off"
        return f"pace limit {int(self.limit_seconds)} s, quiet cost {damage(self.cost_per_10_seconds):.2f} damage per 10 s"

    def to_json(self) -> dict[str, Any]:
        return {
            "limit_seconds": int(self.limit_seconds),
            "on": bool(self.on),
            "cost_per_10_seconds": float(self.cost_per_10_seconds),
        }

    @classmethod
    def from_json(cls, data: Any) -> "PaceRule":
        """The rule ``data`` holds, each value kept within its range; the
        default's where one is missing or unreadable."""

        if not isinstance(data, Mapping):
            return cls()
        default = cls()
        try:
            limit = int(data.get("limit_seconds", default.limit_seconds))
        except (TypeError, ValueError):
            limit = default.limit_seconds
        try:
            cost = float(data.get("cost_per_10_seconds", default.cost_per_10_seconds))
        except (TypeError, ValueError):
            cost = default.cost_per_10_seconds
        if not math.isfinite(cost):
            cost = default.cost_per_10_seconds
        return cls(
            limit_seconds=max(LIMIT_SECONDS_RANGE[0], min(LIMIT_SECONDS_RANGE[1], limit)),
            on=bool(data.get("on", default.on)),
            cost_per_10_seconds=round(max(COST_RANGE[0], min(COST_RANGE[1], cost)), 4),
        )


DEFAULT_PACE = PaceRule()
