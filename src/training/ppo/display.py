"""Units shared by the training screen and its human-readable log."""

HARM_PER_DAMAGE = 1.5


def damage(harm: float) -> float:
    """Convert only for display. A full 30-point ship pays 0.5 crew plus 1.0 kill."""
    return float(harm) / HARM_PER_DAMAGE
