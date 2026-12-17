"""Units shared by the training screen and its human-readable log."""


def damage(harm: float) -> float:
    """Convert only for display. A full 30-point ship pays 0.5 crew plus 1.0 kill."""
    return float(harm) / 1.5
