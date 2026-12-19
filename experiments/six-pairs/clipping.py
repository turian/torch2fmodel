"""Keep exact saturation boundaries distinct from the two plateaus."""
import math


def clip_branch(raw):
    if not math.isfinite(raw):
        raise ValueError("Nonfinite raw score")
    if raw < 0:
        return "low"
    if raw == 0:
        return "at_zero"
    if raw < 100:
        return "interior"
    if raw == 100:
        return "at_hundred"
    return "high"
