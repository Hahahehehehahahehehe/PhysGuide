"""Native friction goal predicates."""

import math


def finite_number(value, low, high, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return float(value)


def score_resting_slider(
    position,
    velocity,
    *,
    target_x,
    half_width,
    lane_half_width,
    stable_for_s,
    stable_duration_s,
    stable_speed,
):
    if len(position) != 3 or len(velocity) != 3:
        raise ValueError("Expected 3D position and velocity")
    if not all(math.isfinite(float(x)) for x in [*position, *velocity]):
        raise ValueError("Nonfinite physical state")
    speed = math.sqrt(sum(float(x) ** 2 for x in velocity))
    return {
        "success": bool(
            abs(position[0] - target_x) <= half_width
            and abs(position[1]) <= lane_half_width
            and speed <= stable_speed
            and stable_for_s >= stable_duration_s
        ),
        "target_error_m": abs(position[0] - target_x),
        "lateral_error_m": abs(position[1]),
        "speed_m_s": speed,
        "stable_for_s": stable_for_s,
    }
