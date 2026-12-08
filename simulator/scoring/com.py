"""Native com goal predicates."""

import numpy as np


def score_balance(
    position,
    rotation,
    com_local,
    velocity,
    angular_speed,
    contact_forces,
    *,
    support_center,
    support_size,
    beam_height,
    table_height,
    stable_for,
    settings,
):
    position = np.asarray(position)
    rotation = np.asarray(rotation)
    com = position + rotation @ np.asarray(com_local)
    tilt = float(np.degrees(np.arccos(np.clip(rotation[2, 2], -1, 1))))
    error = com[:2] - np.asarray(support_center[:2])
    half = np.asarray(support_size[:2]) / 2 - settings["support_margin_m"]
    supported = bool(np.all(np.abs(error) <= half))
    expected_z = table_height + support_size[2] + beam_height / 2
    height_error = float(position[2] - expected_z)
    clear = bool(all(f <= settings["released_contact_max_N"] for f in contact_forces))
    settled = bool(
        np.linalg.norm(velocity) <= settings["stable_speed_m_s"]
        and angular_speed <= settings["stable_angular_speed_rad_s"]
    )
    valid = bool(
        supported
        and abs(height_error) <= settings["height_tolerance_m"]
        and tilt <= settings["max_tilt_deg"]
        and clear
        and settled
    )
    return {
        "success": bool(valid and stable_for >= settings["stable_duration_s"]),
        "instantaneously_valid": valid,
        "projected_com_error_xy_m": error.tolist(),
        "projected_com_inside_support": supported,
        "geometric_center_position_m": position.tolist(),
        "actual_com_world_m": com.tolist(),
        "height_error_m": height_error,
        "tilt_deg": tilt,
        "speed_m_s": float(np.linalg.norm(velocity)),
        "angular_speed_rad_s": float(angular_speed),
        "stable_for_s": float(stable_for),
        "fingers_released": clear,
    }
