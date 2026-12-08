"""Native mass goal predicates."""

import numpy as np


def score(trace, settings, ground):
    if not trace:
        raise ValueError("Empty physical trace")
    # The declared split impulse activates before geometric overlap. At 120 Hz
    # its one-step swept bound can exceed 3 mm; the old sampled AABB gate then
    # missed an actual event. Use the native event recorded on this very step.
    # All release, contact, footprint and stability predicates below are intact.
    if "stone_pair_collision" in settings:
        impact = next(
            (
                i
                for i, r in enumerate(trace)
                if isinstance(r.get("pair_impulse_index"), int)
                and not isinstance(r.get("pair_impulse_index"), bool)
                and r["pair_impulse_index"] >= 0
                and r["target"]["velocity_m_s"][0] > 0.01
            ),
            None,
        )
        impact_source = "recorded_declared_rigid_pair_impulse"
    else:
        impact = next(
            (
                i
                for i, r in enumerate(trace)
                if r["target"]["velocity_m_s"][0] > 0.01 and r["gap_x_m"] <= 0.003
            ),
            None,
        )
        impact_source = "legacy_geometric_contact"

    free = False
    guard = False
    if impact is not None:
        start = trace[impact]["time_s"] - settings["release_guard_s"]
        rows = [r for r in trace[: impact + 1] if r["time_s"] >= start]
        guard = bool(
            rows
            and rows[-1]["time_s"] - rows[0]["time_s"] >= settings["release_guard_s"] - 0.01
            and all(
                max(r["pad_contact_N"], default=0) <= settings["released_contact_max_N"]
                for r in rows
            )
        )
        free = guard and all(
            max(r["pad_contact_N"], default=0) <= settings["released_contact_max_N"]
            for r in trace[impact:]
        )
    stable = 0.0
    last = trace[-1]
    for row in reversed(trace):
        target = row["target"]
        lo = np.asarray(target["min_m"])
        hi = np.asarray(target["max_m"])
        center = np.asarray(settings["target_center_xy_m"])
        if "curling" in settings:
            c = settings["curling"]
            radius = c["house_radii_m"][c["success_ring"] - 1]
            # All projected vertices, not its centre or its AABB corners. The
            # convex footprint fits iff its furthest vertex fits in the circle.
            distance = float(target["max_goal_radius_m"])
            if not np.isfinite(distance) or distance < 0:
                raise ValueError("Invalid live stone footprint")
            inside = distance <= radius
        else:
            half = np.asarray(settings["target_half_size_xy_m"])
            inside = bool(np.all(lo[:2] >= center - half) and np.all(hi[:2] <= center + half))
        resting = (
            abs(lo[2] - ground) <= 0.004
            and target["max_vertex_speed_m_s"] <= settings["stable_speed_m_s"]
        )
        if row["phase"] != "collision_rest" or not inside or not resting:
            break
        stable += row["dt_s"]
    result = dict(
        success=bool(impact is not None and free and stable >= settings["stable_duration_s"]),
        collision_observed=impact is not None,
        collision_detection_source=impact_source,
        collision_detection_version="native-event-v2",
        released_before_impact=guard,
        no_robot_contact_after_impact=free,
        stable_in_target_s=stable,
        final_target_position_m=last["target"]["position_m"],
        target_center_error_x_m=last["target"]["position_m"][0] - settings["target_center_xy_m"][0],
        impact_time_s=trace[impact]["time_s"] if impact is not None else None,
        scoring_source="Live UIPC geometry and simulated contact gradients; offline only",
    )
    if "curling" in settings:
        c = settings["curling"]
        distance = float(last["target"]["max_goal_radius_m"])
        released = _first_free_release_sample(trace)
        smooth = bool(
            released
            and released["striker"]["max_m"][0] < c["rough_start_x_m"]
            and released["striker"]["min_m"][0] >= c["rink_x_bounds_m"][0]
        )
        result["success"] = result["success"] and smooth
        result["released_on_smooth_ice"] = smooth
        result.update(
            success_ring=c["success_ring"],
            success_radius_m=c["house_radii_m"][c["success_ring"] - 1],
            whole_stone_max_radius_m=distance,
            center_radial_error_m=float(
                np.linalg.norm(
                    np.asarray(last["target"]["position_m"][:2]) - settings["target_center_xy_m"]
                )
            ),
            innermost_containing_ring=next(
                (i + 1 for i, r in enumerate(c["house_radii_m"]) if distance <= r), None
            ),
            success_rule="whole_stone_inside",
        )
    return result


def _first_free_release_sample(trace):
    first_impact = next(
        (
            i
            for i, r in enumerate(trace)
            if r["target"]["velocity_m_s"][0] > 1e-5
            and (
                isinstance(r.get("pair_impulse_index"), int)
                and not isinstance(r.get("pair_impulse_index"), bool)
                and r["pair_impulse_index"] >= 0
                or r["gap_x_m"] <= 0.003
            )
        ),
        len(trace),
    )
    held = [
        i
        for i, r in enumerate(trace[:first_impact])
        if r["phase"].startswith("launch_") and max(r["pad_contact_N"], default=0) > 1e-6
    ]
    if not held:
        return None
    free = next(
        (
            r
            for r in trace[held[-1] + 1 : first_impact]
            if max(r["pad_contact_N"], default=0) <= 1e-6
        ),
        None,
    )
    return free
