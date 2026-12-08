"""Original phase rules used for the inertia protocol."""

import math
from collections import Counter


FRICTION = [
    ("ready", 1, "first"),
    ("grasp", 4, "uniform"),
    ("probe_forward", 9, "uniform"),
    ("probe_return", 9, "uniform"),
    ("probe_complete", 1, "last"),
]


HAND_FRICTION = [
    ("ready", 1, "first"),
    ("grasp", 3, "uniform"),
    ("probe_contact_ready", 3, "uniform"),
    ("probe_forward", 8, "uniform"),
    ("probe_return", 8, "uniform"),
    ("probe_complete", 1, "last"),
]


MASS = [
    ("initial_settle", 2, "uniform"),
    ("probe_grasp", 3, "uniform"),
    ("probe_lift", 4, "uniform"),
    ("probe_hold", 4, "uniform"),
    ("probe_raise", 4, "uniform"),
    ("probe_lower", 4, "uniform"),
    ("probe_recovery", 3, "uniform"),
]


COM = [
    ("ready", 1, "first"),
    ("probe_grasp", 3, "uniform"),
    ("probe_lift", 4, "uniform"),
    ("probe_pitch_positive", 6, "uniform"),
    ("probe_pitch_negative", 6, "uniform"),
    ("probe_return_level", 3, "uniform"),
    ("probe_complete", 1, "last"),
]


INERTIA = [
    ("open_baseline", 1, "first"),
    ("open_gripper", 1, "middle"),
    ("approach_hover", 1, "middle"),
    ("approach_handle", 1, "middle"),
    ("unloaded_tool_center_calibration", 1, "middle"),
    ("unloaded_contact_preposition", 1, "middle"),
    ("grasp_handle", 4, "uniform"),
    ("probe_turn", 12, "uniform"),
    ("return_zero", 2, "uniform"),
]


YOUNGS = [
    ("initial_settle", 1, "first"),
    ("probe_baseline", 2, "uniform"),
    ("probe_approach", 1, "last"),
    ("probe_load_0", 3, "uniform"),
    ("probe_hold_0", 2, "uniform"),
    ("probe_load_1", 3, "uniform"),
    ("probe_hold_1", 2, "uniform"),
    ("probe_load_2", 3, "uniform"),
    ("probe_hold_2", 2, "uniform"),
    ("probe_unload", 3, "uniform"),
    ("probe_recovery", 2, "uniform"),
]


POLICIES = {
    "friction__friction": FRICTION,
    "com__com": COM,
    "mass__mass": MASS,
    "inertia__inertia": INERTIA,
    "youngs__youngs": YOUNGS,
    "industrial__mass": MASS,
    "industrial__friction": FRICTION,
    "payload__mass": MASS,
    "payload__com": COM,
    "inhand__friction": HAND_FRICTION,
    "inhand__com": COM,
}


def unique_capture_indices(phases, times):
    """Keep initial baseline; at other equal ticks retain the last event capture."""
    if len(times) != len(phases) or not times:
        raise ValueError("Native phase/clock shape mismatch")
    if any(not math.isfinite(float(t)) for t in times):
        raise ValueError("Nonfinite native timestamp")
    if any(float(b) < float(a) for a, b in zip(times, times[1:])):
        raise ValueError("Native clock moves backwards")
    indices = []
    for i, t in enumerate(times):
        if indices and abs(float(t) - float(times[indices[-1]])) < 1e-8:
            if abs(float(t) - float(times[0])) >= 1e-8:
                indices[-1] = i
        else:
            indices.append(i)
    return indices


def select(phases, times, protocol):
    if protocol not in POLICIES:
        raise ValueError("Unknown atomic protocol")
    phases = [str(p) for p in phases]
    times = [float(t) for t in times]
    policy = POLICIES[protocol]
    if sum(q for p, q, a in policy) != 24:
        raise ValueError("Every atomic input must contain24 frames")
    candidates = unique_capture_indices(phases, times)
    order = [
        phases[i]
        for j, i in enumerate(candidates)
        if j == 0 or phases[i] != phases[candidates[j - 1]]
    ]
    if order != [p for p, q, a in policy]:
        raise ValueError("Native physical phase sequence differs: " + repr(order))
    chosen = []
    for phase, count, anchor in policy:
        ids = [i for i in candidates if phases[i] == phase]
        if len(ids) < count:
            raise ValueError(
                f"{protocol}/{phase}: {len(ids)} real distinct frames, need{count}; never duplicate or borrow from another phase"
            )
        if count == 1:
            if anchor == "first":
                wanted = ids[0]
            elif anchor == "last":
                wanted = ids[-1]
            else:
                middle = (times[ids[0]] + times[ids[-1]]) / 2
                wanted = min(ids, key=lambda i: (abs(times[i] - middle), i))
            chosen.append(wanted)
            continue
        # Endpoint-preserving nearest actual timestamps, monotonically assigned.
        positions = [0]
        for slot in range(1, count - 1):
            target = times[ids[0]] + (times[ids[-1]] - times[ids[0]]) * slot / (count - 1)
            lo = positions[-1] + 1
            hi = len(ids) - (count - slot)
            positions.append(min(range(lo, hi + 1), key=lambda j: (abs(times[ids[j]] - target), j)))
        positions.append(len(ids) - 1)
        chosen.extend(ids[j] for j in positions)
    if (
        len(chosen) != 24
        or len(set(chosen)) != 24
        or any(b <= a for a, b in zip(chosen, chosen[1:]))
    ):
        raise ValueError("Frame indices must increase and be unique")
    if any(times[b] <= times[a] for a, b in zip(chosen, chosen[1:])):
        raise ValueError("Selected real clocks must increase strictly")
    if Counter(phases[i] for i in chosen) != Counter({p: q for p, q, a in policy}):
        raise ValueError("Phase quotas changed")
    return chosen
