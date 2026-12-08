"""Stage-priority v2 selection of 24 distinct synchronized native frames."""

from collections import Counter, defaultdict
import hashlib
import json

from .frames_base import unique_capture_indices
from . import frames_parent


VERSION = "stage_priority24_c03_v2"


PARENT_VERSION = "stage_priority24_c03_v1"


PARENT_POLICY_SHA256 = "96bae9722ccd51b464ce4f86868c7453eb8c262021823d943bcd37fb7e2d3c9d"


MASS = dict(
    initial_settle=1,
    probe_grasp=1,
    probe_lift=6,
    probe_hold=5,
    probe_raise=5,
    probe_lower=5,
    probe_recovery=1,
)


COM = dict(
    ready=1,
    probe_grasp=1,
    probe_lift=2,
    probe_pitch_positive=5,
    probe_pitch_negative=10,
    probe_return_level=4,
    probe_complete=1,
)


MASS_ROUTES = ("mass__mass", "industrial__mass", "payload__mass")


COM_ROUTES = ("com__com", "payload__com")


CHANGED = set(MASS_ROUTES + COM_ROUTES)


MASS_FALLBACK = ("probe_hold", "probe_lift", "probe_recovery")


POLICY = dict(
    version=VERSION,
    parent_version=PARENT_VERSION,
    parent_sha256=PARENT_POLICY_SHA256,
    quotas={
        **{p: list(MASS.items()) for p in MASS_ROUTES},
        **{p: list(COM.items()) for p in COM_ROUTES},
    },
    short_mass_stages=["probe_raise", "probe_lower"],
    short_mass_fill=list(MASS_FALLBACK),
    single_first=["initial_settle", "ready"],
    single_other="last",
    multiple="nearest distinct native times, retain both endpoints",
    other_routes="inherit the parent index exactly",
)


def policy_sha256():
    return hashlib.sha256(
        json.dumps(POLICY, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def select_changed(phases, times, protocol):
    """Return original capture indices for a route covered by the new rule."""
    stages = defaultdict(list)
    for i in unique_capture_indices(phases, times):
        stages[phases[i]].append(i)
    if protocol in MASS_ROUTES:
        quotas = MASS.copy()
        for stage in ("probe_raise", "probe_lower"):
            quotas[stage] = min(quotas[stage], len(stages[stage]))
        remaining = 24 - sum(quotas.values())
        for stage in MASS_FALLBACK:
            add = min(remaining, max(0, len(stages[stage]) - quotas[stage]))
            quotas[stage] += add
            remaining -= add
    elif protocol in COM_ROUTES:
        quotas = COM
    else:
        raise ValueError("Route inherits the exact parent indices: " + protocol)

    if sum(quotas.values()) != 24 or any(not 0 < n <= len(stages[p]) for p, n in quotas.items()):
        raise ValueError(f"{protocol} lacks the distinct raw frames required for {quotas}")
    chosen = []
    for stage, count in quotas.items():
        ids = stages[stage]
        if count == 1:
            chosen.append(ids[0] if stage in ("initial_settle", "ready") else ids[-1])
            continue
        slots = [0]
        for k in range(1, count - 1):
            target = times[ids[0]] + (times[ids[-1]] - times[ids[0]]) * k / (count - 1)
            low, high = slots[-1] + 1, len(ids) - (count - k)
            slots.append(min(range(low, high + 1), key=lambda i: (abs(times[ids[i]] - target), i)))
        slots.append(len(ids) - 1)
        chosen.extend(ids[i] for i in slots)
    if len(chosen) != 24 or any(b <= a or times[b] <= times[a] for a, b in zip(chosen, chosen[1:])):
        raise ValueError("Candidate indices and timestamps must both increase strictly")
    return chosen


def select(phases, times, protocol):
    if protocol in CHANGED:
        return select_changed(phases, times, protocol)
    return frames_parent.select(phases, times, protocol)
