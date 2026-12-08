"""Inherited stage-priority rules for unchanged protocols."""

from . import frames_base


COM = dict(
    ready=1,
    probe_grasp=2,
    probe_lift=3,
    probe_pitch_positive=5,
    probe_pitch_negative=8,
    probe_return_level=4,
    probe_complete=1,
)


MASS = dict(
    initial_settle=1,
    probe_grasp=2,
    probe_lift=5,
    probe_hold=4,
    probe_raise=5,
    probe_lower=5,
    probe_recovery=2,
)


MASS_FILL = ("probe_hold", "probe_lift", "probe_recovery")


YOUNGS = dict(
    probe_unloaded_reference=1,
    probe_contact_zero=1,
    probe_load_0=1,
    probe_hold_0=6,
    probe_hold_1=6,
    probe_hold_2=6,
    probe_unload=2,
    probe_recovery=1,
)


FIRST = {"ready", "initial_settle", "probe_unloaded_reference"}


def select(phases, times, protocol):
    atom = protocol.split("__")[1]
    if atom == "inertia":
        return frames_base.select(phases, times, protocol)
    indices = frames_base.unique_capture_indices(phases, times)
    stages = {}
    for i in indices:
        stages.setdefault(phases[i], []).append(i)
    if atom == "friction":
        forward, backward = (len(stages[p]) for p in ("probe_forward", "probe_return"))
        quotas = dict(
            baseline=2,
            grasp=21 - forward - backward,
            probe_forward=forward,
            probe_return=backward,
            recovery=1,
        )
    elif atom == "mass":
        quotas = MASS.copy()
        for p in ("probe_raise", "probe_lower"):
            quotas[p] = min(quotas[p], len(stages[p]))
        remaining = 24 - sum(quotas.values())
        for p in MASS_FILL:
            extra = min(remaining, max(0, len(stages[p]) - quotas[p]))
            quotas[p] += extra
            remaining -= extra
    else:
        quotas = {"com": COM, "youngs": YOUNGS}[atom]
    assert sum(quotas.values()) == 24 and all(0 < n <= len(stages[p]) for p, n in quotas.items()), (
        protocol,
        quotas,
    )
    chosen = []
    for phase, count in quotas.items():
        ids = stages[phase]
        if count == 1:
            chosen.append(ids[0] if phase in FIRST else ids[-1])
            continue
        positions = [0]
        for slot in range(1, count - 1):
            target = times[ids[0]] + (times[ids[-1]] - times[ids[0]]) * slot / (count - 1)
            lo, hi = positions[-1] + 1, len(ids) - (count - slot)
            positions.append(min(range(lo, hi + 1), key=lambda j: (abs(times[ids[j]] - target), j)))
        positions.append(len(ids) - 1)
        chosen.extend(ids[j] for j in positions)
    assert len(chosen) == len(set(chosen)) == 24 and all(
        b > a for a, b in zip(chosen, chosen[1:])
    ), protocol
    assert all(times[b] > times[a] for a, b in zip(chosen, chosen[1:])), protocol
    return chosen
