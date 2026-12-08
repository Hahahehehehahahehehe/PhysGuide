"""Prime a newly constructed native bridge from its already completed solve."""
import json
import os
from pathlib import Path


def ensure_capture_cadence(task, hz=30.):
    """Keep an existing recorder's phase across a zero-time stage handoff."""
    clock = getattr(task, 'capture_clock', None)
    if clock is None or abs(float(clock.hz)-hz)>1e-9:
        task.enable_capture_cadence(hz)


def prime_initial_force_sample(task):
    if getattr(task, '_v3_backend', None) is not None:
        return
    bridge = task.reaction_bridge
    before = (int(task.step_count), int(task.uipc_sim.world.frame()))
    empty = not bridge.last
    if empty:
        bridge.retrieve()
    after = (int(task.step_count), int(task.uipc_sim.world.frame()))
    if before != after or len(bridge.last) != 2:
        raise RuntimeError('Initial bilateral native contact readback is unavailable')
    path = Path(os.environ['JOINT8_PIPELINE_OUTPUT']) / 'v3-initial-contact-readback.json'
    path.write_text(json.dumps(dict(
        initial_bridge_empty=empty, native_readback_called=empty,
        control_step=before[0], solver_frame=before[1],
        physical_steps_advanced=0, force_values_synthesized=False,
        channels=bridge.last), indent=2))
