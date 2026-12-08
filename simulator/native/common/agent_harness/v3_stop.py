"""STOP reference takeover shared by every dynamic v3 robot.

Only motor references change. Native positions/velocities, finite drive gains,
effort limits, and gripper intent remain untouched.
"""


def begin_stop(backend):
    import torch
    native = backend.robot.root_physx_view
    position = native.get_dof_positions()[0, backend.arm_ids].clone()
    velocity = native.get_dof_velocities()[0, backend.arm_ids].clone()
    if not torch.isfinite(position).all() or not torch.isfinite(velocity).all():
        raise RuntimeError('STOP requires finite measured native joint state')
    previous = backend.qref.clone()
    backend.qref = position
    backend.qvel = velocity.clamp(-backend.speed_limit, backend.speed_limit)
    backend.robot.set_joint_position_target(backend.qref[None], joint_ids=backend.arm_ids)
    backend.robot.set_joint_velocity_target(backend.qvel[None], joint_ids=backend.arm_ids)
    backend.capability_events.append(dict(event_type='v3_stop_reference_takeover',
        control_step=backend.read().control_step,
        previous_reference_rad=previous.tolist(), measured_position_rad=position.tolist(),
        measured_velocity_rad_s=velocity.tolist(), braking_reference_rad_s=backend.qvel.tolist(),
        robot_state_written=False, gripper_intent_preserved=True))


def install(harness_class):
    previous = harness_class._brake
    if getattr(previous, '_v3_stop_takeover', False):
        return
    def brake(harness, action_id, index):
        takeover = getattr(harness.backend, 'begin_stop', None)
        requested = getattr(harness, '_v3_takeover_requested', False)
        harness._v3_takeover_requested = False
        if requested and takeover is not None:
            takeover()
            for event in getattr(harness.backend, 'drain_capability_events', lambda: [])():
                harness.emit('robot_capability_event', action_id=action_id, action_index=index, **event)
        return previous(harness, action_id, index)
    brake._v3_stop_takeover = True
    harness_class._brake = brake
    original_abort = harness_class.abort
    def abort(harness, reason):
        harness._v3_takeover_requested = True
        try:
            return original_abort(harness, reason)
        finally:
            harness._v3_takeover_requested = False
    harness_class.abort = abort
