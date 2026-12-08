"""Common motion handoff and latched failures for the finite v3 robot."""
import copy

from .geometry import multiply, norm, rotate, rotation_vector


ZERO = (0., 0., 0.)
TWIST_ZERO = (ZERO, ZERO)
PASSIVE_ACTIONS = {'HOLD', 'SET_GRIPPER', 'SET_ACTUATOR'}


def moving(twist):
    return any(abs(x) > 1e-10 for channel in twist for x in channel)


def declared_twist(atom, start_pose):
    channels = []
    for target, endpoint in (('target_linear_velocity_m_s','end_linear_velocity_m_s'),
                             ('target_angular_velocity_rad_s','end_angular_velocity_rad_s')):
        value = atom.get(target, atom.get(endpoint, ZERO))
        channels.append(tuple(rotate(start_pose[3:], value) if atom.get('frame') == 'tool' else value))
    return tuple(channels)


def pose_endpoint(atom, pose):
    """Public rigid transform only; no scene or object query."""
    if 'target_tcp_wxyz' in atom:
        return tuple(atom['target_tcp_wxyz'])
    translation, rotation = atom.get('delta_position_m', ZERO), atom.get('delta_rotation_rad', ZERO)
    if atom.get('frame') == 'tool':
        translation, rotation = rotate(pose[3:], translation), rotate(pose[3:], rotation)
    dq = rotation_vector(rotation)
    pivot = atom.get('pivot_m', pose[:3])
    radius = rotate(dq, tuple(a-b for a, b in zip(pose[:3], pivot)))
    q = multiply(dq, pose[3:]);q = tuple(x/norm(q) for x in q)
    return (*tuple(p+r+d for p, r, d in zip(pivot, radius, translation)), *q)


def plan_common_chunk(atoms, state, limits, *, initial_twist=None):
    """Stop ordinary pose windows; retain only explicitly commanded motion.

    The legacy timed-reference sampler is still used by frozen v2 protocols.
    V3 uses its existing C2 pose splines and exact pivot time law. Passive work
    after an explicit moving endpoint advances that same public TCP reference,
    rather than retaining a fixed position target with an old velocity target.
    """
    from .v2_runtime import plan_chunk
    initial_twist = initial_twist or TWIST_ZERO
    original = plan_chunk(atoms, state, limits, initial_twist=initial_twist)
    internal = [];cursor = state.tcp_wxyz;twist = initial_twist;index = 0;retained = []
    for requested in atoms:
        atom = copy.deepcopy(requested)
        if atom['action'] == 'STOP':
            internal.append(atom);continue
        duration = original[index].duration;index += 1
        carry = atom['action'] in PASSIVE_ACTIONS and moving(twist)
        retained.append(carry)
        if carry:
            from .contract import ContractError
            if norm(twist[0])*duration > limits.max_translation_m+1e-12 or norm(twist[1])*duration > limits.max_rotation_rad+1e-12:
                raise ContractError('Retained motion exceeds the public per-action displacement limit')
            atom.update(action='TRACK_TCP', duration_s=duration, frame='world',
                        delta_position_m=tuple(x*duration for x in twist[0]),
                        delta_rotation_rad=tuple(x*duration for x in twist[1]),
                        end_linear_velocity_m_s=twist[0], end_angular_velocity_rad_s=twist[1])
        elif atom['action'] == 'TRACK_TCP':
            twist = declared_twist(atom, cursor)
            # Preserve a single scalar time law for a circular pivot path.
            if 'pivot_m' in atom and not any(k in atom for k in (
                    'end_linear_velocity_m_s', 'end_angular_velocity_rad_s',
                    'target_linear_velocity_m_s', 'target_angular_velocity_rad_s')):
                atom['end_angular_velocity_rad_s'] = ZERO
        if atom['action'] == 'TRACK_TCP':
            cursor = pose_endpoint(atom, cursor)
        internal.append(atom)
    segments = plan_chunk(internal, state, limits, initial_twist=initial_twist)
    requested_segments = [a for a in atoms if a['action'] != 'STOP']
    for segment, requested, carry in zip(segments, requested_segments, retained):
        segment.retained_motion = carry
        segment.requested_kind = requested['action']
        if segment.kind == 'TRACK_TCP' and not segment.terminal_twist_specified:
            # The legacy planner already computed compatible C2 tangents. Use
            # them even when there was no explicit moving predecessor.
            segment.blend_incoming_twist = True
        segment.check(limits)
    return segments


def finish_motion_atom(harness, segment, item, *, following_kind=None):
    complete = item['steps_executed'] >= segment.steps
    authorized = segment.retained_motion or moving(declared_twist(segment.atom, segment.start_pose))
    endpoint, _, linear, angular = segment.sample(segment.steps)
    continuous = following_kind == 'TRACK_TCP' and segment.kind == 'TRACK_TCP' and moving((linear, angular))
    harness._motion_reference_explicit = bool(authorized)
    if complete and (authorized or continuous) and not harness.terminated and not harness.failed:
        harness.motion_twist = (tuple(linear), tuple(angular))
        harness.reference_tcp = endpoint
        harness.reference_width = segment.end_width if 'gripper_width_m' in segment.atom else None
        harness.reference_pivot = tuple(segment.pivot) if segment.smooth_pivot else None
        item['arm_reference_policy'] = 'explicit_moving_reference' if authorized else 'continuous_pose_reference'
    else:
        harness.motion_twist = TWIST_ZERO
        harness.reference_tcp = harness.reference_width = harness.reference_pivot = None
        if not harness.terminated and not harness.failed:
            harness.backend.hold_arm_reference()
        item['arm_reference_policy'] = 'stationary_reference'


def finish_motion_chunk(harness):
    authorized = (getattr(harness, '_motion_reference_explicit', False) and
                  moving(harness.motion_twist) and not harness.terminated and not harness.failed)
    if not authorized and not harness.terminated and not harness.failed:
        harness.motion_twist = TWIST_ZERO
        harness.reference_tcp = harness.reference_width = harness.reference_pivot = None
        harness.backend.hold_arm_reference()
    return dict(braking_steps=0, braking_duration_s=0.,
                moving_endpoint_authorized=authorized,
                reference_window_endpoint_preserved=authorized)


def abort_backend_failure(harness,error,result,action_id):
    # An invalid native solve cannot support additional braking solves. End
    # execution on this measured interval and preserve the physical evidence.
    reason=getattr(error,'reason','backend_execution_failure')
    evidence=getattr(error,'evidence',dict(error=type(error).__name__+':'+str(error)))
    harness.failed=True;harness.terminated=True;harness.token=None
    harness.abort_reason=reason;harness.reference_tcp=None;harness.reference_width=None
    harness.reference_pivot=None;harness.motion_twist=TWIST_ZERO
    result.update(terminated=True,failed=True,termination_reason=reason,physical_goal_success=False,
        termination_authority='common v3 executor',fault_evidence=evidence)
    harness.emit('v3_protocol_abort',action_id=action_id,terminated=True,failed=True,
        termination_reason=reason,physical_goal_success=False,fault_evidence=evidence)


def abort_tracking_guard(harness, action_id, index):
    # Reuse the measured STOP path. A score reached while stopping after a
    # fatal tracking breach cannot turn that already failed execution into success.
    poll=harness._poll_environment_success
    harness._poll_environment_success=lambda:False
    ticks=0;status=dict(verified=False,reason='Stop not completed')
    try:
        harness._v3_takeover_requested=True
        ticks=harness._brake(action_id,index)
        more,status=harness._verify_stop(action_id,index)
        ticks+=more
    except Exception as error:
        status=dict(verified=False,reason='Bounded stop failed',error=type(error).__name__+':'+str(error))
    finally:
        harness._poll_environment_success=poll
        harness.failed=True;harness.terminated=True;harness.token=None
        harness.abort_reason='measured_tracking_guard'
        harness.reference_tcp=None;harness.reference_width=None
        harness.reference_pivot=None;harness.motion_twist=TWIST_ZERO
    result=dict(terminated=True,failed=True,termination_reason='measured_tracking_guard',physical_goal_success=False,
        termination_authority='common v3 executor',guard_stopping_ticks=ticks,physical_stop=status)
    harness.emit('v3_protocol_abort',action_id=action_id,action_index=index,**result)
    return result
