"""Auditable public-JSON replay. This module cannot access an expert backend."""
from dataclasses import asdict
import hashlib
import json

from .contract import ContractError, number, vector
from .geometry import multiply, norm, pose_error
from .v2_contract import validate_intents


def quaternion_delta(a, b):
    """Shortest world rotation from orientation a to b, in radians."""
    dq = multiply(b, (a[0], -a[1], -a[2], -a[3]))
    if dq[0] < 0.:
        dq = tuple(-v for v in dq)
    size = norm(dq[1:])
    factor = 2.*__import__('math').atan2(size, max(0., dq[0]))/size if size > 1e-12 else 2.
    return tuple(factor*v for v in dq[1:])


def public_blocks(actions,limits):
    """Observe fresh proprioception before activating TCP after passive work.

    A passive force/gripper window can physically move the arm. Its old pose
    is not a valid start for a later Cartesian spline. Boundaries use public
    verbs and budgets only, never teacher phases or a hidden reference tape.
    """
    offset=0
    while offset<len(actions):
        block=[];seconds=0.
        while offset+len(block)<len(actions) and len(block)<limits.max_actions:
            atom=actions[offset+len(block)]
            if block and (seconds+atom.get('duration_s',0.)>limits.max_chunk_s or
                (atom['action']=='TRACK_TCP' and block[-1]['action'] in {'HOLD','SET_GRIPPER','SET_ACTUATOR'})):
                break
            block.append(atom);seconds+=atom.get('duration_s',0.)
            if atom['action'] == 'STOP':break
        yield offset,block
        offset+=len(block)


def planning_protocol_id():
    from pathlib import Path
    root=Path(__file__).parent
    hashes={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in
        ['public_roundtrip.py','v2_planner.py','v2_contract.py','v2_runtime.py','v2_backend.py','workcell_collision.py',
         'isaac_backend.py','geometry.py','gripper_force.py','pressure_force.py','adaptive_force.py','physical_servo.py','inertia_public_port.py','motion_readback.py','physical_actuators.py','native_cadence.py','numerical_queue.py','youngs_cadence.py','youngs_native_port.py','youngs_public_port.py','v2_quarantine.py','softgel_boundary.py','youngs_measurement.py','mass_control_capability.py']}
    return hashlib.sha256(json.dumps(dict(protocol='fresh-observation-and-continuous-reference-v2',code=hashes),sort_keys=True).encode()).hexdigest()


def check_plan_from_public_observations(payload,observations,limits):
    """CPU feasibility from observable teacher states, never actor injection.

    The actor instead observes its own live robot at these public boundaries.
    This optimistic reference-side check cannot establish physical replay.
    Every block is checked independently, so one rejection does not create
    cascading fictitious high speeds from an obsolete simulated cursor.
    """
    from .runtime import RobotState
    from .v2_planner import plan_chunk
    allowed={'control_step','time_s','tcp_wxyz','gripper_width_m'}
    for i,row in enumerate(observations):
        if set(row)!=allowed:raise ValueError('CPU plan requires public robot observations only')
        if i and (row['control_step']!=observations[i-1]['control_step']+1 or abs(row['time_s']-observations[i-1]['time_s']-limits.control_dt_s)>1e-8):
            raise ValueError('Public teacher observation clock discontinuity')
    total=0;violations=[];blocks=0;twist=((0.,0.,0.),(0.,0.,0.));reference=None;reference_width=None
    native_samples=0;native_linear=native_angular=0.;anchor_linear=anchor_angular=0.
    for offset,block in public_blocks(payload['actions'],limits):
        normalized=validate_intents(block,limits);ticks=sum(round(a.get('duration_s',0.)/limits.control_dt_s) for a in normalized)
        if total+ticks>=len(observations):raise ValueError('Incomplete public teacher observation clock')
        row=observations[total]
        state=RobotState(**row)
        if reference is not None and block[0]['action']=='TRACK_TCP' and 'target_tcp_wxyz' in block[0]:
            from dataclasses import replace
            state=replace(state,tcp_wxyz=reference,gripper_width_m=reference_width if reference_width is not None and 'gripper_width_m' in block[0] else state.gripper_width_m)
        try:
            segments=plan_chunk(normalized,state,limits,initial_twist=twist)
            if limits.native_reference_dt_s:
                for segment in segments:
                    if segment.kind!='TRACK_TCP':continue
                    previous=segment.sample(0)[0]
                    for tick in range(1,segment.steps+1):
                        current,_,v,w=segment.sample(tick);position,rotation=pose_error(previous,current)
                        anchor_linear=max(anchor_linear,position/segment.dt);anchor_angular=max(anchor_angular,rotation/segment.dt)
                        native_linear=max(native_linear,norm(v),0. if segment.velocity_goal else position/segment.dt)
                        native_angular=max(native_angular,norm(w),0. if segment.velocity_goal else rotation/segment.dt)
                        previous=current;native_samples+=1
            reference=segments[-1].sample(segments[-1].steps)[0] if block[-1]['action']=='TRACK_TCP' else None
            reference_width=segments[-1].end_width if 'gripper_width_m' in block[-1] else None
        except Exception as error:
            reference=None;reference_width=None
            violations.append(dict(action_offset=offset,relative_start_tick=total,error=str(error)))
        last=block[-1];twist=(tuple(last.get('target_linear_velocity_m_s',last.get('end_linear_velocity_m_s',[0.,0.,0.]))),tuple(last.get('target_angular_velocity_rad_s',last.get('end_angular_velocity_rad_s',[0.,0.,0.])))) if last['action']=='TRACK_TCP' else ((0.,0.,0.),(0.,0.,0.))
        total+=ticks;blocks+=1
    if total!=len(observations)-1:raise ValueError('Public actions do not preserve complete teacher duration')
    return dict(CPU_plan_passed=not violations,planning_violations=violations,public_blocks=blocks,native_intervals=total,
        registered_limits=asdict(limits),native_reference_validation=(dict(executed_reference_samples=native_samples,
            native_dt_s=limits.native_reference_dt_s,max_translation_speed_m_s=native_linear,max_rotation_speed_rad_s=native_angular,
            max_feedback_anchor_translation_change_per_s=anchor_linear,max_feedback_anchor_rotation_change_per_s=anchor_angular,
            physical_velocity_goal_and_feedback_anchor_distinguished=True,
            intermediate_spline_samples_executed=False) if native_samples else None),
        planning_protocol_id=planning_protocol_id(),CPU_state_source='fresh public robot observations after passive work; own public-command reference retained across continuous absolute TCP chunks',
        teacher_states_injected_into_actor=False,public_actor_run=False)


def compile_demonstration(observations, limits, *, rate_hz=30):
    """Convert *robot-only observed states*, never private motor target tapes.

    The input key allowlist intentionally excludes object poses, hidden expert
    targets, q/qdot/effort and drive/profile events. Sampling is at the declared
    Agent rate, not a native120Hz trajectory injection. Losses are reported;
    this representation is NOT claimed to preserve every expert motor command.
    """
    rate_hz = number(rate_hz, 1e-9, 30., 'rate_hz')
    stride = 1./(rate_hz*limits.control_dt_s)
    if abs(stride-round(stride)) > 1e-8 or rate_hz > 30.:
        raise ContractError('Public demonstration rate must divide native clock and be <=30Hz')
    stride = round(stride)
    if len(observations) < 2:
        raise ContractError('At least two robot observations required')
    permitted = {'control_step', 'time_s', 'tcp_wxyz', 'gripper_width_m'}
    selected = []
    origin = observations[0]['control_step']
    previous = -1
    for index, row in enumerate(observations):
        if set(row) != permitted:
            raise ContractError('Teacher export must contain only public robot observations')
        pose = vector(row['tcp_wxyz'], 7, 'tcp_wxyz')
        if abs(norm(pose[3:])-1.) > 1e-4:
            raise ContractError('Demonstration orientation must have unit norm')
        number(row['time_s'], 0., 1e9, 'time_s')
        number(row['gripper_width_m'], 0., limits.max_gripper_width_m, 'gripper_width_m')
        if type(row['control_step']) is not int or row['control_step'] <= previous:
            raise ContractError('Demonstration clock is duplicated or reversed')
        if index and row['control_step'] != previous+1:
            raise ContractError('Demonstration native robot clock has gaps')
        previous = row['control_step']
        if (row['control_step']-origin)%stride == 0:
            selected.append(row)
    # A short trailing remainder is retained explicitly, never silently lost.
    if selected[-1] is not observations[-1]:
        selected.append(observations[-1])
    atoms = []
    for a, b in zip(selected, selected[1:]):
        duration = (b['control_step']-a['control_step'])*limits.control_dt_s
        if abs(b['time_s']-a['time_s']-duration) > 1e-8:
            raise ContractError('Observed simulation time disagrees with robot tick')
        dp = [y-x for x, y in zip(a['tcp_wxyz'][:3], b['tcp_wxyz'][:3])]
        dr = list(quaternion_delta(a['tcp_wxyz'][3:], b['tcp_wxyz'][3:]))
        atom = {'action': 'TRACK_TCP', 'delta_position_m': dp, 'delta_rotation_rad': dr,
                'duration_s': duration, 'gripper_width_m': b['gripper_width_m']}
        validate_intents([atom], limits)
        atoms.append(atom)
    result = {'schema_version': 2, 'input_kind': 'public_robot_observation_demonstration',
              'public_actions_only': True, 'private_reference_stream': False,
              'rate_hz': rate_hz, 'initial_robot': dict(observations[0]),
              'native_observations': len(observations), 'sampled_observations': len(selected),
              'lossless_native_command_reconstruction_claimed': False, 'actions': atoms}
    result['public_payload_sha256'] = hashlib.sha256(json.dumps(atoms, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return result


def replay_public(harness, payload, *, prefix='public-roundtrip'):
    """Only observe+execute; no task/robot pointers or hidden control callbacks."""
    if set(payload)-{'schema_version', 'input_kind', 'public_actions_only', 'private_reference_stream',
                      'rate_hz', 'initial_robot', 'native_observations', 'sampled_observations',
                      'lossless_native_command_reconstruction_claimed', 'actions', 'public_payload_sha256'}:
        raise ContractError('Unexpected replay payload fields')
    if payload.get('schema_version') != 2 or payload.get('private_reference_stream') is not False:
        raise ContractError('Replay requires the v2 public interface')
    raw = json.dumps(payload['actions'], sort_keys=True, allow_nan=False).encode()
    if hashlib.sha256(raw).hexdigest() != payload['public_payload_sha256']:
        raise ContractError('Public replay payload hash mismatch')
    limits = harness.limits
    # Validate the ENTIRE tape before starting; chunk planner still checks each
    # block's feasibility from its fresh robot observation.
    for atom in payload['actions']:
        validate_intents([atom], limits)
    observation = harness.observe()
    initial = payload['initial_robot']
    p_error, r_error = pose_error(observation['robot']['tcp_wxyz'], initial['tcp_wxyz'])
    width_error = abs(observation['robot']['gripper_width_m']-initial['gripper_width_m'])
    if p_error > limits.position_tolerance_m or r_error > limits.rotation_tolerance_rad or width_error > limits.gripper_tolerance_m:
        raise ContractError('Initial robot mismatch; do not teleport or inject a saved state to compensate')
    results = []
    offset = 0
    for start,block in public_blocks(payload['actions'],limits):
        assert start==offset
        answer = harness.execute(observation_version=observation['observation_version'],
                                 observation_token=observation['observation_token'],
                                 action_id=prefix+'-'+str(len(results)), actions=block)
        results.append(answer)
        if answer['failed'] or answer['discarded_suffix'] or any(not (a.get('target_reached', False) or a.get('motion_window_completed',False)) for a in answer['actions']):
            break
        offset += len(block)
        observation = harness.observe()
    return {'schema_version': 2, 'executed_via_public_api': True,
            'public_payload_sha256': payload['public_payload_sha256'],
            'requested_actions': len(payload['actions']), 'fully_completed_actions': offset,
            'all_public_actions_completed': offset == len(payload['actions']),
            'task_success': None, 'independent_scoring_required': True, 'chunks': results}


def qualified_replay(harness, payload, *, prefix='public-roundtrip',read_only_callbacks=(),read_only_code_objects=()):
    from .v2_quarantine import public_execution_only
    with public_execution_only(read_only_callbacks=read_only_callbacks,read_only_code_objects=read_only_code_objects):
        return replay_public(harness, payload, prefix=prefix)


def compare_robot_traces(expert, replay, *, dt_s=1/120):
    """Same relative ticks only; never time-warp or silently drop failed tails."""
    def keyed(rows):
        if not rows:
            return {}
        start = rows[0]['control_step']
        result = {}
        for row in rows:
            k = row['control_step']-start
            if k in result:
                raise ContractError('Duplicate robot tick in comparison')
            result[k] = row
        return result
    a, b = keyed(expert), keyed(replay)
    common = sorted(set(a)&set(b))
    if not common:
        raise ContractError('No synchronized robot observations to compare')
    p, r, w = [], [], []
    for k in common:
        pe, re = pose_error(a[k]['tcp_wxyz'], b[k]['tcp_wxyz'])
        p.append(pe); r.append(re); w.append(abs(a[k]['gripper_width_m']-b[k]['gripper_width_m']))
    def stats(values):
        values = sorted(values)
        return {'max': max(values), 'rms': (sum(v*v for v in values)/len(values))**.5,
                'p95': values[max(0, __import__('math').ceil(.95*len(values))-1)]}
    return {'matched_relative_ticks': len(common), 'expert_ticks': len(a), 'replay_ticks': len(b),
            'missing_expert_ticks': len(set(a)-set(b)), 'extra_replay_ticks': len(set(b)-set(a)),
            'full_clock_coverage': set(a) == set(b), 'time_warp_used': False,
            'duration_error_s': (max(b)-max(a))*dt_s,
            'tcp_position_error_m': stats(p), 'tcp_rotation_error_rad': stats(r),
            'full_gripper_width_error_m': stats(w)}
