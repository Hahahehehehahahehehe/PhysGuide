"""Agent-visible v2 intents. Native references are never accepted here."""
from dataclasses import asdict, dataclass
import math
import re

from .contract import ContractError, number, vector


ACTIONS = ('TRACK_TCP', 'SET_GRIPPER', 'SET_ACTUATOR', 'HOLD', 'STOP')


@dataclass(frozen=True)
class MotionLimits:
    control_dt_s: float = 1/120
    native_reference_dt_s: float = 0.  # environment capability, never an atom parameter
    max_actions: int = 64
    max_atom_s: float = 10.
    max_chunk_s: float = 12.
    max_episode_steps: int = 72000
    max_decisions: int = 18000
    max_translation_m: float = .6
    max_rotation_rad: float = math.pi
    max_translation_speed_m_s: float = .5
    max_rotation_speed_rad_s: float = 4.
    max_translation_acceleration_m_s2: float = 3.
    max_rotation_acceleration_rad_s2: float = 20.
    max_gripper_width_m: float = .08
    max_gripper_speed_m_s: float = .4  # full aperture, NOT per-finger speed
    max_gripper_acceleration_m_s2: float = 4.
    max_gripper_force_per_jaw_n: float = 50.
    gripper_force_tolerance_n: float = .2
    gripper_force_relative_tolerance: float = .1
    default_force_settle_s: float = 4.
    workspace_min_m: tuple = (.1, -.8, -.05)
    workspace_max_m: tuple = (1.5, .8, 1.1)
    position_tolerance_m: float = .002
    rotation_tolerance_rad: float = math.pi/180
    gripper_tolerance_m: float = .001
    linear_velocity_tolerance_m_s: float = .003
    angular_velocity_tolerance_rad_s: float = .02
    max_tracking_position_error_m: float = .035
    max_tracking_rotation_error_rad: float = math.pi/6
    tracking_error_policy: str = 'abort'  # position lag only; rotation guard remains mandatory
    default_hold_s: float = .1

    def __post_init__(self):
        for key, value in asdict(self).items():
            if key=='tracking_error_policy':
                if value not in {'abort','report'}:raise ContractError('Invalid registered tracking error policy')
            elif key=='native_reference_dt_s':
                if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0 or (value and abs(value-self.control_dt_s)>1e-12):
                    raise ContractError('Native reference validation needs the exact unsplit physical clock')
            elif key.startswith('workspace'):
                vector(value, 3, key)
            elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ContractError('Invalid positive capability: '+key)
        for key in ('max_actions', 'max_episode_steps', 'max_decisions'):
            if type(getattr(self, key)) is not int:
                raise ContractError(key+' must be an integer')
        if any(a >= b for a, b in zip(self.workspace_min_m, self.workspace_max_m)):
            raise ContractError('Invalid robot workspace')


def validate_intents(actions, limits):
    if not isinstance(actions, list) or not 1 <= len(actions) <= limits.max_actions:
        raise ContractError('Invalid ordered intent chunk length')
    normalized = []
    for index, source in enumerate(actions):
        if not isinstance(source, dict) or source.get('action') not in ACTIONS:
            raise ContractError('Unknown v2 action')
        atom = dict(source)
        kind = atom['action']
        allowed = {'action'}
        if kind == 'STOP':
            if index != len(actions)-1:
                raise ContractError(kind+' must end its chunk')
        else:
            allowed.add('duration_s')
            if 'duration_s' in atom:
                seconds = number(atom['duration_s'], limits.control_dt_s, limits.max_atom_s, 'duration_s')
                ticks = seconds/limits.control_dt_s
                if abs(ticks-round(ticks)) > 1e-7:
                    raise ContractError('duration_s must match the declared control clock; nearest duration is '+str(round(ticks)*limits.control_dt_s))
                atom['duration_s'] = seconds
            if kind == 'TRACK_TCP':
                allowed |= {'delta_position_m', 'delta_rotation_rad', 'target_tcp_wxyz', 'frame', 'pivot_m',
                            'gripper_width_m', 'gripper_at_fraction', 'gripper_force_per_jaw_n'}
                allowed |= {'end_linear_velocity_m_s','end_angular_velocity_rad_s','target_linear_velocity_m_s','target_angular_velocity_rad_s'}
                from .geometry import norm
                if 'target_tcp_wxyz' in atom:
                    if any(k in source for k in ('delta_position_m','delta_rotation_rad','frame','pivot_m')):
                        raise ContractError('Choose one absolute world TCP goal or relative pose change')
                    atom['target_tcp_wxyz']=vector(atom['target_tcp_wxyz'],7,'target_tcp_wxyz')
                    if abs(norm(atom['target_tcp_wxyz'][3:])-1.)>1e-4:
                        raise ContractError('Absolute TCP goal requires a unit quaternion')
                else:
                    if not any(key in atom for key in ('delta_position_m', 'delta_rotation_rad')):
                        raise ContractError('TRACK_TCP requires a pose goal or change')
                    for key in ('delta_position_m', 'delta_rotation_rad'):
                        atom[key] = vector(atom.get(key, [0., 0., 0.]), 3, key)
                    if norm(atom['delta_position_m']) > limits.max_translation_m+1e-12 or norm(atom['delta_rotation_rad']) > limits.max_rotation_rad+1e-12:
                        raise ContractError('Pose change exceeds public robot capability')
                if 'target_tcp_wxyz' not in atom:atom['frame'] = atom.get('frame', 'world')
                if atom.get('frame','world') not in {'world', 'tool'}:
                    raise ContractError('Unknown reference frame')
                for key,cap in [('end_linear_velocity_m_s',limits.max_translation_speed_m_s),('end_angular_velocity_rad_s',limits.max_rotation_speed_rad_s),('target_linear_velocity_m_s',limits.max_translation_speed_m_s),('target_angular_velocity_rad_s',limits.max_rotation_speed_rad_s)]:
                    if key in atom:
                        atom[key]=vector(atom[key],3,key)
                        if norm(atom[key])>cap+1e-12:raise ContractError('Terminal TCP speed exceeds public capability')
                if any(k in atom for k in ['target_linear_velocity_m_s','target_angular_velocity_rad_s']) and 'duration_s' not in atom:
                    raise ContractError('Physical TCP velocity target needs an explicit time window')
                if 'pivot_m' in atom and any(k in atom for k in ['end_linear_velocity_m_s','target_linear_velocity_m_s','target_angular_velocity_rad_s']):
                    raise ContractError('Pivot derives tangential velocity from its orbit; use end_angular_velocity_rad_s for a smooth timed arc')
                if 'pivot_m' in atom and 'end_angular_velocity_rad_s' in atom:
                    if 'duration_s' not in atom or norm(atom['delta_rotation_rad'])<1e-12 or norm(atom['delta_position_m'])>1e-12:
                        raise ContractError('Smooth pivot needs duration, nonzero rotation and zero additional translation')
                if 'pivot_m' in atom:
                    if 'delta_rotation_rad' not in source:
                        raise ContractError('pivot_m requires delta_rotation_rad')
                    atom['pivot_m'] = vector(atom['pivot_m'], 3, 'pivot_m')
                if 'gripper_at_fraction' in atom:
                    if 'gripper_width_m' not in atom:
                        raise ContractError('Gripper progress requires a width target')
                    atom['gripper_at_fraction'] = number(atom['gripper_at_fraction'], 0., 1., 'gripper_at_fraction')
            if kind=='SET_ACTUATOR':
                allowed|={'device_id','enabled'}
                if not isinstance(atom.get('device_id'),str) or not re.fullmatch('[a-z][a-z0-9_]{0,47}',atom['device_id']):
                    raise ContractError('SET_ACTUATOR requires a registered device identifier')
                if type(atom.get('enabled')) is not bool:raise ContractError('SET_ACTUATOR enabled must be boolean')
                if any(k in atom for k in ('gripper_width_m','gripper_force_per_jaw_n')):
                    raise ContractError('Device actuation preserves existing robot/gripper commands')
            if 'gripper_width_m' in atom:
                if kind=='HOLD':raise ContractError('Passive HOLD cannot replace a gripper reference')
                allowed.add('gripper_width_m')
                atom['gripper_width_m'] = number(atom.get('gripper_width_m'), 0., limits.max_gripper_width_m, 'gripper_width_m')
            if 'gripper_force_per_jaw_n' in atom:
                if kind=='HOLD':raise ContractError('Passive HOLD cannot replace a force reference')
                allowed.add('gripper_force_per_jaw_n')
                atom['gripper_force_per_jaw_n'] = number(atom['gripper_force_per_jaw_n'], 1e-6, limits.max_gripper_force_per_jaw_n, 'gripper_force_per_jaw_n')
            if 'gripper_force_ramp_s' in atom:
                allowed.add('gripper_force_ramp_s')
                if kind not in {'TRACK_TCP','SET_GRIPPER'} or 'gripper_force_per_jaw_n' not in atom or 'duration_s' not in atom:
                    raise ContractError('Force ramp requires a force target and explicit motion window')
                ramp=number(atom['gripper_force_ramp_s'],limits.control_dt_s,atom['duration_s'],'gripper_force_ramp_s')
                if abs(ramp/limits.control_dt_s-round(ramp/limits.control_dt_s))>1e-7:raise ContractError('Force ramp must match the native clock')
                atom['gripper_force_ramp_s']=ramp
            if 'gripper_force_per_jaw_n' in atom and 'gripper_width_m' in atom:
                raise ContractError('Choose aperture or actual force intent, not both')
            if kind == 'SET_GRIPPER' and not any(k in atom for k in ('gripper_width_m','gripper_force_per_jaw_n')):
                raise ContractError('SET_GRIPPER requires aperture or per-jaw force')
        extra = set(source)-allowed
        if extra:
            raise ContractError('Unexpected v2 parameters: '+', '.join(sorted(extra)))
        normalized.append(atom)
    return normalized


def controller_motion_limits(frozen,**kwargs):
    """Pre-episode environment registration, never Agent-provided limits."""
    values=frozen.get('public_motion_limits',{})
    extended=set(values)-{'max_gripper_force_per_jaw_n','native_reference_dt_s'}
    reviewed={'tracking_error_policy','max_translation_speed_m_s','max_gripper_width_m'}
    if extended-reviewed:raise ValueError('Unreviewed controller capability registration')
    if extended:
        review=frozen.get('motion_boundary_review',{})
        if review.get('approved') is not True or review.get('source_id')!=frozen.get('source_id'):
            raise ValueError('Source-bound approved motion registration required; Agent cannot change limits')
    return MotionLimits(**dict(values,**kwargs))


def public_contract(limits):
    return {'schema_version': 2, 'actions': list(ACTIONS), 'limits': asdict(limits),
            'schema_file': 'agent_tools_v2.schema.json',
            'units': 'metres, radians, simulation seconds; full two-finger aperture',
            'motion': 'relative pose changes, or one absolute world target_tcp_wxyz; planner expands trajectories and IK internally',
            'pivot': 'world-space pivot; rotate first, then translate; tool axes fixed at action start. For pure timed rotation, end_angular_velocity_rad_s enables an exact circular path with smooth scalar progress, continuous commanded speed and bounded acceleration. End angular velocity must align with the rotation axis; tangential speed is derived. Endpoint measured TCP speed is checked separately; object speed is not provided.',
            'duration': 'optional; explicit timing is never silently stretched',
            'continuity': 'compatible consecutive motion blends internally; a moving terminal velocity continues across inference boundaries, otherwise a stationary reference is submitted',
            'terminal_twist': 'optional endpoint derivative of a pose trajectory; it does not select a velocity goal',
            'TCP_velocity_target': 'optional target_linear_velocity_m_s/target_angular_velocity_rad_s, including zero; independently interpolated from own previous commanded twist over explicit duration, with a Cartesian feedback anchor; no algorithm or gains exposed',
            'gripper_at_fraction': 'normalized motion progress, default zero; gripper then follows within remaining duration',
            'gripper_force_per_jaw_n': 'optional actual contact-force intent, requires calibrated bilateral tactile force capability; never motor effort',
            'gripper_force_ramp_s': 'optional linear physical force transition from the previous own commanded force, within an explicit motion window; requires an established force reference, no gain/phase parameters',
            'physical_devices': 'SET_ACTUATOR accepts only registered device_id and boolean enabled; one native interval by default, actual effective readback required; no object/gel state setter',
            'termination': 'No Agent completion or abandonment actions. Environment terminates at original physical success; final task success requires the original physical goal, no execution failure and independent full native QC.'}
