"""Public atomic actions. No task identifiers, object poses or task macros."""
from dataclasses import asdict, dataclass
import math

from .geometry import norm


class ContractError(ValueError):
    pass


SIGNALS = frozenset({'normal_force_max_n', 'gripper_width_m', 'tcp_speed_m_s'})


@dataclass(frozen=True)
class Limits:
    control_dt_s: float = 1/120
    max_actions: int = 8
    max_atom_s: float = 1.
    max_chunk_s: float = 2.
    max_episode_steps: int = 12000
    max_decisions: int = 200
    max_translation_m: float = .05
    max_rotation_rad: float = math.pi/6
    max_translation_speed_m_s: float = .5
    max_rotation_speed_rad_s: float = 2.
    max_gripper_width_m: float = .078
    max_gripper_speed_m_s: float = .04
    workspace_min_m: tuple = (.2, -.6, .02)
    workspace_max_m: tuple = (1., .6, .8)
    position_tolerance_m: float = .002
    rotation_tolerance_rad: float = math.pi/180
    gripper_tolerance_m: float = .001

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name.startswith('workspace'):
                vector(value, 3, name)
            elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ContractError('Invalid positive limit: '+name)
        for name in ['max_actions', 'max_episode_steps', 'max_decisions']:
            if not isinstance(getattr(self, name), int):
                raise ContractError(name+' must be an integer')
        if any(a >= b for a, b in zip(self.workspace_min_m, self.workspace_max_m)):
            raise ContractError('Invalid workspace')


def number(value, low, high, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ContractError(name+' outside its finite range')
    return float(value)


def vector(value, count, name):
    if not isinstance(value, (tuple, list)) or len(value) != count:
        raise ContractError(name+' must have '+str(count)+' components')
    return tuple(number(x, -1e6, 1e6, name) for x in value)


def validate(actions, limits):
    if not isinstance(actions, list) or not 1 <= len(actions) <= limits.max_actions:
        raise ContractError('Invalid ordered action chunk length')
    normalized, duration = [], 0.
    for index, source in enumerate(actions):
        if not isinstance(source, dict):
            raise ContractError('Expected action object')
        atom = dict(source)
        kind = atom.get('action')
        allowed = {'action'}
        if kind in {'DONE', 'GIVE_UP'}:
            if index != len(actions)-1:
                raise ContractError('Termination must be last')
        elif kind in {'MOVE_TCP', 'SET_GRIPPER', 'HOLD'}:
            allowed |= {'duration_s', 'stop_when'}
            seconds = number(atom.get('duration_s'), limits.control_dt_s, limits.max_atom_s, 'duration_s')
            atom['steps'] = math.ceil(seconds/limits.control_dt_s-1e-10)
            atom['duration_s'] = seconds
            duration += atom['steps']*limits.control_dt_s
            if kind == 'MOVE_TCP':
                allowed |= {'delta_position_m', 'delta_rotation_rad', 'frame',
                            'gripper_width_m', 'gripper_speed_m_s'}
                for key in ['delta_position_m', 'delta_rotation_rad']:
                    atom[key] = vector(atom.get(key, [0., 0., 0.]), 3, key)
                atom['frame'] = atom.get('frame', 'world')
                if atom['frame'] not in {'world', 'tool'}:
                    raise ContractError('Unknown coordinate frame')
                linear, angular = norm(atom['delta_position_m']), norm(atom['delta_rotation_rad'])
                actual_duration = atom['steps']*limits.control_dt_s
                if linear > limits.max_translation_m+1e-12 or angular > limits.max_rotation_rad+1e-12:
                    raise ContractError('Per-action displacement exceeds limit')
                if linear/actual_duration > limits.max_translation_speed_m_s+1e-12 or angular/actual_duration > limits.max_rotation_speed_rad_s+1e-12:
                    raise ContractError('Per-action speed exceeds limit')
            if kind == 'HOLD' and ('gripper_width_m' in atom or 'gripper_speed_m_s' in atom):
                raise ContractError('HOLD cannot change gripper references')
            if kind == 'SET_GRIPPER' or 'gripper_width_m' in atom:
                allowed |= {'gripper_width_m', 'gripper_speed_m_s'}
                atom['gripper_width_m'] = number(atom.get('gripper_width_m'), 0., limits.max_gripper_width_m, 'gripper_width_m')
                atom['gripper_speed_m_s'] = number(atom.get('gripper_speed_m_s'), 1e-9, limits.max_gripper_speed_m_s, 'gripper_speed_m_s')
            elif 'gripper_speed_m_s' in atom:
                raise ContractError('Gripper speed requires width')
            guards = atom.get('stop_when', [])
            if not isinstance(guards, list) or len(guards) > 4:
                raise ContractError('Invalid stop conditions')
            for guard in guards:
                if not isinstance(guard, dict) or set(guard) != {'signal', 'op', 'threshold', 'max_age_s'}:
                    raise ContractError('Stop condition requires signal/op/threshold/max_age_s')
                if guard['signal'] not in SIGNALS or guard['op'] not in {'ge', 'le'}:
                    raise ContractError('Unsupported observable stop condition')
                number(guard['threshold'], 0., 1e6, 'threshold')
                number(guard['max_age_s'], 0., 1., 'max_age_s')
        else:
            raise ContractError('Unknown atomic action')
        if set(source)-allowed:
            raise ContractError('Unexpected action parameters: '+','.join(sorted(set(source)-allowed)))
        normalized.append(atom)
    if duration > limits.max_chunk_s+1e-10:
        raise ContractError('Chunk simulation duration exceeds budget')
    return normalized


def public_contract(limits):
    return {'schema_version': 1, 'actions': ['MOVE_TCP', 'SET_GRIPPER', 'HOLD', 'DONE', 'GIVE_UP'],
            'limits': asdict(limits), 'units': 'metres, radians, simulation seconds',
            'gripper': 'full separation of both fingers; smaller closes; never a force target',
            'rotation': 'rotation vector about current TCP; world or start-of-action tool axes',
            'simultaneous_gripper': 'MOVE_TCP may also specify a full gripper width and speed',
            'stop_when': 'bounded sensor thresholds stop the entire chunk; agent chooses recovery',
            'termination': 'DONE is a model declaration; the evaluator scores independently'}
