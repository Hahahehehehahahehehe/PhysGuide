"""One observer/action/execution loop shared by every task and policy."""
from dataclasses import asdict, dataclass, field
import copy
import hashlib
import json
import math
from pathlib import Path
import threading
import time
import uuid

from .contract import ContractError, Limits, SIGNALS, public_contract, validate, vector
from .geometry import increment, pose_error


@dataclass(frozen=True)
class RobotState:
    control_step: int
    time_s: float
    tcp_wxyz: tuple
    gripper_width_m: float
    joint_positions: tuple = ()
    joint_velocities: tuple = ()
    # Each signal is (value, sample_simulation_time_s). No private object state.
    signals: dict = field(default_factory=dict)

    def __post_init__(self):
        vector(self.tcp_wxyz, 7, 'tcp_wxyz')
        if abs(sum(x*x for x in self.tcp_wxyz[3:])-1.) > 1e-4:
            raise ContractError('Robot orientation must have unit norm')
        if type(self.control_step) is not int or self.control_step < 0:
            raise ContractError('Invalid control step')
        if not math.isfinite(self.time_s) or self.time_s < 0 or not math.isfinite(self.gripper_width_m) or self.gripper_width_m < 0:
            raise ContractError('Invalid measured robot state')
        vector(self.joint_positions, len(self.joint_positions), 'joint_positions')
        vector(self.joint_velocities, len(self.joint_velocities), 'joint_velocities')
        if set(self.signals)-SIGNALS:
            raise ContractError('Unexpected observable signal')
        for value in self.signals.values():
            vector(value, 2, 'signal value/timestamp')


class Journal:
    """Append-only requested/measured records, linked by step and action ID."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.sequence = 0
        self.previous_hash = ''
        path = self.directory / 'events.jsonl'
        if path.exists():
            raise FileExistsError('Create a new journal; do not append an unrelated episode')
        self.stream = path.open('x', encoding='utf8')

    def write(self, kind, **fields):
        record = {'sequence': self.sequence, 'kind': kind, 'previous_sha256': self.previous_hash,
                  'wall_monotonic_s': time.monotonic(), **fields}
        raw = json.dumps(record, sort_keys=True, allow_nan=False, separators=(',', ':'))
        self.previous_hash = hashlib.sha256(raw.encode()).hexdigest()
        self.stream.write(json.dumps({'record': record, 'sha256': self.previous_hash}, allow_nan=False)+'\n')
        self.stream.flush()
        self.sequence += 1

    def close(self):
        self.stream.close()


class Harness:
    """Backend exposes read/apply/hold/step only; it cannot select task actions."""
    def __init__(self, backend, *, limits=None, journal=None, sensors=None):
        self.backend = backend
        self.limits = limits or Limits()
        self.journal = journal
        self.sensors = sensors
        self.initial_step = backend.read().control_step
        self.version = 0
        self.token = None
        self.observed_step = None
        self.terminated = False
        self.failed = False
        self.completed = {}
        self.lock = threading.RLock()

    def emit(self, kind, **fields):
        if self.journal:
            self.journal.write(kind, **fields)

    def observe(self):
        with self.lock:
            state = self.backend.read()
            self.token = uuid.uuid4().hex
            self.observed_step = state.control_step
            result = {'observation_version': self.version, 'observation_token': self.token,
                      'robot': asdict(state), 'contract': public_contract(self.limits),
                      'remaining_steps': max(0, self.limits.max_episode_steps-(state.control_step-self.initial_step)),
                      'remaining_decisions': max(0, self.limits.max_decisions-self.version),
                      'terminated': self.terminated, 'failed': self.failed}
            if self.sensors:
                # The environment supplies camera/tactile data through this explicit port.
                result['sensors'] = self.sensors()
            self.emit('observation', **result)
            return result

    def _guard(self, state, guards):
        for guard in guards:
            signal = guard['signal']
            if signal == 'gripper_width_m':
                value, sampled = state.gripper_width_m, state.time_s
            elif signal in state.signals:
                value, sampled = state.signals[signal]
            else:
                return 'signal_unavailable:'+signal
            age = state.time_s-sampled
            if age < -1e-9 or age > guard['max_age_s']+1e-9:
                return 'signal_stale:'+signal
            if (guard['op'] == 'ge' and value >= guard['threshold']) or (guard['op'] == 'le' and value <= guard['threshold']):
                return 'condition_met:'+signal
        return None

    def execute(self, *, observation_version, observation_token, action_id, actions):
        with self.lock:
            if not isinstance(action_id, str) or not 1 <= len(action_id) <= 128:
                raise ContractError('Invalid action_id')
            signature = hashlib.sha256(json.dumps([observation_version, observation_token, actions], sort_keys=True, allow_nan=False).encode()).hexdigest()
            if action_id in self.completed:
                old_signature, result = self.completed[action_id]
                if old_signature != signature:
                    raise ContractError('Action ID reused with different request')
                return copy.deepcopy(result)
            if self.terminated or self.failed:
                raise ContractError('Episode already ended or backend failed')
            if self.version >= self.limits.max_decisions:
                raise ContractError('Episode decision budget exhausted')
            if not self.token or observation_version != self.version or observation_token != self.token:
                raise ContractError('Stale or missing observation receipt')
            before = self.backend.read()
            if before.control_step != self.observed_step:
                raise ContractError('Environment advanced after observation')
            atoms = validate(actions, self.limits)
            # Check the whole chunk before moving any motors.
            planned = before.tcp_wxyz
            for atom in atoms:
                if atom['action'] == 'MOVE_TCP':
                    planned = increment(planned, atom['delta_position_m'], atom['delta_rotation_rad'], atom['frame'])
                    if any(x < lo-1e-12 or x > hi+1e-12 for x, lo, hi in zip(planned[:3], self.limits.workspace_min_m, self.limits.workspace_max_m)):
                        raise ContractError('TCP endpoint outside workspace')
            needed = sum(a.get('steps', 0) for a in atoms)
            if before.control_step-self.initial_step+needed > self.limits.max_episode_steps:
                raise ContractError('Episode simulation-step budget exceeded')
            self.emit('requested_chunk', action_id=action_id, observation_version=self.version, actions=actions)
            self.token = None
            result = {'accepted': True, 'action_id': action_id, 'actions': [], 'terminated': False,
                      'independent_task_score': None, 'discarded_suffix': 0}
            for index, atom in enumerate(atoms):
                kind = atom['action']
                if kind in {'DONE', 'GIVE_UP'}:
                    try:
                        self.backend.hold()
                    except Exception as error:
                        self.failed = True
                        result['actions'].append({'action': kind, 'steps_executed': 0,
                            'stop_reason': 'backend_error:'+type(error).__name__+':'+str(error)})
                        break
                    self.terminated = True
                    result.update(terminated=True, termination_reason='model_done' if kind == 'DONE' else 'model_give_up')
                    result['actions'].append({'action': kind, 'steps_executed': 0})
                    break
                start = self.backend.read()
                current = start
                end_pose = increment(start.tcp_wxyz, atom['delta_position_m'], atom['delta_rotation_rad'], atom['frame']) if kind == 'MOVE_TCP' else start.tcp_wxyz
                width = start.gripper_width_m
                stop = self._guard(start, atom.get('stop_when', []))
                if kind == 'MOVE_TCP' and any(x < lo-1e-12 or x > hi+1e-12 for x, lo, hi in zip(end_pose[:3], self.limits.workspace_min_m, self.limits.workspace_max_m)):
                    stop = 'endpoint_outside_workspace_after_tracking_error'
                count = 0
                try:
                    if kind == 'HOLD':
                        self.backend.hold()
                    for tick in range(1, atom['steps']+1):
                        if stop:
                            break
                        if kind == 'MOVE_TCP':
                            pose = increment(start.tcp_wxyz, atom['delta_position_m'], atom['delta_rotation_rad'], atom['frame'], tick/atom['steps'])
                            linear = tuple(x/(atom['steps']*self.limits.control_dt_s) for x in atom['delta_position_m'])
                            angular = tuple(x/(atom['steps']*self.limits.control_dt_s) for x in atom['delta_rotation_rad'])
                            if atom['frame'] == 'tool':
                                from .geometry import rotate
                                linear, angular = rotate(start.tcp_wxyz[3:], linear), rotate(start.tcp_wxyz[3:], angular)
                        else:
                            pose, linear, angular = start.tcp_wxyz, (0.,)*3, (0.,)*3
                        if 'gripper_width_m' in atom:
                            distance = atom['gripper_width_m']-width
                            maximum = atom['gripper_speed_m_s']*self.limits.control_dt_s
                            width += max(-maximum, min(maximum, distance))
                        if kind != 'HOLD':
                            self.backend.apply(pose, width if 'gripper_width_m' in atom else None, linear, angular)
                        previous = self.backend.read()
                        self.backend.step()
                        current = self.backend.read()
                        if current.control_step != previous.control_step+1 or abs(current.time_s-previous.time_s-self.limits.control_dt_s) > 1e-8:
                            raise RuntimeError('Backend did not advance exactly one declared control tick')
                        count += 1
                        self.emit('executed_tick', action_id=action_id, action_index=index,
                                  requested_tcp_wxyz=pose, requested_gripper_width_m=width if 'gripper_width_m' in atom else None,
                                  measured=asdict(current))
                        stop = self._guard(current, atom.get('stop_when', []))
                    self.backend.hold()
                except Exception as error:
                    self.failed = True
                    stop = 'backend_error:'+type(error).__name__+':'+str(error)
                    self.emit('backend_failure', action_id=action_id, action_index=index,
                              last_known_state=asdict(current), error=stop)
                    # Stop remaining commands. A failed driver is not asked to recover.
                position_error, rotation_error = pose_error(current.tcp_wxyz, end_pose)
                width_error = abs(current.gripper_width_m-atom['gripper_width_m']) if 'gripper_width_m' in atom else None
                outcome = {'action': kind, 'steps_executed': count, 'duration_executed_s': count*self.limits.control_dt_s,
                           'stop_reason': stop or 'duration_complete', 'actual': asdict(current),
                           'position_error_m': position_error, 'rotation_error_rad': rotation_error,
                           'gripper_error_m': width_error,
                           'target_reached': position_error <= self.limits.position_tolerance_m and rotation_error <= self.limits.rotation_tolerance_rad and (width_error is None or width_error <= self.limits.gripper_tolerance_m)}
                result['actions'].append(outcome)
                self.emit('atom_result', action_id=action_id, action_index=index, **outcome)
                if stop or not outcome['target_reached']:
                    result['discarded_suffix'] = len(atoms)-index-1
                    break
            self.version += 1
            result.update(observation_version=self.version, failed=self.failed)
            self.completed[action_id] = (signature, copy.deepcopy(result))
            self.emit('chunk_result', **result)
            return result
