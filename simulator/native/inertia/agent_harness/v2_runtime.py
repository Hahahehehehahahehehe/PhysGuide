"""Version2 execution through exactly the same public API as the Agent."""
import copy
from dataclasses import asdict
import hashlib
import json
import math
import time

from .contract import ContractError
from .geometry import pose_error
from .runtime import Harness
from .v2_contract import MotionLimits, public_contract, validate_intents
from .v2_planner import plan_chunk


class IntentHarness(Harness):
    """No public reference-stream, joint command, profile setter or task macro."""
    def __init__(self, backend, *, limits=None, journal=None, sensors=None):
        super().__init__(backend, limits=limits or MotionLimits(), journal=journal, sensors=sensors)
        if self.limits.native_reference_dt_s and abs(getattr(backend,'native_reference_dt_s',0.)-self.limits.native_reference_dt_s)>1e-12:
            raise ContractError('Registered unsplit native reference-clock capability unavailable')
        self.motion_twist=((0.,0.,0.),(0.,0.,0.))
        self.reference_tcp=None;self.reference_width=None
        self.environment_success_check=None
        self.environment_success=None
        self.environment_failure=None
        self.environment_score_timing=dict(calls=0,wall_s=0.,nested_in_atom_execution=True)
        self.yield_unreached_targets=False
        from .tcp_velocity_readback import TCPVelocityReadback
        self.tcp_velocity_readback=TCPVelocityReadback(self.limits.control_dt_s)

    def _poll_environment_success(self):
        """Evaluator owns task termination, distinct from execution failure."""
        if self.environment_success is not None or self.environment_failure is not None:return True
        if self.environment_success_check is None:return False
        started=time.perf_counter()
        try:receipt=self.environment_success_check()
        finally:
            self.environment_score_timing['calls']+=1
            self.environment_score_timing['wall_s']+=time.perf_counter()-started
        if receipt is None:return False
        if not isinstance(receipt,dict):
            raise RuntimeError('Invalid environment success receipt')
        is_failure=receipt.get('success') is False and receipt.get('terminated') is True
        if receipt.get('success') is not True and not is_failure:
            raise RuntimeError('Invalid environment success receipt')
        if is_failure and (not isinstance(receipt.get('termination_reason'),str) or not receipt['termination_reason'] or len(receipt['termination_reason'])>128):
            raise RuntimeError('Invalid environment task-failure reason')
        state=self.backend.read()
        if is_failure:
            self.environment_failure=dict(receipt,control_step=state.control_step,time_s=state.time_s)
            self.terminated=True;self.abort_reason=receipt['termination_reason']
            self.emit('environment_task_failure',receipt=self.environment_failure,authority='original physical evaluator')
            return True
        self.environment_success=dict(receipt,control_step=state.control_step,time_s=state.time_s)
        self.terminated=True
        self.emit('environment_success',receipt=self.environment_success,
                  authority='original physical evaluator; no Agent completion required')
        return True

    def observe(self):
        # Parent observation receipt/idempotency and sensor port are retained.
        # Override the contract before publication; no v1 MOVE_TCP is exposed.
        with self.lock:
            import uuid
            state = self.backend.read()
            self.tcp_velocity_readback.observe(state)
            self.token = uuid.uuid4().hex
            self.observed_step = state.control_step
            result = {'observation_version': self.version, 'observation_token': self.token,
                      'robot': asdict(state), 'contract': public_contract(self.limits),
                      'remaining_steps': max(0, self.limits.max_episode_steps-(state.control_step-self.initial_step)),
                      'remaining_decisions': None,
                      'terminated': self.terminated, 'failed': self.failed}
            result['capabilities']={'bilateral_tactile_force_control':getattr(self.backend,'supports_force_intent',lambda:False)(),
                                    'linear_physical_force_ramp':getattr(self.backend,'supports_force_ramp',lambda:False)(),
                                    'moving_TCP_reference':True,
                                    'physical_devices':getattr(self.backend,'actuator_catalog',lambda:[])()}
            result['robot']['tcp_motion_readback']=self.tcp_velocity_readback.read(state)
            if self.sensors:
                result['sensors'] = self.sensors()
            geometry=getattr(self.backend,'gripper_geometry_status',None)
            if callable(geometry):
                result['gripper_geometry_readback']=geometry()
            # Capturing pixels must never advance the robot clock.
            if self.backend.read().control_step != state.control_step:
                self.failed = True
                raise RuntimeError('Sensor observation advanced physics')
            self.emit('observation', **result)
            return result

    def _step(self, action_id, index, pose, width, linear, angular, *, braking=False, kind='TRACK_TCP'):
        previous = self.backend.read()
        self.tcp_velocity_readback.observe(previous)
        if kind=='SET_ACTUATOR':pass
        elif kind in {'HOLD','SET_GRIPPER'} and hasattr(self.backend,'apply_gripper'):
            if kind=='SET_GRIPPER':self.backend.apply_gripper(width)
        else:self.backend.apply(pose, width, linear, angular)
        self.backend.step()
        for event in getattr(self.backend,'drain_capability_events',lambda:[])():
            self.emit('robot_capability_event',action_id=action_id,action_index=index,**event)
        current = self.backend.read()
        if current.control_step != previous.control_step+1 or abs(current.time_s-previous.time_s-self.limits.control_dt_s) > 1e-8:
            raise RuntimeError('Backend did not advance one declared control tick')
        self.tcp_velocity_readback.observe(current)
        status=getattr(self.backend,'gripper_force_status',None)
        force_readback=status() if callable(status) and getattr(self.backend,'supports_force_intent',lambda:False)() else None
        window=getattr(self,'contact_window',None)
        if window is not None:window.add(force_readback,current.control_step,current.time_s)
        self.emit('executed_tick', schema_version=2, action_id=action_id, action_index=index,
                  requested_tcp_wxyz=pose, requested_gripper_width_m=width,
                  requested_linear_velocity_m_s=linear, requested_angular_velocity_rad_s=angular,
                  force_readback=force_readback,
                  braking=braking, measured=asdict(current))
        self._poll_environment_success()
        return current

    def _brake(self, action_id, index):
        required = getattr(self.backend, 'braking_required', lambda: False)
        count = 0
        while required():
            if self._poll_environment_success():break
            previous = self.backend.read()
            if previous.control_step-self.initial_step >= self.limits.max_episode_steps:
                break
            if count >= math.ceil(self.limits.max_atom_s/self.limits.control_dt_s):
                raise RuntimeError('Bounded braking exceeded declared time capability')
            self.backend.brake_tick()
            current = self.backend.read()
            if current.control_step != previous.control_step+1 or abs(current.time_s-previous.time_s-self.limits.control_dt_s) > 1e-8:
                raise RuntimeError('Braking clock mismatch')
            self.emit('braking_tick', schema_version=2, action_id=action_id, action_index=index, measured=asdict(current))
            count += 1
            if self._poll_environment_success():break
        if not self.terminated:self.backend.hold()
        return count

    def _verify_stop(self, action_id, index):
        sample=getattr(self.backend,'physical_stop_status',None)
        if self._poll_environment_success():return 0,dict(verified=False,reason='Environment completed; physics closed without extra stopping intervals')
        if sample is None:return 0,dict(verified=False,reason='Measured stop capability unavailable')
        count=0;stable=0;status=sample()
        for _ in range(math.ceil(self.limits.max_atom_s/self.limits.control_dt_s)):
            if status['verified']:
                stable+=1
                if stable>=3:break
            else:stable=0
            previous=self.backend.read()
            if previous.control_step-self.initial_step>=self.limits.max_episode_steps:break
            # A stationary finite-drive reference supplies braking; no velocity
            # state is overwritten. Grip/force intent remains under its servo.
            self.backend.hold();self.backend.step();current=self.backend.read()
            if current.control_step!=previous.control_step+1 or abs(current.time_s-previous.time_s-self.limits.control_dt_s)>1e-8:
                raise RuntimeError('Physical stopping clock mismatch')
            count+=1
            self.emit('braking_tick',schema_version=2,action_id=action_id,action_index=index,measured=asdict(current))
            status=sample()
            if self._poll_environment_success():break
        return count,dict(status,verified=bool(status['verified'] and stable>=3),stable_samples=stable)

    def abort(self,reason):
        """Internal supervisor lifecycle; deliberately absent from Agent atoms."""
        with self.lock:
            if self._poll_environment_success():
                return dict(terminated=True,termination_reason='environment_success' if self.environment_success else self.environment_failure['termination_reason'],
                    physical_goal_success=self.environment_success is not None,termination_authority='environment')
            if self.terminated:return dict(terminated=True,termination_reason=getattr(self,'abort_reason','harness_terminated'))
            if not isinstance(reason,str) or not reason or len(reason)>128:raise ValueError('Invalid harness abort reason')
            ticks=self._brake('harness-abort',0)
            more,status=self._verify_stop('harness-abort',0)
            self.terminated=True;self.token=None;self.abort_reason='harness_'+reason
            receipt=dict(terminated=True,termination_reason=self.abort_reason,physical_goal_success=False,
                stopping_ticks=ticks+more,physical_stop=status,termination_authority='internal supervisor')
            self.emit('harness_abort',**receipt);return receipt

    def execute(self, *, observation_version, observation_token, action_id, actions):
        with self.lock:
            if not isinstance(action_id, str) or not 1 <= len(action_id) <= 128:
                raise ContractError('Invalid action_id')
            try:
                signature = hashlib.sha256(json.dumps([observation_version, observation_token, actions], sort_keys=True, allow_nan=False).encode()).hexdigest()
            except (ValueError, TypeError) as error:
                raise ContractError('Request is not finite JSON') from error
            if action_id in self.completed:
                old_signature, result = self.completed[action_id]
                if signature != old_signature:
                    raise ContractError('Action ID reused for another request')
                return copy.deepcopy(result)
            if self.terminated or self.failed:
                raise ContractError('Episode ended or driver failed')
            if not self.token or observation_version != self.version or observation_token != self.token:
                raise ContractError('Stale or missing observation receipt')
            before = self.backend.read()
            if before.control_step != self.observed_step:
                raise ContractError('Physics advanced after observation')
            atoms = validate_intents(actions, self.limits)
            if any('gripper_force_per_jaw_n' in a for a in atoms) and not getattr(self.backend,'supports_force_intent',lambda:False)():
                raise ContractError('Calibrated bilateral tactile force capability unavailable')
            force_established=getattr(self.backend,'force_target',None) is not None
            for atom in atoms:
                if 'gripper_force_ramp_s' in atom and (not force_established or not getattr(self.backend,'supports_force_ramp',lambda:False)()):
                    raise ContractError('Force ramp needs an established force reference and declared ramp capability')
                if 'gripper_force_per_jaw_n' in atom:force_established=True
                elif 'gripper_width_m' in atom:force_established=False
            devices={d['device_id'] for d in getattr(self.backend,'actuator_catalog',lambda:[])()}
            if any(a['action']=='SET_ACTUATOR' and a['device_id'] not in devices for a in atoms):
                raise ContractError('Unregistered physical device')
            planning_state=before
            continuous_pivot=(atoms[0]['action']=='TRACK_TCP' and 'end_angular_velocity_rad_s' in atoms[0]
                and 'pivot_m' in atoms[0] and tuple(atoms[0]['pivot_m'])==getattr(self,'reference_pivot',None))
            common_handoff = getattr(self.backend, 'reference_handoff', False)
            retained_motion = common_handoff and any(abs(x)>1e-10 for channel in self.motion_twist for x in channel)
            if self.reference_tcp is not None and (retained_motion or (not common_handoff and atoms[0]['action']=='TRACK_TCP' and ('target_tcp_wxyz' in atoms[0] or continuous_pivot))):
                from dataclasses import replace
                planning_state=replace(before,tcp_wxyz=self.reference_tcp,
                    gripper_width_m=self.reference_width if self.reference_width is not None and 'gripper_width_m' in atoms[0] else before.gripper_width_m)
            planner = getattr(self.backend, 'plan_intents', plan_chunk)
            # A deterministic, whole-chunk planning rejection occurs before
            # sensor tokens, targets, motors or physical time are changed.
            # Preserve the incoming reference; never "repair" it by zeroing it.
            try:
                segments = list(planner(atoms, planning_state, self.limits,initial_twist=self.motion_twist))
            except ContractError as error:
                if str(error) != 'Planner generated a non-monotone path':
                    raise
                rejection = dict(code='motion_path_not_monotone', action_index=0,
                    execution_status='not_started', motor_commands_submitted=False,
                    scope='whole_chunk_preflight', physics_steps_added=0,
                    incoming_linear_velocity_m_s=list(self.motion_twist[0]),
                    incoming_angular_velocity_rad_s=list(self.motion_twist[1]))
                result = dict(accepted=False, schema_version=2, action_id=action_id,
                    actions=[], terminated=False, failed=False,
                    discarded_suffix=len(atoms), parameter_rejection=rejection,
                    braking_steps=0, braking_duration_s=0.,
                    moving_endpoint_authorized=retained_motion,
                    reference_window_endpoint_preserved=retained_motion)
                self.version += 1
                result['observation_version'] = self.version
                result['next_observation'] = self.observe()
                self.emit('chunk_planning_rejected_before_execution',
                    action_id=action_id, **rejection)
                self.completed[action_id] = (signature, copy.deepcopy(result))
                return result
            planned_steps = sum(s.steps for s in segments)
            remaining_steps = self.limits.max_episode_steps-(before.control_step-self.initial_step)
            if planned_steps > remaining_steps:
                raise ContractError('Episode physics budget exhausted')
            dt = self.limits.control_dt_s
            settle_budget_steps = min(remaining_steps, math.floor((self.limits.max_chunk_s+1e-10)/dt))-planned_steps
            # Registered fixed scene geometry is checked before any numerical
            # context, gripper target, motor command or observation receipt changes.
            collision_preflight=getattr(self.backend,'collision_preflight',None)
            if collision_preflight is not None:collision_preflight.validate(segments)
            prepare_numerics=getattr(self.backend,'prepare_authorized_segments',None)
            if prepare_numerics is not None:prepare_numerics(segments)
            self.emit('requested_chunk', schema_version=2, action_id=action_id,
                      observation_version=self.version, actions=actions)
            self.token = None
            result = {'accepted': True, 'schema_version': 2, 'action_id': action_id, 'actions': [],
                      'terminated': False, 'independent_task_score': None, 'discarded_suffix': 0}
            segment_index = 0
            current = before
            try:
                for index, atom in enumerate(atoms):
                    if self._poll_environment_success():
                        result['discarded_suffix']=len(atoms)-index;break
                    validator=getattr(self.backend,'validate_action_parameters',None)
                    rejection=validator(atom) if validator is not None else None
                    if rejection is not None:
                        result['parameter_rejection']=dict(rejection,action_index=index)
                        result['discarded_suffix']=len(atoms)-index
                        self.emit('atom_parameter_rejected',action_id=action_id,**result['parameter_rejection'])
                        break
                    kind = atom['action']
                    self.active_intent=dict(action_id=action_id,action_index=index,atom=copy.deepcopy(atom),start_state=current)
                    if kind == 'STOP':
                        braking_ticks = self._brake(action_id, index)
                        stopping_ticks,stop_status=self._verify_stop(action_id,index)
                        item = {'action': kind, 'steps_executed': braking_ticks, 'stop_reason': 'reference_stopped',
                                'target_reached': stop_status['verified'],'physical_stop':stop_status}
                        item['steps_executed']+=stopping_ticks
                        item['duration_executed_s']=item['steps_executed']*self.limits.control_dt_s
                        item['stop_reason']='physically_stopped' if stop_status['verified'] else 'physical_stop_unverified'
                        current=self.backend.read()
                        result['actions'].append(item)
                        result['discarded_suffix']=len(atoms)-index-1
                        self.motion_twist=((0.,0.,0.),(0.,0.,0.))
                        break
                    if common_handoff and index and kind=='TRACK_TCP' and atoms[index-1]['action'] in {'HOLD','SET_GRIPPER','SET_ACTUATOR'}:
                        # Passive contact can move the actual arm. Revalidate the
                        # unexecuted suffix from fresh robot proprioception, or
                        # yield without submitting its first motor command.
                        from .v3_runtime import moving
                        if not moving(self.motion_twist):
                            try:
                                suffix=planner(atoms[index:],current,self.limits,initial_twist=self.motion_twist)
                                available=min(self.limits.max_episode_steps-(current.control_step-self.initial_step),
                                    math.floor((self.limits.max_chunk_s+1e-10)/dt)-(current.control_step-before.control_step))
                                if sum(s.steps for s in suffix)>available:
                                    raise ContractError('Rebased suffix exceeds remaining physical time')
                                if collision_preflight is not None:collision_preflight.validate(suffix)
                                if prepare_numerics is not None:prepare_numerics(suffix)
                            except ContractError as error:
                                result.update(discarded_suffix=len(atoms)-index,yielded_for_feedback=True,
                                              suffix_rejection=str(error))
                                self.emit('suffix_rejected_before_execution',action_id=action_id,
                                          action_index=index,reason=str(error),physical_steps_added=0)
                                break
                            segments[segment_index:]=suffix
                            settle_budget_steps=available-sum(s.steps for s in suffix)
                    segment = segments[segment_index]
                    segment_index += 1
                    if common_handoff and kind in {'HOLD','SET_GRIPPER','SET_ACTUATOR'} and not getattr(segment,'retained_motion',False):
                        self.backend.hold_arm_reference()
                    if hasattr(self.backend,'set_tcp_velocity_goal'):
                        self.backend.set_tcp_velocity_goal(segment.velocity_goal)
                    if 'gripper_force_per_jaw_n' in atom:
                        if 'gripper_force_ramp_s' in atom:
                            self.backend.set_gripper_force_target(atom['gripper_force_per_jaw_n'],ramp_s=atom['gripper_force_ramp_s'])
                        else:self.backend.set_gripper_force_target(atom['gripper_force_per_jaw_n'])
                    if kind=='SET_ACTUATOR':self.backend.set_actuator(atom['device_id'],atom['enabled'])
                    delayed_aperture_pending = atom.get('gripper_at_fraction', 0.) > 0.
                    if 'gripper_width_m' in atom and not delayed_aperture_pending and getattr(self.backend,'force_target',None) is not None:
                        segment.start_width=current.gripper_width_m
                        if segment.moving_reference and segment_index<len(segments):
                            following=segments[segment_index]
                            if 'gripper_width_m' in following.atom:
                                # Infer the commanded opening rate from the
                                # next public aperture goal. Contact may have
                                # moved the actual gap away from its old value;
                                # that offset is not the intended opening speed.
                                segment.gripper_velocity_override=(following.end_width-segment.end_width)/following.duration
                    count = 0
                    from .contact_window import ContactWindow
                    self.contact_window=ContactWindow(self.limits.control_dt_s)
                    final_pose, _, _, _ = segment.sample(segment.steps)
                    maximum_position_error = maximum_rotation_error = 0.
                    maximum_gripper_error = 0.
                    tracking_guard=None
                    tracking_warning_count=0
                    settle_limit = 0
                    if kind=='SET_GRIPPER' and not getattr(segment,'retained_motion',False) and 'gripper_width_m' in atom and segment.end_width<current.gripper_width_m:
                        settle_limit = min(settle_budget_steps, math.floor((.15+1e-10)/dt),
                                           math.floor((self.limits.max_atom_s+1e-10)/dt)-segment.steps)
                    for tick in range(1, segment.steps+settle_limit+1):
                        settling = tick>segment.steps
                        if settling:
                            if abs(current.gripper_width_m-segment.end_width)<=self.limits.gripper_tolerance_m:
                                break
                            pose, width, linear, angular = final_pose, segment.end_width, (0.,0.,0.), (0.,0.,0.)
                        else:
                            pose, width, linear, angular = segment.sample(tick)
                        if delayed_aperture_pending and width is not None:
                            # The retained grip can change the measured gap during the wait.
                            # Check the rebased trajectory before issuing its first aperture target.
                            segment.start_width = current.gripper_width_m
                            segment.check(self.limits)
                            _, width, _, _ = segment.sample(tick)
                            delayed_aperture_pending = False
                        if not delayed_aperture_pending and hasattr(self.backend,'set_gripper_velocity_reference'):
                            rate=0.
                            if not settling:
                                rate=segment.gripper_velocity(tick) if (segment.velocity_goal or not segment.moving_reference) else 0.
                            if tick==segment.steps and width is not None:
                                following=segments[segment_index] if segment_index<len(segments) else None
                                if following is None or ('gripper_width_m' in following.atom and abs(following.end_width-segment.end_width)<1e-10):rate=0.
                            self.backend.set_gripper_velocity_reference(rate)
                        execution_kind = 'TRACK_TCP' if getattr(segment,'retained_motion',False) else kind
                        current = self._step(action_id, index, pose, width, linear, angular,kind=execution_kind)
                        count += 1
                        p_error, r_error = pose_error(current.tcp_wxyz, pose)
                        maximum_position_error = max(maximum_position_error, p_error)
                        maximum_rotation_error = max(maximum_rotation_error, r_error)
                        if width is not None:
                            maximum_gripper_error = max(maximum_gripper_error, abs(current.gripper_width_m-width))
                        if self.environment_success or self.environment_failure:break
                        if (kind=='TRACK_TCP' or getattr(segment,'retained_motion',False)) and segment.moving_reference and (p_error>self.limits.max_tracking_position_error_m or r_error>self.limits.max_tracking_rotation_error_rad):
                            if r_error>self.limits.max_tracking_rotation_error_rad or self.limits.tracking_error_policy=='abort':
                                tracking_guard='measured_tracking_guard';break
                            tracking_warning_count+=1
                            self.emit('tracking_reference_warning',action_id=action_id,action_index=index,
                                control_step=current.control_step,position_error_m=p_error,rotation_error_rad=r_error,
                                registered_policy='report',native_drive_limits_unchanged=True)
                    gripper_settle_steps = max(0, count-segment.steps)
                    settle_budget_steps -= gripper_settle_steps
                    p_error, r_error = pose_error(current.tcp_wxyz, final_pose)
                    w_error = abs(current.gripper_width_m-segment.end_width) if 'gripper_width_m' in atom else None
                    force_status=None;force_error=None
                    if 'gripper_force_per_jaw_n' in atom:
                        force_status=self.backend.gripper_force_status()
                        force_error=max(abs(x-atom['gripper_force_per_jaw_n']) for x in force_status['per_jaw_n'])
                    force_tolerance=max(self.limits.gripper_force_tolerance_n,
                        atom.get('gripper_force_per_jaw_n',0.)*self.limits.gripper_force_relative_tolerance)
                    actuator_status=None;actuator_reached=True
                    if kind=='SET_ACTUATOR':
                        actuator_status=self.backend.actuator_status(atom['device_id']);effective=actuator_status.get('effective')
                        actuator_reached=bool(effective and effective['enabled']==atom['enabled'] and effective['effective_control_step']==current.control_step)
                    from .tcp_velocity_readback import explicit_velocity_status
                    velocity_status=explicit_velocity_status(atom,self.tcp_velocity_readback.read(current),self.limits)
                    if segment.smooth_pivot:
                        from .pivot_feedback import pivot_velocity_status
                        velocity_status=pivot_velocity_status(segment,current,self.tcp_velocity_readback.read(current),self.limits)
                    reached = ((kind in {'HOLD','SET_GRIPPER','SET_ACTUATOR'} or (p_error <= self.limits.position_tolerance_m and r_error <= self.limits.rotation_tolerance_rad))
                               and (w_error is None or w_error <= self.limits.gripper_tolerance_m)
                               and (force_error is None or force_error<=force_tolerance) and actuator_reached
                               and (velocity_status is None or velocity_status['target_reached']))
                    item = {'action': kind, 'steps_executed': count, 'duration_executed_s': count*self.limits.control_dt_s,
                            'duration_selected_by_planner': 'duration_s' not in atom,
                            'position_error_m': p_error, 'rotation_error_rad': r_error, 'gripper_error_m': w_error,
                            'maximum_position_error_m': maximum_position_error, 'maximum_rotation_error_rad': maximum_rotation_error,
                            'maximum_gripper_error_m': maximum_gripper_error if w_error is not None else None,
                            'tracking_warning_intervals':tracking_warning_count,
                            'force_error_per_jaw_n':force_error,'force_status':force_status,
                            'force_target_reached':None if force_error is None else force_error<=force_tolerance,
                            'actuator_status':actuator_status,
                            'velocity_status':velocity_status,
                            'tcp_motion_readback':self.tcp_velocity_readback.read(current),
                            'contact_window':self.contact_window.result(),
                            'moving_reference':segment.moving_reference,
                            'motion_window_completed':segment.moving_reference and count>=segment.steps and tracking_guard is None,
                            'target_reached': reached, 'stop_reason': 'environment_success' if self.environment_success else tracking_guard or ('reference_window_complete' if segment.moving_reference else ('duration_complete' if reached else 'tracking_error')),
                            'actual': asdict(current)}
                    if gripper_settle_steps:
                        item['gripper_settle_steps'] = gripper_settle_steps
                        if not self.environment_success and not self.environment_failure:
                            item['stop_reason'] = 'aperture_settled' if reached else 'aperture_settle_timeout'
                    if common_handoff:
                        from .v3_runtime import finish_motion_atom
                        following_kind = atoms[index+1]['action'] if index+1<len(atoms) else None
                        if tracking_guard or (self.yield_unreached_targets and not reached):following_kind=None
                        finish_motion_atom(self,segment,item,following_kind=following_kind)
                    result['actions'].append(item)
                    self.emit('atom_result', action_id=action_id, action_index=index, **item)
                    if self.environment_success or self.environment_failure:
                        item['stop_reason']='environment_success' if self.environment_success else self.environment_failure['termination_reason']
                        result['discarded_suffix']=len(atoms)-index-1;break
                    if self.yield_unreached_targets and not reached:
                        result['discarded_suffix']=len(atoms)-index-1
                        result['yielded_for_feedback']=True
                        break
                    if tracking_guard or (not reached and not item['motion_window_completed']):
                        result['discarded_suffix'] = len(atoms)-index-1
                        break
                    if kind=='TRACK_TCP' and index+1<len(atoms) and atoms[index+1]['action'] in {'SET_GRIPPER','HOLD'}:
                        terminal_moving=any(abs(x)>1e-10 for x in [*atom.get('end_linear_velocity_m_s',()),*atom.get('end_angular_velocity_rad_s',()),*atom.get('target_linear_velocity_m_s',()),*atom.get('target_angular_velocity_rad_s',())])
                        if not common_handoff and not terminal_moving and not segment.moving_reference:
                            transition_braking=self._brake(action_id,index)
                            result.setdefault('transition_braking_steps',[]).append(dict(after_action_index=index,steps=transition_braking))
                if common_handoff:
                    from .v3_runtime import finish_motion_chunk
                    if result.get('parameter_rejection'):
                        from .v3_runtime import moving
                        result.update(braking_steps=0,braking_duration_s=0.,moving_endpoint_authorized=moving(self.motion_twist),reference_window_endpoint_preserved=moving(self.motion_twist))
                    else:
                        result.update(finish_motion_chunk(self))
                elif result['actions'] or not result.get('parameter_rejection'):
                    # Keep the last position/width references while inference waits.
                    # There is deliberately no hold/reset between compatible segments.
                    effective_atoms=atoms[:len(result['actions'])]
                    last_atom=effective_atoms[-1] if effective_atoms else {}
                    last_segment=segments[segment_index-1] if segment_index else None
                    moving_end=(bool(last_segment) and last_atom.get('action')=='TRACK_TCP'
                        and any(abs(x)>1e-10 for x in [*last_atom.get('end_linear_velocity_m_s',()),*last_atom.get('end_angular_velocity_rad_s',()),*last_atom.get('target_linear_velocity_m_s',()),*last_atom.get('target_angular_velocity_rad_s',())])
                        and all(a.get('target_reached',False) or a.get('motion_window_completed',False) for a in result['actions']) and not self.terminated)
                    reference_window_end=bool(last_segment and result['actions'] and last_atom.get('action')=='TRACK_TCP'
                        and last_segment.moving_reference and result['actions'][-1].get('motion_window_completed') and not self.terminated)
                    self.motion_twist=last_segment.sample(last_segment.steps)[2:] if moving_end else ((0.,0.,0.),(0.,0.,0.))
                    self.reference_tcp=None;self.reference_width=None;self.reference_pivot=None
                    if (result['actions'] and result['actions'][-1]['action']=='TRACK_TCP' and
                        (result['actions'][-1].get('target_reached') or result['actions'][-1].get('motion_window_completed'))):
                        self.reference_tcp=segments[segment_index-1].sample(segments[segment_index-1].steps)[0]
                        if segments[segment_index-1].smooth_pivot:self.reference_pivot=tuple(segments[segment_index-1].pivot)
                        if 'gripper_width_m' in atoms[len(result['actions'])-1]:
                            self.reference_width=segments[segment_index-1].end_width
                    passive_end=bool(result['actions'] and result['actions'][-1]['action'] in {'HOLD','SET_GRIPPER','SET_ACTUATOR'})
                    # Passive actions preserve the existing native arm targets.
                    # They must not become an implicit STOP at a chunk boundary.
                    result['braking_steps'] = 0 if self.terminated or moving_end or reference_window_end or passive_end else self._brake(action_id, len(result['actions']))
                    result['braking_duration_s'] = result['braking_steps']*self.limits.control_dt_s
                    result['moving_endpoint_authorized']=moving_end
                    result['reference_window_endpoint_preserved']=reference_window_end
            except Exception as error:
                self.reference_tcp=None;self.reference_width=None
                self.failed = True
                result['discarded_suffix'] = len(atoms)-len(result['actions'])
                result['backend_error'] = type(error).__name__+':'+str(error)
                result['last_known_state'] = asdict(current)
                self.emit('backend_failure', action_id=action_id, last_known_state=asdict(current), error=result['backend_error'])
            self.version += 1
            if self.environment_success:
                result.update(terminated=True,termination_reason='environment_success',physical_goal_success=True,
                    environment_success_control_step=self.environment_success['control_step'])
            elif self.environment_failure:
                result.update(terminated=True,termination_reason=self.environment_failure['termination_reason'],physical_goal_success=False,
                    environment_failure_control_step=self.environment_failure['control_step'],termination_authority='environment')
            result.update(observation_version=self.version, failed=self.failed)
            self.completed[action_id] = (signature, copy.deepcopy(result))
            self.emit('chunk_result', **result)
            return result
