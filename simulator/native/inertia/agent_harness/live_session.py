"""One live policy session across sensor probes, prediction and main execution.

Lifecycle operations only seal observations or set evaluation windows. They
never move the robot, select a controller, reset a scene or rewrite an object.
The environment supplies a recorder and a frozen, sensor-only predictor port.
"""
from dataclasses import replace
import copy
import json
from pathlib import Path
import time

from .evaluation import CHECKPOINT_SHA, TimingLedger
from .v2_quarantine import public_execution_only


class LiveSession:
    def __init__(self,harness,scene,*,task_name,public_goal,recorder,predictor,
                 read_only_callbacks=(),read_only_code_objects=(),main_force_limit_n=None,policy_kind='live_agent',
                 fixed_probe_pool=None,require_fixed_probe=False,main_force_choices_n=None,success_monitor=None,auto_observe=False,
                 automatic_main=False,geometry_assistance=None):
        self.harness=harness;self.scene=scene;self.task_name=task_name
        self.public_goal=copy.deepcopy(public_goal);self.recorder=recorder;self.predictor=predictor
        self.main_force_limit_n=main_force_limit_n
        self.main_force_choices_n=tuple(main_force_choices_n or ());self.main_force_choice_n=None
        if automatic_main and (main_force_limit_n is not None or self.main_force_choices_n):
            raise ValueError('Automatic main entry cannot bypass a registered physical force handoff')
        self.automatic_main=bool(automatic_main)
        self.fixed_probe_pool=fixed_probe_pool;self.require_fixed_probe=require_fixed_probe
        if require_fixed_probe and fixed_probe_pool is None:
            raise ValueError('Live evaluation requires a registered complete fixed probe executor')
        if policy_kind not in {'live_agent','scripted_qualification'}:raise ValueError('Unregistered policy origin')
        self.policy_kind=policy_kind
        self.callbacks=read_only_callbacks;self.codes=read_only_code_objects
        self.ledger=TimingLedger();self.prediction=None;self.main_start=None
        self.requests=[];self.actions=[];self.executions=[]
        self.active_probe=None;self.windows={}
        self.termination_reason=None
        self.success_monitor=success_monitor
        self.auto_observe=auto_observe;self.responses={}
        self.completed_trial_receipts={}
        if geometry_assistance is not None and task_name!='youngs':
            raise ValueError('Selected-hole geometry assistance is registered only for Youngs')
        self.geometry_assistance=geometry_assistance;self.geometry_requests={};self.selected_hole=None
        self.geometry_distance_samples=[]
        self.harness.yield_unreached_targets=auto_observe
        if success_monitor is not None:
            self.harness.environment_success_check=lambda:success_monitor(self) if self.scene.stage=='main' else None

    def _quarantine(self):
        return public_execution_only(read_only_callbacks=self.callbacks,read_only_code_objects=self.codes)

    def _with_current_observation(self,result):
        result=copy.deepcopy(result)
        if self.auto_observe and not self.harness.terminated and not self.harness.failed:
            result['next_observation']=self.observe()
        return result

    def observe(self):
        self.scene.assert_identity()
        with self.ledger.measure('sensor_observation'):
            with self._quarantine():
                observation=self.harness.observe()
                # A completed probe can leave real contact without a public
                # force goal on the newly bound backend. Publish that current
                # tactile measurement too; target=None truthfully means no
                # public command has yet been established, not zero contact.
                if (callable(getattr(self.harness.backend,'gripper_force_status',None)) and
                        getattr(self.harness.backend,'supports_force_intent',lambda:False)()):
                    observation['gripper_force_readback']=self.harness.backend.gripper_force_status()
        observation['episode']=dict(task=self.task_name,stage=self.scene.stage,
            active_probe=self.active_probe,completed_probes=sorted(self.windows),
            goal=self.public_goal,property_evidence=self.prediction)
        observation['episode']['main_elapsed_s']=(observation['robot']['time_s']-self.main_start.time_s if self.main_start else None)
        recent=[]
        for execution in self.executions[-4:]:
            outcomes=[]
            for item in execution.get('atom_outcomes',[]):
                outcomes.append({k:item.get(k) for k in ['action','duration_executed_s','target_reached',
                    'force_target_reached','position_error_m','rotation_error_rad','gripper_error_m',
                    'force_error_per_jaw_n','stop_reason','contact_window','velocity_status']})
            recent.append(dict(action_id=execution['action_id'],stage=execution['stage'],simulated_s=execution['simulated_s'],outcomes=outcomes))
        observation['episode']['recent_action_feedback']=recent
        if self.geometry_assistance is not None:
            observation['episode']['geometry_assistance']=dict(self.geometry_assistance.catalog(),selected_hole=self.selected_hole)
            distance=getattr(self.geometry_assistance,'distance',None)
            if callable(distance) and self.selected_hole is not None and self.scene.stage=='main':
                with self.ledger.measure('geometry_assistance'):
                    with self._quarantine():sample=distance(hole_id=self.selected_hole,read=self.harness.backend.read)
                if sample['control_step']!=observation['robot']['control_step']:
                    raise RuntimeError('Distance feedback does not match the published observation clock')
                observation['episode']['selected_hole_distance']=sample
                self.geometry_distance_samples.append(dict(observation_version=observation['observation_version'],**sample))
                self.harness.emit('privileged_vertical_distance_observation',observation_version=observation['observation_version'],measurement=sample)
        if self.fixed_probe_pool is not None:observation['episode']['probe_pool']=self.fixed_probe_pool.catalog()
        return observation

    def execute(self,request):
        self.scene.assert_identity()
        if request['action_id'] in self.geometry_requests:raise ValueError('Action ID reused across physical and geometry operations')
        if request['action_id'] in self.requests:
            with self._quarantine():self.harness.execute(**request)
            return copy.deepcopy(self.responses[request['action_id']])
        if self.scene.stage not in {'probe','handoff','main'}:
            raise ValueError('Robot execution is unavailable during paused prediction or completion')
        if self.require_fixed_probe and self.scene.stage=='probe' and any(a.get('action') not in {'HOLD','STOP'} for a in request['actions']):
            raise ValueError('Use execute_probe(atom) for the complete fixed trial; Agent cannot replace its grasp, force or motion recipe')
        if self.main_force_choice_n is not None and any('gripper_force_per_jaw_n' in a and
                abs(a['gripper_force_per_jaw_n']-self.main_force_choice_n)>1e-8 for a in request['actions']):
            raise ValueError('Main transport must retain its declared physical force recipe')
        before=self.harness.backend.read()
        with self.ledger.measure('atom_execution',stage=self.scene.stage,action_id=request['action_id']):
            with self._quarantine():answer=self.harness.execute(**request)
        after=self.harness.backend.read();self.scene.assert_identity()
        # The public harness owns idempotency. Do not add duplicate clock spans
        # or duplicate action records when a lost RPC result is reconciled.
        if request['action_id'] not in self.requests:
            self.requests.append(request['action_id'])
            self.actions.extend(copy.deepcopy(request['actions']))
            self.executions.append(dict(action_id=request['action_id'],stage=self.scene.stage,
                first_control_step=before.control_step,last_control_step=after.control_step,
                simulated_s=after.time_s-before.time_s,actions=copy.deepcopy(request['actions']),
                atom_outcomes=copy.deepcopy(answer.get('actions',[]))))
        if answer.get('terminated'):self.termination_reason=answer.get('termination_reason')
        if self.harness.terminated and self.scene.stage=='main':self.scene.transition('complete')
        if self.auto_observe and not self.harness.terminated and not self.harness.failed:
            answer=dict(answer,next_observation=self.observe())
        self.responses[request['action_id']]=copy.deepcopy(answer)
        return answer

    def align_selected_hole(self,request):
        """An explicitly privileged condition, separate from the five atoms."""
        import hashlib
        if set(request)!={'observation_version','observation_token','action_id','hole_id'}:
            raise ValueError('Alignment accepts only a chosen hole and a fresh observation receipt')
        aid=self.geometry_assistance
        if aid is None:raise ValueError('Geometry assistance is disabled in this evaluation condition')
        action_id=request['action_id']
        if not isinstance(action_id,str) or not 1<=len(action_id)<=128:raise ValueError('Invalid alignment action ID')
        signature=hashlib.sha256(json.dumps(request,sort_keys=True,allow_nan=False).encode()).hexdigest()
        if action_id in self.geometry_requests:
            old,result=self.geometry_requests[action_id]
            if old!=signature:raise ValueError('Alignment action ID reused with different arguments')
            return copy.deepcopy(result)
        if action_id in self.requests:raise ValueError('Action ID reused across physical and geometry operations')
        self.scene.assert_identity();h=self.harness
        if self.scene.stage!='main' or h.terminated or h.failed:raise ValueError('Alignment requires an active main episode')
        if (not h.token or request['observation_version']!=h.version or request['observation_token']!=h.token
                or h.backend.read().control_step!=h.observed_step):raise ValueError('Stale alignment observation receipt')
        if request['hole_id'] not in aid.holes:raise ValueError('Choose a registered hole explicitly')
        force_status=getattr(h.backend,'gripper_force_status',None)
        if getattr(h.backend,'force_target',None) is None or not callable(force_status):
            raise ValueError('Establish your own physical grasp force before alignment')
        status=force_status();loads=status['per_jaw_n']
        import math
        if len(loads)!=2 or not all(math.isfinite(v) and v>.02 for v in loads):
            raise ValueError('Establish real bilateral contact before alignment')
        if not math.isfinite(h.backend.force_target) or h.backend.force_target<=0:
            raise ValueError('Establish a positive physical grasp force before alignment')
        if 'sample_time_s' in status and not 0<=h.backend.read().time_s-status['sample_time_s']<=2*h.limits.control_dt_s+1e-9:
            raise ValueError('Stale bilateral force measurement')
        self.selected_hole=request['hole_id']
        h.emit('privileged_geometry_assistance_requested',action_id=action_id,hole_id=self.selected_hole,
            condition=aid.catalog()['condition'],material_GT_read=False)
        before=h.backend.read();force_before=h.backend.force_target
        def execute(internal_id,atom):
            if h.token is None or h.observed_step!=h.backend.read().control_step:self.observe()
            answer=self.execute(dict(observation_version=h.version,observation_token=h.token,action_id=internal_id,actions=[atom]))
            for item in self.executions:
                if item['action_id']==internal_id:item.update(origin='privileged_geometry_assistance',parent_action_id=action_id,selected_hole=self.selected_hole)
            if h.backend.force_target!=force_before:raise RuntimeError('Geometry assistance changed the grasp force command')
            return answer
        original_measure=aid.measure
        def measured():
            with self.ledger.measure('geometry_assistance'):
                with self._quarantine():return original_measure()
        try:
            result=aid.run(hole_id=self.selected_hole,action_id=action_id,read=h.backend.read,execute=execute,
                dt=h.limits.control_dt_s,terminal=lambda:h.terminated or h.failed,measure=measured)
        except ValueError as error:
            from .selected_hole_geometry import AlignmentRefused
            from .contract import ContractError
            if not isinstance(error,(AlignmentRefused,ContractError)):raise
            result=dict(protocol=aid.catalog()['protocol'],privileged_geometry=True,hole_id=self.selected_hole,
                aligned=False,stop_reason='alignment_refused',reason=str(error),control_steps=h.backend.read().control_step-before.control_step,
                alignment_is_not_task_success=True)
        if h.backend.force_target!=force_before:raise RuntimeError('Geometry assistance changed the grasp force command')
        self.scene.assert_identity()
        result.update(terminated=h.terminated,failed=h.failed,
            physical_goal_success=h.environment_success is not None,
            task_success_authority='unchanged original physical evaluator')
        result=self._with_current_observation(result)
        h.emit('privileged_geometry_assistance_result',action_id=action_id,
            result={k:v for k,v in result.items() if k!='next_observation'})
        self.geometry_requests[action_id]=(signature,copy.deepcopy(result))
        return result

    def abort(self,reason):
        before=self.harness.backend.read()
        with self._quarantine():result=self.harness.abort(reason)
        after=self.harness.backend.read();self.termination_reason=result['termination_reason']
        self.executions.append(dict(action_id='harness-abort',stage=self.scene.stage,
            first_control_step=before.control_step,last_control_step=after.control_step,
            simulated_s=after.time_s-before.time_s,actions=[dict(action='HARNESS_ABORT',reason=reason)]))
        if self.scene.stage=='main':self.scene.transition('complete')
        return result

    def start_probe(self,atom,*,_registered=False):
        if self.require_fixed_probe and not _registered:
            raise ValueError('Manual trial-window control is disabled; call execute_probe(atom)')
        if self.scene.stage!='probe' or self.active_probe is not None or atom in self.windows:
            raise ValueError('Probe window already active, sealed or out of order')
        self.scene.assert_identity()
        # Recorder validates the registered task composition and captures the
        # initial real sensor sample. It has no robot command capability.
        self.scene.paused(lambda:self.recorder.begin(atom))
        self.active_probe=atom
        return dict(active_probe=atom,robot_actions_executed=0)

    def finish_probe(self,*,_registered=False):
        if self.require_fixed_probe and not _registered:
            raise ValueError('Manual trial-window control is disabled; call execute_probe(atom)')
        if self.scene.stage!='probe' or self.active_probe is None:
            raise ValueError('No active physical sensor window')
        self.scene.assert_identity()
        window=self.scene.paused(lambda:self.recorder.seal(self.active_probe))
        if set(window)!={'path','spec','sensor_sha256'}:
            raise ValueError('Probe recorder returned non-sensor inputs')
        self.windows[self.active_probe]=window;self.active_probe=None
        # Only scalar capture status is public. No filesystem selection API is
        # exposed to the policy, and teacher archives cannot be substituted.
        return dict(completed_probes=sorted(self.windows),sealed_frames=24)

    def execute_probe(self,atom):
        if not self.require_fixed_probe or self.fixed_probe_pool is None:
            raise ValueError('Complete fixed trial executor is not admitted in this native port')
        self.scene.assert_identity();before=self.harness.backend.read()
        if atom in self.completed_trial_receipts:
            result=copy.deepcopy(self.completed_trial_receipts[atom])
            result.update(already_completed=True,newly_executed=False,
                          original_control_steps=result['control_steps'],control_steps=0)
            return self._with_current_observation(result)
        if self.scene.stage!='probe' or self.active_probe is not None or atom in self.windows or atom not in self.recorder.required_atoms:
            raise ValueError('Probe window already active, sealed or unregistered')
        window_start=None
        result=None
        try:
            prepare=getattr(self.fixed_probe_pool,'prepare',None)
            if prepare is not None:
                with self.ledger.measure('handoff',atom=atom):prepare(atom)
            window_start=self.harness.backend.read()
            self.start_probe(atom,_registered=True)
            with self.ledger.measure('probe',atom=atom):result=self.fixed_probe_pool.execute(atom)
            self.scene.assert_identity();sealed=self.finish_probe(_registered=True)
            after_seal=getattr(self.fixed_probe_pool,'after_seal',None)
            if after_seal is not None:
                with self.ledger.measure('handoff',atom=atom):after_seal(atom)
                self.scene.assert_identity()
        except Exception as error:
            self.harness.failed=True
            raise RuntimeError('Registered fixed trial failed: '+str(error)) from error
        finally:
            after=self.harness.backend.read()
            boundary=window_start or after
            if boundary.control_step!=before.control_step:
                self.executions.append(dict(action_id='fixed-probe-prelude-'+atom,stage='handoff',first_control_step=before.control_step,
                    last_control_step=boundary.control_step,simulated_s=boundary.time_s-before.time_s,
                    actions=[dict(action='EXECUTE_PROBE_PRELUDE',atom=atom)]))
            self.executions.append(dict(action_id='fixed-probe-'+atom,stage='probe',first_control_step=boundary.control_step,
                last_control_step=after.control_step,simulated_s=after.time_s-boundary.time_s,
                actions=[dict(action='EXECUTE_PROBE',atom=atom,recipe_id=result['recipe_id'] if result else None)]))
            # An executed or partially executed trial invalidates old tokens.
            self.harness.version+=1;self.harness.token=None
            self.harness.reference_tcp=None;self.harness.reference_width=None
            self.harness.motion_twist=((0.,0.,0.),(0.,0.,0.))
        result=dict(**result,**sealed,control_steps=after.control_step-before.control_step,
                    already_completed=False,newly_executed=True)
        self.completed_trial_receipts[atom]=copy.deepcopy(result)
        return self._with_current_observation(result)

    def predict(self):
        if self.prediction is not None:
            return self._with_current_observation(dict(self.prediction,already_completed=True,
                                                       model_inference_repeated=False))
        if self.active_probe is not None or set(self.windows)!=set(self.recorder.required_atoms):
            raise ValueError('Every registered probe window must be sealed first')
        self.scene.transition('prediction')
        # Worker load/preprocess/inference durations are returned separately.
        # This host interval also includes RPC/process startup and is labelled
        # as service time to avoid misreporting it as model computation.
        with self.ledger.measure('predictor_service'):
            result=self.scene.transition('handoff',operation=lambda:self.predictor(self.task_name,self.windows))
        allowed={'source','checkpoint_sha256','properties','sensor_windows','calibration_refitted',
                 'preprocess_wall_s','inference_wall_s','ground_truth_supplied','load_wall_s'}
        if set(result)-allowed or result.get('checkpoint_sha256')!=CHECKPOINT_SHA or result.get('source')!='learned_predictor' or result.get('calibration_refitted') is not False or result.get('ground_truth_supplied') is not False:
            raise ValueError('Only the frozen sensor-only learned property may reach the policy')
        if any(not isinstance(v,(int,float)) or not __import__('math').isfinite(v) for v in result['properties'].values()):
            raise ValueError('Nonfinite learned property')
        self.prediction=copy.deepcopy(result)
        if self.main_force_choices_n:
            self.harness.limits=replace(self.harness.limits,max_gripper_force_per_jaw_n=max(self.main_force_choices_n))
        if self.automatic_main:
            self._enter_main()
        return self._with_current_observation(result)

    def _enter_main(self):
        """Pure environment lifecycle; never issue motion or choose a recipe."""
        if self.main_start is not None:
            return False
        if self.scene.stage!='handoff' or self.prediction is None:
            raise ValueError('The continuous probe and prediction must finish first')
        if self.main_force_choices_n:
            target=getattr(self.harness.backend,'force_target',None)
            reference=getattr(self.harness.backend,'force_reference_target',None)
            if target is None or reference is None or not any(abs(target-x)<1e-8 for x in self.main_force_choices_n) or abs(reference-target)>1e-8:
                raise ValueError('Declare an allowed physical transport force with SET_GRIPPER before main')
            self.main_force_choice_n=target
        if self.main_force_limit_n is not None:
            target=getattr(self.harness.backend,'force_target',None)
            reference=getattr(self.harness.backend,'force_reference_target',None)
            if target is None or reference is None or max(target,reference)>self.main_force_limit_n+1e-8:
                raise ValueError('Complete the public physical force handoff before main')
            # This narrows the public physical limit; it does not change a
            # native drive or implicitly issue a force/reference command.
            self.harness.limits=replace(self.harness.limits,max_gripper_force_per_jaw_n=self.main_force_limit_n)
        self.scene.transition('main')
        self.main_start=self.harness.backend.read()
        return True

    def begin_main(self):
        # Kept idempotent for older callers and environments with a physical
        # preparation handoff. Automatic payload callers never need this tool.
        started=self._enter_main()
        return self._with_current_observation(dict(stage=self.scene.stage,control_step=self.main_start.control_step,
                    simulated_time_s=self.main_start.time_s,robot_actions_executed=0,already_started=not started))

    def write_evidence(self,directory):
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
        value=dict(task=self.task_name,stage=self.scene.stage,checkpoint_sha256=CHECKPOINT_SHA,
                   live_agent_atoms=self.policy_kind=='live_agent',policy_kind=self.policy_kind,scene_transitions=self.scene.transitions,
                   original_scene_identity_preserved=self.scene._identity()==self.scene.initial,
                   main_entry_authority='environment_after_prediction' if self.automatic_main else 'registered_preparation_handoff',
                   main_start_control_step=self.main_start.control_step if self.main_start else None,
                   main_start_tcp_wxyz=list(self.main_start.tcp_wxyz) if self.main_start else None,
                   termination_reason=self.termination_reason,
                   environment_success=self.harness.environment_success,
                   environment_failure=self.harness.environment_failure,
                   environment_score_timing=self.harness.environment_score_timing,
                   executions=self.executions,timing=self.ledger.snapshot(),
                   evaluation_condition=(self.geometry_assistance.catalog()['condition'] if self.geometry_assistance else 'unassisted'),
                   privileged_geometry_assistance_used=bool(self.geometry_requests),
                   geometry_assistance_receipts=[dict(action_id=k,**{n:v for n,v in result.items() if n!='next_observation'}) for k,(_,result) in self.geometry_requests.items()],
                   geometry_distance_observations=self.geometry_distance_samples,
                   private_motor_or_teacher_inputs_used=False)
        # Action payloads and proprioceptive traces are retained server-side.
        (directory/'live-session.json').write_text(json.dumps(value,indent=2))
        return value


def serve(session,directory,*,timeout_s=2400.,poll_s=.1):
    """Serialized public file RPC. Waiting for the policy never steps physics."""
    import hashlib
    import re
    from .mailbox import write_json
    from .v2_contract import ACTIONS
    directory=Path(directory);inbox=directory/'commands';replies=directory/'responses'
    inbox.mkdir(parents=True,exist_ok=True);replies.mkdir(exist_ok=True)
    started=time.monotonic();deadline=None if timeout_s==0 else started+timeout_s
    write_json(directory/'ready.json',dict(state='awaiting_live_agent',
        task=session.task_name,public_actions=list(ACTIONS),
        ready_unix=time.time(),ready_monotonic_s=started,
        control_step=session.harness.backend.read().control_step,
        main_entry=getattr(session,'main_entry_authority','environment_after_prediction' if session.automatic_main else 'registered_preparation_handoff'),
        wall_budget_s=None if timeout_s==0 else timeout_s,policy_kind=session.policy_kind,teacher_payload_allowed=False))
    try:
        while not session.harness.terminated and not session.harness.failed:
            pending=[]
            with session.ledger.measure('agent_decision',includes='provider, policy, transport and mailbox wait'):
                while not pending:
                    if deadline is not None and time.monotonic()>deadline:
                        session.abort('wall_budget_exhausted');return dict(terminated=True,failed=session.harness.failed,
                            termination_reason=session.termination_reason,wall_s=time.monotonic()-started,success_claimed=False)
                    pending=sorted(p for p in inbox.glob('*.json') if not (replies/p.name).exists())
                    if not pending:time.sleep(poll_s)
            for path in pending:
                raw=path.read_bytes();fingerprint=hashlib.sha256(raw).hexdigest()
                try:
                    request=json.loads(raw)
                    if set(request)!={'request_id','operation','arguments'} or not re.fullmatch('[A-Za-z0-9_-]{1,128}',request['request_id']) or request['request_id']!=path.stem:
                        raise ValueError('Invalid live RPC envelope')
                    operation=request['operation'];args=request['arguments']
                    if operation=='execute':
                        if set(args)!={'observation_version','observation_token','action_id','actions'}:
                            raise ValueError('Only the public v2 execution fields are accepted')
                        result=session.execute(args)
                    elif operation=='align_selected_hole':
                        result=session.align_selected_hole(args)
                    elif operation=='start_probe':
                        if set(args)!={'atom'}:raise ValueError('start_probe accepts only a registered atom')
                        result=session.start_probe(args['atom'])
                    elif operation=='execute_probe':
                        if set(args)!={'atom'}:raise ValueError('execute_probe accepts only the registered property atom')
                        result=session.execute_probe(args['atom'])
                    elif operation=='abort':
                        if set(args)!={'reason'}:raise ValueError('Invalid supervisor lifecycle request')
                        result=session.abort(args['reason'])
                    else:
                        if args:raise ValueError('This observation/lifecycle operation takes no arguments')
                        methods={'observe':session.observe,'finish_probe':session.finish_probe,
                                 'predict':session.predict,'begin_main':session.begin_main}
                        if operation not in methods:raise ValueError('Unregistered live operation')
                        result=methods[operation]()
                    write_json(replies/path.name,dict(ok=True,request_sha256=fingerprint,result=result))
                except (ValueError,TypeError,KeyError) as error:
                    write_json(replies/path.name,dict(ok=False,request_sha256=fingerprint,error=str(error)))
                except Exception as error:
                    write_json(replies/path.name,dict(ok=False,request_sha256=fingerprint,error=type(error).__name__+': '+str(error)))
                    session.harness.failed=True
                    raise
                if session.harness.terminated or session.harness.failed:break
        return dict(terminated=session.harness.terminated,failed=session.harness.failed,
                    termination_reason=session.termination_reason,
                    physical_goal_success=bool(session.harness.environment_success),
                    wall_s=time.monotonic()-started,success_claimed=False)
    finally:
        session.write_evidence(directory)
        write_json(directory/'session-ended.json',dict(terminated=session.harness.terminated,
            failed=session.harness.failed,termination_reason=session.termination_reason,
            physical_goal_success=bool(session.harness.environment_success),
            live_server_closed=True,original_goal_scored_separately=True))
