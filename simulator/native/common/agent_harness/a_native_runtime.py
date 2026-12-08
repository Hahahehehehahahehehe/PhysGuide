"""A-collection reference inlet. Native A functions own every physical tick.

Only own-robot pose/aperture, their authorized references, and bilateral jaw
loads select a native channel. No source trajectory phase, object pose,
material value or expert policy is consulted. This adapter is experimental
until the separate eight-case physical replay qualification has passed.
"""
import hashlib
import inspect
import json
import math
import os
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np

from .isaac_backend import IsaacFrankaBackend
from .v2_runtime import IntentHarness as EvidenceHarness
from .a_baseline_interface import _slerp, _angular_velocity

ACTIVE = None


def synchronize_rate_reference(controller):
    rm=controller.rm
    controller.launch_q_reference=rm.robot.data.joint_pos_target[0,rm._arm_ids].clone()
    controller.launch_q_velocity=rm.robot.data.joint_vel_target[0,rm._arm_ids].clone()


def inertia_finger_phase(state,mode,width,actual,loads):
    if (getattr(state,'A_inertia_contact',False) or state.jaw.contact_seen) and width-actual>.001:
        state.A_inertia_release=True
    if width-actual<-.002:state.A_inertia_release=False
    if max(loads)>.02 and mode!='opening':state.A_inertia_contact=True
    if mode=='opening' or getattr(state,'A_inertia_release',False):
        state.A_inertia_contact=False
        return 'open_and_retreat'
    return 'grasp_handle' if getattr(state,'A_inertia_contact',False) else 'A_baseline_position'


def initialize_inertia_pressure_state(backend):
    """Carry the source's unloaded force-filter state into the first contact.

    Source A enters its pressure channel while still unloaded. A contact-latched
    adapter must not instead cold-start that filter from an already loaded pad.
    Preserve any state already initialized by A; read only present tactile load.
    """
    task=backend.task
    if not hasattr(task,'_softgel_kin_force'):
        task._softgel_kin_force=float(np.mean(backend.loads()))
    return task._softgel_kin_force


def native_aperture_velocity(kind, full_width_velocity):
    # A inertia fingers prescribe position and explicitly command zero native
    # joint velocity. A measured aperture derivative is not that motor input.
    return 0. if kind=='inertia' else full_width_velocity/2


def write(path, value):
    path=Path(path);temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,allow_nan=False));temporary.replace(path)


class JawMode:
    """Public aperture intent selects position or a latched native hold.

    Deadbands are robot-reference numerics, fixed before replay outcomes.
    They do not depend on the physical property or a teacher phase tape.
    """
    def __init__(self):self.mode='position';self.contact_seen=False
    def update(self, *, desired, velocity, actual, loads, pressure_reference=False):
        self.contact_seen |= min(loads)>.02
        if pressure_reference and self.contact_seen:
            # Achieved-aperture labels contain micrometre FEM breathing while
            # holding pressure. Positive derivative alone is not an open verb.
            # A clear positive aperture gap is still an opening request; raw
            # tactile force/state and the original physical guards are intact.
            self.mode='opening' if desired-actual>.001 else 'hold'
            return self.mode
        if velocity>1e-5 or desired-actual>.002:
            self.mode='opening'
        elif min(loads)>.02 and velocity<=1e-5:
            self.mode='hold'
        elif velocity<-.0002 or desired<actual-.0002:
            self.mode='closing'
        return self.mode


class NativeBackend(IsaacFrankaBackend):
    """IsaacFrankaBackend is used ONLY for native readback, never its apply."""
    def __init__(self, task, controller, kind, **capabilities):
        from sim.tcp import HAND_TO_GRASP_CENTRE_M
        self.task=task;self.controller=controller;self.kind=kind
        # A inertia's source clock starts before the 120-tick preparation.
        # Its native budget is not a fresh 4800 ticks at the baseline inlet.
        self.native_budget_end_step=(int(controller.initial_step)+int(task.settings['max_control_steps'])
            if kind=='inertia' else None)
        rm=task._robot_manager
        super().__init__(robot=rm.robot,arm_ids=rm._arm_ids,finger_ids=rm._gripper_ids,
            hand_body_id=rm._body_idx,jacobian_body_id=rm._jacobi_body_idx,
            tcp_offset_m=HAND_TO_GRASP_CENTRE_M,dt_s=controller.dt,
            step_callback=controller.step,
            state_callback=lambda:(int(task.step_count),float(task.step_count)*controller.dt))
        if abs(self.dt-1/120)>1e-12:raise RuntimeError('A native robot is not120Hz')
        self.physical_actuators=capabilities.get('physical_actuators')
        self.jaw=JawMode();self.force_target=None;self.force_reference_target=None
        self.events=[];self.last_reference=None;self.native_reference_dt_s=self.dt
        self.native_drive_snapshot=self.drive_snapshot()
        self.mode_stream=(Path(os.environ['JOINT8_PIPELINE_OUTPUT'])/'A-native-mode-trace.jsonl').open('w')
        self.source_root=Path(json.loads(Path('/live-contract.json').read_text())['original_A_source'])
        # Container paths, not host paths, are the inspectable callback owners.
        source=Path(inspect.getsourcefile(type(controller))).resolve()
        self.source_root=next(p for p in source.parents if (p/'deploy/main8_collect_runtime.py').exists())
        lock=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks'][kind]
        proofs={}
        for name,callback in [('track',controller.track),('step',controller.step),('set_gripper',rm.set_gripper)]:
            fn=getattr(callback,'__func__',callback);p=Path(fn.__code__.co_filename).resolve()
            sha=hashlib.sha256(p.read_bytes()).hexdigest()
            try:rel=p.relative_to(self.source_root).as_posix()
            except ValueError:rel=str(p)
            verified=lock['source_sha256'].get(rel)==sha
            dependencies=json.loads((Path(__file__).parent/'A-native-dependencies.json').read_text())
            dependency_verified=dependencies.get(kind,{}).get(fn.__module__+':'+fn.__qualname__)==sha
            if not verified and not (name=='set_gripper' and dependency_verified):
                raise RuntimeError('Non-A native callback: '+rel)
            proofs[name]=dict(file=rel,sha256=sha,line=fn.__code__.co_firstlineno,
                verified_against_A_source_manifest=verified,verified_A_mounted_dependency=dependency_verified)
        write(Path(os.environ['JOINT8_PIPELINE_OUTPUT'])/'A-native-binding.json',dict(
            source_id=lock['source_id'],callbacks=proofs,robot_hz=120,reference_hz=30,
            B_C_robot_controller_called=False,native_drive=self.native_drive_snapshot,
            mode_adapter='own-reference-contact-mode-v1',physical_qualification=False))
        limits=self.robot.root_physx_view.get_dof_limits()[0,self.finger_ids]
        self.maximum_width=float(limits[:,1].sum())
        self.minimum_width=max(0.,float(limits[:,0].sum()))
        self.current_mode='position';self.current_force=None
        case=json.loads((Path(os.environ['JOINT8_PIPELINE_OUTPUT'])/'case.json').read_text())
        self.reference_timing=case.get('A_aperture_reference_timing','linear')
        if self.reference_timing not in {'linear','bounded-late-opening-v1'}:
            raise ValueError('Unknown A reference timing profile')
        if self.kind=='inertia':initialize_inertia_pressure_state(self)

    def drive_snapshot(self):
        v=self.robot.root_physx_view
        return {k:getattr(v,n)()[0].detach().cpu().tolist() for k,n in
            [('stiffness','get_dof_stiffnesses'),('damping','get_dof_dampings'),('effort_limits','get_dof_max_forces'),('velocity_limits','get_dof_max_velocities')]}

    def loads(self):
        pads=list(getattr(self.task.reaction_bridge,'last',{}).values())
        if len(pads)!=2:return [0.,0.]
        axis=np.asarray(pads[1]['body_position_world_m'])-np.asarray(pads[0]['body_position_world_m'])
        axis/=max(float(np.linalg.norm(axis)),1e-12)
        return [float(abs(np.dot(p['contact_force_world_N'],axis))) for p in pads]

    def supports_force_intent(self):return False
    def gripper_force_status(self):return dict(per_jaw_n=self.loads(),target_per_jaw_n=self.current_force,mode=self.current_mode)
    def actuator_catalog(self):return self.physical_actuators.catalog() if self.physical_actuators else []
    def drain_capability_events(self):r=self.events;self.events=[];return r
    def set_actuator(self,name,enabled):self.physical_actuators.command(name,enabled,self.read().control_step)
    def hold(self):pass  # No extra physical tick, braking macro or state write.

    def apply(self, pose, width, linear, angular):
        from envs.utils.transforms import Pose
        ctrl=self.controller;task=self.task
        state=self.read();previous=self.last_reference
        velocity=(width-(state.gripper_width_m if previous is None else previous[1]))/self.dt
        mode=self.jaw.update(desired=width,velocity=velocity,actual=state.gripper_width_m,loads=self.loads(),
            pressure_reference=self.kind in {'inhand','inertia'})
        self.current_mode=mode
        if self.kind=='com' and not getattr(ctrl,'_probe_transition_kinematic',False):
            # Original A boundary, activated by this port's first authorized
            # reference; not by an object state or a source teacher phase.
            from deploy.probe_transition_kinematic import begin
            if not getattr(self,'transport_boundary',False):begin(task,ctrl);self.transport_boundary=True
        if self.kind=='inertia':
            ctrl.phase=task.phase='open_and_retreat' if mode=='opening' else 'accelerate' if min(self.loads())>.02 else 'grasp_handle'
            # The A native position branch must own an explicit aperture
            # reference. Its pressure branch replaces that reference with a
            # force-admittance target, which is a different action channel.
            # Preserve A's native slew/contact solver, and latch its native
            # release-speed mode until an actual closing reference arrives.
            # A's grasp code defines touched by ANY pad, whereas bilateral
            # contact is the later grasp-success condition. Waiting for both
            # pads before engaging the existing pressure law keeps closing
            # into an already loaded first pad and injects a rotor impulse.
            task._softgel_phase=inertia_finger_phase(self,mode,width,state.gripper_width_m,self.loads())
        elif self.kind=='youngs':
            # Bind A's existing60Hz preparation /120Hz moving+insertion modes
            # to authorized own motion. Never read a source teacher phase.
            speed=float(np.linalg.norm(linear));loaded=min(self.loads())>.02
            if loaded and speed>1e-5:
                phase='insertion' if float(linear[2])<0 and speed<=float(task.insertion['insertion_speed_m_s'])*1.1 else 'lift' if float(linear[2])>1e-5 else 'transport'
            else:phase='insertion' if getattr(self,'A_fine_contact_mode',False) else 'clamping' if loaded else 'formal_approach'
            self.A_fine_contact_mode=phase=='insertion'
            ctrl.phase=task._softgel_phase=phase
        elif self.kind=='mass':
            # Call the original source's release wrapper, which restores its
            # own finite position drive. No gain is authored by this adapter.
            if self.jaw.contact_seen and width-state.gripper_width_m>.001:
                self.A_release_registered=True
            ctrl.phase='launch_release' if getattr(self,'A_release_registered',False) else 'A_baseline_'+mode
            task._softgel_phase=ctrl.phase
        else:
            ctrl.phase='A_baseline_'+mode
            task._softgel_phase=ctrl.phase
        parameters=inspect.signature(ctrl.track).parameters
        end_target=Pose(np.asarray(pose[:3]),np.asarray(pose[3:]))
        start=getattr(self,'interval_start_pose',None)
        start_target=Pose(np.asarray(start[:3]),np.asarray(start[3:])) if start is not None else end_target
        target=end_target if self.kind in {'com','friction','mass','inertia'} else start_target
        if self.kind=='mass':
            from .a_native_pd_reference import submit
            self.pose_reference_evidence=submit(self,end_target,linear,angular)
        elif self.kind=='inertia':
            from .a_native_pose_reference import submit
            self.pose_reference_evidence=submit(self,target)
        elif 'angular_velocity' in parameters:ctrl.track(target,np.asarray(linear),np.asarray(angular))
        elif 'velocity' in parameters:ctrl.track(target,np.asarray(linear))
        else:ctrl.track(target)
        if self.kind=='mass':self.arm_channel='original_A_native_PD_with_explicit_state_reference_decoder'
        self._aperture(width,velocity)
        self.last_reference=(pose,width)

    def _aperture(self,width,velocity):
        import torch
        ctrl=self.controller;rm=ctrl.rm;task=self.task
        actual=rm.robot.data.joint_pos[0,self.finger_ids]
        st=getattr(ctrl,'_implicit_jaw',getattr(rm,'_implicit_jaw',None))
        loads=self.loads();mode=self.current_mode
        if self.kind=='youngs' and mode!='hold':self.previous_pressure_mode=mode
        # Original finite-K A hand law q_ref=q_actual_mean-F/K. Desired
        # achieved width is inverted using measured load, with original50N
        # native cap. No GT friction, COM, angle or teacher force is read.
        if self.kind=='inhand':
            k=100000.;normal=min(loads)
            force=float(np.clip(np.mean(loads)+k*(float(actual.mean())-width/2),0.,50.))
            if mode=='closing' and normal<.02:
                q=float(actual.mean())-.02*self.dt;v=-.02
            elif mode=='opening':q=width/2;v=velocity/2
            else:q=float(actual.mean())-force/k;v=0.
            self.current_force=force if mode!='opening' else None
            rm.set_gripper(torch.full_like(actual,q),vel=torch.full_like(actual,v),force=False)
            return
        # A kinematic finger boundary already implements its native slew.
        # It takes its actual-aperture reference directly; no foreign force
        # controller or robot joint-state writer is installed by this port.
        if self.kind=='youngs' and mode=='hold' and hasattr(self,'native_pressure_hold'):
            self.native_pressure_hold(width)
            self.current_force=4.
            return
        if self.kind in {'inertia','youngs'}:
            self.current_force=float(task.settings['grasp_target_normal_force_n']) if self.kind=='inertia' and task._softgel_phase=='grasp_handle' else None
            rm.set_gripper(torch.full_like(actual,width/2),vel=torch.full_like(actual,native_aperture_velocity(self.kind,velocity)),force=False)
            return
        if st is None:raise RuntimeError('A implicit gripper was not initialized by its original source')
        if mode=='hold':
            # Invert the original steady D=8000 force/velocity command using
            # own measured reaction. This is explicit reference adaptation,
            # not a claim that the expert force policy has been recovered.
            correction=(width-state_width(actual))*15.+velocity/2
            cap={'com':20.,'friction':4.,'mass':4.,'payload':4.,'industrial':2.}[self.kind]
            force=float(np.clip(np.mean(loads)-4000.*correction,0.,cap))
            newly=not st['active'];st.update(active=True,target_n=force)
            if newly:st['contact_ticks']=0
            self.current_force=force
        else:st['active']=False;self.current_force=None
        if hasattr(ctrl,'normal_target'):ctrl.normal_target=self.current_force
        rm.set_gripper(torch.full_like(actual,width/2),vel=torch.full_like(actual,velocity/2),force=False)

    def step(self):
        self.advance()
        self.mode_stream.write(json.dumps(dict(step=self.read().control_step,mode=self.current_mode,
            force=self.current_force,loads=self.loads(),actual_width=self.read().gripper_width_m,
            native_finger_phase=getattr(self.task,'_softgel_phase',None),reference_decoder=getattr(self,'pose_reference_evidence',None)))+'\n')
        self.mode_stream.flush()


def state_width(actual):return float(actual.sum())


class NativeHarness(EvidenceHarness):
    """Keep observation/evidence/scoring; use A callbacks instead of B planner."""
    def execute(self, *, observation_version,observation_token,action_id,actions):
        with self.lock:
            old=getattr(self,'A_receipts',{}).get(action_id)
            fingerprint=hashlib.sha256(json.dumps(actions,sort_keys=True).encode()).hexdigest()
            if old is not None:
                if old['sha']!=fingerprint:raise ValueError('Changed duplicate action')
                if old['result'] is None:raise RuntimeError('Incomplete native action; reconcile original receipt')
                return dict(old['result'],duplicate_action_not_executed=True)
            if self.terminated:raise RuntimeError('Scene has terminated')
            if observation_token!=self.token or observation_version!=self.version or self.backend.read().control_step!=self.observed_step:
                raise ValueError('Stale A observation')
            if not hasattr(self,'A_receipts'):self.A_receipts={}
            targets=[]
            for a in actions:
                duration=float(a['duration_s']);n=round(duration/self.backend.dt)
                if a['action']!='TRACK_TCP' or not 1<=n<=4 or abs(duration-n*self.backend.dt)>1e-9:raise ValueError('A accepts native1..4tick intervals; policy endpoints remain30Hz')
                pose=np.asarray(a['target_tcp_wxyz'],dtype=float);width=float(a['gripper_width_m'])
                if pose.shape!=(7,) or not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:])-1)>1e-4:raise ValueError('Invalid A reference')
                if not self.backend.minimum_width<=width<=self.backend.maximum_width+1e-6:raise ValueError('Outside original A native aperture limits')
                targets.append((pose,width,n))
            self.A_receipts[action_id]=dict(sha=fingerprint,result=None)
            self.emit('accepted_chunk',action_id=action_id,actions=actions,executor='A-native-reference-v1')
            state=self.backend.read();start=state.control_step
            origin=getattr(self,'A_reference',(np.asarray(state.tcp_wxyz),state.gripper_width_m))
            for index,(pose,width,n) in enumerate(targets):
                p0,w0=origin
                linear_reference=(pose[:3]-p0[:3])/(n*self.backend.dt)
                if getattr(self.backend,'kind',None)=='mass':
                    v0=getattr(self,'A_reference_tangent',linear_reference)
                    v1=(targets[index+1][0][:3]-p0[:3])/((n+targets[index+1][2])*self.backend.dt) if index+1<len(targets) else linear_reference
                for tick in range(1,n+1):
                    if self._poll_environment_success():break
                    current=self.backend.read().control_step
                    native_end=getattr(self.backend,'native_budget_end_step',None)
                    if (current-self.initial_step>=self.limits.max_episode_steps or
                            (native_end is not None and current>=native_end)):
                        self.terminated=True;self.abort_reason='original_physics_budget_exhausted';break
                    u=tick/n;q=_slerp(p0[3:],pose[3:],u);qp=_slerp(p0[3:],pose[3:],(tick-1)/n)
                    target=np.r_[p0[:3]+u*(pose[:3]-p0[:3]),q]
                    velocity=linear_reference
                    if getattr(self.backend,'kind',None)=='mass':
                        from .a_native_pd_reference import hermite
                        target[:3],velocity=hermite(p0[:3],pose[:3],v0,v1,n*self.backend.dt,u)
                    self.backend.interval_start_pose=np.r_[p0[:3]+(tick-1)/n*(pose[:3]-p0[:3]),qp].tolist()
                    from .a_native_reference_timing import aperture_reference
                    aperture=aperture_reference(self.backend,w0,width,tick,n)
                    self._step(action_id,index,target.tolist(),aperture,velocity.tolist(),_angular_velocity(qp,q,self.backend.dt).tolist())
                origin=(pose,width);self.A_reference=origin
                if getattr(self.backend,'kind',None)=='mass':self.A_reference_tangent=v1
                if self.terminated:break
            end=self.backend.read().control_step;self.version+=1;self.token=None
            result=dict(terminated=self.terminated,failed=self.failed,
                termination_reason='environment_success' if self.environment_success else getattr(self,'abort_reason',None),
                executed_steps=end-start,actions=[],physical_goal_success=bool(self.environment_success))
            self.A_receipts[action_id]['result']=result
            self.emit('chunk_complete',action_id=action_id,**result)
            return result

    def abort(self,reason):
        self._poll_environment_success();self.terminated=True;self.token=None
        if not self.environment_success:self.abort_reason=reason
        self.emit('harness_abort',reason=reason,additional_physical_steps=0)
        return dict(terminated=True,termination_reason=getattr(self,'abort_reason','environment_success'))


def factory(task, **kwargs):
    global ACTIVE
    if ACTIVE is None or ACTIVE[0] is not task:raise RuntimeError('No original A controller is bound')
    if len(ACTIVE)==4:return ACTIVE[3]
    backend=NativeBackend(task,ACTIVE[1],ACTIVE[2],**kwargs);ACTIVE=(*ACTIVE,backend)
    return backend


def install_session():
    from . import baseline_worker
    original=baseline_worker.baseline_session_class
    Base=original()
    class Session(Base):
        def _install_industrial_score_adapter(self):
            super()._install_industrial_score_adapter()
            # LiveSession's old lambda captured the constructor argument;
            # replacing self.success_monitor alone did not replace that cell.
            self.harness.environment_success_check=lambda:self.success_monitor(self) if self.scene.stage=='main' else None
        def _public_lifecycle_tick(self):
            if self.task_name!='inhand':return super()._public_lifecycle_tick()
            state=self.harness.backend.read()
            if self.baseline_last_lifecycle_step==state.control_step:return
            self.baseline_last_lifecycle_step=state.control_step
            loads=self.harness.backend.loads()
            # A guarded_lift reaches this fixed public pivot height and then
            # holds24ticks. Do not enter main midway up at an arbitrary40mm.
            ready=(min(loads)>.02 and abs(state.tcp_wxyz[2]-self.public_goal['main_grip_height_m'])<.001)
            self.A_ready_ticks=getattr(self,'A_ready_ticks',0)+1 if ready else 0
            if self.main_start is None and self.A_ready_ticks>=24:
                self._enter_main();maximum=round(self.public_goal['maximum_main_s']/self.harness.limits.control_dt_s)
                self.harness.limits=replace(self.harness.limits,max_episode_steps=min(self.harness.limits.max_episode_steps,
                    self.main_start.control_step-self.harness.initial_step+maximum))
                self.harness.emit('A_preparation_handoff',ready_ticks=self.A_ready_ticks,own_TCP_height_m=state.tcp_wxyz[2],
                    loads=loads,source_teacher_phase_read=False)
    baseline_worker.baseline_session_class=lambda:Session
    return Session
