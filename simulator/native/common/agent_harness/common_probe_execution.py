"""Registered legacy trial references executed by the frozen common executor.

This module owns no gains, IK, force law or object-state command. The inner
harness counts bounded reference submissions, not Agent decisions: one outer
registered trial may contain many native references. All physical limits and
the original trial's control-step bound remain enforced.
"""
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
import numpy as np


class RobotView:
    def __init__(self,controller,original):self.controller,self.original=controller,original
    def __getattr__(self,name):return getattr(self.original,name)
    def set_gripper(self,q,vel=None,force=False):
        if force:raise RuntimeError('A probe cannot overwrite joint state')
        values=q.detach().cpu().numpy() if hasattr(q,'detach') else np.asarray(q)
        self.controller.pending_width=float(np.asarray(values).sum())
    def set_arm(self,q,vel=None,force=False):
        if force:raise RuntimeError('A probe cannot overwrite joint state')
        # Legacy line() ends by stopping the last arm reference. No old IK or
        # joint position is submitted to the new executor.
        self.controller.stop_requested=True


class ProbeController:
    def __init__(self,task,backend,harness,*,settings,directory,grasp=None):
        self.task,self.backend,self.harness=task,backend,harness
        self.settings=settings;self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.dt=backend.dt;self.initial_step=task.step_count;self.phase='ready'
        self.rm=RobotView(self,task._robot_manager);self.grasp=grasp
        self.pending=None;self.pending_width=None;self.pending_force=None;self.stop_requested=False
        self.last_command={};self.calls=[];self.target_pose=self.pose();self.last_reference=list(backend.read().tcp_wxyz)
        self.finger_reference=backend.read().gripper_width_m/2;self.native_force_phases=set();self.phase_force_N=None

    def pose(self):
        from envs.utils.transforms import Pose
        p=self.backend.read().tcp_wxyz;return Pose(np.asarray(p[:3]),np.asarray(p[3:]))

    def execute(self,atom):
        if self.task.step_count-self.initial_step>=self.settings['max_control_steps']:raise RuntimeError('Original probe control-step budget exhausted')
        before=self.backend.read();o=self.harness.observe()
        owner=getattr(self,'source_owner',None)
        if owner is not None:owner.phase=self.phase
        answer=self.harness.execute(observation_version=o['observation_version'],observation_token=o['observation_token'],
            action_id='registered-reference-'+str(self.harness.version),actions=[atom])
        after=self.backend.read();row=dict(phase=self.phase,first_control_step=before.control_step,last_control_step=after.control_step,
            atom=atom,outcomes=answer.get('actions',[]),failed=answer.get('failed',False))
        self.calls.append(row)
        (self.directory/'public-intents.json').write_text(json.dumps(self.calls))
        if answer.get('failed') or answer.get('terminated'):raise RuntimeError('Common executor rejected/failed registered probe: '+json.dumps(answer))
        self.last_command=dict(target_tcp_pose_wxyz=list(after.tcp_wxyz))
        return answer

    def command(self,pose,seconds,*,width=None,force=None,linear=(0.,0.,0.),angular=(0.,0.,0.)):
        if seconds<=0:raise ValueError('Positive physical interval required')
        target=pose.tolist() if hasattr(pose,'tolist') else list(pose)
        atom=dict(action='TRACK_TCP',target_tcp_wxyz=target,duration_s=float(seconds),
            end_linear_velocity_m_s=list(linear),end_angular_velocity_rad_s=list(angular))
        if width is not None:atom['gripper_width_m']=float(width)
        elif force is not None:atom['gripper_force_per_jaw_n']=float(force)
        result=self.execute(atom);self.last_reference=target;return result

    def track(self,pose,velocity=None,angular_velocity=None):
        self.pending=(pose,velocity,angular_velocity);self.target_pose=pose

    def step(self):
        if self.pending is None:
            from envs.utils.transforms import Pose
            p=Pose(np.asarray(self.last_reference[:3]),np.asarray(self.last_reference[3:]));linear=angular=(0.,0.,0.)
        else:
            p,v,w=self.pending
            linear=(np.asarray(p.p)-np.asarray(self.last_reference[:3]))/self.dt if v is None else v
            if w is None:
                from transforms3d.quaternions import qmult,qconjugate,quat2axangle
                axis,angle=quat2axangle(qmult(p.q,qconjugate(np.asarray(self.last_reference[3:]))))
                if angle>math.pi:angle-=2*math.pi
                angular=np.asarray(axis)*angle/self.dt
            else:angular=w
        self.pending=None
        if self.phase in self.native_force_phases:
            self.pending_width=None;self.pending_force=self.phase_force_N
        self.command(p,self.dt,width=self.pending_width,force=self.pending_force,linear=linear,angular=angular)
        self.pending_width=self.pending_force=None

    def hold(self,seconds,track=False):
        duration=math.ceil(seconds/self.dt)*self.dt
        if track:return self.command(self.target_pose,duration)
        return self.execute(dict(action='HOLD',duration_s=duration))

    def hold_joint_reference(self):self.stop_requested=True

    def aperture(self,target,speed=.02):
        if not 0<=target<=self.settings['open_joint_m'] or speed<=0:raise ValueError('Original probe aperture outside its declared bounds')
        if self.grasp and target<=self.grasp['maximum_closing_target_m']:
            result=self.command(self.pose(),self.grasp['duration_s'],force=self.grasp['per_jaw_N'])
            if self.grasp.get('readiness_timeout_s'):
                stable=0
                for _ in range(math.ceil(self.grasp['readiness_timeout_s']/self.dt)):
                    self.step();pads=list(self.backend.task.reaction_bridge.last.values())
                    axis=np.asarray(pads[1]['body_position_world_m'])-pads[0]['body_position_world_m'];axis/=np.linalg.norm(axis)
                    loads=np.abs([np.dot(p['contact_force_world_N'],axis) for p in pads])
                    good=max(abs(loads-self.grasp['per_jaw_N']))<=self.grasp['relative_tolerance']*self.grasp['per_jaw_N']
                    stable=stable+1 if good else 0
                    if stable*self.dt>=.3:break
                if stable*self.dt<.3:raise RuntimeError('Original industrial bilateral grasp readiness failed')
            return result
        start=self.backend.read().gripper_width_m/2
        # Explicit moving-reference windows already retain a linear aperture
        # law in the frozen common planner, so no duration conversion is needed.
        ticks=max(1,math.ceil(abs(target-start)/(speed*self.dt)))
        self.command(self.pose(),ticks*self.dt,width=2*target)
        self.hold(.15)

    def finger(self,target,speed):
        self.finger_reference+=float(np.clip(target-self.finger_reference,-speed*self.dt,speed*self.dt))
        self.pending_width=2*self.finger_reference

    def line(self,target,speed=None,*,settle=True):
        if hasattr(target,'p'):
            # Inertia's legacy line(Pose, seconds).
            pose=target;duration=float(speed)
            settling=.25
        else:
            from envs.utils.transforms import Pose
            start=self.pose();delta=np.asarray(target,float)
            duration=max(1,math.ceil(np.linalg.norm(delta)/(speed*self.dt)))*self.dt
            pose=Pose(start.p+delta,start.q)
            settling=.2
        self.target_pose=pose
        result=self.command(pose,duration)
        if settle:self.hold(settling)
        return result

    def smooth_line(self,delta,speed,acceleration):
        from envs.utils.transforms import Pose
        start=self.pose();delta=np.asarray(delta,float);length=float(np.linalg.norm(delta))
        duration=max(1,math.ceil(max(1.875*length/speed,math.sqrt(5.774*length/acceleration))/self.dt))*self.dt
        result=self.command(Pose(start.p+delta,start.q),duration);self.hold(.2);return result

    def pitch(self,angle,duration,origin):
        from envs.utils.transforms import Pose
        from transforms3d.quaternions import axangle2quat,qmult
        target=Pose(origin.p,qmult(axangle2quat([0,1,0],angle),origin.q))
        self.command(target,math.ceil(duration/self.dt)*self.dt);self.hold(18*self.dt)


class ProbeSampler:
    def __init__(self,task,backend,controller,directory):
        self.task,self.backend,self.ctrl=task,backend,controller;self.out=Path(directory)
        self.frames=[];self.trace=[];self.origin=task.step_count;self.atom=None
        self.original_step=backend.step
        def step():
            value=self.original_step();self.capture();return value
        backend.step=step

    def begin(self,atom):
        self.atom=atom;self.frames=[];self.origin=self.task.step_count
        from .source_probe_recorder import bind_source_capture_clock
        import sim.cadence
        bind_source_capture_clock(self.task,20.,expected_cadence_sha256=hashlib.sha256(Path(sim.cadence.__file__).read_bytes()).hexdigest())
        if atom not in {'mass','youngs'}:self.capture(force=True)

    def capture(self,force=False):
        if self.atom is None:return
        step=self.task.step_count
        if self.frames and self.frames[-1]['step']==step:
            # Original forced boundary captures retain the final phase at an
            # unchanged native timestamp; pixels and sensor values stay real.
            if force:self.frames[-1]['phase']=self.ctrl.phase
            return
        if not force and (step-self.origin)%6:return
        before=step
        self.task.ensure_fresh_observation();raw=self.task._get_observations()
        row=dict(step=step,time_s=(step-self.origin)*self.backend.dt,phase=self.ctrl.phase)
        def cpu(x):return x.detach().cpu().numpy() if hasattr(x,'detach') else np.asarray(x)
        def rgb(x):
            x=cpu(x)[...,:3]
            x=x if x.dtype==np.uint8 else np.clip(x*(255 if x.max()<=1 else 1),0,255).astype(np.uint8)
            from PIL import Image
            return np.asarray(Image.fromarray(x).resize((128,128),Image.Resampling.BILINEAR))
        for name,v in raw['observation'].items():row['camera_'+name]=rgb(v['rgb'])
        for name,v in raw['tactile'].items():
            row['tactile_'+name+'_rgb']=rgb(v['rgb']);row['tactile_'+name+'_marker']=cpu(v['marker']).copy()
        if self.task.step_count!=before:raise RuntimeError('Sensor capture advanced physics')
        self.frames.append(row)
        state=self.backend.read();channels=self.task.reaction_bridge.last.values()
        self.trace.append(dict(atom=self.atom,phase=self.ctrl.phase,step=step,tcp_wxyz=state.tcp_wxyz,
            aperture_m=state.gripper_width_m,raw_contact_norm_N=[v['contact_force_norm_N'] for v in channels]))

    def seal(self,selector,task_name):
        self.capture(force=True)
        if len(self.frames)<24:raise RuntimeError('Incomplete trial has fewer than24 real sensor frames')
        phase=np.array([r['phase'] for r in self.frames]);times=np.array([r['time_s'] for r in self.frames])
        indices=np.asarray(selector(phase,times,24),int)
        if indices.shape!=(24,) or (np.diff(indices)<=0).any():raise RuntimeError('Original selector did not yield24 distinct real frames')
        directory=self.out/'probe-windows';directory.mkdir(exist_ok=True)
        raw_path=directory/(self.atom+'-raw.npz');path=directory/(self.atom+'-sensors.npz')
        arrays={k:np.stack([r[k] for r in self.frames]) for k in self.frames[0]}
        np.savez_compressed(raw_path,**arrays)
        np.savez_compressed(path,**{k:v[indices] for k,v in arrays.items()})
        spec=dict(protocol=task_name+'__'+self.atom,selected_indices=list(range(24)),
            relative_times_s=(times[indices]-times[indices[0]]).tolist(),selected_phases=phase[indices].tolist())
        proof=dict(path=str(path),spec=spec,sensor_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            selected_raw_indices=indices.tolist(),source_frame_count=len(self.frames),original_selector_used=True,
            real_native_frames_only=True,interpolation=False,padding=False,labels_used=False)
        proof.update(spatial_RGB_resize_wh=[128,128],spatial_resize='Same PIL bilinear step as frozen predictor; no temporal interpolation')
        (directory/(self.atom+'-seal.json')).write_text(json.dumps(proof,indent=2))
        self.atom=None;return {k:proof[k] for k in ['path','spec','sensor_sha256']}

    def close(self):
        self.backend.step=self.original_step
        if self.atom and self.frames:
            np.savez_compressed(self.out/(self.atom+'-incomplete-sensors.npz'),**{k:np.stack([r[k] for r in self.frames]) for k in self.frames[0]})
        (self.out/'probe-reference-readback.json').write_text(json.dumps(self.trace))
