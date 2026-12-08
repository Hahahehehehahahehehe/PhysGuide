"""One finite-dynamic robot implementation; no task identities or properties."""
import json
from pathlib import Path
from dataclasses import replace
from .v2_backend import IntentFrankaBackend, PlantBoundary, RobotControlProfile
from .v2_contract import MotionLimits
from .v3_force import CommonForceServo
from .v3_config import CONFIG_PATH, load_config, config_identity


def common_limits(frozen=None, **kwargs):
    values=dict(control_dt_s=1/120, native_reference_dt_s=0., max_actions=64,
        max_atom_s=10.,max_chunk_s=12.,max_decisions=128,
        max_translation_speed_m_s=1.,max_rotation_speed_rad_s=4.,
        max_translation_acceleration_m_s2=3.,max_rotation_acceleration_rad_s2=20.,
        max_gripper_width_m=.078,max_gripper_speed_m_s=.4,max_gripper_acceleration_m_s2=4.,
        max_gripper_force_per_jaw_n=80.,gripper_force_tolerance_n=.05,
        gripper_force_relative_tolerance=.1,default_force_settle_s=4.,
        position_tolerance_m=.0002,rotation_tolerance_rad=.003490658503988659,
        gripper_tolerance_m=.0001,max_tracking_position_error_m=.035,
        max_tracking_rotation_error_rad=.5235987755982988,tracking_error_policy='abort')
    for name in ('control_dt_s','max_episode_steps','max_decisions'):
        if name in kwargs:values[name]=kwargs[name]
    return MotionLimits(**values)


class CommonFrankaBackend(IntentFrankaBackend):
    def __init__(self, *, task, **kwargs):
        import torch
        self.task=task
        profile=RobotControlProfile(pose_servo='integrated_twist', integrated_origin='hand',
            joint_acceleration_rad_s2=8.,coupled_slew=True,native_hand_pose_readback=True,
            native_velocity_reference='integrator')
        super().__init__(boundary=PlantBoundary(),control_profile=profile,**kwargs)
        self.config=load_config()
        self.force_control=CommonForceServo(self.config['gripper']['force_mode'],self.dt)
        self.force_servo=None
        self.arm_reference_initialized=True
        self._native_force_cached_tick=None
        self._configure_drives()
        self.width_target=self.read().gripper_width_m
        self.aperture_drive_active=True
        self._force_samples_seen=0
        self._reaction_calls=0
        self._state_write_attempts=0
        original=task.reaction_bridge.apply
        if getattr(original,'__name__','')=='<lambda>':
            raise RuntimeError('v3 dynamic plant has disabled contact reaction feedback')
        def applied(*a,**kw):
            from .v3_feedback import native_solve_health
            native_solve_health(task)
            self._reaction_calls+=1
            return original(*a,**kw)
        task.reaction_bridge.apply=applied
        original_retrieve=task.reaction_bridge.retrieve
        def retrieved(*a,**kw):
            from .v3_feedback import native_solve_health
            # Reject the completed solve before converting its gradients to
            # measured forces or preparing reaction for the next PhysX tick.
            native_solve_health(task)
            return original_retrieve(*a,**kw)
        task.reaction_bridge.retrieve=retrieved
        def forbidden(*a,**kw):
            self._state_write_attempts+=1
            raise RuntimeError('v3 forbids runtime robot state overwrites')
        for name in ('write_joint_position_to_sim','write_joint_velocity_to_sim','write_joint_state_to_sim'):
            setattr(self.robot,name,forbidden)
        if self.config.get('tactile_camera_pose'):
            import os
            from .v3_camera_pose import install as install_camera_pose
            install_camera_pose(task,Path(os.environ['JOINT8_PIPELINE_OUTPUT']))
        self._save_manifest()
        if getattr(task, '_softgel_explicit_fem', False):
            import os
            from .v3_coupling import install as install_coupling
            install_coupling(task, Path(os.environ['JOINT8_PIPELINE_OUTPUT']))

    def _configure_drives(self):
        import torch
        robot=self.robot
        arm=self.config['arm']
        for field,method,key in [('stiffness','write_joint_stiffness_to_sim','K_nm_rad'),
                                ('damping','write_joint_damping_to_sim','D_nms_rad'),
                                ('effort_limit','write_joint_effort_limit_to_sim','effort_caps_nm'),
                                ('velocity_limit','write_joint_velocity_limit_to_sim','joint_speed_caps_rad_s')]:
            getattr(robot,method)(torch.tensor([arm[key]],device=self.device,dtype=torch.float32),joint_ids=self.arm_ids)
        for name in ['panda_shoulder','panda_forearm']:
            actuator=robot.actuators[name]
            actuator.stiffness.fill_(arm['K_nm_rad'][0]);actuator.damping.fill_(arm['D_nms_rad'][0])
        robot.write_joint_velocity_limit_to_sim(torch.full((1,2),self.config['gripper']['hardware_per_finger_speed_cap_m_s'],device=self.device),joint_ids=self.finger_ids)
        self.native_drive_snapshot=self.drive_snapshot()
        self._width_drive('v3_initial_aperture')
        self.speed_limit=robot.root_physx_view.get_dof_max_velocities()[0,self.arm_ids].to(self.device)

    def _finger_drive(self,K,D,cap,reason):
        import torch
        current=self.drive_snapshot()
        desired={'stiffness':[K,0.],'damping':[D,0.],'effort_limits':[cap,0.]}
        if all(all(current[k][i]==float(torch.tensor(v,dtype=torch.float32)) for i,v in zip(self.finger_ids,vals)) for k,vals in desired.items()):return
        before_q=self.robot.root_physx_view.get_dof_positions().clone()
        before_v=self.robot.root_physx_view.get_dof_velocities().clone()
        for field,method in [('stiffness','write_joint_stiffness_to_sim'),('damping','write_joint_damping_to_sim'),('effort_limits','write_joint_effort_limit_to_sim')]:
            getattr(self.robot,method)(torch.tensor([desired[field]],device=self.device,dtype=torch.float32),joint_ids=self.finger_ids)
        for name,stiff,damp in [('panda_hand',K,D),('panda_hand_follower',0.,0.)]:
            self.robot.actuators[name].stiffness.fill_(stiff)
            self.robot.actuators[name].damping.fill_(damp)
        actual=self.drive_snapshot()
        if not torch.equal(before_q,self.robot.root_physx_view.get_dof_positions()) or not torch.equal(before_v,self.robot.root_physx_view.get_dof_velocities()):
            raise RuntimeError('v3 drive transition changed physical state')
        for field,values in actual.items():
            for i,value in enumerate(values):
                if i not in self.finger_ids and value!=current[field][i]:raise RuntimeError('v3 gripper changed arm drive')
        for field,values in desired.items():
            if any(actual[field][i]!=float(torch.tensor(v,dtype=torch.float32)) for i,v in zip(self.finger_ids,values)):
                raise RuntimeError('v3 native drive readback mismatch')
        self.native_drive_snapshot=actual
        self.finger_stiffness=self.robot.root_physx_view.get_dof_stiffnesses()[0,self.finger_ids].to(self.device)
        self.capability_events.append(dict(event_type='v3_effective_drive',reason=reason,
            control_step=self.read().control_step,hardware_master_effort_cap_n=200.,effective_master_effort_cap_n=cap,
            master_K=K,master_D=D,follower_effort=0.,robot_state_written=False))

    def _width_drive(self,reason):
        c=self.config['gripper'];a=c['aperture_mode']
        self._finger_drive(a['master_K_n_m'],a['master_D_ns_m'],c['hardware_master_effort_cap_n'],reason)

    def _sample(self):
        import numpy as np
        from .geometry import rotate
        from .gripper_force import ForceSample
        from .v3_feedback import native_solve_health
        self.native_feedback_health=native_solve_health(self.task)
        state=self.read();axis=np.asarray(rotate(state.tcp_wxyz[3:],(0.,1.,0.)))
        rows=list(self.task.reaction_bridge.last.values())
        if len(rows)!=2:raise RuntimeError('v3 requires both calibrated native tactile channels')
        values=tuple(float(abs(np.dot(row['contact_force_world_N'],axis))) for row in rows)
        age=getattr(self.task,'_multirate_pending',0)*self.dt
        return ForceSample(values,state.time_s-age)

    def supports_force_intent(self):return True
    def supports_force_ramp(self):return True

    def set_gripper_force_target(self,target,*,ramp_s=None):
        state=self.read()
        if self.force_target is None:
            self.force_control=CommonForceServo(self.config['gripper']['force_mode'],self.dt)
        self.force_control.set_target(target,state.time_s,state.gripper_width_m,ramp_s)
        self.force_target=target;self.force_reference_target=self.force_control.reference
        self.width_target=None;self.width_velocity_reference=0.
        self.aperture_drive_active=False

    def _aperture_mode(self):
        if not self.aperture_drive_active:
            self._width_drive('v3_force_to_width')
            self.force_target=None;self.force_reference_target=None
            # The old force servo is no longer commanding the plant. Do not
            # publish its cached seeking/regulating state after a width intent.
            self.force_control=CommonForceServo(self.config['gripper']['force_mode'],self.dt)
            self.aperture_drive_active=True

    def _gripper_reference(self,**kwargs):
        import torch
        if self.force_target is not None:
            sample=self._sample();now=self.read().time_s
            result=self.force_control.command(width=self.read().gripper_width_m,forces=sample.per_jaw_n,
                sample_time=sample.time_s,now=now)
            self.force_reference_target=self.force_control.reference
            c=self.config['gripper']['force_mode']
            self._finger_drive(c['master_K_n_m'],c['master_D_ns_m'],result['effective_master_effort_cap_n'],'v3_common_force_law')
            q=self.robot.root_physx_view.get_dof_positions()[:,self.finger_ids].clone()
            v=torch.zeros_like(q);v[:,0]=result['master_velocity_m_s']
            self.robot.set_joint_position_target(q,joint_ids=self.finger_ids)
            self.robot.set_joint_velocity_target(v,joint_ids=self.finger_ids)
        elif self.width_target is not None:
            self._aperture_mode()
            q=torch.full((1,2),self.width_target/2,device=self.device)
            v=torch.zeros_like(q);v[:,0]=self.width_velocity_reference/2
            self.robot.set_joint_position_target(q,joint_ids=self.finger_ids)
            self.robot.set_joint_velocity_target(v,joint_ids=self.finger_ids)

    def gripper_force_status(self):
        sample=self._sample()
        result=self.force_control.status(sample.per_jaw_n,sample.time_s,self.read().time_s)
        result['active_control_mode']='force' if self.force_target is not None else 'aperture'
        if self.force_target is None:
            result.update(state='aperture',target_per_jaw_n=None,reference_per_jaw_n=None,
                force_reference_per_jaw_n=None,force_ready=False,
                master_velocity_m_s=self.width_velocity_reference/2,
                integral_correction_per_jaw_n=0.,
                native_master_D_ns_m=self.config['gripper']['aperture_mode']['master_D_ns_m'],
                effective_master_effort_cap_n=self.config['gripper']['hardware_master_effort_cap_n'],
                hardware_master_effort_cap_n=self.config['gripper']['hardware_master_effort_cap_n'])
        return result

    def _submit_arm_reference(self,previous_reference):
        self.qvel=(self.qref-previous_reference)/self.dt
        self.robot.set_joint_position_target(self.qref[None],joint_ids=self.arm_ids)
        self.robot.set_joint_velocity_target(self.qvel[None],joint_ids=self.arm_ids)

    def braking_required(self):return bool((self.qvel.abs()>1e-7).any())

    def begin_stop(self):
        from .v3_stop import begin_stop
        begin_stop(self)

    def _save_manifest(self):
        import os
        p=Path(os.environ['JOINT8_PIPELINE_OUTPUT'])/'v3-effective-robot.json'
        p.write_text(json.dumps(dict(protocol=self.config['architecture']['profile_id'],configuration=config_identity(),dynamic_arm=True,dynamic_fingers=True,
            single_master_mimic=True,gravity_disabled_on_robot=True,native_drive=self.drive_snapshot(),
            TCP_offset_m=self.offset,control_dt_s=self.dt,force_controller='CommonForceServo',
            reaction_apply_calls=self._reaction_calls,robot_state_write_attempts=self._state_write_attempts,
            control_step=self.read().control_step,physical_qualification_passed=False),indent=2))

    def step(self):
        super().step()
        from .v3_feedback import native_solve_health,CommonRobotFault
        self.native_feedback_health=native_solve_health(self.task)
        error=abs(float(self.robot.root_physx_view.get_dof_positions()[0,self.finger_ids[0]]-
                        self.robot.root_physx_view.get_dof_positions()[0,self.finger_ids[1]]))
        if error>.0001:raise CommonRobotFault('physical_mimic_synchronization',dict(error_m=error,limit_m=.0001,control_step=self.read().control_step))
        if self.steps%30==0:self._save_manifest()


def from_task(task,**ignored_legacy_options):
    existing=getattr(task,'_v3_backend',None)
    if existing is not None:return existing
    from sim.tcp import HAND_TO_GRASP_CENTRE_M
    rm=task._robot_manager
    backend=CommonFrankaBackend(task=task,robot=rm.robot,arm_ids=rm._arm_ids,finger_ids=rm._gripper_ids,
        hand_body_id=rm._body_idx,jacobian_body_id=rm._jacobi_body_idx,tcp_offset_m=HAND_TO_GRASP_CENTRE_M,
        dt_s=float(task.physics_dt*task.cfg.decimation),step_callback=lambda:task._step(is_save=False),
        state_callback=lambda:(int(task.step_count),float(task.step_count)*float(task.physics_dt*task.cfg.decimation)),
        physical_actuators=ignored_legacy_options.get('physical_actuators'))
    task._v3_backend=backend
    return backend
