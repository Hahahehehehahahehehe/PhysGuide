"""Frozen robot execution boundaries for the v2 Cartesian executor.

No expert controller is imported or invoked. Kinematic boundaries describe the
plant used by a teacher; they do not establish finite-torque feasibility.
"""
from dataclasses import dataclass
import math

from .isaac_backend import IsaacFrankaBackend


@dataclass(frozen=True)
class PlantBoundary:
    arm_mode: str = 'dynamic'
    finger_mode: str = 'dynamic'
    kinematic_velocity: str = 'zero'
    reference: str = 'source/image frozen by the run manifest'
    arm_activate_on_track: bool = False
    native_arm_sync: bool = False
    native_finger_sync: bool = False

    def __post_init__(self):
        if self.arm_mode not in {'dynamic', 'kinematic'} or self.finger_mode not in {'dynamic', 'kinematic'}:
            raise ValueError('Unknown frozen robot boundary')
        if self.kinematic_velocity not in {'zero', 'command'}:
            raise ValueError('Unknown native velocity boundary')
        for name,mode in [('native_arm_sync',self.arm_mode),('native_finger_sync',self.finger_mode)]:
            if type(getattr(self,name)) is not bool or (getattr(self,name) and mode!='kinematic'):
                raise ValueError('Native synchronization requires a declared prescribed robot boundary')


@dataclass(frozen=True)
class RobotControlProfile:
    """Frozen robot capability; never an Agent parameter or task policy."""
    pose_servo: str = 'direct_ik'
    integrated_origin: str = 'tcp'
    joint_speed_rad_s: float = math.inf
    joint_acceleration_rad_s2: float = 9.6
    coupled_slew: bool = True
    initial_reference: str = 'measured'
    pose_velocity_feedforward: bool = True
    independent_pose_rate_memory: bool = False
    rate_origin: str = 'pose'
    native_velocity_reference: str = 'integrator'
    native_hand_pose_readback: bool = False
    stationary_position_noise_floor_m: float = 0.
    stationary_rotation_noise_floor_rad: float = 0.

    def __post_init__(self):
        if self.pose_servo not in {'direct_ik','integrated_twist'} or self.integrated_origin not in {'tcp','hand'}:
            raise ValueError('Unknown frozen Cartesian servo capability')
        if self.initial_reference not in {'measured','current_native_target','measured_on_first_track'}:
            raise ValueError('Unknown robot reference initialization')
        if type(self.pose_velocity_feedforward) is not bool:raise ValueError('Invalid frozen robot feedforward capability')
        if type(self.independent_pose_rate_memory) is not bool or self.rate_origin not in {'tcp','hand','pose'}:raise ValueError('Invalid frozen physical goal memory')
        if self.native_velocity_reference not in {'integrator','position_difference'}:raise ValueError('Invalid native robot velocity reference')
        if type(self.native_hand_pose_readback) is not bool or self.native_hand_pose_readback and (self.pose_servo!='integrated_twist' or self.integrated_origin!='hand'):
            raise ValueError('Native hand pose numerics requires the registered hand-origin tracker')
        if any(not math.isfinite(v) or v<0 for v in [self.stationary_position_noise_floor_m,self.stationary_rotation_noise_floor_rad]):
            raise ValueError('Invalid registered robot numerical noise floor')
        if not self.joint_speed_rad_s>0 or not math.isfinite(self.joint_acceleration_rad_s2) or self.joint_acceleration_rad_s2<=0:
            raise ValueError('Invalid frozen joint capability')


@dataclass(frozen=True)
class ApertureDriveCapability:
    """Position-drive capability selected only by a public grip intent change."""
    stiffness_n_m: tuple
    damping_ns_m: tuple
    effort_limits_n: tuple
    velocity_feedforward: bool = True

    def __post_init__(self):
        for values in (self.stiffness_n_m,self.damping_ns_m,self.effort_limits_n):
            if len(values)!=2 or any(not math.isfinite(x) or x<0 for x in values):
                raise ValueError('Invalid frozen native finger drive capability')


class IntentFrankaBackend(IsaacFrankaBackend):
    def __init__(self, *, boundary=None, control_profile=None, aperture_drive=None, kinematic_force_capability=None, finite_preload_capability=None, pressure_force_capability=None, adaptive_force_capability=None, physical_servo_capability=None, native_finger_slew=None, physical_actuators=None, boundary_before_step=None, jaw_force_callback=None, rate_reference_callback=None, **kwargs):
        self.physical_actuators=physical_actuators
        self.control_profile=control_profile or RobotControlProfile()
        self.physical_servo_capability=physical_servo_capability
        if physical_servo_capability and (self.control_profile.pose_servo!='integrated_twist' or self.control_profile.integrated_origin!='hand'):
            raise ValueError('Registered physical servo requires the hand-origin integrated robot tracker')
        kwargs.setdefault('joint_speed_rad_s',self.control_profile.joint_speed_rad_s)
        kwargs.setdefault('joint_acceleration_rad_s2',self.control_profile.joint_acceleration_rad_s2)
        super().__init__(**kwargs)
        self.boundary = boundary or PlantBoundary()
        if native_finger_slew is not None:
            from .softgel_boundary import NativeFingerSlew
            if type(native_finger_slew) is not NativeFingerSlew or not self.boundary.native_finger_sync:
                raise ValueError('Native aperture rate owner requires the prescribed finger boundary')
        self.native_finger_slew=native_finger_slew
        if self.control_profile.native_velocity_reference=='position_difference' and self.boundary.arm_mode!='kinematic':
            raise ValueError('Reference-difference velocity requires the registered prescribed-arm boundary')
        self.arm_boundary_active=not self.boundary.arm_activate_on_track
        self.refresh_boundary = boundary_before_step
        self.native_drive_snapshot = self.drive_snapshot()
        self.initial_drive_snapshot=self.drive_snapshot()
        self.aperture_drive=aperture_drive;self.aperture_drive_active=False;self.capability_events=[]
        self.jaw_force_callback = jaw_force_callback
        self.force_target = None
        self.force_reference_target=None;self.force_ramp=None
        self.pressure_force_capability=pressure_force_capability
        self.adaptive_force_capability=adaptive_force_capability
        self.force_servo = None
        self.width_velocity_reference = 0.
        self.velocity_goal=False
        self.rate_reference_callback=rate_reference_callback
        self.own_goal_memories={};self.own_goal_memory_kind=None
        self.coupled_slew=self.control_profile.coupled_slew
        self.arm_reference_initialized=self.control_profile.initial_reference!='measured_on_first_track'
        if self.control_profile.initial_reference=='current_native_target':
            self.qref=self.robot.data.joint_pos_target[0,self.arm_ids].clone()
        if jaw_force_callback:
            from .gripper_force import TactileForceServo
            d=self.robot.root_physx_view.get_dof_dampings()[0,self.finger_ids].detach().cpu().tolist()
            self.force_servo=TactileForceServo(dt=self.dt,stiffness=self.finger_stiffness.detach().cpu().tolist(),damping=d,
                finger_kinematic=self.boundary.finger_mode=='kinematic',kinematic_capability=kinematic_force_capability,finite_preload_capability=finite_preload_capability,pressure_capability=pressure_force_capability,adaptive_capability=adaptive_force_capability)
        from .motion_readback import MotionReadback
        self.motion_readback=MotionReadback(self.dt)
        self.motion_readback.capture(self.read())

    @classmethod
    def from_task(cls, task, *, boundary=None, control_profile=None, aperture_drive=None, kinematic_force_capability=None, finite_preload_capability=None, pressure_force_capability=None, adaptive_force_capability=None, physical_servo_capability=None, native_finger_slew=None, physical_actuators=None, normal_force_callback=None, boundary_before_step=None, jaw_force_callback=None, rate_reference_callback=None):
        from sim.tcp import HAND_TO_GRASP_CENTRE_M
        rm = task._robot_manager
        return cls(robot=rm.robot, arm_ids=rm._arm_ids, finger_ids=rm._gripper_ids,
                   hand_body_id=rm._body_idx, jacobian_body_id=rm._jacobi_body_idx,
                   tcp_offset_m=HAND_TO_GRASP_CENTRE_M, dt_s=float(task.physics_dt*task.cfg.decimation),
                   step_callback=lambda: task._step(is_save=False),
                   state_callback=lambda: (int(task.step_count), float(task.step_count)*float(task.physics_dt*task.cfg.decimation)),
                   boundary=boundary, control_profile=control_profile, aperture_drive=aperture_drive, kinematic_force_capability=kinematic_force_capability, finite_preload_capability=finite_preload_capability, pressure_force_capability=pressure_force_capability, adaptive_force_capability=adaptive_force_capability, physical_servo_capability=physical_servo_capability, physical_actuators=physical_actuators, normal_force_callback=normal_force_callback,
                   native_finger_slew=native_finger_slew,boundary_before_step=boundary_before_step,jaw_force_callback=jaw_force_callback,rate_reference_callback=rate_reference_callback)

    def supports_force_intent(self):
        return self.force_servo is not None

    def actuator_catalog(self):
        return self.physical_actuators.catalog() if self.physical_actuators else []

    def set_actuator(self,name,enabled):
        if not self.physical_actuators:raise RuntimeError('No registered physical devices')
        self.physical_actuators.command(name,enabled,self.read().control_step)

    def actuator_status(self,name):
        if not self.physical_actuators:raise RuntimeError('No registered physical devices')
        return self.physical_actuators.status(name)

    def supports_force_ramp(self):return self.supports_force_intent() and self.pressure_force_capability is not None

    def set_gripper_force_target(self, target, *, ramp_s=None):
        if not self.supports_force_intent():raise RuntimeError('Bilateral calibrated tactile force capability unavailable')
        if ramp_s is not None and (self.force_target is None or self.force_reference_target is None):raise RuntimeError('No established physical force reference for ramp')
        if self.aperture_drive_active:
            self._change_finger_drive(self.initial_drive_snapshot,'aperture_to_force_intent')
            self.aperture_drive_active=False
        if self.force_target is None:
            self.force_reference_target=None
            if self.pressure_force_capability:
                from .pressure_force import PressureForceServo
                self.force_servo.pressure_servo=PressureForceServo(self.pressure_force_capability,self.dt)
            if getattr(self,'adaptive_force_capability',None):
                from .adaptive_force import AdaptiveForceServo
                self.force_servo.adaptive_servo=AdaptiveForceServo(self.adaptive_force_capability,self.dt)
            self.force_servo.target=None
            self.force_servo.command_width=(float(self.robot.data.joint_pos_target[0,self.finger_ids].sum())
                if self.force_servo.finite_preload_capability else self.read().gripper_width_m)
        self.force_target=target
        self.width_velocity_reference=0.
        self.force_ramp=None
        if ramp_s is not None:
            from .pressure_force import ForceRamp
            start=self.force_reference_target
            self.force_ramp=ForceRamp(start,target,ramp_s,self.read().time_s)
        else:self.force_reference_target=target
        self.force_servo.set_target(self.force_reference_target if self.force_reference_target is not None else target,self.read().gripper_width_m)
        if self.native_finger_slew:self.native_finger_slew.own_intents.force(target)

    def gripper_force_status(self):
        sample=self.jaw_force_callback()
        now=self.read().time_s
        if now-sample.time_s < -1e-8 or now-sample.time_s>2*self.dt+1e-8:
            raise RuntimeError('Force readback is stale')
        return {'per_jaw_n':list(sample.per_jaw_n),'sample_time_s':sample.time_s,'target_per_jaw_n':self.force_target,
                'reference_per_jaw_n':self.force_reference_target}

    def drive_snapshot(self):
        view = self.robot.root_physx_view
        return {'stiffness': view.get_dof_stiffnesses()[0].detach().cpu().tolist(),
                'damping': view.get_dof_dampings()[0].detach().cpu().tolist(),
                'effort_limits': view.get_dof_max_forces()[0].detach().cpu().tolist(),
                'velocity_limits': view.get_dof_max_velocities()[0].detach().cpu().tolist()}

    def assert_drive_unchanged(self):
        if self.drive_snapshot() != self.native_drive_snapshot:
            raise RuntimeError('Undeclared drive-profile change during public execution')

    def _change_finger_drive(self,requested,reason):
        import torch
        self.assert_drive_unchanged();robot=self.robot;native=robot.root_physx_view
        actuator=robot.actuators.get('panda_hand')
        if actuator is None:raise RuntimeError('Frozen aperture drive requires the declared Franka hand actuator')
        before_q=native.get_dof_positions().clone();before_v=native.get_dof_velocities().clone();before=self.drive_snapshot()
        for field,method in [('stiffness','write_joint_stiffness_to_sim'),('damping','write_joint_damping_to_sim'),('effort_limits','write_joint_effort_limit_to_sim')]:
            values=[requested[field][i] for i in self.finger_ids]
            getattr(robot,method)(torch.as_tensor([values],device=self.device,dtype=torch.float32),joint_ids=self.finger_ids)
        for name in ['panda_hand','panda_hand_follower']:
            if name in robot.actuators:
                robot.actuators[name].stiffness.fill_(max(requested['stiffness'][i] for i in self.finger_ids))
                robot.actuators[name].damping.fill_(max(requested['damping'][i] for i in self.finger_ids))
        actual=self.drive_snapshot()
        if not torch.equal(before_q,native.get_dof_positions()) or not torch.equal(before_v,native.get_dof_velocities()):
            raise RuntimeError('A drive capability transition wrote robot state')
        for field,values in actual.items():
            for i,value in enumerate(values):
                if i not in self.finger_ids and value!=before[field][i]:raise RuntimeError('Finger drive transition changed another joint')
                expected=requested[field][i] if field in {'stiffness','damping','effort_limits'} and i in self.finger_ids else before[field][i]
                expected=float(torch.tensor(expected,dtype=torch.float32))
                if value!=expected:raise RuntimeError('Native drive capability readback mismatch')
        self.native_drive_snapshot=actual
        self.finger_stiffness=native.get_dof_stiffnesses()[0,self.finger_ids].to(self.device)
        if self.force_servo:
            self.force_servo.stiffness=tuple(actual['stiffness'][i] for i in self.finger_ids)
            self.force_servo.damping=tuple(actual['damping'][i] for i in self.finger_ids)
        event=dict(event_type='declared_finger_drive_transition',reason=reason,
            issued_control_step=self.read().control_step,expected_effective_control_step=self.read().control_step+1,
            native_drive=actual,robot_state_written=False,physical_interval_completed=False)
        self.capability_events.append(event)
        self.pending_drive_interval=event

    def _aperture_mode(self):
        if self.force_servo:self.force_servo.kinematic_contact_seen=False
        if self.aperture_drive and self.force_target is not None and not self.aperture_drive_active:
            requested={k:list(v) for k,v in self.native_drive_snapshot.items()}
            for field,values in [('stiffness',self.aperture_drive.stiffness_n_m),('damping',self.aperture_drive.damping_ns_m),('effort_limits',self.aperture_drive.effort_limits_n)]:
                for i,value in zip(self.finger_ids,values):requested[field][i]=value
            self._change_finger_drive(requested,'force_to_aperture_intent');self.aperture_drive_active=True

    def drain_capability_events(self):
        events=self.capability_events;self.capability_events=[];return events

    def synchronize_kinematic_robot(self):
        robot = self.robot
        ids = []
        if self.boundary.arm_mode == 'kinematic' and self.arm_boundary_active and not self.boundary.native_arm_sync:
            ids.extend(self.arm_ids)
        if self.boundary.finger_mode == 'kinematic' and not self.boundary.native_finger_sync:
            ids.extend(self.finger_ids)
        if not ids:
            return
        import torch
        view = robot.root_physx_view
        native_q, native_v = view.get_dof_positions().clone(), view.get_dof_velocities().clone()
        passive = [i for i in range(native_q.shape[-1]) if i not in ids]
        # IsaacLab partial setters serialize a cached full vector. Preserve all
        # passive joints from native readback before either partial write.
        robot.data.joint_pos.copy_(native_q)
        robot.data.joint_vel.copy_(native_v)
        q = robot.data.joint_pos_target[:, ids].clone()
        v = robot.data.joint_vel_target[:, ids].clone()
        if self.boundary.kinematic_velocity == 'zero':
            v.zero_()
        if not bool(torch.isfinite(q).all()) or not bool(torch.isfinite(v).all()):
            raise RuntimeError('Non-finite internally generated IK reference')
        robot.write_joint_position_to_sim(q, joint_ids=ids)
        robot.write_joint_velocity_to_sim(v, joint_ids=ids)
        robot._physics_sim_view.update_articulations_kinematic()
        if passive and (not torch.equal(native_q[:, passive], view.get_dof_positions()[:, passive])
                        or not torch.equal(native_v[:, passive], view.get_dof_velocities()[:, passive])):
            raise RuntimeError('Robot boundary changed a passive joint')

    def apply(self, tcp_wxyz, gripper_width_m, linear_velocity, angular_velocity):
        self.assert_drive_unchanged()
        self._activate_arm_reference()
        self.arm_boundary_active=True
        if gripper_width_m is not None:
            if self.native_finger_slew:self.native_finger_slew.own_intents.aperture(gripper_width_m,self.read().gripper_width_m)
            self._aperture_mode();self.force_target=None
        if not self.control_profile.pose_velocity_feedforward and not self.velocity_goal:
            # Some frozen pose trackers prescribe moving poses but submit no
            # twist feedforward. Planning derivatives are not native driver
            # commands in that plant. The Agent cannot select this profile.
            linear_velocity=angular_velocity=(0.,0.,0.)
        compliance=getattr(self,'contact_compliance',None)
        if compliance is not None:
            tcp_wxyz=compliance.reference(tcp_wxyz,force_goal_n=self.force_target,now=self.read().time_s)
        if self.velocity_goal or self.control_profile.pose_servo=='integrated_twist':
            origin=(self.control_profile.rate_origin if self.velocity_goal and self.control_profile.rate_origin!='pose' else self.control_profile.integrated_origin)
            if origin=='hand':
                self._integrated_hand_reference(tcp_wxyz,linear_velocity,angular_velocity)
                if gripper_width_m is not None:self.width_target=gripper_width_m
                self._gripper_reference()
            else:super().apply(tcp_wxyz, gripper_width_m, linear_velocity, angular_velocity)
        else:
            self._pose_reference(tcp_wxyz,linear_velocity,angular_velocity)
            if gripper_width_m is not None:self.width_target=gripper_width_m
            self._gripper_reference()
        self.synchronize_kinematic_robot()

    def _activate_arm_reference(self):
        if not self.arm_reference_initialized:
            import torch
            self.qref=self.robot.root_physx_view.get_dof_positions()[0,self.arm_ids].clone()
            self.qvel=torch.zeros_like(self.qref)
            self.arm_reference_initialized=True

    def set_tcp_velocity_goal(self,enabled):
        if self.control_profile.independent_pose_rate_memory:
            kind='velocity' if enabled else 'pose'
            if kind!=self.own_goal_memory_kind:
                if self.own_goal_memory_kind is not None:
                    self.own_goal_memories[self.own_goal_memory_kind]=(self.qref.clone(),self.qvel.clone(),self.arm_reference_initialized)
                if kind in self.own_goal_memories:
                    self.qref,self.qvel,self.arm_reference_initialized=self.own_goal_memories[kind]
                else:self.arm_reference_initialized=False
                self.own_goal_memory_kind=kind
        elif enabled and not self.velocity_goal and self.control_profile.pose_servo!='integrated_twist':
            # A new physical velocity goal starts from current proprioception,
            # rather than inheriting a former position-servo reference offset.
            import torch
            self.qref=self.robot.root_physx_view.get_dof_positions()[0,self.arm_ids].clone()
            self.qvel=torch.zeros_like(self.qref)
        self.velocity_goal=enabled

    def _submit_arm_reference(self,previous_reference):
        if self.velocity_goal and self.rate_reference_callback is not None:
            self.rate_reference_callback(previous_reference,self.qvel,self.dt)
        elif self.control_profile.native_velocity_reference=='position_difference':
            current=self.robot.root_physx_view.get_dof_positions()[0,self.arm_ids].clone()
            velocity=(self.qref-current)/self.dt
            self.robot.set_joint_position_target(self.qref[None],joint_ids=self.arm_ids)
            self.robot.set_joint_velocity_target(velocity[None],joint_ids=self.arm_ids)
        else:super()._submit_arm_reference(previous_reference)

    def _integrated_hand_reference(self,pose,linear,angular):
        """Robot-proprioceptive DLS with a fixed hand-origin Jacobian."""
        import torch
        from isaaclab.utils.math import compute_pose_error
        from .geometry import rotate
        from .v2_planner import cross
        if self.control_profile.native_hand_pose_readback:
            import numpy as np
            from transforms3d.quaternions import quat2mat
            native=self.robot.root_physx_view.get_link_transforms()[0,self.hand_body_id].detach().cpu().numpy()
            hand=native[:3];actual_q=native[[6,3,4,5]]
            target=np.asarray(pose[:3])-quat2mat(np.asarray(pose[3:]))@np.asarray(self.offset)
            # The native Pose path forms this lever by subtraction, then
            # converts to float32. Preserve its rounding, not a TCP round trip.
            desired_offset=np.asarray(pose[:3])-target
        else:
            actual=self.read();offset=rotate(actual.tcp_wxyz[3:],self.offset);desired_offset=rotate(pose[3:],self.offset)
            hand=[x-y for x,y in zip(actual.tcp_wxyz[:3],offset)];target=[x-y for x,y in zip(pose[:3],desired_offset)]
            actual_q=actual.tcp_wxyz[3:]
        tensor=lambda x:torch.as_tensor(x,device=self.device,dtype=torch.float32)[None]
        ep,er=compute_pose_error(tensor(hand),tensor(actual_q),tensor(target),tensor(pose[3:]),rot_error_type='axis_angle')
        # Re-solving an already satisfied, stationary prescribed pose can
        # integrate float32 FK/quaternion roundoff into motor jitter. Retain
        # the actual robot reference within a registered numerical noise floor.
        # Moving targets, finite dynamic plants and reference deceleration
        # still use the original DLS/speed/acceleration path below.
        profile=self.control_profile
        if (self.boundary.arm_mode=='kinematic' and profile.stationary_position_noise_floor_m>0 and
            not any(abs(v)>1e-12 for v in [*linear,*angular]) and float(self.qvel.abs().max())<1e-6 and
            float(torch.linalg.vector_norm(ep))<=profile.stationary_position_noise_floor_m and
            float(torch.linalg.vector_norm(er))<=profile.stationary_rotation_noise_floor_rad):
            self.qref=self.robot.root_physx_view.get_dof_positions()[0,self.arm_ids].clone()
            self.qvel.zero_();self.robot.set_joint_position_target(self.qref[None],joint_ids=self.arm_ids)
            self.robot.set_joint_velocity_target(self.qvel[None],joint_ids=self.arm_ids)
            return
        calibration=(self.physical_servo_capability.select(pose,linear,angular,force_goal_n=self.force_target)
                     if self.physical_servo_capability else None)
        position_gain=calibration.position_gain_s_inv if calibration else 12.
        rotation_gain=calibration.rotation_gain_s_inv if calibration else 8.
        hand_velocity=[x-y for x,y in zip(linear,cross(angular,desired_offset))]
        twist=tensor([*hand_velocity,*angular])[0]+torch.cat((position_gain*ep[0],rotation_gain*er[0]))
        j=self.robot.root_physx_view.get_jacobians()[0,self.jacobian_body_id,:6][:,self.arm_ids]
        qv=j.T@torch.linalg.solve(j@j.T+torch.eye(6,device=self.device)*.01**2,twist)
        qv*=min(1.,float(torch.min(self.speed_limit/(qv.abs()+1e-9))))
        delta=qv-self.qvel;slew=(calibration.joint_acceleration_rad_s2 if calibration else self.acceleration)*self.dt
        self.qvel+=delta*min(1.,slew/(float(delta.abs().max())+1e-9)) if self.coupled_slew else delta.clamp(-slew,slew)
        previous_reference=self.qref
        self.qref=(self.qref+self.qvel*self.dt).clamp(self.joint_limit[:,0]+.005,self.joint_limit[:,1]-.005)
        self._submit_arm_reference(previous_reference)

    def _pose_reference(self,pose,linear,angular):
        import torch
        from isaaclab.utils.math import compute_pose_error
        from .geometry import rotate
        state=self.read();actual_offset=rotate(state.tcp_wxyz[3:],self.offset);target_offset=rotate(pose[3:],self.offset)
        actual_hand=[x-y for x,y in zip(state.tcp_wxyz[:3],actual_offset)]
        target_hand=[x-y for x,y in zip(pose[:3],target_offset)]
        tensor=lambda v:torch.as_tensor(v,device=self.device,dtype=torch.float32)[None]
        ep,er=compute_pose_error(tensor(actual_hand),tensor(state.tcp_wxyz[3:]),tensor(target_hand),tensor(pose[3:]),rot_error_type='axis_angle')
        j=self.robot.root_physx_view.get_jacobians()[0,self.jacobian_body_id,:6][:,self.arm_ids]
        reg=torch.eye(6,device=self.device)*.002**2
        dq=j.T@torch.linalg.solve(j@j.T+reg,torch.cat((ep[0],er[0])))
        step=self.speed_limit*self.dt if self.boundary.arm_mode=='kinematic' else torch.full_like(dq,.025)
        actual=self.robot.root_physx_view.get_dof_positions()[0,self.arm_ids]
        self.qref=(actual+dq.clamp(-step,step)).clamp(self.joint_limit[:,0]+.005,self.joint_limit[:,1]-.005)
        from .v2_planner import cross
        hand_v=[v-c for v,c in zip(linear,cross(angular,target_offset))]
        qv=j.T@torch.linalg.solve(j@j.T+reg,tensor([*hand_v,*angular])[0])
        qv*=min(1.,float(torch.min(self.speed_limit/(qv.abs()+1e-9))))
        if self.boundary.arm_mode=='kinematic':qv.zero_()
        self.qvel=qv
        self.robot.set_joint_position_target(self.qref[None],joint_ids=self.arm_ids)
        self.robot.set_joint_velocity_target(self.qvel[None],joint_ids=self.arm_ids)

    def apply_gripper(self, width):
        """Grip-only intent preserves the existing arm motor reference."""
        self.assert_drive_unchanged()
        if width is not None:
            if self.native_finger_slew:self.native_finger_slew.own_intents.aperture(width,self.read().gripper_width_m)
            self._aperture_mode()
            self.force_target=None;self.width_target=width
        self._gripper_reference()
        self.synchronize_kinematic_robot()

    def set_gripper_velocity_reference(self,velocity):
        self.width_velocity_reference=velocity

    def native_force_reference(self):
        """Registered native-contact update; no task/object policy inputs."""
        if self.force_target is not None:self._gripper_reference(native_boundary=True)

    def _gripper_reference(self,*,native_boundary=False):
        if self.force_target is not None and getattr(self,'force_at_native_boundary',False) and not native_boundary:
            return
        if getattr(self,'force_target',None) is None:
            if getattr(self,'boundary',None) and self.boundary.finger_mode=='kinematic' and self.width_target is not None:
                import torch
                actual=self.robot.root_physx_view.get_dof_positions()[:,self.finger_ids]
                desired=torch.full_like(actual,self.width_target/2)
                step=self.finger_velocity_limit[None]*self.dt
                target=actual+(desired-actual).clamp(-step,step)
                self.robot.set_joint_position_target(target,joint_ids=self.finger_ids)
                self.robot.set_joint_velocity_target(torch.zeros_like(target),joint_ids=self.finger_ids)
                return
            if self.width_target is not None:
                import torch
                target=torch.full((1,len(self.finger_ids)),self.width_target/2,device=self.device)
                actual=self.robot.data.joint_pos[:,self.finger_ids]
                velocity=((target-actual)*30.+self.width_velocity_reference/2).clamp(-self.finger_velocity_limit,self.finger_velocity_limit)
                pd_velocity=torch.full_like(velocity,self.width_velocity_reference/2).clamp(-self.finger_velocity_limit,self.finger_velocity_limit) if self.aperture_drive_active and self.aperture_drive.velocity_feedforward else torch.zeros_like(velocity)
                velocity=torch.where(self.finger_stiffness[None]>0,pd_velocity,velocity)
                self.robot.set_joint_position_target(target,joint_ids=self.finger_ids)
                self.robot.set_joint_velocity_target(velocity,joint_ids=self.finger_ids)
                return
            return super()._gripper_reference()
        import torch
        if self.force_ramp:
            self.force_reference_target=self.force_ramp.at(self.read().time_s+self.dt)
            self.force_servo.set_target(self.force_reference_target,self.read().gripper_width_m)
        if self.pressure_force_capability:
            calibrated=self.pressure_force_capability.drive(self.force_reference_target)
            requested={k:list(v) for k,v in self.native_drive_snapshot.items()};changed=False
            for field,value in calibrated.items():
                rounded=float(torch.tensor(value,dtype=torch.float32))
                for i in self.finger_ids:
                    requested[field][i]=rounded;changed=changed or rounded!=self.native_drive_snapshot[field][i]
            if changed:self._change_finger_drive(requested,'continuous_actual_force_calibration')
        native_position=self.robot.root_physx_view.get_dof_positions()[0,self.finger_ids]
        actual=native_position.detach().cpu().tolist();native_width=None
        if self.force_servo.finite_preload_capability or self.pressure_force_capability or getattr(self,'adaptive_force_capability',None) or self.force_servo.kinematic_capability:
            # Mean in the native dtype, matching the frozen finite driver.
            # Neither positions nor targets come from an external replay tape.
            actual=(float(native_position.mean()),)*2
            native_width=(2*float(native_position.mean()) if self.force_servo.kinematic_capability and not native_boundary else
                          2*float(self.robot.data.joint_pos_target[0,self.finger_ids].mean()))
            # At the post-contact native barrier PhysX may have displaced the
            # joints since the last prescribed write. The original kinematic
            # force owner integrates its last committed float32 reference,
            # not that transient drift. commit_bounded_native_target makes
            # this robot's target the completed boundary reference, without
            # importing a teacher state, private q history or shadow tape.
        q,v=self.force_servo.reference(actual,self.jaw_force_callback(),maximum_finger_open_m=.04,
            now=self.read().time_s,native_reference_width=native_width)
        target=torch.as_tensor([q],device=self.device,dtype=torch.float32)
        # The declared native finger owner prescribes aperture and zero
        # physical joint-velocity reference; its bounded displacement is
        # distinct from a native velocity-drive command.
        velocity=(torch.zeros_like(target) if self.boundary.native_finger_sync else
                  torch.as_tensor([v],device=self.device,dtype=torch.float32))
        self.robot.set_joint_position_target(target,joint_ids=self.finger_ids)
        self.robot.set_joint_velocity_target(velocity,joint_ids=self.finger_ids)

    def step(self):
        self.assert_drive_unchanged()
        compliance=getattr(self,'contact_compliance',None)
        if compliance is not None:compliance.passive_interval(self.read().time_s)
        self._gripper_reference()
        self.synchronize_kinematic_robot()
        if self.refresh_boundary and ((self.boundary.arm_mode=='kinematic' and self.arm_boundary_active) or self.boundary.finger_mode=='kinematic'):
            # Explicit robot/gel backing geometry refresh, never an expert
            # callback that chooses grip, hole, release or insertion commands.
            self.refresh_boundary()
        self.advance()
        self.synchronize_kinematic_robot()
        event=getattr(self,'pending_drive_interval',None)
        if event:
            self.assert_drive_unchanged()
            if self.read().control_step!=event['expected_effective_control_step']:raise RuntimeError('Native drive transition physical interval mismatch')
            self.capability_events.append(dict(event,event_type='native_drive_completed_interval',
                physical_interval_completed=True,effective_control_step=self.read().control_step))
            self.pending_drive_interval=None
        if self.physical_actuators:self.physical_actuators.after_step(self.read().control_step)
        self.steps += 1
        self.motion_readback.capture(self.read())

    def hold(self):
        # This sets a stationary reference; native finite drives supply physical
        # damping. Kinematic stop/braking equivalence needs physical validation.
        self.width_velocity_reference=0.
        super().hold()
        self.synchronize_kinematic_robot()

    def braking_required(self):
        # Finite dynamic motors brake through their original torque-limited
        # native drive after a stationary reference is submitted. Extra
        # prescribed joint-motion ticks would change the requested timeline.
        if self.boundary.arm_mode=='dynamic' or not self.arm_boundary_active:return False
        return bool((self.qvel.abs() > 1e-7).any())

    def physical_stop_status(self):
        """Measured native motion, separate from a zero velocity reference."""
        return self.motion_readback.stopped(self.read(),self.arm_ids,self.finger_ids)

    def brake_tick(self):
        """One bounded joint-reference deceleration tick, entirely internal."""
        import torch
        change = self.acceleration*self.dt
        self.qvel -= self.qvel.clamp(-change, change)
        self.qref = (self.qref+self.qvel*self.dt).clamp(self.joint_limit[:, 0]+.005, self.joint_limit[:, 1]-.005)
        self.robot.set_joint_position_target(self.qref[None], joint_ids=self.arm_ids)
        self.robot.set_joint_velocity_target(self.qvel[None], joint_ids=self.arm_ids)
        self.step()


class PublicRobotRecorder:
    """Read-only robot demonstration capture; no object or command tape fields."""
    def __init__(self, backend, directory):
        from pathlib import Path
        self.backend = backend
        self.path = Path(directory)/'public-robot-observations.jsonl'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open('x', encoding='utf8')
        self.last_step = None
        self.rows = 0

    def capture(self):
        import json
        state = self.backend.read()
        if self.last_step == state.control_step:
            return
        if self.last_step is not None and state.control_step != self.last_step+1:
            raise RuntimeError('Public robot demonstration clock gap')
        row = {'control_step': state.control_step, 'time_s': state.time_s,
               'tcp_wxyz': list(state.tcp_wxyz), 'gripper_width_m': state.gripper_width_m}
        self.stream.write(json.dumps(row, allow_nan=False)+'\n')
        self.stream.flush()
        self.last_step = state.control_step
        self.rows += 1

    def close(self):
        self.stream.close()
