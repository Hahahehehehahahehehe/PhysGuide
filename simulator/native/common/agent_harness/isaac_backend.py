"""Franka-only motor adapter. Imports no task controller or task property."""
import math

from .geometry import rotate
from .runtime import RobotState


class IsaacFrankaBackend:
    """Bind a reset environment, retaining its declared dynamics and sensors.

    The caller owns setup/scoring and supplies one physical control-tick callback.
    No grasp, release, force-hold, alignment or recovery policy is invoked here.
    """
    def __init__(self, *, robot, arm_ids, finger_ids, hand_body_id,
                 jacobian_body_id, tcp_offset_m, dt_s, step_callback,
                 state_callback=None, normal_force_callback=None,
                 joint_speed_rad_s=1.5, joint_acceleration_rad_s2=10.):
        import torch
        self.robot = robot
        self.arm_ids = list(map(int, arm_ids))
        self.finger_ids = list(map(int, finger_ids))
        self.hand_body_id = int(hand_body_id)
        self.jacobian_body_id = int(jacobian_body_id)
        self.offset = tuple(tcp_offset_m)
        self.dt = dt_s
        self.advance = step_callback
        self.clock = state_callback
        self.force_sensor = normal_force_callback
        self.steps = 0
        self.device = robot.device
        self.qref = robot.data.joint_pos[0, self.arm_ids].clone()
        self.qvel = torch.zeros_like(self.qref)
        self.joint_limit = robot.root_physx_view.get_dof_limits()[0].to(self.device)[self.arm_ids]
        self.speed_limit = robot.root_physx_view.get_dof_max_velocities()[0].to(self.device)[self.arm_ids].clamp(max=joint_speed_rad_s)
        self.acceleration = joint_acceleration_rad_s2
        self.finger_stiffness = robot.root_physx_view.get_dof_stiffnesses()[0, self.finger_ids].to(self.device)
        self.finger_velocity_limit = robot.root_physx_view.get_dof_max_velocities()[0, self.finger_ids].to(self.device)
        self.width_target = None

    @classmethod
    def from_task(cls, task, *, normal_force_callback=None):
        from sim.tcp import HAND_TO_GRASP_CENTRE_M
        rm = task._robot_manager
        return cls(robot=rm.robot, arm_ids=rm._arm_ids, finger_ids=rm._gripper_ids,
                   hand_body_id=rm._body_idx, jacobian_body_id=rm._jacobi_body_idx,
                   tcp_offset_m=HAND_TO_GRASP_CENTRE_M,
                   dt_s=float(task.physics_dt*task.cfg.decimation),
                   step_callback=lambda: task._step(is_save=False),
                   state_callback=lambda: (int(task.step_count), float(task.step_count)*float(task.physics_dt*task.cfg.decimation)),
                   normal_force_callback=normal_force_callback)

    def read(self):
        robot = self.robot
        # Native readback avoids the stale FK/partial-joint cache problem.
        link = robot.root_physx_view.get_link_transforms()[0, self.hand_body_id].detach().cpu().tolist()
        q = (link[6], *link[3:6])
        magnitude = math.sqrt(sum(x*x for x in q))
        q = tuple(x/magnitude for x in q)
        offset = rotate(q, self.offset)
        tcp = (*[x+y for x, y in zip(link[:3], offset)], *q)
        joints = robot.root_physx_view.get_dof_positions()[0].detach().cpu().tolist()
        velocities = robot.root_physx_view.get_dof_velocities()[0].detach().cpu().tolist()
        step, seconds = self.clock() if self.clock else (self.steps, self.steps*self.dt)
        signals = {}
        if self.force_sensor:
            signals['normal_force_max_n'] = self.force_sensor()
        return RobotState(step, seconds, tcp, sum(joints[i] for i in self.finger_ids),
                          tuple(joints), tuple(velocities), signals)

    def apply(self, tcp_wxyz, gripper_width_m, linear_velocity, angular_velocity):
        import numpy as np
        import torch
        from isaaclab.utils.math import compute_pose_error
        state = self.read()
        def tensor(v):
            return torch.as_tensor(v, device=self.device, dtype=torch.float32)[None]
        ep, er = compute_pose_error(tensor(state.tcp_wxyz[:3]), tensor(state.tcp_wxyz[3:]),
                                    tensor(tcp_wxyz[:3]), tensor(tcp_wxyz[3:]), rot_error_type='axis_angle')
        jacobian = self.robot.root_physx_view.get_jacobians()[0, self.jacobian_body_id, :6][:, self.arm_ids].clone()
        offset = np.asarray(rotate(state.tcp_wxyz[3:], self.offset))
        x, y, z = offset
        skew = torch.as_tensor([[0., -z, y], [z, 0., -x], [-y, x, 0.]], device=self.device, dtype=jacobian.dtype)
        jacobian[:3] -= skew@jacobian[3:]
        twist = tensor([*linear_velocity, *angular_velocity])[0]+torch.cat((12.*ep[0], 8.*er[0]))
        qv = jacobian.T@torch.linalg.solve(jacobian@jacobian.T+torch.eye(6, device=self.device)*.01**2, twist)
        qv *= min(1., float(torch.min(self.speed_limit/(qv.abs()+1e-9))))
        slew = self.acceleration*self.dt
        delta=qv-self.qvel
        self.qvel += delta*min(1.,slew/(float(delta.abs().max())+1e-9)) if getattr(self,'coupled_slew',False) else delta.clamp(-slew,slew)
        previous_reference=self.qref
        self.qref = (self.qref+self.qvel*self.dt).clamp(self.joint_limit[:, 0]+.005, self.joint_limit[:, 1]-.005)
        self._submit_arm_reference(previous_reference)
        if gripper_width_m is not None:
            self.width_target = gripper_width_m
            self._gripper_reference()

    def _submit_arm_reference(self,previous_reference):
        self.robot.set_joint_position_target(self.qref[None], joint_ids=self.arm_ids)
        self.robot.set_joint_velocity_target(self.qvel[None], joint_ids=self.arm_ids)

    def _gripper_reference(self):
        if self.width_target is not None:
            import torch
            target = torch.full((1, len(self.finger_ids)), self.width_target/len(self.finger_ids), device=self.device)
            actual = self.robot.data.joint_pos[:, self.finger_ids]
            # A K=0 implicit drive needs a position-error velocity reference.
            # This fixed robot-only servo has no force target/contact decision.
            velocity = ((target-actual)*30.).clamp(-self.finger_velocity_limit, self.finger_velocity_limit)
            velocity = torch.where(self.finger_stiffness[None] > 0, torch.zeros_like(velocity), velocity)
            self.robot.set_joint_position_target(target, joint_ids=self.finger_ids)
            self.robot.set_joint_velocity_target(velocity, joint_ids=self.finger_ids)

    def hold(self):
        import torch
        self.qvel.zero_()
        self.robot.set_joint_velocity_target(self.qvel[None], joint_ids=self.arm_ids)
        if self.width_target is None:
            self.robot.set_joint_velocity_target(torch.zeros((1, len(self.finger_ids)), device=self.device), joint_ids=self.finger_ids)
        else:
            self._gripper_reference()

    def step(self):
        self._gripper_reference()
        self.advance()
        self.steps += 1
