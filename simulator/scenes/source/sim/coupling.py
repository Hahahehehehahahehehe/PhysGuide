"""Staggered PhysX/UIPC coupling, derived from the frozen solver's energies.

No object pose enters the actuator. Reaction forces are applied on the following
physics step; this is an explicit partitioned bridge, not a monolithic solver.
"""
import numpy as np


def disable_native_collisions(stage, root_pattern):
    """UIPC-owned geometry must not also be a PhysX static collider."""
    import re
    from pxr import Usd, UsdPhysics
    roots = [p for p in stage.Traverse() if re.fullmatch(root_pattern, str(p.GetPath()))]
    if not roots:
        raise RuntimeError('UIPC object root not found: ' + root_pattern)
    rows = []
    for root in roots:
        for prim in Usd.PrimRange(root):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                attr = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr()
                before = attr.Get()
                attr.Set(False)
                rows.append({'prim': str(prim.GetPath()), 'before': before, 'after': attr.Get()})
    return rows


def attachment_reaction(positions, aims, masses, strength, dt):
    # UIPC SoftPositionConstraint: E_scaled = .5*s*m*||x-aim||^2.
    # E_scaled is dt^2 times physical energy. Reaction on the anchor has + sign.
    return (np.asarray(positions) - np.asarray(aims)) * (
        np.asarray(masses).reshape(-1, 1) * np.asarray(strength).reshape(-1, 1) / dt**2)


def reduce_wrench(points, forces, com):
    return forces.sum(axis=0), np.cross(points - com, forces).sum(axis=0)


class ReactionBridge:
    def __init__(self, task):
        self.task, self.robot = task, task._robot_manager.robot
        self.dt = float(task.cfg.sim.dt)
        self.pads = list(task._tactile_manager.tactiles.values())
        self.body_ids, self.mass, self.strength = [], [], []
        for pad in self.pads:
            self.body_ids.append(int(pad.attachment.rigid_body_id[0]))
            geo, rest = task.uipc_sim.scene.geometries().find(pad.gelpad.obj_id)
            geo, rest = geo.geometry(), rest.geometry()
            volumes = np.asarray(rest.vertices().find('volume').view()).reshape(-1).copy()
            rho = geo.vertices().find('mass_density')
            if rho is None:
                rho = geo.meta().find('mass_density')
            masses = volumes * np.asarray(rho.view()).reshape(-1)
            ids = np.asarray(pad.attachment.attachment_points_idx, dtype=int).reshape(-1)
            self.mass.append(masses[ids])
            self.strength.append(np.asarray(geo.vertices().find('strength_ratio').view()).reshape(-1)[ids].copy())
        if len(set(self.body_ids)) != len(self.body_ids):
            raise RuntimeError('Reaction bridge requires distinct finger bodies')
        self.pending_forces = np.zeros((1, len(self.pads), 3))
        self.pending_torques = np.zeros_like(self.pending_forces)
        self.last = {}

    def apply(self):
        import torch
        from isaaclab.utils.math import quat_apply_inverse
        # Explicit conversion avoids ambiguity between global and body-local
        # wrench APIs. Joint response is checked by private force-pulse controls.
        quat = self.robot.data.body_link_quat_w[:, self.body_ids]
        forces = torch.as_tensor(self.pending_forces, dtype=torch.float32, device=self.task.device)
        torques = torch.as_tensor(self.pending_torques, dtype=torch.float32, device=self.task.device)
        self.robot.set_external_force_and_torque(
            quat_apply_inverse(quat, forces), quat_apply_inverse(quat, torques),
            body_ids=self.body_ids, is_global=False)

    def retrieve(self):
        coms = self.robot.data.body_com_pos_w[0].detach().cpu().numpy()
        idx, grad = self.task.uipc_sim.get_contact_gradient()
        offsets = self.task.uipc_sim._system_vertex_offsets['uipc::backend::cuda::GlobalVertexManager']
        jacobians = self.robot.root_physx_view.get_jacobians()[0]
        result = {}
        for i, pad in enumerate(self.pads):
            geometry = pad.gelpad.geo_slot_list[0].geometry()
            nodes = np.asarray(geometry.positions().view()).reshape(-1, 3)
            ids = np.asarray(pad.attachment.attachment_points_idx, dtype=int).reshape(-1)
            # Read the aim used by the completed solve, not a future callback.
            aims = np.asarray(geometry.vertices().find('aim_position').view()).reshape(-1, 3)[ids]
            reaction = attachment_reaction(nodes[ids], aims, self.mass[i], self.strength[i], self.dt)
            force, torque = reduce_wrench(aims, reaction, coms[self.body_ids[i]])
            if not np.isfinite(reaction).all() or np.linalg.norm(force) > 2000 or np.linalg.norm(torque) > 200:
                raise RuntimeError('Unstable reaction coupling; abort rather than clamp contact forces')
            self.pending_forces[0, i], self.pending_torques[0, i] = force, torque
            start = int(offsets[pad.gelpad.global_system_id])
            selected = (idx >= start) & (idx < start + len(nodes))
            # Exported contact gradient also contains dt^2 (normal + friction).
            contact = -grad[selected] / self.dt**2
            result[pad.name] = {'body_id': self.body_ids[i],
                'body_position_world_m': self.robot.data.body_link_pos_w[0, self.body_ids[i]].tolist(),
                'body_quaternion_wxyz': self.robot.data.body_link_quat_w[0, self.body_ids[i]].tolist(),
                'finger_reaction_generalized_N': (jacobians[self.body_ids[i]-1, :3, self.task._robot_manager._gripper_ids].T @
                    __import__('torch').as_tensor(force, dtype=jacobians.dtype, device=self.task.device)).tolist(),
                'attachment_force_world_N': force.tolist(),
                'attachment_torque_world_Nm': torque.tolist(),
                'contact_force_world_N': contact.sum(axis=0).tolist(),
                'contact_force_norm_N': float(np.linalg.norm(contact.sum(axis=0))),
                'contact_vertices': int(selected.sum()),
                'max_attachment_error_m': float(np.linalg.norm(nodes[ids]-aims, axis=1).max())}
        self.last = result

    def metadata(self):
        return {'mode': 'soft_attachment_reaction_to_PhysX', 'reaction_delay_steps': 1,
                'reaction_delay_s': self.dt,
                'control_dt_s': self.dt*self.task.cfg.decimation,
                'physics_substeps_per_control_step': self.task.cfg.decimation,
                'force_conversion': 'scaled energy gradient / physics_dt^2',
                'application_frame': 'explicit world-to-body-local conversion, moment about body COM',
                'physics_dt_s': self.dt, 'force_clamping': False,
                'newton_velocity_tol_m_s': float(self.task.uipc_sim.cfg.newton.velocity_tol),
                'pcg_tolerance_rate': float(self.task.uipc_sim.cfg.linear_system.tol_rate),
                'friction_regularization_velocity_m_s': float(self.task.uipc_sim.cfg.contact.eps_velocity),
                'gripper_command_speed_m_s': .02,
                'native_gripper_velocity_limit_m_s': .2,
                'attachment_node_lumped_mass_kg': [float(m.sum()) for m in self.mass],
                'attachment_total_stiffness_N_m': [float((m*s).sum()/self.dt**2)
                                                  for m,s in zip(self.mass,self.strength)],
                'validation': 'requires independent dynamic controls'}
