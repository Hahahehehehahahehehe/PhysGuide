"""Real Franka/gel/rotor partitioned coupling, with no shaft launch motor.

PhysX owns the rotor's mass, inertia and revolute constraint. UIPC owns gel
deformation and contact. A constrained UIPC handle proxy follows the completed
native rotor pose; UIPC is explicitly advanced before the next PhysX integration.
Its contact wrench and gel attachment reactions return to actual native bodies. This is an
explicit partitioned solver, not a weld, state replay or monolithic solver.
"""
import math
import time
from pathlib import Path
import numpy as np

from core.sim.univtac_task import PilotTask, TaskCfg
from inertia_turntable.model import brake_torque, unwrap_angle


class TurntableArmTask(PilotTask):
    def __init__(self, cfg, settings, output_dir, **kwargs):
        self.settings = dict(settings)
        self.output_dir = Path(output_dir)
        self.phase = 'initializing'
        self.control_command = {}
        self.pending_handle_force = np.zeros(3)
        self.pending_handle_torque = np.zeros(3)
        self.contact_record = {}
        self.rotor_angle = self.previous_raw_angle = 0.
        self.physics_trace = []
        self.substep_rows = []
        self.rotor_wheel_id = None
        self.proxy_target = np.eye(4)
        self.proxy_callback_errors = []
        from inertia_turntable.runtime_profile import RuntimeProfile
        self.runtime_profile = RuntimeProfile()
        from balance.workcell import configure_lighting
        configure_lighting(cfg)
        requested_hz = 1/self.settings['physics_dt_s']
        hz = round(requested_hz)
        if abs(hz-requested_hz) > 1e-8:
            raise ValueError('Native physics frequency must be an exact integer')
        super().__init__(cfg, density_multiplier=1., coupling_physics_hz=hz, **kwargs)

    def load_robot_and_sensors(self, cfg):
        cfg = super().load_robot_and_sensors(cfg)
        cfg.uipc_sim.logger_level = 'Error'
        cfg.uipc_sim.contact.eps_velocity = self.settings['contact_eps_velocity_m_s']
        cfg.uipc_sim.newton.velocity_tol = self.settings['newton_velocity_tol_m_s']
        cfg.uipc_sim.linear_system.tol_rate = self.settings['pcg_tolerance_rate']
        cfg.robot.robot.spawn.articulation_props.sleep_threshold = 0.
        cfg.robot.robot.spawn.articulation_props.stabilization_threshold = 0.
        return cfg

    def create_actors(self):
        import omni.usd
        from pxr import UsdGeom, UsdPhysics, PhysxSchema, Gf
        from isaaclab.assets import Articulation, ArticulationCfg
        from isaaclab.actuators import ImplicitActuatorCfg
        from envs.utils.transforms import Pose
        from tacex_uipc import UipcObjectCfg
        from sim.coupling import disable_native_collisions
        from friction.assets import write_cuboid
        from inertia_turntable.scene import author_rotor, material, cylinder
        s = self.settings; stage = omni.usd.get_context().get_stage()
        self.rotor_path = '/World/InertiaRotor'
        self.mass_design = author_rotor(stage, s, self.rotor_path, s['rotor_world_center_m'], s['ballast_offset_m'])
        fixed = stage.GetPrimAtPath(self.rotor_path+'/FixedBase')
        PhysxSchema.PhysxArticulationAPI(fixed).CreateSolverVelocityIterationCountAttr(0)
        cfg = ArticulationCfg(prim_path=self.rotor_path, spawn=None, actuators={'bearing': ImplicitActuatorCfg(
            joint_names_expr=['ShaftJoint'], stiffness=0., damping=0., effort_limit_sim=2., velocity_limit_sim=20., armature=0., friction=0.)})
        self.rotor = Articulation(cfg)
        self.scene.articulations['inertia_rotor'] = self.rotor
        self.initial_wheel_pose = np.eye(4)
        self.initial_wheel_pose[:3, 3] = s['rotor_world_center_m']
        asset = self.output_dir/'assets/handle-contact-proxy.usda'
        write_cuboid(asset, s['handle_size_m'], (.98, .43, .055))
        center = np.asarray(s['rotor_world_center_m'])+[0, -s['handle_radius_m'], s['handle_center_z_m']]
        self.can = self.handle = self._actor_manager.add_from_usd_file(name='handle_contact_proxy', asset_path=str(asset),
            pose=Pose(center, [1, 0, 0, 0]), constitution_cfg=UipcObjectCfg.AffineBodyConstitutionCfg(kinematic=False),
            density=s['handle_mass_kg']/np.prod(s['handle_size_m']))
        self.handle._set_pose_animate = self._animate_handle
        self.uipc_collision_ownership.extend(disable_native_collisions(stage, self.handle.cfg.prim_path))
        # The native handle supplies rendering; the proxy exists only for contact.
        UsdGeom.Imageable(stage.GetPrimAtPath(self.handle.cfg.prim_path.replace('env_.*', 'env_0'))).MakeInvisible()
        self._create_guard_proxy(stage)
        from balance.workcell import install_workcell
        s['support_center_xy_m'] = s['rotor_world_center_m'][:2]
        self.workcell = install_workcell(stage, self)
        UsdGeom.Imageable(stage.GetPrimAtPath('/World/BalanceLab/SupportFoot')).MakeInvisible()
        foot = material(stage, '/World/InertiaStandMaterial', (.42, .47, .5))
        z = s['rotor_world_center_m'][2]
        cylinder(stage, '/World/InertiaStand', (center[0], s['rotor_world_center_m'][1], (z-.02+self.cfg.uipc_sim.ground_height)/2),
                 .048, z-.02-self.cfg.uipc_sim.ground_height, foot, True)

    def _create_guard_proxy(self, stage):
        """The hood has matching native and UIPC collision meshes for pad contact."""
        from pxr import Usd, UsdGeom
        from envs.utils.transforms import Pose
        from tacex_uipc import UipcObjectCfg
        from balance.geometry import write_mesh, surface_faces
        from friction.assets import cuboid_mesh
        from sim.coupling import disable_native_collisions
        _, box_tets, _ = cuboid_mesh([1, 1, 1])
        points, tets = [], []
        for prim in Usd.PrimRange(stage.GetPrimAtPath(self.rotor_path+'/Guard')):
            if prim.IsA(UsdGeom.Mesh) and any(v in prim.GetName() for v in ('Roof', 'Wall')):
                p = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
                tets.extend((box_tets+len(points)).tolist()); points.extend(p.tolist())
        p, t = np.asarray(points), np.asarray(tets, dtype=np.int32)
        v = p[t]; det = np.linalg.det(np.stack([v[:, 1]-v[:, 0], v[:, 2]-v[:, 0], v[:, 3]-v[:, 0]], axis=-1))
        t[det < 0, 1:3] = t[det < 0, 2:0:-1]
        asset = self.output_dir/'assets/guard-contact-proxy.usda'
        write_mesh(asset, p, t, surface_faces(t), (.65, .8, .85))
        self.guard_proxy = self._actor_manager.add_from_usd_file(name='guard_contact_proxy', asset_path=str(asset),
            pose=Pose([0, 0, 0], [1, 0, 0, 0]), constitution_cfg=UipcObjectCfg.AffineBodyConstitutionCfg(kinematic=True), density=1000.)
        self.uipc_collision_ownership.extend(disable_native_collisions(stage, self.guard_proxy.cfg.prim_path))
        UsdGeom.Imageable(stage.GetPrimAtPath(self.guard_proxy.cfg.prim_path.replace('env_.*', 'env_0'))).MakeInvisible()

    def native_wheel_matrix(self):
        from transforms3d.quaternions import quat2mat
        if self.rotor_wheel_id is None:
            self.rotor_wheel_id = self.rotor.body_names.index('Wheel')
        pose = self.rotor.root_physx_view.get_link_transforms()[0, self.rotor_wheel_id].cpu().numpy()
        m = np.eye(4); m[:3, 3] = pose[:3]
        m[:3, :3] = quat2mat(pose[[6, 3, 4, 5]])
        return m

    def _animate_handle(self, info):
        from uipc import builtin, view
        try:
            observed = self.native_wheel_matrix()
            if getattr(self, 'explicit_coupling', False):
                # End-of-step boundary prediction from measured angular velocity;
                # no control reference or hidden inertia enters this prediction.
                delta = 0.  # Current measured rotor boundary; no explicit one-step velocity extrapolation
                c, s = math.cos(delta), math.sin(delta)
                observed[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])@observed[:3, :3]
            self.proxy_target = observed@np.linalg.inv(self.initial_wheel_pose)
            geo = info.geo_slots()[0].geometry()
            view(geo.instances().find(builtin.is_constrained))[:] = 1
            view(geo.instances().find(builtin.aim_transform))[:] = self.proxy_target[None]
        except Exception:
            import traceback
            self.proxy_callback_errors.append(traceback.format_exc())
            raise

    def _setup_scene(self):
        super()._setup_scene()
        tab = self.uipc_sim.scene.contact_tabular()
        handle, pad, guard = [tab.create(n) for n in ('inertia_handle', 'inertia_gels', 'inertia_guard')]
        handle.apply_to(self.handle.uipc_meshes[0]); guard.apply_to(self.guard_proxy.uipc_meshes[0])
        for tactile in self._tactile_manager.tactiles.values():
            pad.apply_to(tactile.gelpad.uipc_meshes[0])
        resistance = tab.default_model().resistance()
        tab.insert(handle, pad, self.settings['handle_gel_friction'], resistance)
        tab.insert(guard, pad, .2, resistance)
        tab.insert(handle, guard, 0., resistance, enable=False)
        tab.insert(guard, guard, 0., resistance, enable=False)
        setup = self.uipc_sim.setup_sim
        def initialize_aligned():
            import torch
            from uipc import view
            from envs.utils.transforms import estimate_rigid_transform
            robot = self._robot_manager.robot
            q = robot.data.default_joint_pos.clone()
            robot.write_joint_state_to_sim(q, torch.zeros_like(q)); robot.set_joint_position_target(q)
            self.scene.write_data_to_sim(); self.sim.forward(); self.scene.update(dt=self.physics_dt)
            self.gel_alignment = {}
            for name, tactile in self._tactile_manager.tactiles.items():
                gel, attachment = tactile.gelpad, tactile.attachment
                targets = attachment._compute_aim_positions()
                points = np.asarray(gel.geo_slot_list[0].geometry().positions().view()).reshape(-1, 3).copy()
                transform = estimate_rigid_transform(points[attachment.attachment_points_idx], targets)
                moved = points@transform[:3, :3].T+transform[:3, 3]
                error = float(np.linalg.norm(moved[attachment.attachment_points_idx]-targets, axis=1).max())
                if error > 1e-5:
                    raise RuntimeError('Initial gel attachment alignment failed')
                live, rest = self.uipc_sim.scene.geometries().find(gel.obj_id)
                for geometry in (live.geometry(), rest.geometry(), gel.uipc_meshes[0]):
                    view(geometry.positions())[:] = moved.reshape(-1, 3, 1)
                gel.init_vertex_pos = torch.as_tensor(moved, device=self.device, dtype=torch.float64)
                gel.init_world_transform = torch.as_tensor(transform, device=self.device, dtype=torch.float64)@gel.init_world_transform
                gel.update(dt=self.physics_dt)
                self.gel_alignment[name] = dict(max_attachment_error_m=error, initialized_once=True)
            setup()
        self.uipc_sim.setup_sim = initialize_aligned

    def _reset_actors(self):
        if getattr(self, 'episode_initialized', False):
            raise RuntimeError('Fresh scene required; replay/reset is not an execution action')
        self.episode_initialized = True

    def pre_move(self):
        # The worker records its actual finite-PD approach after this open reset.
        pass

    def enable_dynamic_control(self):
        super().enable_dynamic_control()
        # Physics event callbacks do not provide a force-submission barrier.
        # Take ownership of the solve order, advancing UIPC exactly once before
        # Scene.write_data_to_sim and the corresponding PhysX integration.
        self.sim.remove_physics_callback('uicp_step')
        self.explicit_coupling = True
        self.coupling_solve_count = 0
        self.applied_handle_force = np.zeros(3)
        self.applied_handle_torque = np.zeros(3)
        def forbidden(*args, **kwargs):
            raise RuntimeError('Joint-state and FEM-state writes forbidden during execution')
        for body in (self._robot_manager.robot, self.rotor):
            body.write_joint_state_to_sim = forbidden
        for tactile in self._tactile_manager.tactiles.values():
            tactile.gelpad.write_vertex_positions_to_sim = forbidden
        self.handle.write_vertex_positions_to_sim = forbidden

    def _solve_contact_before_physx(self):
        started = time.perf_counter()
        import torch
        from isaaclab.utils.math import quat_apply_inverse
        from inertia_turntable.arm_control import predict_rigid_points, predict_from_displacement, predict_from_two_step_displacement
        robot = self._robot_manager.robot
        self.predicted_pad_aims = {}
        if not hasattr(self, '_previous_pad_actual'):
            self._previous_pad_actual = {}
            self._older_pad_actual = {}
        for name, pad in self._tactile_manager.tactiles.items():
            actual = pad.attachment._compute_aim_positions()
            body = int(pad.attachment.rigid_body_id[0])
            predictor = self.settings.get('pad_boundary_mode', 'constant_velocity')
            if predictor == 'current_pose':
                predicted = np.asarray(actual).copy()
            elif predictor == 'measured_displacement':
                predicted = predict_from_displacement(actual, self._previous_pad_actual.get(name))
            elif predictor == 'two_step_displacement':
                predicted = predict_from_two_step_displacement(actual,
                    self._previous_pad_actual.get(name), self._older_pad_actual.get(name))
            elif predictor == 'constant_velocity':
                predicted = predict_rigid_points(actual, robot.data.body_com_pos_w[0, body].cpu().numpy(),
                    robot.data.body_com_lin_vel_w[0, body].cpu().numpy(),
                    robot.data.body_com_ang_vel_w[0, body].cpu().numpy(), self.physics_dt)
            else:
                raise ValueError('Unknown pad boundary mode: '+predictor)
            self._older_pad_actual[name] = self._previous_pad_actual.get(name)
            self._previous_pad_actual[name] = np.asarray(actual).copy()
            pad.attachment.aim_positions = predicted
            self.predicted_pad_aims[name] = predicted.copy()
        self.runtime_profile.record(self.phase, 'contact_boundary', started)
        started = time.perf_counter()
        self.uipc_sim.step(self.physics_dt)
        self.runtime_profile.record(self.phase, 'uipc_solve', started)
        started = time.perf_counter()
        self.reaction_bridge.retrieve()
        self.reaction_bridge.apply()
        wheel = self.rotor.body_names.index('Wheel')
        com = self.rotor.data.body_com_pos_w[0, wheel].cpu().numpy()
        force, torque, _ = self._proxy_wrench(self.handle, com)
        if not np.isfinite([*force, *torque]).all() or (np.linalg.norm(force) > 100 and not self.settings.get('validation_limits_alarm_only', False)):
            raise RuntimeError('Unstable actual handle contact; no force clipping')
        q = self.rotor.data.body_link_quat_w[:, [wheel]]
        f = torch.as_tensor(force[None, None], dtype=torch.float32, device=self.device)
        t = torch.as_tensor(torque[None, None], dtype=torch.float32, device=self.device)
        self.rotor.set_external_force_and_torque(quat_apply_inverse(q, f), quat_apply_inverse(q, t), body_ids=[wheel], is_global=False)
        self.applied_handle_force, self.applied_handle_torque = force.copy(), torque.copy()
        self.coupling_solve_count += 1
        self.runtime_profile.record(self.phase, 'reaction_transfer', started)

    def _proxy_wrench(self, actor, origin):
        idx, gradient = self.uipc_sim.get_contact_gradient()
        from uipc import builtin
        geo = actor.geo_slot_list[0].geometry()
        start = int(np.asarray(geo.meta().find(builtin.global_vertex_offset).view()).reshape(-1)[0])
        p = np.asarray(geo.positions().view()).reshape(-1, 3)
        transform = np.asarray(geo.transforms().view()).reshape(-1, 4, 4)[0]
        points = p@transform[:3, :3].T+transform[:3, 3]
        selected = (idx >= start)&(idx < start+len(p))
        forces = -gradient[selected]/self.physics_dt**2
        contact_points = points[idx[selected]-start]
        return forces.sum(0), np.cross(contact_points-origin, forces).sum(0), points

    def _step(self, is_save=True):
        import torch
        from isaaclab.utils.math import quat_apply_inverse
        self.step_count += 1
        self.substep_rows = []
        for _ in range(self.cfg.decimation):
            started = time.perf_counter()
            finger_target = self._robot_manager.robot.data.joint_pos_target[0, self._robot_manager._gripper_ids].tolist()
            before_raw = float(self.rotor.data.joint_pos[0, 0]); before_omega = float(self.rotor.data.joint_vel[0, 0])
            brake = brake_torque(before_omega, self.settings)
            self.rotor.set_joint_effort_target(torch.tensor([[brake]], device=self.device))
            wheel = self.rotor.body_names.index('Wheel')
            explicit = getattr(self, 'explicit_coupling', False)
            self.runtime_profile.record(self.phase, 'state_reference', started)
            if explicit:
                count = self.coupling_solve_count
                self._solve_contact_before_physx()
                applied_force, applied_torque = self.applied_handle_force.copy(), self.applied_handle_torque.copy()
            else:
                applied_force, applied_torque = np.zeros(3), np.zeros(3)
            started = time.perf_counter()
            self.scene.write_data_to_sim(); self.sim.step(render=False)
            self.runtime_profile.record(self.phase, 'physx_step', started)
            if explicit and self.coupling_solve_count != count+1:
                raise RuntimeError('Exactly one explicit UIPC solve required per native step')
            started = time.perf_counter()
            self.scene.update(dt=self.cfg.sim.dt); self._actor_manager.update(dt=self.cfg.sim.dt)
            for pad in self._tactile_manager.tactiles.values():
                pad.gelpad.update(dt=self.cfg.sim.dt)
            self.runtime_profile.record(self.phase, 'state_refresh', started)
            started = time.perf_counter()
            self.physics_substep_count += 1
            if self.proxy_callback_errors:
                raise RuntimeError(self.proxy_callback_errors[-1])
            if hasattr(self, 'reaction_bridge'):
                from sim.gripper import assert_synchronized
                self.max_gripper_sync_error_m = max(self.max_gripper_sync_error_m, assert_synchronized(self._robot_manager))
            com = self.rotor.data.body_com_pos_w[0, wheel].cpu().numpy()
            self.pending_handle_force, self.pending_handle_torque, points = self._proxy_wrench(self.handle, com)
            guard_f, guard_t, _ = self._proxy_wrench(self.guard_proxy, np.zeros(3))
            if not np.isfinite([*self.pending_handle_force, *self.pending_handle_torque]).all() or (np.linalg.norm(self.pending_handle_force) > 100 and not self.settings.get('validation_limits_alarm_only', False)):
                raise RuntimeError('Unstable actual handle contact; no force clipping')
            raw = float(self.rotor.data.joint_pos[0, 0]); omega = float(self.rotor.data.joint_vel[0, 0])
            self.rotor_angle = unwrap_angle(self.rotor_angle, before_raw, raw)
            rest = np.asarray(self.handle.geo_slot_list[0].geometry().positions().view()).reshape(-1, 3)
            expected = rest@self.proxy_target[:3, :3].T+self.proxy_target[:3, 3]
            native_transform = self.native_wheel_matrix()@np.linalg.inv(self.initial_wheel_pose)
            native_points = rest@native_transform[:3, :3].T+native_transform[:3, 3]
            boundary_errors = {}
            if explicit:
                for name, pad in self._tactile_manager.tactiles.items():
                    actual = pad.attachment._compute_aim_positions()
                    boundary_errors[name] = float(np.linalg.norm(self.predicted_pad_aims[name]-actual, axis=1).max())
            contact = getattr(getattr(self, 'reaction_bridge', None), 'last', {})
            self.contact_record = dict(handle_force_world_n=self.pending_handle_force.tolist(),
                handle_torque_about_com_world_nm=self.pending_handle_torque.tolist(),
                guard_contact_force_n=guard_f.tolist(), guard_contact_torque_world_nm=guard_t.tolist(),
                proxy_tracking_max_error_m=float(np.linalg.norm(points-expected, axis=1).max()),
                proxy_actual_native_max_error_m=float(np.linalg.norm(points-native_points, axis=1).max()),
                pad_predicted_boundary_error_m=boundary_errors,
                fingers=contact)
            row = dict(step=self.physics_substep_count, control_step=self.step_count,
                time_s=(self.phase_clock.time_at(self.physics_substep_count) if hasattr(self,'phase_clock') else self.physics_substep_count*self.physics_dt), phase=self.phase,
                theta_rad=self.rotor_angle, native_theta_raw_rad=raw, omega_rad_s=omega,
                omega_before_rad_s=before_omega, brake_torque_nm=brake, shaft_launch_motor_torque_nm=0.,
                applied_handle_force_world_n=applied_force.tolist(), applied_handle_torque_world_nm=applied_torque.tolist(),
                finger_position_target_m=finger_target,
                contact=self.contact_record, finger_joint_m=self._robot_manager.robot.data.joint_pos[0, self._robot_manager._gripper_ids].tolist())
            self.substep_rows.append(row)
            if getattr(self, 'record_physics', False):
                self.physics_trace.append(row)
                if getattr(self, 'physics_file', None):
                    import json
                    self.physics_file.write(json.dumps(row)+'\n')
            # The callback runs at this measured state, before the next UIPC /
            # PhysX step. It may submit motor targets, never overwrite states.
            callback = getattr(self, 'native_step_callback', None)
            if callback is not None:
                callback(row)
            self.runtime_profile.record(self.phase, 'physics_audit_and_record', started)
        self.physical_state_step = self.step_count
        started = time.perf_counter()
        self._update_render()
        self.runtime_profile.record(self.phase, 'sensor_render', started)
        if self.trace_callback:
            started = time.perf_counter()
            self.trace_callback(self)
            self.runtime_profile.record(self.phase, 'capture_and_log', started)

    def check_success(self):
        return False

    def check_early_stop(self):
        return False
