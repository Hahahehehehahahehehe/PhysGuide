"""Free UIPC payload + real FEM gels + native articulated balance platform.

The platform contact proxy follows measured native motion. ONLY its actual
UIPC contact gradient is returned as a native wrench. The payload is never a
proxy, constrained, welded, repositioned or given a controller force.
The original PilotTask staggered 1920 Hz gel/Franka coupling is retained.
"""
from pathlib import Path
import time
import numpy as np
from core.sim.univtac_task import PilotTask, TaskCfg
from stiffness.task import StiffnessTask
from envs.utils.transforms import Pose


class PayloadBalanceArmTask(PilotTask):
    pre_move = StiffnessTask.pre_move

    def _setup_base_scene(self):
        hand = self.cfg.robot.robot.actuators['panda_hand']
        actuator = self.settings.get('gripper_actuator', {})
        if actuator:
            hand.stiffness = float(actuator['stiffness_n_m'])
            hand.damping = float(actuator['damping_ns_m'])
            hand.effort_limit_sim = float(actuator.get('effort_limit_n', 200.))
        super()._setup_base_scene()
        if actuator:
            for coupling in self.gripper_coupling:
                coupling['motor_limit_note'] = (f"Configured {hand.effort_limit_sim:g} N single master limit; "
                    'passive mimic follower. Gain presets may change only while unloaded; not hardware calibrated.')

    def load_robot_and_sensors(self, cfg):
        cfg = super().load_robot_and_sensors(cfg)
        cfg.uipc_sim.logger_level = 'Error'
        cfg.uipc_sim.gravity = (0., 0., -float(self.settings['gravity_m_s2']))
        for section, key in (('contact', 'eps_velocity'), ('newton', 'velocity_tol'), ('linear_system', 'tol_rate')):
            if key in self.settings['solver']:
                setattr(getattr(cfg.uipc_sim, section), key, float(self.settings['solver'][key]))
        return cfg

    def __init__(self, cfg, settings, mass_kg, com_x, output_dir, **kwargs):
        self.settings = dict(settings)
        self.settings['mass_kg'] = float(mass_kg)
        self.com_x = float(com_x)
        self.output_dir = Path(output_dir)
        self.phase = 'initializing'
        self.latch_enabled = True
        self.pending_deck_force = np.zeros(3)
        self.pending_deck_torque = np.zeros(3)
        self.substep_rows = []
        self.proxy_errors = []
        from balance.workcell import configure_lighting
        configure_lighting(cfg)
        # Native articulation and UIPC payload must share the same field.
        # UIPC's bundled default is 9.8, whereas PhysX defaults to 9.81.
        gravity = (0., 0., -float(self.settings['gravity_m_s2']))
        cfg.sim.gravity = gravity
        cfg.uipc_sim.gravity = gravity
        super().__init__(cfg, density_multiplier=1., coupling_physics_hz=120, **kwargs)
        # The bundled UIPC wrapper enables every nested C++ timer globally.
        # Each timer synchronizes CUDA and retains a heap record until report.
        # Profile periodic controls and the critical contact stages, outside
        # all solver timer scopes; clear records after each sampled interval.
        # Disabling instrumentation changes neither dt nor solver tolerances.
        from uipc import Timer
        Timer.report_as_json()
        Timer.disable_all()

    def create_actors(self):
        import omni.usd
        from pxr import UsdGeom, PhysxSchema
        from isaaclab.assets import Articulation, ArticulationCfg
        from isaaclab.actuators import ImplicitActuatorCfg
        from tacex_uipc import UipcObjectCfg
        from balance.geometry import weighted_beam, write_mesh, surface_faces
        from friction.assets import cuboid_mesh
        from sim.coupling import disable_native_collisions
        from payload_balance.scene import author_cell
        s = self.settings; stage = omni.usd.get_context().get_stage()
        self.origin = np.array([*s['platform_center_xy_m'], self.cfg.uipc_sim.ground_height+s['platform_height_m']])
        design = author_cell(stage, s, '/World/PayloadBalance', self.origin, {}, include_cargo=False)
        self.platform_design = design
        root = design['mechanism_path']
        PhysxSchema.PhysxArticulationAPI(stage.GetPrimAtPath(root+'/FixedBase')).CreateSolverVelocityIterationCountAttr(0)
        cfg = ArticulationCfg(prim_path=root, spawn=None, actuators={'pivot': ImplicitActuatorCfg(
            joint_names_expr=['Pivot'], stiffness=0., damping=0., effort_limit_sim=s['joint_effort_limit_nm'],
            velocity_limit_sim=20., armature=0., friction=0.)})
        self.platform = Articulation(cfg)
        self.scene.articulations['payload_platform'] = self.platform
        p, t, f, props = weighted_beam(s['beam_size_m'], s['wall_thickness_m'], s['ballast_size_m'], self.com_x)
        asset = self.output_dir/'assets/payload.usda'
        write_mesh(asset, p, t, f, (.12, .43, .67))
        self.can = self.beam = self._actor_manager.add_from_usd_file(name='payload', asset_path=str(asset),
            pose=Pose([*s['object_origin_xy_m'], self.cfg.uipc_sim.ground_height+s['beam_size_m'][2]/2+.0001], [1, 0, 0, 0]),
            density=s['mass_kg']/props['volume_m3'])
        self.mesh_design_private = props
        self.uipc_collision_ownership.extend(disable_native_collisions(stage, self.beam.cfg.prim_path))
        points, tets = [], []
        for size, center in ((s['deck_size_m'], [0, 0, 0]), (s['counterweight_size_m'], s['counterweight_center_m'])):
            pp, tt, _ = cuboid_mesh(size)
            tets.extend((tt+len(points)).tolist()); points.extend((pp+center).tolist())
        points, tets = np.asarray(points), np.asarray(tets, dtype=np.int32)
        proxy_asset = self.output_dir/'assets/deck-contact-proxy.usda'
        write_mesh(proxy_asset, points, tets, surface_faces(tets), (.6, .65, .68))
        self.deck_proxy = self._actor_manager.add_from_usd_file(name='deck_contact_proxy', asset_path=str(proxy_asset),
            pose=Pose(self.origin, [1, 0, 0, 0]), density=1000.,
            constitution_cfg=UipcObjectCfg.AffineBodyConstitutionCfg(kinematic=False))
        self.deck_proxy._set_pose_animate = self._animate_deck
        self.uipc_collision_ownership.extend(disable_native_collisions(stage, self.deck_proxy.cfg.prim_path))
        UsdGeom.Imageable(stage.GetPrimAtPath(self.deck_proxy.cfg.prim_path.replace('env_.*', 'env_0'))).MakeInvisible()
        self.initial_platform = np.eye(4); self.initial_platform[:3, 3] = self.origin
        from balance.workcell import install_workcell
        self.settings['support_center_xy_m'] = s['platform_center_xy_m']
        self.workcell_private = install_workcell(stage, self)
        UsdGeom.Imageable(stage.GetPrimAtPath('/World/BalanceLab/SupportFoot')).MakeInvisible()

    def deck_matrix(self):
        from transforms3d.quaternions import quat2mat
        index = self.platform.body_names.index('Deck')
        pose = self.platform.root_physx_view.get_link_transforms()[0, index].cpu().numpy()
        matrix = np.eye(4); matrix[:3, 3] = pose[:3]
        matrix[:3, :3] = quat2mat(pose[[6, 3, 4, 5]])
        return matrix

    def _animate_deck(self, info):
        from uipc import builtin, view
        try:
            self.proxy_target = self.deck_matrix()@np.linalg.inv(self.initial_platform)
            geo = info.geo_slots()[0].geometry()
            view(geo.instances().find(builtin.is_constrained))[:] = 1
            view(geo.instances().find(builtin.aim_transform))[:] = self.proxy_target[None]
        except Exception:
            import traceback
            self.proxy_errors.append(traceback.format_exc())
            raise

    def _setup_scene(self):
        PilotTask._setup_scene(self)
        active = self.uipc_sim.sio.to_json()['__data__']['config']
        import omni.usd
        from pxr import UsdPhysics
        physics_scene = UsdPhysics.Scene(omni.usd.get_context().get_stage().GetPrimAtPath(
            self.physx_force_configuration['scene']))
        direction = np.asarray(physics_scene.GetGravityDirectionAttr().Get(), dtype=float)
        native_gravity = direction/np.linalg.norm(direction)*physics_scene.GetGravityMagnitudeAttr().Get()
        uipc_gravity = np.asarray(active['gravity'], dtype=float).reshape(3)
        requested_gravity = np.array([0., 0., -self.settings['gravity_m_s2']])
        if not (np.allclose(native_gravity, requested_gravity, rtol=0., atol=1e-6) and
                np.allclose(uipc_gravity, requested_gravity, rtol=0., atol=1e-6)):
            raise RuntimeError('Native/UIPC gravity fields differ from the configured physical model')
        self.gravity_private = dict(requested_m_s2=requested_gravity.tolist(),
            native_m_s2=native_gravity.tolist(), uipc_m_s2=uipc_gravity.tolist(), checked_before_probes=True)
        self.solver_active_private = {key: active[section][key] for section, key in
            (('contact', 'eps_velocity'), ('newton', 'velocity_tol'), ('linear_system', 'tol_rate'))}
        for section, key in (('contact', 'eps_velocity'), ('newton', 'velocity_tol'), ('linear_system', 'tol_rate')):
            if not np.isclose(active[section][key], getattr(getattr(self.cfg.uipc_sim, section), key), rtol=1e-10, atol=0):
                raise RuntimeError('Requested/active solver configuration mismatch: '+key)
        tab = self.uipc_sim.scene.contact_tabular(); resistance = tab.default_model().resistance()
        cargo, pad, deck = [tab.create(k) for k in ('payload', 'payload_gels', 'payload_deck')]
        cargo.apply_to(self.beam.uipc_meshes[0]); deck.apply_to(self.deck_proxy.uipc_meshes[0])
        for tactile in self._tactile_manager.tactiles.values(): pad.apply_to(tactile.gelpad.uipc_meshes[0])
        tab.insert(cargo, pad, self.settings['finger_object_friction'], resistance)
        tab.insert(cargo, deck, self.settings['cargo_platform_friction'], resistance)
        tab.insert(cargo, tab.default_element(), self.settings['table_object_friction'], resistance)
        tab.insert(deck, pad, self.settings['finger_object_friction'], resistance)
        # Rigid parts of the same proxy deliberately share an interface.
        tab.insert(deck, deck, 0., resistance, enable=False)
        setup = self.uipc_sim.setup_sim
        def initialize_aligned():
            import torch
            from uipc import view
            from envs.utils.transforms import estimate_rigid_transform
            robot = self._robot_manager.robot
            q = robot.data.default_joint_pos.clone()
            robot.write_joint_state_to_sim(q, torch.zeros_like(q)); robot.set_joint_position_target(q)
            self.scene.write_data_to_sim(); self.sim.forward(); self.scene.update(dt=self.physics_dt)
            self.initialization_alignment_private = {}
            for name, pad in self._tactile_manager.tactiles.items():
                gel, att = pad.gelpad, pad.attachment
                target = att._compute_aim_positions()
                points = np.asarray(gel.geo_slot_list[0].geometry().positions().view()).reshape(-1, 3).copy()
                transform = estimate_rigid_transform(points[att.attachment_points_idx], target)
                moved = points@transform[:3, :3].T+transform[:3, 3]
                error = float(np.linalg.norm(moved[att.attachment_points_idx]-target, axis=1).max())
                if error > 1e-5: raise RuntimeError('Initial gel alignment failed')
                live, rest = self.uipc_sim.scene.geometries().find(gel.obj_id)
                for geometry in (live.geometry(), rest.geometry(), gel.uipc_meshes[0]):
                    view(geometry.positions())[:] = moved.reshape(-1, 3, 1)
                gel.init_vertex_pos = torch.as_tensor(moved, device=self.device, dtype=torch.float64)
                gel.init_world_transform = torch.as_tensor(transform, device=self.device, dtype=torch.float64)@gel.init_world_transform
                gel.update(dt=self.physics_dt)
                self.initialization_alignment_private[name] = dict(max_error_m=error, initialization_only=True)
            setup()
        self.uipc_sim.setup_sim = initialize_aligned

    def _reset_actors(self):
        if getattr(self, 'episode_initialized', False): raise RuntimeError('Fresh scene required')
        self.episode_initialized = True

    def enable_dynamic_control(self):
        super().enable_dynamic_control()
        # Both bridges read the same completed contact solve. Cache that
        # readback by the strictly increasing solver frame; no force/model or
        # timestep changes. Avoid two synchronous GPU exports per substep.
        get_gradient = self.uipc_sim.get_contact_gradient
        cached_frame, cached_value = None, None
        def contact_gradient_once():
            nonlocal cached_frame, cached_value
            frame = self.uipc_sim.world.frame()
            if cached_frame != frame:
                cached_value = get_gradient(); cached_frame = frame
            return cached_value
        self.uipc_sim.get_contact_gradient = contact_gradient_once
        def forbidden(*args, **kwargs):
            raise RuntimeError('State/pose writes forbidden after initialization')
        for actor in (self.beam, self.deck_proxy):
            actor.set_pose = forbidden
            actor.write_vertex_positions_to_sim = forbidden
        self._robot_manager.robot.write_joint_state_to_sim = forbidden
        self.platform.write_joint_state_to_sim = forbidden

    def mass_audit(self):
        from balance.task import BalanceTask
        result = BalanceTask.mass_audit(self)
        geo = self.beam.geo_slot_list[0].geometry()
        flags = {}
        for name in ('is_fixed', 'is_constrained'):
            value = geo.instances().find(name)
            flags[name] = np.asarray(value.view()).reshape(-1).tolist() if value is not None else []
            if any(flags[name]): raise RuntimeError('Payload must remain free')
        return dict(**result, flags=flags)

    def _step(self, is_save=True):
        import torch
        from isaaclab.utils.math import quat_apply_inverse
        from inertia_turntable.arm_task import TurntableArmTask
        from payload_balance.model import passive_torque
        started = time.perf_counter(); timings = dict(native_and_uipc_s=0., readback_s=0., audit_s=0.)
        self.step_count += 1; self.substep_rows = []
        active_phase = getattr(getattr(self, 'active_controller', None), 'phase', '')
        sample_solver = bool(getattr(self, 'physics_file', None)) and (
            self.step_count % 60 == 0 or getattr(self, 'active_atom', None) == 'com' or active_phase.startswith('oracle_'))
        if sample_solver:
            from uipc import Timer
            Timer.enable_all()
        for _ in range(self.cfg.decimation):
            substep_started = time.perf_counter()
            angle = float(self.platform.data.joint_pos[0, 0]); omega = float(self.platform.data.joint_vel[0, 0])
            passive = passive_torque(angle, omega, self.settings)
            latch = (-self.settings['latch_stiffness_nm_rad']*angle-self.settings['latch_damping_nms_rad']*omega) if self.latch_enabled else 0.
            effort = float(np.clip(passive+latch, -self.settings['joint_effort_limit_nm'], self.settings['joint_effort_limit_nm']))
            self.platform.set_joint_effort_target(torch.tensor([[effort]], device=self.device))
            deck = self.platform.body_names.index('Deck')
            quat = self.platform.data.body_link_quat_w[:, [deck]]
            force, torque = self.pending_deck_force.copy(), self.pending_deck_torque.copy()
            f = torch.as_tensor(force[None, None], dtype=torch.float32, device=self.device)
            t = torch.as_tensor(torque[None, None], dtype=torch.float32, device=self.device)
            self.platform.set_external_force_and_torque(quat_apply_inverse(quat, f), quat_apply_inverse(quat, t), body_ids=[deck], is_global=False)
            if hasattr(self, 'reaction_bridge'): self.reaction_bridge.apply()
            before_frame = self.uipc_sim.world.frame()
            self.scene.write_data_to_sim(); self.sim.step(render=False)
            solved = time.perf_counter(); timings['native_and_uipc_s'] += solved-substep_started
            if self.uipc_sim.world.frame() != before_frame+1:
                raise RuntimeError('Exactly one UIPC solve required per native physics step')
            self.scene.update(dt=self.physics_dt); self._actor_manager.update(dt=self.physics_dt)
            for pad in self._tactile_manager.tactiles.values(): pad.gelpad.update(dt=self.physics_dt)
            self.physics_substep_count += 1
            if self.proxy_errors: raise RuntimeError(self.proxy_errors[-1])
            com = self.platform.data.body_com_pos_w[0, deck].cpu().numpy()
            self.pending_deck_force, self.pending_deck_torque, points = TurntableArmTask._proxy_wrench(self, self.deck_proxy, com)
            if not np.isfinite([*self.pending_deck_force, *self.pending_deck_torque]).all(): raise RuntimeError('Non-finite contact wrench')
            if hasattr(self, 'reaction_bridge'):
                self.reaction_bridge.retrieve()
                from sim.gripper import assert_synchronized
                self.max_gripper_sync_error_m = max(self.max_gripper_sync_error_m, assert_synchronized(self._robot_manager))
            readback = time.perf_counter(); timings['readback_s'] += readback-solved
            # Actor.get_pose also calls SceneIO.simplicial_surface. Reuse the
            # same observed vertices for the identical rigid fit and bounds.
            from envs.utils.transforms import estimate_rigid_transform
            nodes = np.asarray(self.beam.vertices).reshape(-1, 3)
            pose = Pose.from_matrix(estimate_rigid_transform(self.beam.origin_surf_pts, nodes))
            previous = getattr(self, '_last_cargo_pose', pose)
            velocity = (pose.p-previous.p)/self.physics_dt
            rotation_delta = pose.R@previous.R.T
            from transforms3d.axangles import mat2axangle
            axis, rotation_angle = mat2axangle(rotation_delta)
            self._last_cargo_pose = pose
            contacts = getattr(getattr(self, 'reaction_bridge', None), 'last', {})
            row = dict(time_s=(self.phase_clock.time_at(self.physics_substep_count) if hasattr(self,'phase_clock') else self.physics_substep_count*self.physics_dt), physics_step=self.physics_substep_count,
                control_step=self.step_count, atom=getattr(self, 'active_atom', None), phase=getattr(getattr(self, 'active_controller', None), 'phase', self.phase),
                platform_angle_rad=float(self.platform.data.joint_pos[0, 0]),
                platform_velocity_rad_s=float(self.platform.data.joint_vel[0, 0]),
                passive_torque_nm=passive, latch_enabled=self.latch_enabled, joint_effort_nm=effort,
                angle_before_rad=angle, omega_before_rad_s=omega,
                cargo_position_m=pose.p.tolist(), cargo_quaternion_wxyz=pose.q.tolist(),
                cargo_linear_velocity_m_s=velocity.tolist(), cargo_angular_velocity_rad_s=(np.asarray(axis)*rotation_angle/self.physics_dt).tolist(),
                cargo_min_z_m=float(nodes[:, 2].min()),
                applied_deck_force_n=force.tolist(), applied_deck_torque_nm=torque.tolist(),
                measured_deck_force_n=self.pending_deck_force.tolist(),
                finger_contacts=contacts)
            self.substep_rows.append(row)
            if getattr(self, 'physics_file', None):
                import json
                self.physics_file.write(json.dumps(row)+'\n')
            timings['audit_s'] += time.perf_counter()-readback
        if sample_solver:
            import json
            report = Timer.report_as_json()
            Timer.disable_all()
            if not hasattr(self, 'solver_profile_file'):
                self.solver_profile_file = (self.output_dir/'solver-profile.jsonl').open('w', buffering=1)
            self.solver_profile_file.write(json.dumps(dict(control_step=self.step_count,
                phase=row['phase'], report=report))+'\n')
        self.physical_state_step = self.step_count; self._update_render()
        if self.trace_callback: self.trace_callback(self)
        if getattr(self, 'physics_file', None):
            from sim.tcp import get_tcp_pose
            import json
            if not hasattr(self, 'runtime_file'):
                self.runtime_file = (self.output_dir/'runtime-control.jsonl').open('w', buffering=1)
            elapsed = time.perf_counter()-started
            rm = self._robot_manager
            self.runtime_file.write(json.dumps(dict(control_step=self.step_count, phase=row['phase'],
                elapsed_wall_s=elapsed, **timings, tcp_wxyz=get_tcp_pose(rm).tolist(),
                arm_q=rm.robot.data.joint_pos[0,rm._arm_ids].tolist(),
                arm_reference=rm.robot.data.joint_pos_target[0,rm._arm_ids].tolist(),
                gripper_q=rm.robot.data.joint_pos[0,rm._gripper_ids].tolist(),
                gripper_reference=rm.robot.data.joint_pos_target[0,rm._gripper_ids].tolist()))+'\n')
            limit = self.settings.get('slow_control_limit_s', 20.)
            self._slow_controls = getattr(self, '_slow_controls', 0)+1 if elapsed > limit else 0
            if getattr(self, '_slow_phase', None) != row['phase']:
                self._slow_phase, self._slow_window = row['phase'], []
            self._slow_window = (self._slow_window+[elapsed])[-12:]
            if self._slow_controls >= 3 or (len(self._slow_window) == 12 and np.mean(self._slow_window) > 15.):
                raise RuntimeError('Sustained physical-solver slowdown; see runtime-control.jsonl and solver-profile.jsonl')
        if self.step_count % 60 == 0:
            import json
            state = dict(state='running', phase=getattr(getattr(self, 'active_controller', None), 'phase', 'initial_approach'),
                         control_step=self.step_count, physics_step=self.physics_substep_count)
            print('PAYLOAD_ARM_PROGRESS '+json.dumps(state), flush=True)
            if not self.trace_callback:
                from payload_balance.worker import write
                write(self.output_dir/'status.json', state)

    def check_success(self): return False
    def check_early_stop(self): return False
