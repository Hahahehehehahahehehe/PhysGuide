"""Fixed-asset original lift_can scoring, with an explicit mass treatment.

Loaded only AFTER AppLauncher. Uses the legacy 4.5 environment snapshot.
Reset starts from the robot home pose. Object pose is only used by private scoring.
"""
from envs.lift_can import Task as OriginalTask, TaskCfg
from envs.utils.transforms import Pose
import numpy as np
from sim.cadence import RenderCadenceMixin


class PilotTask(RenderCadenceMixin, OriginalTask):
    def __init__(self, cfg, density_multiplier=1.0, **kwargs):
        self.density_multiplier = float(density_multiplier)
        self.trace_callback = None
        # Preserve the 120 Hz control/video timeline and its 5000-step budget.
        # Exchange physical wrenches at 1920 Hz inside every control step.
        # Four substeps still produced a contact-force limit cycle in the
        # private loaded-grasp control; sixteen resolve the light finger mass.
        cfg.sim.dt = (1/120)/16
        cfg.decimation = 16
        # Automatic rendering is disabled in _step; sensor captures use the
        # explicit 25 Hz clock. Keep the base configuration internally valid.
        # Independent, user-authorized 120 Hz experiment.
        cfg.sim.dt = 1/120
        cfg.decimation = 1
        cfg.sim.render_interval = cfg.decimation
        cfg.uipc_sim.dt = cfg.sim.dt
        from sim.table_geometry import PLATE_TOP_M
        cfg.uipc_sim.ground_height = PLATE_TOP_M
        self.physics_substep_count = 0
        # Constraint displacement errors become reaction forces. The legacy
        # loose Newton stopping tolerance is insufficient for that exchange.
        cfg.uipc_sim.newton.velocity_tol = 1e-4
        cfg.uipc_sim.linear_system.tol_rate = 1e-5
        cfg.uipc_sim.contact.eps_velocity = .001
        # GPU scenes share the largest active body's iteration counts. Clamp
        # velocity iterations to zero so unrelated rigid assets cannot raise
        # the TGS drive solve back above the validated articulation setting.
        cfg.sim.physx.min_velocity_iteration_count = 0
        cfg.sim.physx.max_velocity_iteration_count = 0
        from sim.camera_geometry import configure_camera_tracking
        configure_camera_tracking(cfg)
        super().__init__(cfg, **kwargs)

    def _setup_base_scene(self):
        from sim.gripper import configure_actuators, install_constraint
        configure_actuators(self.cfg.robot.robot)
        for tactile in self.cfg.robot.tactiles:
            # SoftPositionConstraint stiffness is ratio*mass/dt². Preserve the
            # original physical mount stiffness when reducing the solve dt.
            tactile.gelpad_attachment_cfg.constraint_strength_ratio *= (self.cfg.sim.dt/(1/120))**2
        super()._setup_base_scene()
        # This hook runs before clone_environments and the first sim.reset.
        import omni.usd
        import re
        stage = omni.usd.get_context().get_stage()
        from sim.table_geometry import inspect_table_surface
        self.table_surface = inspect_table_surface(stage, self.cfg.plate.prim_path)
        if abs(self.table_surface['top_height_m']-self.cfg.uipc_sim.ground_height) > 1e-6:
            raise RuntimeError('UIPC/PhysX tabletop heights disagree: '+str(self.table_surface))
        from pxr import UsdPhysics, PhysxSchema
        scenes = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
        if len(scenes) != 1:
            raise RuntimeError('Expected one physics scene for force coupling')
        scene_api = PhysxSchema.PhysxSceneAPI.Apply(scenes[0])
        # Apply the exchanged wrench proportionally at each TGS substep. With
        # a single frame-start impulse, joint velocity limits brake the impulse
        # before the drive substeps and corrupt the static load response.
        scene_api.CreateEnableExternalForcesEveryIterationAttr().Set(True)
        self.physx_force_configuration = {
            'scene': str(scenes[0].GetPath()),
            'external_forces_every_iteration': scene_api.GetEnableExternalForcesEveryIterationAttr().Get()}
        roots = [p for p in stage.Traverse()
                 if re.fullmatch(self.cfg.robot.robot.prim_path, str(p.GetPath()))]
        if not roots:
            raise RuntimeError('Spawned Franka articulation root not found')
        from sim.camera_geometry import attach_render_camera_to_hand
        self.camera_mounts = [attach_render_camera_to_hand(stage, root) for root in roots]
        self.gripper_coupling = [install_constraint(stage, root) for root in roots]
        from sim.coupling import disable_native_collisions
        self.uipc_collision_ownership = []
        for root in roots:
            for name in ('gelpad_left', 'gelpad_right'):
                self.uipc_collision_ownership.extend(disable_native_collisions(
                    stage, re.escape(str(root.GetPath())+'/'+name)))

    def create_actors(self):
        self.can = self._actor_manager.add_from_usd_file(
            name="can", asset_path="Can_d5cm.usd", pose=Pose([-1, 0, self.cfg.uipc_sim.ground_height+.026]),
            density=1000.0 * self.density_multiplier)
        self.cans = {5: self.can}
        import omni.usd
        from sim.coupling import disable_native_collisions
        self.uipc_collision_ownership.extend(disable_native_collisions(
            omni.usd.get_context().get_stage(), self.can.cfg.prim_path))

    def _reset_actors(self):
        offset = self.create_noise([0.02, 0.05, 0.0])
        self.can.set_pose(Pose([0.7, 0, self.cfg.uipc_sim.ground_height+.025], [1, 0, 0, 0]).add_offset(offset))

    def pre_move(self):
        # Task-independent initialization only. The LLM owns alignment and motion.
        self.delay(10)
        self.move(self.atom.open_gripper(1.0), is_save=False)

    def _step(self, is_save=True):
        if self.plan_success is False:
            return
        self.step_count += 1
        self.coupling_substep_samples = []
        for _ in range(self.cfg.decimation):
            if hasattr(self, 'reaction_bridge'):
                self.reaction_bridge.apply()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(dt=self.cfg.sim.dt)
            self._actor_manager.update(dt=self.cfg.sim.dt)
            for pad in self._tactile_manager.tactiles.values():
                pad.gelpad.update(dt=self.cfg.sim.dt)
            self.physics_substep_count += 1
            if hasattr(self, 'reaction_bridge'):
                self.reaction_bridge.retrieve()
                from sim.gripper import assert_synchronized
                error = assert_synchronized(self._robot_manager)
                self.max_gripper_sync_error_m = max(getattr(self, 'max_gripper_sync_error_m', 0), error)
                from sim.tcp import finger_joint_positions
                pose = self.can.get_pose()
                self.coupling_substep_samples.append({
                    'physics_substep': self.physics_substep_count,
                    'finger_joints_m': finger_joint_positions(self._robot_manager),
                    'reaction_generalized_N': [p['finger_reaction_generalized_N']
                        for p in self.reaction_bridge.last.values()],
                    'can_pose_wxyz': pose.tolist(),
                    'can_min_z_m': float(np.asarray(self.can.vertices).reshape(-1, 3)[:, 2].min()),
                    'can_tilt_deg': float(np.rad2deg(np.arcsin(np.clip(abs(
                        pose.to_transformation_matrix()[2, 0]), 0, 1)))),
                    'contact_N': [p['contact_force_norm_N'] for p in self.reaction_bridge.last.values()]})
        self.physical_state_step = self.step_count
        self._update_render()
        if self.trace_callback:
            self.trace_callback(self)

    def enable_dynamic_control(self):
        from sim.coupling import ReactionBridge
        from sim.gripper import assert_synchronized
        self.reaction_bridge = ReactionBridge(self)
        # A fresh episode has no weld and no reassert path. Reject any accidental
        # legacy state teleport after initialization (including future callers).
        rm = self._robot_manager
        self.max_gripper_sync_error_m = assert_synchronized(rm)
        for name in ('set_arm', 'set_gripper'):
            original = getattr(rm, name)
            def dynamic_only(*args, _original=original, **kwargs):
                if kwargs.get('force', False):
                    raise RuntimeError('Joint state writes forbidden during episode execution')
                kwargs['force'] = False
                return _original(*args, **kwargs)
            setattr(rm, name, dynamic_only)
        def forbidden(*args, **kwargs):
            raise RuntimeError('Joint state writes forbidden during episode execution')
        rm.reassert = forbidden

    def native_control_parameters(self):
        robot = self._robot_manager.robot
        view = robot.root_physx_view
        return {'native_stiffness': view.get_dof_stiffnesses()[0].tolist(),
                'table_surface': self.table_surface,
                'body_names': list(robot.body_names),
                'native_body_masses_kg': view.get_masses()[0].tolist(),
                'camera_mounts': self.camera_mounts,
                'native_damping': view.get_dof_dampings()[0].tolist(),
                'native_max_effort': view.get_dof_max_forces()[0].tolist(),
                'native_max_velocity': view.get_dof_max_velocities()[0].tolist(),
                'reported_stiffness': robot.data.joint_stiffness[0].tolist(),
                'reported_damping': robot.data.joint_damping[0].tolist(),
                'gripper_coupling': self.gripper_coupling,
                'uipc_collision_ownership': self.uipc_collision_ownership,
                'configured_articulation_solver_iterations': {
                    'position': self.cfg.robot.robot.spawn.articulation_props.solver_position_iteration_count,
                    'velocity': self.cfg.robot.robot.spawn.articulation_props.solver_velocity_iteration_count},
                'physx_solver_type': int(self.cfg.sim.physx.solver_type),
                'physx_force_configuration': self.physx_force_configuration,
                'scene_velocity_iteration_range': [self.cfg.sim.physx.min_velocity_iteration_count,
                                                   self.cfg.sim.physx.max_velocity_iteration_count],
                'physics_dt_s': float(self.physics_dt),
                'control_dt_s': float(self.physics_dt*self.cfg.decimation),
                'physics_substeps_per_control_step': self.cfg.decimation,
                'max_gripper_sync_error_m': getattr(self, 'max_gripper_sync_error_m', 0),
                'is_fixed_base': robot.is_fixed_base}

    def physical_process_sample(self):
        # ABD geometry.positions are rest-space; Actor.vertices comes from the
        # live SceneIO surface with the affine instance transform applied.
        nodes = np.asarray(self.can.vertices).reshape(-1, 3)
        forces = [pad['contact_force_norm_N'] for pad in self.reaction_bridge.last.values()]
        pose = self.can.get_pose()
        rotation = pose.to_transformation_matrix()[:3, :3]
        samples = self.coupling_substep_samples
        if samples:
            forces = [min(s['contact_N'][i] for s in samples) for i in range(len(forces))]
        return {'can_min_z_m': float(nodes[:, 2].min()),
                'can_min_z_range_m': [min(s['can_min_z_m'] for s in samples),
                                      max(s['can_min_z_m'] for s in samples)] if samples else None,
                'can_tilt_range_deg': [min(s['can_tilt_deg'] for s in samples),
                                       max(s['can_tilt_deg'] for s in samples)] if samples else None,
                'table_height_m': float(self.uipc_sim.cfg.ground_height),
                'can_tilt_deg': float(np.rad2deg(np.arcsin(np.clip(abs(rotation[2, 0]), 0, 1)))),
                'bilateral_contact_N': forces, 'reaction_bridge': self.reaction_bridge.last,
                'coupling_substep_samples': self.coupling_substep_samples}


def read_dynamic_mass(actor):
    """Use actual UIPC scene geometry attributes, cross-check mesh integration."""
    geo = actor.geo_slot_list[0].geometry()
    rho_attr = geo.meta().find("mass_density")
    if rho_attr is None:
        raise RuntimeError("UIPC mass_density attribute missing")
    density = float(np.asarray(rho_attr.view()).reshape(-1)[0])
    # libuipc's AffineBodyConstitution creates instances.volume internally.
    # This older Python binding does not export compute_instance_volume.
    vol_attr = geo.instances().find('volume')
    if vol_attr is None:
        raise RuntimeError('UIPC instance volume attribute missing')
    volume = float(np.asarray(vol_attr.view()).sum())
    points = np.asarray(geo.positions().view()).reshape(-1, 3)
    tets = np.asarray(geo.tetrahedra().topo().view()).reshape(-1, 4)
    tetra = points[tets]
    integrated = float(np.abs(np.linalg.det(np.stack([
        tetra[:, 1] - tetra[:, 0], tetra[:, 2] - tetra[:, 0],
        tetra[:, 3] - tetra[:, 0]], axis=-1))).sum() / 6)
    if not np.isclose(volume, integrated, rtol=1e-5, atol=1e-12):
        raise RuntimeError(f"UIPC volume mismatch: {volume} != {integrated}")
    if density <= 0 or volume <= 0:
        raise RuntimeError("Invalid dynamic mass")
    return {"mass_kg": density * volume, "density_kg_m3": density,
            "uipc_volume_m3": volume, "integrated_tet_volume_m3": integrated,
            "source": "UIPC live scene geometry meta.mass_density * instances.volume",
            "independent_load_validation": False}
