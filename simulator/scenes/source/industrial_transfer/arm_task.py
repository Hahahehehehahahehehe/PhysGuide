"""Free UIPC cargo contacted by actual Franka-mounted FEM fingertips.

No cargo weld, pose constraint, external force or assigned slip trajectory.
Native PhysX integrates Franka; the existing staggered bridge returns gel mount
reactions. Only initial gel/rest alignment may write geometry.
"""
from pathlib import Path
import numpy as np
from core.sim.univtac_task import PilotTask, TaskCfg, read_dynamic_mass
from stiffness.task import StiffnessTask


class IndustrialArmTask(StiffnessTask):
    def load_robot_and_sensors(self, cfg):
        cfg = super().load_robot_and_sensors(cfg)
        if self.settings.get('diagnostic_near_start', False):
            cfg.robot.robot.init_state.joint_pos = {
                **{f'panda_joint{i+1}': q for i, q in enumerate(self.settings['diagnostic_initial_arm_joint_rad'])},
                'panda_finger.*': self.settings['open_joint_m']}
        return cfg

    def pre_move(self):
        if self.settings.get('diagnostic_near_start', False):
            # Short solver screening starts at the public grasp pose. This
            # branch is never used by a full transport/probe episode.
            self.delay(12, is_save=False)
        else:
            super().pre_move()

    def __init__(self, cfg, settings, mass_kg, friction, output_dir, **kwargs):
        self.settings = dict(settings)
        self.mass_private, self.mu_private = float(mass_kg), float(friction)
        if not .05 <= mass_kg <= .6 or not .05 <= friction <= 1.2:
            raise ValueError('Physical cargo parameters outside configured domain')
        self.output_dir = Path(output_dir)
        self.phase = 'initializing'
        self.substep_rows = []
        self.physics_file = None
        self.control_command = {}
        from balance.workcell import configure_lighting
        configure_lighting(cfg)
        PilotTask.__init__(self, cfg, density_multiplier=1., coupling_physics_hz=settings['physics_hz'], **kwargs)

    def create_actors(self):
        import omni.usd
        from envs.utils.transforms import Pose
        from tacex_uipc import UipcObjectCfg
        from sim.coupling import disable_native_collisions
        from friction.assets import write_cuboid, visual_box
        from pxr import UsdGeom, UsdShade, Sdf, Gf
        s = self.settings; z = self.cfg.uipc_sim.ground_height
        asset = self.output_dir/'assets/cargo.usda'
        write_cuboid(asset, s['object_size_m'], [.93, .43, .07])
        self.can = self.cargo = self._actor_manager.add_from_usd_file(name='industrial_cargo',
            asset_path=str(asset), pose=Pose([*s['object_origin_xy_m'], z+s['object_size_m'][2]/2+s['initial_ground_gap_m']], [1, 0, 0, 0]),
            constitution_cfg=UipcObjectCfg.AffineBodyConstitutionCfg(kinematic=False),
            density=self.mass_private/np.prod(s['object_size_m']))
        stage = omni.usd.get_context().get_stage()
        self.uipc_collision_ownership.extend(disable_native_collisions(stage, self.cargo.cfg.prim_path))
        from balance.workcell import install_workcell
        s['support_center_xy_m'] = s['target_center_xy_m']
        self.workcell = install_workcell(stage, self)
        UsdGeom.Imageable(stage.GetPrimAtPath('/World/BalanceLab/SupportFoot')).MakeInvisible()
        shader = UsdShade.Shader.Get(stage, '/World/BalanceLab/Materials/NaturalWoodSolid/Shader')
        shader.GetInput('diffuseColor').Set(Gf.Vec3f(.69, .73, .76))
        for name, xy, color in [('Receiving', s['object_origin_xy_m'], [.95, .65, .08]),
                                 ('Dispatch', s['target_center_xy_m'], [.08, .65, .40])]:
            x, y = xy; hx, hy = s['target_half_size_xy_m']
            for k, (p, dims) in enumerate([([x-hx, y, z+.0002], [.002, 2*hy, .0002]),
                ([x+hx, y, z+.0002], [.002, 2*hy, .0002]),
                ([x, y-hy, z+.0002], [2*hx, .002, .0002]), ([x, y+hy, z+.0002], [2*hx, .002, .0002])]):
                visual_box(stage, 'Industrial'+name+str(k), p, dims, color)
        visual_box(stage, 'IndustrialScreen', [.84, -.30, z+.13], [.14, .035, .12], [.04, .25, .36])
        for i in range(3):
            visual_box(stage, 'IndustrialScreenLine'+str(i), [.83, -.32, z+.16-.025*i], [.09-i*.015, .002, .007], [.10, .7, .5])
        if s.get('visual_theme') == 'factory-logistics-v1':
            from industrial_transfer.factory_visuals import install_factory_visuals
            self.workcell = install_factory_visuals(stage, self.cargo.cfg.prim_path, z,
                s['object_origin_xy_m'], s['target_center_xy_m'], s['target_half_size_xy_m'])

    def _setup_scene(self):
        PilotTask._setup_scene(self)
        tab = self.uipc_sim.scene.contact_tabular()
        obj, pad = tab.create('industrial_cargo'), tab.create('industrial_fingers')
        obj.apply_to(self.cargo.uipc_meshes[0])
        for sensor in self._tactile_manager.tactiles.values():
            pad.apply_to(sensor.gelpad.uipc_meshes[0])
        resistance = tab.default_model().resistance()
        tab.insert(obj, pad, self.settings['finger_object_friction'], resistance)
        tab.insert(obj, tab.default_element(), self.mu_private, resistance)
        self.contacts_private = dict(cargo_table=float(tab.at(obj.id(), 0).friction_rate()),
            cargo_fingertip=float(tab.at(obj.id(), pad.id()).friction_rate()))
        setup = self.uipc_sim.setup_sim
        def aligned_setup():
            import torch
            from uipc import view
            from envs.utils.transforms import estimate_rigid_transform
            robot = self._robot_manager.robot; q = robot.data.default_joint_pos.clone()
            robot.write_joint_state_to_sim(q, torch.zeros_like(q)); robot.set_joint_position_target(q)
            self.scene.write_data_to_sim(); self.sim.forward(); self.scene.update(dt=self.physics_dt)
            audit = {}
            for name, sensor in self._tactile_manager.tactiles.items():
                gel, att = sensor.gelpad, sensor.attachment
                target = att._compute_aim_positions()
                points = np.asarray(gel.geo_slot_list[0].geometry().positions().view()).reshape(-1, 3).copy()
                transform = estimate_rigid_transform(points[att.attachment_points_idx], target)
                moved = points@transform[:3, :3].T+transform[:3, 3]
                error = float(np.linalg.norm(moved[att.attachment_points_idx]-target, axis=1).max())
                geo, rest = self.uipc_sim.scene.geometries().find(gel.obj_id)
                for geometry in (geo.geometry(), rest.geometry(), gel.uipc_meshes[0]):
                    view(geometry.positions())[:] = moved.reshape(-1, 3, 1)
                gel.init_vertex_pos = torch.as_tensor(moved, device=self.device, dtype=torch.float64)
                gel.init_world_transform = torch.as_tensor(transform, device=self.device, dtype=torch.float64)@gel.init_world_transform
                gel.update(dt=self.physics_dt); audit[name] = dict(max_attachment_error_m=error)
            self.initialization_alignment_private = audit
            setup()
        self.uipc_sim.setup_sim = aligned_setup

    def mass_audit(self):
        live = read_dynamic_mass(self.cargo)
        geo = self.cargo.geo_slot_list[0].geometry()
        flags = {key: bool(np.any(attr.view())) if (attr := geo.instances().find(key)) is not None else False
                 for key in ('is_fixed', 'is_constrained')}
        if not np.isclose(live['mass_kg'], self.mass_private, rtol=2e-5) or any(flags.values()):
            raise RuntimeError('Cargo is not the requested unconstrained physical mass')
        return dict(**live, **flags, contacts=self.contacts_private,
                    normal_grip_recipes_n=self.settings['grip_normal_per_finger_n'],
                    cargo_state_writes_after_spawn=0, cargo_constraints=0, direct_cargo_forces=0,
                    native_control=self.native_control_parameters())

    def _step(self, is_save=True):
        import json
        from sim.tcp import get_tcp_pose
        if self.plan_success is False:
            raise RuntimeError('Simulator plan flag stopped physics')
        self.step_count += 1; self.substep_rows = []; self.coupling_substep_samples = []
        for _ in range(self.cfg.decimation):
            if hasattr(self, 'reaction_bridge'): self.reaction_bridge.apply()
            self.scene.write_data_to_sim(); self.sim.step(render=False)
            self.scene.update(dt=self.physics_dt); self._actor_manager.update(dt=self.physics_dt)
            for sensor in self._tactile_manager.tactiles.values(): sensor.gelpad.update(dt=self.physics_dt)
            self.physics_substep_count += 1
            if not hasattr(self, 'reaction_bridge'): continue
            self.reaction_bridge.retrieve()
            nodes = np.asarray(self.cargo.vertices).reshape(-1, 3).copy()
            previous = getattr(self, 'previous_nodes_private', nodes)
            velocity = (nodes-previous)/self.physics_dt; self.previous_nodes_private = nodes
            tcp = get_tcp_pose(self._robot_manager).tolist()
            contact = list(self.reaction_bridge.last.values())
            robot = self._robot_manager.robot
            up = nodes[4:].mean(0)-nodes[:4].mean(0)
            upright = float(up[2]/max(np.linalg.norm(up), 1e-12))
            row = dict(physics_substep=self.physics_substep_count, dt_s=self.physics_dt,
                time_s=(self.phase_clock.time_at(self.physics_substep_count) if hasattr(self,'phase_clock') else self.physics_substep_count*self.physics_dt), phase=self.phase,
                cargo_position_m=nodes.mean(0).tolist(), cargo_min_m=nodes.min(0).tolist(), cargo_max_m=nodes.max(0).tolist(),
                cargo_velocity_m_s=velocity.mean(0).tolist(), cargo_max_vertex_speed_m_s=float(np.linalg.norm(velocity, axis=1).max()),
                cargo_upright_cosine=upright,
                tcp_pose_wxyz=tcp, finger_q_m=robot.data.joint_pos[0, self._robot_manager._gripper_ids].tolist(),
                pad_contact_world_n=[v['contact_force_world_N'] for v in contact],
                pad_contact_norm_n=[v['contact_force_norm_N'] for v in contact],
                pad_body_position_m=[v['body_position_world_m'] for v in contact],
                finger_reference_m=self.control_command.get('finger_reference_m'),
                normal_target_n=self.control_command.get('normal_target_n'),
                joint_position=robot.data.joint_pos[0].tolist(), joint_velocity=robot.data.joint_vel[0].tolist())
            if not np.isfinite(np.r_[nodes.ravel(), velocity.ravel(), tcp]).all():
                raise RuntimeError('Nonfinite native state')
            self.substep_rows.append(row)
            if self.physics_file: self.physics_file.write(json.dumps(row, separators=(',', ':'))+'\n')
        self.physical_state_step = self.step_count; self._update_render()
        if self.trace_callback: self.trace_callback(self)
        if self.trace_callback is None and self.step_count % 30 == 0:
            from industrial_transfer.arm_worker import write
            write(self.output_dir/'status.json', dict(state='initializing', phase=self.phase,
                control_step=self.step_count, physical_time_s=(self.phase_clock.time_at(self.physics_substep_count) if hasattr(self,'phase_clock') else self.physics_substep_count*self.physics_dt)))
        if self.step_count % 120 == 0: print('INDUSTRIAL_ARM_STEP', self.step_count, self.phase, flush=True)
