"""Initialization and measurement adapter for the first finite-robot episode."""
import numpy as np
from .task import GravityCompressionTask


class RobotGravityTask(GravityCompressionTask):
    def load_robot_and_sensors(self,cfg):
        cfg=super().load_robot_and_sensors(cfg)
        cfg.uipc_sim.newton.max_iter=self.settings['newton_max_iter']
        cfg.uipc_sim.newton.ccd_tol=1.
        if 'initial_robot_joint_positions_rad' in self.settings:
            q=self.settings['initial_robot_joint_positions_rad']
            if len(q)!=7 or not np.isfinite(q).all():raise ValueError('Seven finite initial arm angles required')
            positions={f'panda_joint{i+1}':float(v) for i,v in enumerate(q)}
            positions['panda_finger_joint.*']=float(self.settings['initial_finger_joint_m'])
            cfg.robot.robot.init_state.joint_pos=positions
        return cfg

    def _setup_scene(self):
        super()._setup_scene()
        tab=self.uipc_sim.scene.contact_tabular()
        # Declare the new probe boundary explicitly. Vertical released loading
        # retains its already qualified pad/weight coefficient.
        tab.insert(*self._gravity_contact_elements,
            self.settings['probe_jaw_friction'],tab.default_model().resistance())
        setup=self.uipc_sim.setup_sim
        def aligned_setup():
            import torch
            from uipc import view
            from envs.utils.transforms import estimate_rigid_transform
            robot=self._robot_manager.robot;q=robot.data.default_joint_pos.clone()
            robot.write_joint_state_to_sim(q,torch.zeros_like(q));robot.set_joint_position_target(q)
            self.scene.write_data_to_sim();self.sim.forward();self.scene.update(dt=self.physics_dt)
            evidence={}
            for name,pad in self._tactile_manager.tactiles.items():
                gel,att=pad.gelpad,pad.attachment;aim=att._compute_aim_positions()
                p=np.asarray(gel.geo_slot_list[0].geometry().positions().view()).reshape(-1,3).copy()
                transform=estimate_rigid_transform(p[att.attachment_points_idx],aim)
                moved=p@transform[:3,:3].T+transform[:3,3]
                error=float(np.linalg.norm(moved[att.attachment_points_idx]-aim,axis=1).max())
                if error>1e-5:raise RuntimeError('Initial gel alignment failed')
                live,rest=self.uipc_sim.scene.geometries().find(gel.obj_id)
                for geo in [live.geometry(),rest.geometry(),gel.uipc_meshes[0]]:
                    view(geo.positions())[:]=moved.reshape(-1,3,1)
                gel.init_vertex_pos=torch.as_tensor(moved,device=self.device,dtype=torch.float64)
                gel.init_world_transform=torch.as_tensor(transform,device=self.device,dtype=torch.float64)@gel.init_world_transform
                gel.update(dt=self.physics_dt);evidence[name]=dict(max_attachment_error_m=error)
            self.initialization_alignment_private=evidence
            setup()
        self.uipc_sim.setup_sim=aligned_setup

    def measure_soft(self):
        p=self._soft_points();self._prepare_measurement_geometry(p)
        g=self._gravity_private_geometry;dt=float(self.cfg.sim.dt*self.cfg.decimation)
        old=getattr(self,'_robot_previous_soft',None)
        speed=float('inf') if old is None else float(np.linalg.norm(p-old,axis=1).max()/dt)
        self._robot_previous_soft=p.copy()
        self.soft_observation=dict(top_mean_z_m=float(g['top_weights']@p[:,2]),maximum_speed_m_s=speed,
            width_x_m=float(np.ptp(p[:,0])),min_J=g['metrics'].measure(p)['min_volume_ratio'])
        return self.soft_observation

    def refresh_unloaded_reference(self):
        if self.selected_weight_id is not None:raise RuntimeError('Reference is immutable after weight selection')
        if max((r['contact_force_norm_N'] for r in self.reaction_bridge.last.values()),default=float('inf'))>.02:
            raise RuntimeError('Cannot zero a loaded block')
        m=self.soft_observation
        if m['maximum_speed_m_s']>self.settings['stable_speed_m_s']:raise RuntimeError('Cannot zero a moving block')
        self.unloaded_top_z_m=m['top_mean_z_m'];self.compression_ruler.set_reference(self.unloaded_top_z_m)
        return self.unloaded_top_z_m
