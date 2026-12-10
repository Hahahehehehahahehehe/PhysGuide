"""One moving UIPC body: identical shell, fixed mass, hidden movable ballast."""
from pathlib import Path
import numpy as np
from core.sim.univtac_task import PilotTask,TaskCfg,read_dynamic_mass
from envs.utils.transforms import Pose
from balance.geometry import weighted_beam,mass_properties,write_mesh,surface_faces
from friction.assets import cuboid_mesh


class BalanceTask(PilotTask):
    def __init__(self,cfg,settings,com_x,output_dir,**kwargs):
        self.settings=settings;self.com_x=float(com_x);self.output_dir=Path(output_dir)
        self.appearance_seed=int(cfg.seed)
        if not settings['com_range_m'][0]<=com_x<=settings['com_range_m'][1]:raise ValueError('COM outside task range')
        from balance.workcell import configure_lighting
        configure_lighting(cfg)
        super().__init__(cfg,density_multiplier=1.,**kwargs)

    def load_robot_and_sensors(self,cfg):
        # PilotTask writes its defaults before BaseTask calls this hook.
        # UipcRLEnv copies cfg into Scene immediately afterwards, before
        # _setup_scene/_setup_base_scene. Later cfg edits do NOT change Scene.
        cfg=super().load_robot_and_sensors(cfg)
        solver=self.settings.get('solver',{})
        for section,key in [('contact','eps_velocity'),('newton','velocity_tol'),('linear_system','tol_rate')]:
            if key in solver:setattr(getattr(cfg.uipc_sim,section),key,float(solver[key]))
        return cfg

    def create_actors(self):
        import omni.usd
        from sim.coupling import disable_native_collisions
        from tacex_uipc import UipcObjectCfg
        s=self.settings
        p,t,f,props=weighted_beam(s['beam_size_m'],s['wall_thickness_m'],s['ballast_size_m'],self.com_x)
        color=np.clip(np.array([.12,.43,.67])+np.random.default_rng(self.appearance_seed+419).uniform(-.035,.035,3),0,1)
        asset=self.output_dir/'assets/weighted-beam.usda';write_mesh(asset,p,t,f,color)
        self.can=self._actor_manager.add_from_usd_file(name='weighted_beam',asset_path=str(asset),
            pose=Pose([-.5,0,self.cfg.uipc_sim.ground_height+s['beam_size_m'][2]/2+.001],[1,0,0,0]),
            density=s['mass_kg']/props['volume_m3'])
        self.slider=self.beam=self.can
        self.mesh_design_private=props
        # One watertight support mesh. A 0.1 mm ground gap avoids initial IPC
        # intersections; the kinematic support's top remains exactly nominal.
        size=[*s['support_size_m'][:2],s['support_size_m'][2]-.0001]
        pp,tt,ff=cuboid_mesh(size);pp[:,2]+=(s['support_size_m'][2]+.0001)/2
        support_asset=self.output_dir/'assets/support.usda';write_mesh(support_asset,pp,tt,ff,[.27,.42,.48])
        self.support=self._actor_manager.add_from_usd_file(name='balance_support',asset_path=str(support_asset),
            pose=Pose([*s['support_center_xy_m'],self.cfg.uipc_sim.ground_height],[1,0,0,0]),
            constitution_cfg=UipcObjectCfg.AffineBodyConstitutionCfg(kinematic=True),density=1000.)
        stage=omni.usd.get_context().get_stage()
        for actor in [self.beam,self.support]:
            self.uipc_collision_ownership.extend(disable_native_collisions(stage,actor.cfg.prim_path))
        from balance.workcell import install_workcell
        self.workcell_private=install_workcell(stage,self)
        self.appearance_private={'seed':self.appearance_seed,'beam_color':color.tolist(),'com_used_to_select_appearance':False}

    def _setup_scene(self):
        # This binding lacks Scene.config(); SceneIO serializes the actual
        # copied C++ config. Assert it before creating expensive scene assets.
        active=self.uipc_sim.sio.to_json()['__data__']['config']
        self.solver_active_private={key:active[section][key]
            for section,key in [('contact','eps_velocity'),('newton','velocity_tol'),('linear_system','tol_rate'),('contact','d_hat')]}
        for section,key in [('contact','eps_velocity'),('newton','velocity_tol'),('linear_system','tol_rate')]:
            if not np.isclose(active[section][key],getattr(getattr(self.cfg.uipc_sim,section),key),rtol=1e-10,atol=0):
                raise RuntimeError('Requested/active UIPC solver config mismatch: '+key)
        super()._setup_scene()
        tab=self.uipc_sim.scene.contact_tabular();beam=tab.create('weighted_beam');pad=tab.create('balance_fingers');support=tab.create('balance_support')
        beam.apply_to(self.beam.uipc_meshes[0]);support.apply_to(self.support.uipc_meshes[0])
        for p in self._tactile_manager.tactiles.values():pad.apply_to(p.gelpad.uipc_meshes[0])
        resistance=tab.default_model().resistance()
        tab.insert(beam,pad,self.settings['finger_object_friction'],resistance)
        tab.insert(beam,support,self.settings['support_object_friction'],resistance)
        tab.insert(beam,tab.default_element(),self.settings['support_object_friction'],resistance)

    def _reset_actors(self):
        if self.settings.get('_diagnostic_support_rest',False):
            s=self.settings
            self.beam.set_pose(Pose([s['support_center_xy_m'][0]-self.com_x,s['support_center_xy_m'][1],
                self.cfg.uipc_sim.ground_height+s['support_size_m'][2]+s['beam_size_m'][2]/2+.001],[1,0,0,0]))
            return
        self.beam.set_pose(Pose([*self.settings['object_origin_xy_m'],self.cfg.uipc_sim.ground_height+self.settings['beam_size_m'][2]/2+.0001],[1,0,0,0]))

    def pre_move(self):
        import torch
        from sim.tcp import tcp_to_hand_pose
        tcp=Pose([*self.settings['object_origin_xy_m'],self.cfg.uipc_sim.ground_height+self.settings['beam_size_m'][2]/2],[0,1,0,0])
        rm=self._robot_manager;result=rm.solve_ik(tcp_to_hand_pose(tcp,rm))
        if result['status']!='Success':raise RuntimeError('Balance fixture IK failed')
        q=rm.robot.data.default_joint_pos.clone();q[0,rm._arm_ids]=result['position'];q[0,rm._gripper_ids]=self.settings['open_joint_m']
        rm.robot.set_joint_position_target(q);rm.robot.write_joint_state_to_sim(q,torch.zeros_like(q))
        self.delay(8,is_save=False)

    def mass_audit(self):
        geo=self.beam.geo_slot_list[0].geometry()
        rest=np.asarray(geo.positions().view()).reshape(-1,3)
        local=(rest-self.beam.init_pose.p)@self.beam.init_pose.R
        rho=float(np.asarray(geo.meta().find('mass_density').view()).reshape(-1)[0])
        tets=np.asarray(geo.tetrahedra().topo().view()).reshape(-1,4)
        props=mass_properties(local,tets,rho)
        live=read_dynamic_mass(self.beam)
        if not np.isclose(props['mass_kg'],self.settings['mass_kg'],rtol=2e-5) or not np.allclose(props['center_m'],[self.com_x,0,0],atol=2e-6):
            raise RuntimeError('Actual UIPC mass/COM does not match requested physical treatment')
        return {**props,'uipc_mass':live,'design':self.mesh_design_private,
                'source':'Live UIPC rest tetrahedra and density; uniform material shell + fixed internal ballast'}

    def _step(self,is_save=True):
        super()._step(is_save=is_save)
        if self.step_count%40==0:print('BALANCE_STEP '+str(self.step_count),flush=True)

    def check_success(self):return False
    def check_early_stop(self):return False
