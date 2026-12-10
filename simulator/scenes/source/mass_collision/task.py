"""Two unconstrained UIPC affine bodies and a real enclosed receiver lane."""
from pathlib import Path
import numpy as np
from core.sim.univtac_task import PilotTask, TaskCfg, read_dynamic_mass
from envs.utils.transforms import Pose
from stiffness.task import StiffnessTask


class MassCollisionTask(StiffnessTask):
    # Reuse the finite fixture approach and pre-play gel alignment convention.
    # All actor construction, contact definitions, dynamics tracing and audits
    # are task-specific; no existing task source is edited.
    def __init__(self,cfg,settings,mass_kg,output_dir,**kwargs):
        self.settings=dict(settings);self.settings['object_size_m']=settings['striker_size_m']
        self.mass_kg=float(mass_kg);self.output_dir=Path(output_dir);self.appearance_seed=int(cfg.seed)
        if not np.isfinite(mass_kg) or not settings['mass_range_kg'][0]<=mass_kg<=settings['mass_range_kg'][1]:
            raise ValueError('Striker mass outside candidate range')
        from balance.workcell import configure_lighting
        configure_lighting(cfg)
        PilotTask.__init__(self,cfg,density_multiplier=1.,**kwargs)

    def _capture_sensors(self):
        if hasattr(self,'curling_visual_followers'):
            from mass_collision.curling import update_visuals
            update_visuals(self)
        return super()._capture_sensors()

    def create_actors(self):
        import omni.usd
        from tacex_uipc import UipcObjectCfg
        from friction.assets import write_cuboid
        from sim.coupling import disable_native_collisions
        from pxr import UsdGeom,UsdShade,Sdf,Gf
        s=self.settings;ground=self.cfg.uipc_sim.ground_height
        stage=omni.usd.get_context().get_stage();self.fixtures=[]
        if 'curling' in s:
            from mass_collision.curling import create_actors
            create_actors(self,stage)
            return
        rng=np.random.default_rng(self.appearance_seed+801)
        color=np.clip(np.array([.2,.46,.68])+rng.uniform(-.04,.04,3),0,1)
        def actor(name,size,center,mass,color,kinematic=False):
            path=self.output_dir/'assets'/(name+'.usda');write_cuboid(path,size,color)
            return self._actor_manager.add_from_usd_file(name=name,asset_path=str(path),
                pose=Pose(center,[1,0,0,0]),density=mass/float(np.prod(size)),
                constitution_cfg=UipcObjectCfg.AffineBodyConstitutionCfg(kinematic=kinematic))
        self.striker=self.can=actor('striker',s['striker_size_m'],
            [*s['object_origin_xy_m'],ground+s['striker_size_m'][2]/2+s['initial_ground_gap_m']],self.mass_kg,color)
        self.target=actor('target_slider',s['target_size_m'],
            [*s['target_initial_xy_m'],ground+s['target_size_m'][2]/2+s['initial_ground_gap_m']],s['target_mass_kg'],[.68,.37,.16])
        # Each moving body and pad is UIPC-only. Kinematic cover colliders also
        # remain native static colliders to stop the robot palm entering the lane.
        for obj in [self.striker,self.target]:
            self.uipc_collision_ownership.extend(disable_native_collisions(stage,obj.cfg.prim_path))
        entry,end=s['cover_entry_x_m'],s['cover_end_x_m'];length=end-entry
        t=s['cover_thickness_m'];h=s['cover_clear_height_m'];w=s['lane_half_width_m']
        definitions=[('LaneLeft',[length,t,h],[.5*(entry+end),-w-t/2,ground+h/2]),
                     ('LaneRight',[length,t,h],[.5*(entry+end),w+t/2,ground+h/2]),
                     ('LaneRoof',[length,2*w+2*t,t],[.5*(entry+end),0,ground+h+t/2]),
                     ('LaneEnd',[t,2*w+2*t,h],[end+t/2,0,ground+h/2])]
        material=UsdShade.Material.Define(stage,'/World/MassLane/Glass')
        shader=UsdShade.Shader.Define(stage,'/World/MassLane/Glass/Shader');shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.7,.85,.9))
        shader.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(.12)
        shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.3)
        shader.CreateOutput('surface',Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
        for name,size,center in definitions:
            obj=actor(name,size,center,1000*np.prod(size),[.7,.85,.9],True)
            self.fixtures.append(obj)
            prims=[p for p in stage.Traverse() if p.GetPath().pathString.startswith(obj.cfg.prim_path.replace('env_.*','env_0'))]
            for prim in prims:
                if prim.IsA(UsdGeom.Mesh):UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
        from balance.workcell import install_workcell
        self.settings['support_center_xy_m']=s['target_center_xy_m']
        self.workcell_private=install_workcell(stage,self)
        UsdGeom.Imageable(stage.GetPrimAtPath('/World/BalanceLab/SupportFoot')).MakeInvisible()
        from mass_collision.visuals import install_goal_markings
        self.goal_visuals_private=install_goal_markings(stage,s,ground)
        self.appearance_private=dict(seed=self.appearance_seed,striker_color=color.tolist(),mass_used_to_select_appearance=False)

    def _setup_scene(self):
        PilotTask._setup_scene(self)
        tab=self.uipc_sim.scene.contact_tabular();resistance=tab.default_model().resistance();s=self.settings
        striker=tab.create('mass_striker');target=tab.create('fixed_mass_target');pad=tab.create('mass_fingers');wall=tab.create('lane_cover')
        self.mass_contact_elements_private=dict(striker=striker,target=target,ground=tab.default_element())
        ice=[]
        for name,obj,mu in getattr(self,'ice_fixtures',[]):
            element=tab.create('ice_'+name);element.apply_to(obj.uipc_meshes[0])
            ice.append((name,element,mu))
        if ice:
            self.mass_contact_elements_private['ice']={name:element for name,element,_ in ice}
            self.mass_contact_elements_private['ground']=self.mass_contact_elements_private['ice']['rough']
        for element,obj in [(striker,self.striker),(target,self.target)]:element.apply_to(obj.uipc_meshes[0])
        for p in self._tactile_manager.tactiles.values():pad.apply_to(p.gelpad.uipc_meshes[0])
        for obj in self.fixtures:wall.apply_to(obj.uipc_meshes[0])
        # All cover parts and the table are fixed to the workcell. Their shared
        # seams are intentional; fixed-fixed IPC contacts would make the initial
        # scene invalid. Keep every moving-body/cover and moving-body/table pair.
        fixed_pairs=[(wall,wall),(wall,tab.default_element())]
        for _,element,_ in ice:
            fixed_pairs.extend([(element,tab.default_element()),(element,wall)])
            fixed_pairs.extend((element,other) for _,other,_ in ice)
        for a,b in fixed_pairs:tab.insert(a,b,0.,resistance,enable=False)
        self.fixed_contact_private=[dict(elements=[a.id(),b.id()],enabled=bool(tab.at(a.id(),b.id()).is_enabled()))
                                    for a,b in fixed_pairs]
        if any(pair['enabled'] for pair in self.fixed_contact_private):
            raise RuntimeError('Fixed workcell contact exclusions were not applied')
        pairs=[(striker,pad,s['finger_object_friction']),(target,pad,s['finger_object_friction'])]
        if 'stone_pair_collision' in s:
            from mass_collision.impulse import validate_pair
            validate_pair(s)
            tab.insert(striker,target,0.,resistance,enable=False)
            if tab.at(striker.id(),target.id()).is_enabled():
                raise RuntimeError('IPC stone-pair contact must be disabled for the rigid impulse model')
        else:
            pairs.append((striker,target,s['object_object_friction']))
        self.floor_contact_ownership_private=[]
        for body in [striker,target]:
            if ice:
                # Disable the infinite plane for moving stones. Coplanar ice
                # meshes own all their floor contacts; never double friction.
                tab.insert(body,tab.default_element(),0.,resistance,enable=False)
                if tab.at(body.id(),tab.default_element().id()).is_enabled():
                    raise RuntimeError('Curling stone still contacts the infinite plane')
                self.floor_contact_ownership_private.append(dict(body_element=body.id(),
                    infinite_plane_enabled=False,physical_floor_elements=[element.id() for _,element,_ in ice]))
                pairs.extend((body,element,mu) for _,element,mu in ice)
            else:
                pairs.append((body,tab.default_element(),s['table_object_friction']))
            pairs.append((body,wall,s['wall_object_friction']))
        for a,b,mu in pairs:tab.insert(a,b,mu,resistance)
        self.contact_private=[dict(elements=[a.id(),b.id()],friction=tab.at(a.id(),b.id()).friction_rate()) for a,b,_ in pairs]
        setup=self.uipc_sim.setup_sim
        def aligned_setup():
            import torch
            from uipc import view
            from envs.utils.transforms import estimate_rigid_transform
            robot=self._robot_manager.robot;q=robot.data.default_joint_pos.clone()
            robot.write_joint_state_to_sim(q,torch.zeros_like(q));robot.set_joint_position_target(q)
            self.scene.write_data_to_sim();self.sim.forward();self.scene.update(dt=self.physics_dt)
            audit={}
            for name,pad in self._tactile_manager.tactiles.items():
                gel=pad.gelpad;att=pad.attachment;target=att._compute_aim_positions()
                points=np.asarray(gel.geo_slot_list[0].geometry().positions().view()).reshape(-1,3).copy()
                transform=estimate_rigid_transform(points[att.attachment_points_idx],target)
                moved=points@transform[:3,:3].T+transform[:3,3]
                error=float(np.linalg.norm(moved[att.attachment_points_idx]-target,axis=1).max())
                if error>1e-5:raise RuntimeError('Mass-task gel alignment failed')
                geo,rest=self.uipc_sim.scene.geometries().find(gel.obj_id)
                for geometry in [geo.geometry(),rest.geometry(),gel.uipc_meshes[0]]:view(geometry.positions())[:]=moved.reshape(-1,3,1)
                gel.init_vertex_pos=torch.as_tensor(moved,device=self.device,dtype=torch.float64)
                gel.init_world_transform=torch.as_tensor(transform,device=self.device,dtype=torch.float64)@gel.init_world_transform
                gel.update(dt=self.physics_dt);audit[name]=dict(max_attachment_error_m=error)
            self.initialization_alignment_private=audit;setup()
        self.uipc_sim.setup_sim=aligned_setup

    def _reset_actors(self):
        if getattr(self,'initial_scene_prepared',False):raise RuntimeError('Create a fresh worker for every mass episode')
        self.initial_scene_prepared=True

    def ground_truth_parameters(self):
        tab=self.uipc_sim.scene.contact_tabular();elements=self.mass_contact_elements_private
        return dict(source='ground_truth_diagnostic',predictor_bypassed=True,
            striker_mass_kg=float(read_dynamic_mass(self.striker)['mass_kg']),
            target_mass_kg=float(read_dynamic_mass(self.target)['mass_kg']),
            striker_table_friction_coefficient=float(tab.at(elements['striker'].id(),elements['ground'].id()).friction_rate()),
            target_table_friction_coefficient=float(tab.at(elements['target'].id(),elements['ground'].id()).friction_rate()))

    def task_environment_conditions(self):
        from mass_collision.environment import read_task_environment_conditions
        return read_task_environment_conditions(self,read_dynamic_mass)

    def initialize_pair_collision(self):
        if 'stone_pair_collision' in self.settings:
            from mass_collision.impulse import RigidPairCollision
            self.rigid_pair=RigidPairCollision(self,read_dynamic_mass)

    def mass_audit(self):
        from balance.geometry import mass_properties
        audit={}
        for name,obj,expected in [('striker',self.striker,self.mass_kg),('target',self.target,self.settings['target_mass_kg'])]:
            live=read_dynamic_mass(obj);geo=obj.geo_slot_list[0].geometry()
            points=np.asarray(geo.positions().view()).reshape(-1,3);tets=np.asarray(geo.tetrahedra().topo().view()).reshape(-1,4)
            props=mass_properties(points,tets,live['density_kg_m3'])
            if not np.isclose(live['mass_kg'],expected,rtol=2e-5):raise RuntimeError('Actual '+name+' mass mismatch')
            fixed=geo.instances().find('is_fixed');constrained=geo.instances().find('is_constrained')
            if (fixed is not None and np.any(fixed.view())) or (constrained is not None and np.any(constrained.view())):
                raise RuntimeError('Moving mass body must not be fixed or constrained')
            audit[name]={**live,**props,'actor_type':obj.actor_type,'unconstrained':True}
        active=self.uipc_sim.sio.to_json()['__data__']['config']
        case_clearance={}
        if 'curling' in self.settings:
            from mass_collision.curling import native_case_clearance
            case_clearance=native_case_clearance(self)
        return dict(bodies=audit,contacts=self.contact_private,fixed_structure_contacts=self.fixed_contact_private,
                    native_control_private=self.native_control_parameters(),
                    floor_contact_ownership=self.floor_contact_ownership_private,
                    native_sensor_case_floor_clearance_m=case_clearance,
                    task_environment_conditions=self.task_environment_conditions(),
                    solver={k:active[section][k] for section,k in
                    [('contact','eps_velocity'),('newton','velocity_tol'),('linear_system','tol_rate')]},
                    normalized_mass_distribution_fixed=True,rotational_inertia_scales_with_mass=True)

    def queue_launch_arm_reference(self,start,velocity,duration_s):
        from friction.drive import PhysicsStepJointReference
        if getattr(self,'pending_launch_arm_reference',None) is not None:
            raise RuntimeError('Unconsumed finite arm reference')
        if not np.isclose(duration_s,self.cfg.decimation*self.physics_dt,rtol=0,atol=1e-12):
            raise ValueError('Arm reference duration differs from the physics clock')
        cfg=self.settings['release_control'];rm=self._robot_manager
        limits=rm.robot.root_physx_view.get_dof_max_velocities()[0].to(self.device)[rm._arm_ids]
        self.pending_launch_arm_reference=PhysicsStepJointReference(start,velocity,self.cfg.decimation,self.physics_dt,
            feedback_gain=cfg.get('arm_velocity_feedback_gain',0.),
            correction_limit=cfg.get('arm_velocity_correction_limit_rad_s',0.),velocity_limits=limits,
            correction_time_constant_s=cfg.get('arm_velocity_correction_time_constant_s',0.),
            initial_correction=getattr(self,'launch_arm_velocity_correction',None))

    def _step(self,is_save=True):
        if self.plan_success is False:return
        self.step_count+=1;self.collision_substeps_private=[];self.coupling_substep_samples=[]
        reference=getattr(self,'pending_launch_arm_reference',None)
        self.pending_launch_arm_reference=None
        for substep in range(self.cfg.decimation):
            drive_sample={}
            if reference is not None:
                rm=self._robot_manager;reported=rm.robot.data.joint_vel[0,rm._arm_ids]
                current=rm.robot.data.joint_pos[0,rm._arm_ids].clone()
                previous=getattr(self,'launch_previous_joint_position',None)
                measured=reported;measurement='native_joint_velocity'
                if self.settings['release_control'].get('arm_velocity_measurement')=='joint_position_difference':
                    from friction.drive import position_difference_velocity
                    if previous is not None:
                        measured=position_difference_velocity(current,previous,self.physics_dt)
                        measurement='joint_position_difference'
                    else:measurement='native_velocity_first_sample_only'
                self.launch_previous_joint_position=current
                commanded=reference.command_velocity(measured);target=reference.at(substep+1)
                self.launch_arm_velocity_correction=reference.correction
                rm.set_arm(target,vel=commanded,force=False)
                if substep in (0,self.cfg.decimation-1):
                    drive_sample={'arm_drive_private':dict(reference_fraction=(substep+1)/self.cfg.decimation,
                        target_q_rad=target.tolist(),nominal_qd_rad_s=reference.velocity.tolist(),
                        measured_qd_rad_s=measured.tolist(),command_qd_rad_s=commanded.tolist(),
                        native_reported_qd_rad_s=reported.tolist(),velocity_measurement=measurement,
                        feedback_gain=reference.feedback_gain,
                        correction_time_constant_s=reference.correction_time_constant_s)}
            impulse_before=len(self.rigid_pair.events) if hasattr(self,'rigid_pair') else 0
            if hasattr(self,'rigid_pair'):self.rigid_pair.before_step()
            if hasattr(self,'reaction_bridge'):self.reaction_bridge.apply()
            self.scene.write_data_to_sim();self.sim.step(render=False);self.scene.update(dt=self.cfg.sim.dt)
            self._actor_manager.update(dt=self.cfg.sim.dt)
            for pad in self._tactile_manager.tactiles.values():pad.gelpad.update(dt=self.cfg.sim.dt)
            self.physics_substep_count+=1
            if hasattr(self,'reaction_bridge'):
                self.reaction_bridge.retrieve()
                from sim.gripper import assert_synchronized
                assert_synchronized(self._robot_manager)
                states={};previous=getattr(self,'previous_substep_nodes_private',{})
                current={}
                for name,obj in [('striker',self.striker),('target',self.target)]:
                    points=np.asarray(obj.vertices).reshape(-1,3).copy();current[name]=points
                    velocity=(points-previous[name])/self.physics_dt if name in previous else np.zeros_like(points)
                    states[name]=dict(position_m=points.mean(0).tolist(),min_m=points.min(0).tolist(),max_m=points.max(0).tolist(),
                                      velocity_m_s=velocity.mean(0).tolist(),max_vertex_speed_m_s=float(np.linalg.norm(velocity,axis=1).max()))
                    if 'curling' in self.settings:
                        states[name]['max_goal_radius_m']=float(np.linalg.norm(
                            points[:,:2]-np.asarray(self.settings['target_center_xy_m']),axis=1).max())
                self.older_substep_nodes_private=previous
                self.previous_substep_nodes_private=current
                self.previous_substep_duration_s=float(self.physics_dt)
                contact=list(self.reaction_bridge.last.values())
                self.collision_substeps_private.append(dict(physics_substep=self.physics_substep_count,dt_s=float(self.physics_dt),
                    **states,gap_x_m=states['target']['min_m'][0]-states['striker']['max_m'][0],
                    pad_contact_N=[p['contact_force_norm_N'] for p in contact],
                    pad_contact_world_N=[p['contact_force_world_N'] for p in contact],
                    **drive_sample,
                    **({'pair_impulse_index':impulse_before} if hasattr(self,'rigid_pair') and len(self.rigid_pair.events)>impulse_before else {})))
        self.physical_state_step=self.step_count;self._update_render()
        if self.trace_callback:self.trace_callback(self)
        if self.step_count%80==0:print('MASS_COLLISION_STEP '+str(self.step_count),flush=True)
