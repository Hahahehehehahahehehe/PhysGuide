"""Loaded after AppLauncher; inherits the pinned finite-motor UniVTAC runtime."""
from pathlib import Path
import numpy as np
from core.sim.univtac_task import PilotTask, TaskCfg
from envs.utils.transforms import Pose
from friction.assets import write_cuboid, visual_box


class FrictionTask(PilotTask):
    def __init__(self, cfg, task_config, track_friction, output_dir, **kwargs):
        self.settings = task_config
        self.appearance_seed = int(cfg.seed if cfg.seed is not None else task_config["seed"])
        self.track_mu = float(track_friction)  # PRIVATE; never put into public observations.
        self.output_dir = Path(output_dir)
        if task_config.get("scene_style")=="friction_curling_v1":
            from friction.curling_style import configure_lighting
            configure_lighting(cfg)
        elif task_config.get("scene_style")=="friction_lab_v1":
            from friction.workcell import configure_lighting
            configure_lighting(cfg)
        super().__init__(cfg, density_multiplier=1.0, **kwargs)

    def _capture_sensors(self):
        if hasattr(self,"friction_curling_visual"):
            from friction.curling_style import update_visuals
            update_visuals(self)
        return super()._capture_sensors()

    def _step(self,is_save=True):
        super()._step(is_save=is_save)
        if self.step_count%20==0:
            print("FRICTION_STEP "+str(self.step_count),flush=True)

    def _setup_scene(self):
        super()._setup_scene()
        # Object constructors apply default element 0. Override only our slider
        # and gels before world initialization; the plane remains element 0.
        tab = self.uipc_sim.scene.contact_tabular()
        self.slider_element = tab.create("friction_slider")
        self.pad_element = tab.create("fixed_fingertips")
        self.slider_element.apply_to(self.can.uipc_meshes[0])
        for pad in self._tactile_manager.tactiles.values():
            self.pad_element.apply_to(pad.gelpad.uipc_meshes[0])
        resistance = tab.default_model().resistance()
        tab.insert(self.slider_element, tab.default_element(), self.track_mu, resistance)
        tab.insert(self.slider_element, self.pad_element,
                   self.settings["finger_slider_friction"], resistance)
        self.contact_parameters_private = {
            "slider_ground": tab.at(self.slider_element.id(), 0).friction_rate(),
            "slider_fingertips": tab.at(self.slider_element.id(), self.pad_element.id()).friction_rate(),
            "slider_element": self.slider_element.id(), "pad_element": self.pad_element.id(),
            "ground_element": 0}

    def create_actors(self):
        import omni.usd
        from sim.coupling import disable_native_collisions
        size = self.settings["slider_size_m"]
        asset = self.output_dir/"assets"/"slider.usda"
        color = [.25,.6,.9]
        track_color = [.2,.22,.25]
        if self.settings.get("appearance_randomization",False):
            rng = np.random.default_rng(self.appearance_seed+17413)
            color = rng.uniform(.15,.85,3).tolist()
            track_color = rng.uniform(.12,.3,3).tolist()
        self.appearance_private = {"seed":self.appearance_seed,"slider_color":color,"track_color":track_color,
            "mass_or_pose_randomized":False,"friction_used_to_choose_appearance":False}
        write_cuboid(asset, size, color=color)
        density = self.settings["mass_kg"]/float(np.prod(size))
        self.can = self._actor_manager.add_from_usd_file(
            name="slider", asset_path=str(asset),
            pose=Pose([-.5, 0, self.cfg.uipc_sim.ground_height+size[2]/2+.001], [1,0,0,0]),
            density=density)
        self.slider = self.can  # Legacy coupling instrumentation uses this alias.
        stage = omni.usd.get_context().get_stage()
        self.uipc_collision_ownership.extend(disable_native_collisions(stage, self.can.cfg.prim_path))
        z = self.cfg.uipc_sim.ground_height
        visual_box(stage, "Track", [.85,0,z-.01995], [1.1,.11,.04], track_color)
        visual_box(stage, "Target", [self.settings["target_x_m"],0,z+.00013],
                   [2*self.settings["target_half_width_m"],.1,.00008], [.15,.8,.25])
        visual_box(stage, "LaunchBoundary", [self.settings["launch_workspace_x_max_m"],0,z+.0002],
                   [.003,.1,.0001], [.9,.55,.15])
        self.workcell_private = {"style":"legacy"}
        if self.settings.get("scene_style")=="friction_curling_v1":
            from friction.curling_style import install_workcell
            self.workcell_private = install_workcell(stage,self)
        elif self.settings.get("scene_style")=="friction_lab_v1":
            from friction.workcell import install_workcell
            self.workcell_private = install_workcell(stage,self)

    def _reset_actors(self):
        x, y = self.settings["slider_origin_m"]
        z = self.cfg.uipc_sim.ground_height+self.settings["slider_size_m"][2]/2+.0001
        self.can.set_pose(Pose([x,y,z], [1,0,0,0]))

    def pre_move(self):
        # Prepared geometry fixture, shared by all friction values. Initialization
        # is not a successful probe; no object pose is used by the execution policy.
        import torch
        from sim.tcp import tcp_to_hand_pose
        x,y = self.settings["slider_origin_m"]
        tcp = Pose([x,y,self.cfg.uipc_sim.ground_height+self.settings["slider_size_m"][2]/2], [0,1,0,0])
        rm = self._robot_manager
        result = rm.solve_ik(tcp_to_hand_pose(tcp, rm))
        if result["status"] != "Success":
            raise RuntimeError("Prepared fixture IK failed")
        q = rm.robot.data.default_joint_pos.clone()
        q[0, rm._arm_ids] = result["position"]
        q[0, rm._gripper_ids] = .026
        rm.robot.set_joint_position_target(q)
        rm.robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        self.delay(8, is_save=False)

    def check_success(self):
        return False  # Full final scoring requires independent rest/stability history.

    def check_early_stop(self):
        return False
