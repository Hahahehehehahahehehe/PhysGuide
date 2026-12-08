"""Read-only equipment calibration for NEW protocol packages, never object state.

Geometry comes from a separate, unmodified CAD stage, not loaded gel vertices.
The live task is accessed only for tabletop registration and robot/camera poses.
Install before worker construction. No simulation step, state setter or scorer.
"""
from pathlib import Path
import copy
import hashlib
import math

PROFILE = 'equipment_calibration_v1'
LINKS = [f'panda_link{i}' for i in range(8)] + ['panda_hand', 'panda_leftfinger', 'panda_rightfinger',
    'gelsight_mini_case_left', 'gelsight_mini_case_right', 'gelpad_left', 'gelpad_right']
JOINTS = [f'panda_joint{i}' for i in range(1, 9)] + ['panda_hand_joint', 'panda_finger_joint1',
    'panda_finger_joint2', 'gsmini_left_joint', 'gsmini_right_joint']


def pose_matrix(position, quaternion):
    import numpy as np
    p, q = np.asarray(position, float), np.asarray(quaternion, float)
    if p.shape != (3,) or q.shape != (4,) or not np.isfinite(p).all() or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1) > 1e-4:
        raise ValueError('Invalid own-robot pose')
    w, x, y, z = q / np.linalg.norm(q)
    t = np.eye(4)
    t[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                  [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                  [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    t[:3, 3] = p
    return t


def cad_geometry(asset_path):
    """Only explicitly named robot parts. No world/obstacle bounding boxes."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics, Sdf
    path = Path(asset_path).resolve(strict=True)
    # Exclude even unrelated CAD file world/environment references from loading.
    mask = Usd.StagePopulationMask([Sdf.Path('/panda')])
    stage = Usd.Stage.OpenMasked(str(path), mask, load=Usd.Stage.LoadNone)
    root = stage.GetDefaultPrim()
    if not root or str(root.GetName()) != 'panda' or abs(UsdGeom.GetStageMetersPerUnit(stage)-1.) > 1e-9:
        raise ValueError('Unregistered metre-valued Franka CAD')
    stage.Load(root.GetPath())
    xforms = UsdGeom.XformCache(Usd.TimeCode.Default())
    rows = []
    for name in LINKS:
        prim = stage.GetPrimAtPath(root.GetPath().AppendChild(name))
        if not prim: raise ValueError('Missing own-robot CAD part: '+name)
        points = []
        inverse = xforms.GetLocalToWorldTransform(prim).GetInverse()
        for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            if child.IsA(UsdGeom.Mesh):
                vertices = np.asarray(UsdGeom.Mesh(child).GetPointsAttr().Get(), dtype=float)
                if vertices.ndim != 2 or vertices.shape[1] != 3: raise ValueError('Missing CAD mesh points')
                matrix = np.asarray(xforms.GetLocalToWorldTransform(child)*inverse)
                points.append((np.c_[vertices, np.ones(len(vertices))] @ matrix)[:, :3])
        if not points: raise ValueError('No CAD mesh for registered part: '+name)
        points = np.concatenate(points)
        low, high = points.min(axis=0), points.max(axis=0)
        if not np.isfinite([low, high]).all() or not ((high-low) > 1e-6).all() or max(high-low) > 2:
            raise ValueError('Incomplete own-robot CAD bounds: '+name)
        rows.append(dict(name=name, minimum_m=low.tolist(), maximum_m=high.tolist()))
    joints = []
    for name in JOINTS:
        found = [p for p in Usd.PrimRange(root) if p.GetName() == name and p.IsA(UsdPhysics.Joint)]
        if len(found) != 1: raise ValueError('Missing/ambiguous robot joint')
        p = found[0]; j = UsdPhysics.Joint(p)
        def frame(n):
            position = getattr(j, f'GetLocalPos{n}Attr')().Get()
            q = getattr(j, f'GetLocalRot{n}Attr')().Get()
            return pose_matrix(position, [q.GetReal(), *q.GetImaginary()]).tolist()
        parent, child = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
        if len(parent) != 1 or len(child) != 1: raise ValueError('Invalid own-robot joint bodies')
        row = dict(name=name, parent=parent[0].name, child=child[0].name,
                   T_parent_from_joint=frame(0), T_child_from_joint=frame(1))
        if p.IsA(UsdPhysics.RevoluteJoint):
            typed = UsdPhysics.RevoluteJoint(p); factor = math.pi/180; row['type'] = 'revolute'
        elif p.IsA(UsdPhysics.PrismaticJoint):
            typed = UsdPhysics.PrismaticJoint(p); factor = 1.; row['type'] = 'prismatic'
        else: typed = None; row['type'] = 'fixed'
        if typed:
            row.update(axis=str(typed.GetAxisAttr().Get()), limits=[float(typed.GetLowerLimitAttr().Get())*factor, float(typed.GetUpperLimitAttr().Get())*factor])
        joints.append(row)
    # Hash the actual CAD layers, including referenced link/sensor geometry.
    layers = []
    for layer in stage.GetUsedLayers():
        if layer.realPath and Path(layer.realPath).is_file():
            layers.append(hashlib.sha256(Path(layer.realPath).read_bytes()).hexdigest())
    return dict(asset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), geometry_layer_sha256=sorted(set(layers)),
                link_local_bounds=rows, joints=joints)


def body_pose(robot, name):
    index = list(robot.body_names).index(name)
    def array(value): return value.detach().cpu().numpy() if hasattr(value, 'detach') else value
    return pose_matrix(array(robot.data.body_link_pos_w[0, index]), array(robot.data.body_link_quat_w[0, index]))


def capture_equipment(task, sensors, geometry):
    """Populate a whitelisted numeric record; callers freeze it at first capture."""
    import numpy as np
    from sim.tcp import HAND_TO_GRASP_CENTRE_M
    robot = task._robot_manager.robot
    base, hand = body_pose(robot, 'panda_link0'), body_pose(robot, 'panda_hand')
    height = float(task.cfg.uipc_sim.ground_height)
    if not math.isfinite(height) or abs(float(task.table_surface['top_height_m'])-height) > 1e-6:
        raise ValueError('Tabletop registrations disagree')
    cameras = []
    for name, frame, t in [('camera_head', 'panda_link0', base), ('camera_wrist', 'panda_hand', hand)]:
        entries = [x['calibration'] for x in sensors['images'] if x['name'] == name]
        if len(entries) != 1: raise ValueError('Missing image-bound camera calibration')
        c = entries[0]
        cameras.append(dict(name=name, parent_frame=frame, T_parent_from_camera_cv=(np.linalg.inv(t) @ np.asarray(c['T_world_from_camera_cv'])).tolist(),
            **{k:copy.deepcopy(c[k]) for k in ['K_native','K_image','native_image_size_wh','image_size_wh','native_to_image_pixel_affine']}))
    tcp = np.eye(4); tcp[:3, 3] = HAND_TO_GRASP_CENTRE_M
    return dict(profile=PROFILE, table_height_world_m=height, T_world_from_base=base.tolist(),
        T_hand_from_tcp=tcp.tolist(), **copy.deepcopy(geometry), cameras=cameras)


def verify_stationary_registration(previous, current):
    """Only camera mount/base numerical roundoff may vary; never update the pin."""
    import numpy as np
    a, b = copy.deepcopy(previous), copy.deepcopy(current)
    for record_a, record_b, field in [(a,b,'T_world_from_base')]+[(x,y,'T_parent_from_camera_cv') for x,y in zip(a['cameras'],b['cameras'])]:
        if not np.allclose(record_a.pop(field), record_b.pop(field), rtol=0, atol=2e-5):
            raise ValueError('Equipment mount changed during episode')
    if a != b: raise ValueError('Static equipment calibration changed during episode')


def install():
    from agent_harness.sensors import NativeSensorPort
    if getattr(NativeSensorPort, '_equipment_v1_installed', False): raise RuntimeError('Calibration already installed')
    original = NativeSensorPort.__call__
    def capture(self):
        step = (int(self.task.step_count), int(self.task.physics_substep_count))
        result = original(self)
        if not hasattr(self, '_equipment_geometry'):
            scale = getattr(self.task._robot_manager.robot.cfg.spawn, 'scale', None)
            if scale is not None and tuple(scale) != (1., 1., 1.):
                raise ValueError('Scaled robot needs a separately registered CAD calibration')
            self._equipment_geometry = cad_geometry(self.task._robot_manager.robot.cfg.spawn.usd_path)
        current = capture_equipment(self.task, result, self._equipment_geometry)
        if hasattr(self, '_equipment_static'): verify_stationary_registration(self._equipment_static, current)
        else: self._equipment_static = current
        result['equipment_calibration'] = copy.deepcopy(self._equipment_static)
        if step != (int(self.task.step_count), int(self.task.physics_substep_count)):
            raise RuntimeError('Equipment observation advanced physics')
        return result
    NativeSensorPort.__call__ = capture
    NativeSensorPort._equipment_v1_installed = True


def main():
    import argparse, runpy, sys
    p = argparse.ArgumentParser()
    p.add_argument('--module', required=True, choices=['agent_harness.v3_integration','agent_harness.inhand_free_scene','agent_harness.live_com_worker','agent_harness.live_friction_worker',
        'agent_harness.live_mass_worker','agent_harness.live_industrial_worker','agent_harness.live_payload_worker',
        'agent_harness.live_inhand_worker','agent_harness.live_inertia_worker','gravity_compression.agent_worker'])
    args, rest = p.parse_known_args()
    from .native_motion import install as motion_install
    motion_install()
    if args.module == 'gravity_compression.agent_worker':
        from .native_visual import install as visual_install
        visual_install()
    if args.module == 'agent_harness.v3_integration':
        import json
        if json.loads(Path('/live-contract.json').read_bytes())['task'] == 'mass':
            from agent_harness.mass_hand_table_collision_ablation import install as mass_table_filter
            mass_table_filter()
    if args.module == 'agent_harness.inhand_free_scene':
        from agent_harness.inhand_table_contact_ablation import install as table_filter
        table_filter()
        from agent_harness.inhand_fem_table_baseline import install as fem_baseline
        fem_baseline()
    from .native_lifecycle import install as lifecycle_install
    lifecycle_install()
    from .native_limits import install as limits_install
    limits_install()
    from .native_aperture import install as aperture_install
    aperture_install()
    if args.module != 'gravity_compression.agent_worker':
        from .collection_optics_bootstrap import bind
        bind()
    install()
    sys.argv = [args.module, *rest]
    runpy.run_module(args.module, run_name='__main__')


if __name__ == '__main__': main()
