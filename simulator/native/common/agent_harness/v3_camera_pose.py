"""Native tactile camera extrinsics from the authored rigid mount.

Fabric/render transforms can lag PhysX between render frames. FEM projection
needs the current physical sensor pose, not that render-cache pose.
"""
import json
import numpy as np


def install(task, output):
    import torch
    from pxr import UsdGeom
    from isaaclab.utils.math import (quat_from_matrix, combine_frame_transforms,
                                     convert_camera_frame_orientation_convention)
    if getattr(task,'_v3_native_camera_pose',False):return
    robot=task._robot_manager.robot
    before_q=robot.root_physx_view.get_dof_positions().clone()
    before_v=robot.root_physx_view.get_dof_velocities().clone()
    frame=int(task.uipc_sim.world.frame());proof=[]
    for name,pad in task._tactile_manager.tactiles.items():
        camera=pad.sensor.marker_motion_simulator.marker_motion_sim.camera
        body_id=int(pad.attachment.rigid_body_id[0])
        if len(camera._sensor_prims)!=1:raise RuntimeError('Native tactile camera requires one physical sensor per pad')
        prim=camera._sensor_prims[0].GetPrim();body=prim
        while body and body.GetName()!=robot.body_names[body_id]:body=body.GetParent()
        if not body:raise RuntimeError('Tactile camera is not below its declared attachment body')
        cache=UsdGeom.XformCache()
        camera_world=np.asarray(cache.GetLocalToWorldTransform(prim)).T
        body_world=np.asarray(cache.GetLocalToWorldTransform(body)).T
        mount=np.linalg.inv(body_world)@camera_world
        if not np.isfinite(mount).all() or not np.allclose(mount[:3,:3].T@mount[:3,:3],np.eye(3),atol=1e-6):
            raise RuntimeError('Nonrigid tactile camera mount')
        offset=torch.as_tensor(mount[:3,3].copy(),device=robot.device,dtype=torch.float32)[None]
        orientation=quat_from_matrix(torch.as_tensor(mount[:3,:3].copy(),device=robot.device,dtype=torch.float32)[None])
        def update(env_ids,_camera=camera,_id=body_id,_p=offset,_q=orientation):
            pose=robot.root_physx_view.get_link_transforms()[:,_id].clone()
            body_q=pose[:,[6,3,4,5]]
            body_q=body_q/body_q.norm(dim=-1,keepdim=True)
            position,opengl=combine_frame_transforms(pose[:,:3],body_q,_p,_q)
            _camera._data.pos_w[env_ids]=position[env_ids]
            _camera._data.quat_w_world[env_ids]=convert_camera_frame_orientation_convention(
                opengl[env_ids],origin='opengl',target='world')
        camera._update_poses=update
        update(camera._ALL_INDICES)
        proof.append(dict(sensor=name,camera_prim=str(prim.GetPath()),body_prim=str(body.GetPath()),
            body_id=body_id,authored_camera_to_body_opengl=mount.tolist(),
            input='current native PhysX link transform plus immutable authored mount'))
    if not torch.equal(before_q,robot.root_physx_view.get_dof_positions()) or not torch.equal(before_v,robot.root_physx_view.get_dof_velocities()) or frame!=int(task.uipc_sim.world.frame()):
        raise RuntimeError('Sensor-pose installation changed physical state')
    task._v3_native_camera_pose=True
    (output/'native-tactile-camera-pose.json').write_text(json.dumps(dict(pads=proof,
        robot_or_FEM_state_written=False,material_or_GT_read=False,optical_reference_or_calibration_changed=False),indent=2))
