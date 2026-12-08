"""Image-bound robot camera calibration; no scene/object state is queried."""


def enable_camera_pose_metadata_updates(task):
    """Refresh sensor pose metadata with RGB; never move the camera or robot."""
    manager=getattr(task,'_camera_manager',None)
    if manager is None:return
    for camera in manager.cameras.values():
        if not hasattr(camera.cfg,'update_latest_camera_pose'):
            raise RuntimeError('Unregistered camera pose metadata contract')
        camera.cfg.update_latest_camera_pose=True


def refresh_camera_pose_metadata(task):
    """Read current camera transforms, including an already cached RGB frame.

    The pinned IsaacLab Camera._update_poses only reads the camera Xform view
    into sensor metadata. It does not render, step physics, or set a pose.
    """
    for camera in task._camera_manager.cameras.values():
        camera._update_poses(camera._ALL_INDICES)


def calibrated_image(camera, *, name, native_wh, preview_wh, image_sha256,
                     control_step, native_step):
    import numpy as np

    def array(value):
        return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)

    # A moving camera's reset-time cache is not a valid observation transform.
    if 'wrist' in name.lower() and not camera.cfg.update_latest_camera_pose:
        raise RuntimeError('Moving camera calibration requires per-frame pose refresh')
    data = camera.data
    k = array(data.intrinsic_matrices)[0].astype(float).copy()
    position = array(data.pos_w)[0].astype(float).copy()
    q = array(data.quat_w_ros)[0].astype(float).copy()
    if (k.shape != (3, 3) or position.shape != (3,) or q.shape != (4,)
            or not all(np.isfinite(v).all() for v in [k, position, q])
            or min(k[0, 0], k[1, 1]) <= 0 or np.linalg.norm(q) < .99
            or not np.allclose(k[2], [0, 0, 1])):
        raise RuntimeError('Invalid native camera calibration')
    prim = camera._sensor_prims[0]
    if str(prim.GetProjectionAttr().Get()) != 'perspective':
        raise RuntimeError('Only registered perspective cameras are calibrated')
    usd_prim = prim.GetPrim()
    projection = usd_prim.GetAttribute('cameraProjectionType')
    mode = projection.Get() if projection and projection.IsValid() else None
    if mode not in (None, '', 'pinhole'):
        raise RuntimeError('Unsupported distorted camera projection: '+str(mode))
    w, x, y, z = q / np.linalg.norm(q)
    rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                         [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                         [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    world = np.eye(4); world[:3, :3] = rotation; world[:3, 3] = position
    inverse = np.eye(4); inverse[:3, :3] = rotation.T; inverse[:3, 3] = -rotation.T @ position
    if list(native_wh) != [int(camera.cfg.width), int(camera.cfg.height)]:
        raise RuntimeError('Camera calibration resolution does not match captured RGB')
    sx, sy = np.asarray(preview_wh, dtype=float) / native_wh
    # PIL resampling maps output pixel centres to (u+.5)/scale-.5.
    affine = np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1.]])
    return dict(schema='image-bound-pinhole-v1', camera=name,
        image_sha256=image_sha256, control_step=int(control_step), native_step=int(native_step),
        native_image_size_wh=list(native_wh), image_size_wh=list(preview_wh),
        K_native=k.tolist(), K_image=(affine @ k).tolist(),
        native_to_image_pixel_affine=affine.tolist(),
        T_world_from_camera_cv=world.tolist(), T_camera_cv_from_world=inverse.tolist(),
        projection_model='pinhole', distortion_coefficients=[],
        distortion_source='Native USD perspective projection; cameraProjectionType absent or pinhole',
        camera_axes='CV/ROS: +X right, +Y down, +Z optical forward',
        world_frame='Same metre-valued world frame as robot.tcp_wxyz and public goal geometry',
        pixel_coordinates='u right, v down; integer pixel centres; PIL half-pixel resize mapping',
        transform_convention='Homogeneous column vectors; translation in metres',
        projection='[u,v,1] proportional to K_image @ (T_camera_cv_from_world @ [Xw,Yw,Zw,1])[:3]; positive camera Z only',
        depth_note='Calibration provides rays; RGB alone does not provide metric depth. Use both calibrated views and known public geometry.',
        pose_refresh='per_sensor_frame' if camera.cfg.update_latest_camera_pose else 'registered_static_camera')
