"""Robot/camera calibration only. No object pose or image target detector."""
import numpy as np


def aim_camera_at_robot_tcp(camera_to_hand_row, tcp_hand):
    """Aim a virtual wrist sensor at robot geometry, preserving lens position/roll."""
    matrix = np.asarray(camera_to_hand_row, dtype=float).T.copy()
    direction = np.asarray(tcp_hand, dtype=float)-matrix[:3, 3]
    if not np.isfinite(matrix).all() or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-6:
        raise ValueError('Invalid wrist camera/TCP baseline')
    z = -direction/np.linalg.norm(direction)  # USD/OpenGL looks along -Z.
    x = np.cross(matrix[:3, 1], z)
    if np.linalg.norm(x) < 1e-6:
        raise ValueError('Wrist camera up direction is degenerate')
    x /= np.linalg.norm(x)
    matrix[:3, :3] = np.column_stack((x, np.cross(z, x), z))
    return matrix.T


def attach_render_camera_to_hand(stage, robot_root):
    """Preserve lens position/optics and aim the virtual sensor at the robot TCP.

    The source's collider-free camera body receives PhysX's fallback 1 kg.
    Copy its composed visual/sensor subtree below the hand, then deactivate
    the original body and joint. Rotate its virtual mounting about the lens;
    all changes are local scene overrides, without inventing camera inertia.
    """
    from pxr import Usd, UsdGeom, UsdPhysics, Sdf, Gf
    old = robot_root.GetPath().AppendChild('WristCamera')
    root = stage.GetPrimAtPath(old)
    hand = robot_root.GetPath().AppendChild('panda_hand')
    joint = UsdPhysics.FixedJoint(stage.GetPrimAtPath(hand.AppendChild('wrist_camera')))
    if (not root or not joint or joint.GetBody1Rel().GetTargets() != [old]
            or joint.GetBody0Rel().GetTargets() != [hand]):
        raise RuntimeError('Pinned wrist camera mount changed')
    def frame(position, rotation):
        matrix = Gf.Matrix4d(1)
        matrix.SetRotate(Gf.Quatd(rotation))
        matrix.SetTranslateOnly(Gf.Vec3d(position))
        return matrix
    mount = frame(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get()).GetInverse() * frame(
        joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get())
    new = hand.AppendChild('PilotWristCamera')
    layer = stage.GetEditTarget().GetLayer()
    Sdf.CreatePrimInLayer(layer, hand)
    if not Sdf.CopySpec(stage.Flatten(), old, layer, new):
        raise RuntimeError('Could not copy composed wrist camera')
    copied = stage.GetPrimAtPath(new)
    copied.SetMetadata('apiSchemas', Sdf.TokenListOp.CreateExplicit([
        name for name in copied.GetAppliedSchemas()
        if name not in ('PhysicsRigidBodyAPI', 'PhysicsMassAPI', 'PhysxRigidBodyAPI')]))
    xform = UsdGeom.Xformable(copied)
    xform.ClearXformOpOrder()
    mount_op = xform.AddTransformOp(opSuffix='pilot_mount')
    mount_op.Set(mount)
    for prim in Usd.PrimRange(copied):
        for rel in prim.GetRelationships():
            rel.SetTargets([p.ReplacePrefix(old, new) for p in rel.GetTargets()])
        for attr in prim.GetAttributes():
            connections = attr.GetConnections()
            if connections: attr.SetConnections([p.ReplacePrefix(old, new) for p in connections])
    local = UsdGeom.Xformable(stage.GetPrimAtPath(new.AppendChild('Camera'))).GetLocalTransformation()
    from sim.tcp import HAND_TO_GRASP_CENTRE_M
    original_camera = local * mount
    aligned = aim_camera_at_robot_tcp(original_camera, HAND_TO_GRASP_CENTRE_M)
    aligned = Gf.Matrix4d(*aligned.reshape(-1).tolist())
    # Rotate the whole virtual camera about its lens, including its housing.
    # Its source orientation looks ahead of the fingers and leaves the TCP
    # outside the vertical FOV, incompatible with Show-Harness wrist alignment.
    mount_op.Set(local.GetInverse()*aligned)
    joint.GetJointEnabledAttr().Set(False)
    root.SetActive(False)
    return {'old_body': str(old), 'new_sensor_root': str(new),
            'camera_prim': str(new.AppendChild('Camera')), 'rigid_body_enabled': False,
            'source_fixed_joint_disabled': True,
            'source_camera_to_hand_matrix_row': [list(row) for row in original_camera],
            'camera_to_hand_matrix_row': [list(row) for row in aligned],
            'virtual_optical_target_hand_m': list(HAND_TO_GRASP_CENTRE_M),
            'optical_alignment': 'robot-only fixed TCP aim; original lens position, optics and camera roll retained',
            'dynamics': 'render sensor only; camera hardware inertia is not calibrated'}


def check_camera_mount(task):
    mounts = getattr(task, 'camera_mounts', [])
    if not mounts: return None
    robot = task._robot_manager.robot
    hand = list(robot.body_names).index('panda_hand')
    p = robot.data.body_link_pos_w[0, hand].detach().cpu().numpy()
    q = robot.data.body_link_quat_w[0, hand].detach().cpu().numpy()
    local = np.asarray(mounts[0]['camera_to_hand_matrix_row']).T
    rotation = rotation_matrix(q)
    data = task._camera_manager.cameras['wrist'].data
    actual_p = data.pos_w[0].detach().cpu().numpy()
    actual_r = rotation_matrix(data.quat_w_opengl[0].detach().cpu().numpy())
    expected_r = rotation @ local[:3, :3]
    cosine = np.clip((np.trace(actual_r.T @ expected_r)-1)/2, -1, 1)
    return {'position_error_m': float(np.linalg.norm(actual_p-(p+rotation@local[:3, 3]))),
            'rotation_error_deg': float(np.degrees(np.arccos(cosine)))}


def validate_grasp_view(camera, tcp, pad_centres):
    """Reject a wrist frame that cannot show the TCP and both sensing faces."""
    position = np.asarray(camera.data.pos_w[0].detach().cpu().numpy())
    quat = camera.data.quat_w_ros[0].detach().cpu().numpy()
    k = camera.data.intrinsic_matrices[0].detach().cpu().numpy()
    pixels = [project(p, position, quat, k) for p in [tcp, *pad_centres]]
    width, height = camera.cfg.width, camera.cfg.height
    visible = [p is not None and 4 <= p[0] < width-4 and 4 <= p[1] < height-4 for p in pixels]
    error = float(np.linalg.norm(np.asarray(pixels[0])-k[:2, 2])) if pixels[0] is not None else float('inf')
    result = {'tcp_pixel_uv': pixels[0], 'sensing_face_pixels_uv': pixels[1:],
              'visible': visible, 'tcp_principal_point_error_px': error,
              'image_size_wh': [width, height]}
    if len(pad_centres) != 2 or not all(visible) or error > 2:
        raise RuntimeError('Wrist grasp-centre visibility calibration failed: '+str(result))
    return result


def configure_camera_tracking(cfg):
    # TiledCamera defaults to a static pose cache even though RGB can move.
    # The wrist camera must refresh extrinsics alongside every sensor sample.
    for camera in cfg.cameras:
        if 'wrist' in camera.name.lower():
            camera.update_latest_camera_pose = True
            camera.prim_path = camera.prim_path.replace('/Robot/WristCamera/',
                '/Robot/panda_hand/PilotWristCamera/')


def rotation_matrix(wxyz):
    w, x, y, z = np.asarray(wxyz, dtype=float) / np.linalg.norm(wxyz)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def project(point, position, quaternion_ros, intrinsics):
    # ROS camera frame: +X image right, +Y image down, +Z optical forward.
    local = rotation_matrix(quaternion_ros).T @ (np.asarray(point) - position)
    if local[2] <= .001:
        return None
    pixel = np.asarray(intrinsics) @ local
    return (pixel[:2] / pixel[2]).tolist()


def camera_geometry(position, quaternion_ros, intrinsics, tcp, width, height):
    position, tcp = np.asarray(position), np.asarray(tcp)
    centre = project(tcp, position, quaternion_ros, intrinsics)
    arrows = {}
    for i, token in enumerate(('MV_FWD', 'MV_RIGHT', 'MV_UP')):
        endpoint = project(tcp + np.eye(3)[i]*.02, position, quaternion_ros, intrinsics)
        arrows[token] = (np.asarray(endpoint)-centre).tolist() if endpoint is not None and centre is not None else None
    return {'position_world_m': position.tolist(), 'orientation_wxyz_ros': list(quaternion_ros),
            'intrinsics': np.asarray(intrinsics).tolist(), 'resolution_wh': [width, height],
            'camera_frame': 'ROS: X right, Y down, Z forward',
            'tcp_pixel_uv': centre, 'tcp_visible_in_frame': bool(centre is not None and
                0 <= centre[0] < width and 0 <= centre[1] < height),
            'world_positive_action_delta_uv_for_2cm': arrows,
            'opposite_tokens': {'MV_BACK': 'opposite MV_FWD', 'MV_LEFT': 'opposite MV_RIGHT',
                                'MV_DOWN': 'opposite MV_UP'}}


def capture_geometry(task, tcp):
    result = {}
    for name, camera in task._camera_manager.cameras.items():
        data = camera.data
        result[name] = camera_geometry(data.pos_w[0].detach().cpu().numpy(),
            data.quat_w_ros[0].detach().cpu().numpy().tolist(),
            data.intrinsic_matrices[0].detach().cpu().numpy(), tcp,
            int(camera.cfg.width), int(camera.cfg.height))
    return result


def annotate(image, geometry):
    from PIL import Image, ImageDraw
    canvas = Image.fromarray(np.asarray(image, dtype=np.uint8))
    draw = ImageDraw.Draw(canvas)
    centre = geometry['tcp_pixel_uv']
    if geometry['tcp_visible_in_frame']:
        x, y = centre
        draw.ellipse((x-3, y-3, x+3, y+3), outline='cyan', width=2)
        draw.text((x+5, y+4), 'TCP', fill='cyan')
    # A screen-space legend projected at the robot TCP, not at any object.
    anchor = np.array([54., canvas.height-43.])
    draw.rectangle((0, canvas.height-84, 150, canvas.height), fill=(18, 18, 18))
    draw.text((4, canvas.height-82), 'WORLD axes at TCP', fill='white')
    for token, color, label in (('MV_FWD', '#68ef79', 'FWD +X'),
                               ('MV_RIGHT', '#ff9999', 'RIGHT +Y'), ('MV_UP', '#80bbff', 'UP +Z')):
        delta = geometry['world_positive_action_delta_uv_for_2cm'][token]
        if delta is None or np.linalg.norm(delta) < .05:
            continue
        direction = np.asarray(delta) / np.linalg.norm(delta)
        end = anchor + direction*26
        draw.line((tuple(anchor), tuple(end)), fill=color, width=2)
        perpendicular = np.array([-direction[1], direction[0]])
        draw.polygon([tuple(end), tuple(end-direction*7+perpendicular*3),
                      tuple(end-direction*7-perpendicular*3)], fill=color)
        label_pos = end + direction*4
        draw.text(tuple(label_pos), label, fill=color, anchor='mm')
    return np.asarray(canvas)


def calibrated_template(original):
    before, marker, rest = original.partition('DIRECTION:')
    discarded, attention, after = rest.partition('ATTENTION:')
    if not marker or not attention:
        raise ValueError('Pinned upstream controller template changed')
    return before + '''DIRECTION (UniVTAC camera calibration):
Use AgentView for global approach, Wrist for local grasp alignment when TARGET is visible.
The cyan TCP mark is measured robot geometry; it is not an object target. The image legend
shows projected WORLD-positive action directions at that TCP. Use the camera_geometry
observation for the exact screen deltas. BACK is opposite FWD; LEFT is opposite RIGHT;
DOWN is opposite UP. This camera mounting differs from the upstream real-robot camera:
do not assume image-left means MV_LEFT, or image-bottom means MV_FWD.
Choose the action that moves the TCP (or held object) toward the visible stage goal.
Resolve depth using both views and measured TCP height; do not infer hidden object coordinates.
MV_UP lifts or retreats; MV_DOWN lowers only when the current stage requires it.
{rotation}

ATTENTION:''' + after
