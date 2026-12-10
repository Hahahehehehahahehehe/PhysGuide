"""Physical gsmini sensing-face centre, independent of legacy fingertip TCP.

The legacy RobotManager uses hand + 131 mm, near the end of the gel face.
Live UIPC face centroids across six empty-hand poses measured 118.183–118.195
mm along hand Z; use the nominal axial centre, with <0.26 mm mesh residual.
Preserve the legacy frame for original task scripts and private controls.
"""
HAND_TO_GRASP_CENTRE_M = (0.0, 0.0, 0.1182)
TCP_FRAME_ID = 'gsmini_symmetric_grasp_centre_v3'


def finger_joint_positions(robot_manager):
    q = robot_manager.get_qpos()[0]
    return [float(q[int(i)]) for i in robot_manager._gripper_ids]


def grasp_centre_offset(robot_manager=None):
    import numpy as np
    offset = np.asarray(HAND_TO_GRASP_CENTRE_M).copy()
    return offset


def get_tcp_pose(robot_manager):
    import numpy as np
    hand = robot_manager.get_ee_pose()
    rotation = hand.to_transformation_matrix()[:3, :3]
    return type(hand)(hand.p + rotation @ grasp_centre_offset(robot_manager), hand.q.copy())


def tcp_to_hand_pose(tcp_pose, robot_manager=None):
    import numpy as np
    rotation = tcp_pose.to_transformation_matrix()[:3, :3]
    return type(tcp_pose)(tcp_pose.p - rotation @ grasp_centre_offset(robot_manager), tcp_pose.q.copy())


def frame_description():
    return {'frame_id': TCP_FRAME_ID, 'position_definition': 'midpoint of the two gsmini sensing faces',
        'parent_link': 'panda_hand', 'parent_local_offset_m': list(HAND_TO_GRASP_CENTRE_M),
        'jaw_coupling': 'Physical mimic q2=q1; fixed hand-relative nominal centre, excluding gel deformation',
        'orientation_definition': 'panda_hand axes, wxyz; local Y is jaw closing axis',
        'calibration': 'Live UIPC sensing-face area centroids at multiple openings and world-axis rotations; residual below 0.26 mm in empty-hand diagnostic',
        'legacy_tip_offset_m': 0.131}
