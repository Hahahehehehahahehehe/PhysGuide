"""Correct the public fixture approach using robot proprioception only.

The original 240 approach ticks and 24 settling ticks are retained. The latter
use the pinned COM Cartesian tracker instead of holding the uncompensated IK
joint target. No object observation, material label, state write or extra step.
"""
import json
import math
import numpy as np


def pre_move(task):
    import torch
    from envs.utils.transforms import Pose
    from sim.tcp import get_tcp_pose, tcp_to_hand_pose
    from balance.control import Controller

    s = task.settings
    rm = task._robot_manager
    desired = Pose([*s['object_origin_xy_m'], task.cfg.uipc_sim.ground_height+
                    s.get('grasp_center_height_m', s['object_size_m'][2]/2)], [0, 1, 0, 0])
    result = rm.solve_ik(tcp_to_hand_pose(desired, rm))
    if result['status'] != 'Success':
        raise RuntimeError('Public fixture approach IK failed')
    start = rm.robot.data.joint_pos[0].clone()
    target = start.clone()
    target[rm._arm_ids] = result['position']
    target[rm._gripper_ids] = s['open_joint_m']
    first_step = task.step_count
    n = math.ceil(s['initial_approach_duration_s']/(task.physics_dt*task.cfg.decimation))
    for u in np.linspace(1/n, 1, n):
        fraction = 10*u**3-15*u**4+6*u**5
        rm.robot.set_joint_position_target((start+(target-start)*fraction).unsqueeze(0))
        task._step(is_save=False)
    before = get_tcp_pose(rm)
    ctrl = Controller(task)
    ctrl.phase = 'initial_approach_alignment'
    # Preserve the already-held finite motor reference, including its static
    # deflection. Starting from measured q would discard that support effort.
    ctrl.joint_reference = target[rm._arm_ids].clone()
    ctrl.joint_velocity = torch.zeros_like(ctrl.joint_reference)
    for _ in range(24):
        ctrl.track(desired)
        ctrl.step()
    rm.set_arm(ctrl.joint_reference, vel=torch.zeros_like(ctrl.joint_reference), force=False)
    after = get_tcp_pose(rm)
    assert task.step_count-first_step == n+24
    record = dict(target_tcp_wxyz=desired.tolist(), before_tcp_wxyz=before.tolist(),
                  after_tcp_wxyz=after.tolist(),
                  before_error_m=(before.p-desired.p).tolist(),
                  after_error_m=(after.p-desired.p).tolist(),
                  approach_ticks=n, settling_ticks=24, physical_steps_added=0,
                  execution_inputs='robot proprioception and public fixture geometry only',
                  material_or_com_inputs=False, object_pose_inputs=False,
                  joint_or_object_state_writes=False, atomic_actions_changed=False)
    (task.output_dir/'initial-alignment-private.json').write_text(json.dumps(record, indent=2)+'\n')
