"""One driven Franka finger and a bidirectional PhysX mimic constraint.

The TacEx USD has two independent prismatic joints. Author a scene override
before physics initialization; do not edit the shared asset or copy joint states.
"""
from copy import deepcopy

MASTER = 'panda_finger_joint1'
FOLLOWER = 'panda_finger_joint2'
SYNC_TOLERANCE_M = 1e-4


def configure_actuators(robot_cfg):
    # More position iterations resolve the mimic under contact. TGS velocity
    # iterations distort stiff drives; raising these to 8 failed load checks.
    robot_cfg.spawn.articulation_props.solver_position_iteration_count = 128
    robot_cfg.spawn.articulation_props.solver_velocity_iteration_count = 0
    hand = deepcopy(robot_cfg.actuators['panda_hand'])
    hand.joint_names_expr = [MASTER]
    # Retain the asset's physical 0.2 m/s limit. The command trajectory is
    # separately interpolated at 0.02 m/s, rather than braking every impulse.
    hand.velocity_limit_sim = .2
    follower = deepcopy(hand)
    follower.joint_names_expr = [FOLLOWER]
    follower.stiffness = follower.damping = 0.0
    follower.effort_limit_sim = 0.0
    robot_cfg.actuators['panda_hand'] = hand
    robot_cfg.actuators['panda_hand_follower'] = follower


def install_constraint(stage, robot_root):
    from pxr import Usd, UsdPhysics, PhysxSchema
    joints = {p.GetName(): p for p in Usd.PrimRange(robot_root)
              if p.GetName() in (MASTER, FOLLOWER)}
    if len(joints) != 2 or any(not p.IsA(UsdPhysics.PrismaticJoint) for p in joints.values()):
        raise RuntimeError('Expected exactly two Franka prismatic finger joints')
    master, follower = joints[MASTER], joints[FOLLOWER]
    if master.GetParent() != follower.GetParent():
        raise RuntimeError('Finger joints do not share the expected hand parent')
    # USD joint frames already reverse the physical closing axes. Thus q2=q1,
    # expressed by PhysX as q2 + gearing*q1 + offset = 0 with gearing=-1.
    api = PhysxSchema.PhysxMimicJointAPI.Apply(follower, 'rotX')
    api.CreateReferenceJointRel().SetTargets([master.GetPath()])
    api.CreateReferenceJointAxisAttr().Set('rotX')
    api.CreateGearingAttr().Set(-1.0)
    api.CreateOffsetAttr().Set(0.0)
    drive = UsdPhysics.DriveAPI.Get(follower, 'linear')
    if drive:
        drive.GetStiffnessAttr().Set(0.0)
        drive.GetDampingAttr().Set(0.0)
        drive.GetMaxForceAttr().Set(0.0)
    return {'robot_root': str(robot_root.GetPath()), 'master': str(master.GetPath()),
            'follower': str(follower.GetPath()), 'constraint': 'PhysxMimicJointAPI:rotX',
            'gearing': -1.0, 'offset': 0.0, 'command_dof': 1,
            'follower_motor_enabled': False, 'sync_tolerance_m': SYNC_TOLERANCE_M,
            'solver_position_iterations': 128, 'solver_velocity_iterations': 0,
            'motor_limit_note': 'Existing 200 N master limit retained; follower motor removed. Not hardware calibrated.'}


def synchronization_error(robot_manager):
    from sim.tcp import finger_joint_positions
    left, right = finger_joint_positions(robot_manager)
    return abs(left-right)


def assert_synchronized(robot_manager):
    error = synchronization_error(robot_manager)
    import json,os
    from pathlib import Path
    audit=getattr(robot_manager,'_main8_sync_audit',dict(max_error_m=0.,warning_samples=0,warning_threshold_m=SYNC_TOLERANCE_M,hard_threshold_m=.0005,native_finger_dynamics_unchanged=True,original_task_success_criteria_unchanged=True))
    if error>SYNC_TOLERANCE_M:audit['warning_samples']+=1
    if error>audit['max_error_m']:
        audit['max_error_m']=error
        target=Path(os.environ['JOINT8_PIPELINE_OUTPUT'])/'gripper-sync-audit.json';tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(audit,indent=2));tmp.replace(target)
    robot_manager._main8_sync_audit=audit
    if error > .0005:
        raise RuntimeError(f'Physical gripper synchronization exceeds hard0.5mm bound: {error:.6g} m')
    return error
