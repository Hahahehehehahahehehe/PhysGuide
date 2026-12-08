"""Read-only native-controller inputs/outputs for an explicit reference trial.

The file remains on the server. It is an offline audit, never an actor input.
This observer neither chooses commands nor changes or advances the robot.
"""
import hashlib
import json
from pathlib import Path
import time


def install(controller,directory):
    cls=type(controller);original=cls.track
    directory=Path(directory);directory.mkdir(exist_ok=True)
    stream=(directory/'native-arm-kernel-audit.jsonl').open('x',encoding='utf8')
    calls=0;wall=0.
    def values(x):return x.detach().cpu().tolist() if hasattr(x,'detach') else list(x)
    def tracked(ctrl,pose,velocity=None,angular_velocity=None):
        nonlocal calls,wall
        started=time.perf_counter();task=ctrl.task;rm=ctrl.rm;robot=rm.robot
        step=(task.step_count,task.physics_substep_count)
        actual=rm.get_ee_pose()
        row=dict(control_step=task.step_count,native_step=task.physics_substep_count,
            source_phase_for_offline_evaluation_only=ctrl.phase,dt_s=ctrl.dt,
            actual_hand_wxyz=actual.tolist(),target_tcp_wxyz=pose.tolist(),
            target_linear_velocity_m_s=values(velocity) if velocity is not None else [0.,0.,0.],
            target_angular_velocity_rad_s=values(angular_velocity) if angular_velocity is not None else [0.,0.,0.],
            cached_joint_positions=values(robot.data.joint_pos[0,ctrl.arm_ids]),
            native_joint_positions=values(robot.root_physx_view.get_dof_positions()[0,ctrl.arm_ids]),
            jacobian=values(robot.root_physx_view.get_jacobians()[0,rm._jacobi_body_idx,:6][:,ctrl.arm_ids]))
        result=original(ctrl,pose,velocity,angular_velocity)
        row.update(source_position_target=values(ctrl.joint_reference),source_internal_velocity=values(ctrl.joint_velocity))
        if step!=(task.step_count,task.physics_substep_count):raise RuntimeError('Native reference track unexpectedly advanced physics')
        stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();calls+=1;wall+=time.perf_counter()-started
        return result
    cls.track=tracked
    def close():
        stream.close()
        # Calibration can decorate this wrapper. The source policy is already
        # finished here; its robot/reference outputs have not been modified.
        (directory/'native-arm-kernel-audit-role.json').write_text(json.dumps(dict(
            captured_calls=calls,observer_wall_s=wall,physical_steps_advanced_by_observer=0,
            output_used_only_for_offline_diagnosis=True,actor_consumes_this_file=False,
            public_interface_qualification_claimed=False),indent=2))
    return close
