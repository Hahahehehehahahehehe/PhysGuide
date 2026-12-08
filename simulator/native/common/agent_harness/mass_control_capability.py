"""Source-bound robot-only drive registration, outside Agent control.

Only proprioception and this executor's own Cartesian-command integrators
reach the existing finite native velocity-feedback kernel. No teacher state,
object property, collision gate or task policy is consumed here.
"""
import hashlib
import inspect
import math
from pathlib import Path

from .v2_backend import RobotControlProfile


def physical_profile():
    return RobotControlProfile(pose_servo='integrated_twist',integrated_origin='hand',
        initial_reference='measured_on_first_track',independent_pose_rate_memory=True,rate_origin='tcp')


def bind_native_rate_drive(task,source_hashes):
    method=task.queue_launch_arm_reference
    path=Path(inspect.getsourcefile(method))
    if not path.as_posix().endswith('/mass_collision/task.py'):
        raise ValueError('Native finite rate drive has another owner')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=source_hashes['mass_collision/task.py']:
        raise ValueError('Native finite rate-drive source changed')
    kernel=path.parents[1]/'friction/drive.py'
    if hashlib.sha256(kernel.read_bytes()).hexdigest()!=source_hashes['friction/drive.py']:
        raise ValueError('Native proprioceptive velocity-feedback kernel changed')
    dt=float(task.physics_dt)
    if task.cfg.decimation!=1 or abs(dt-1/120)>1e-12:
        raise ValueError('Registered sampled reference needs the original unsplit120Hz physical clock')
    cfg=task.settings['release_control']
    expected={'arm_reference_interpolation':'physics_substeps','arm_velocity_feedback_gain':3.,
              'arm_velocity_correction_limit_rad_s':.08,'arm_velocity_correction_time_constant_s':.01,
              'arm_velocity_measurement':'joint_position_difference'}
    if any(cfg.get(k)!=v for k,v in expected.items()):
        raise ValueError('Registered native rate-drive calibration changed')
    if getattr(task,'pending_launch_arm_reference',None) is not None:
        raise ValueError('Native task has an unconsumed external arm reference')
    proof=dict(native_physics_hz=1/dt,control_decimation=task.cfg.decimation,
        native_source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        native_kernel_sha256=hashlib.sha256(kernel.read_bytes()).hexdigest(),
        physical_feedback=expected,teacher_reference_consumed=False,Agent_gain_or_bank_selection=False)
    def queue(start,velocity,duration):
        if abs(duration-dt)>1e-12:raise ValueError('Public drive changed the native reference clock')
        method(start,velocity,duration)
    return queue,proof
