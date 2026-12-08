"""Robot-only servo calibration from own physical grip/reference intentions.

Internal capability candidate: no Agent gain, controller, phase or object
property field exists. Original source labels are used only by CPU auditors.
"""
from dataclasses import dataclass
import math

from .geometry import norm


@dataclass(frozen=True)
class ServoCalibration:
    position_gain_s_inv: float
    rotation_gain_s_inv: float
    joint_acceleration_rad_s2: float

    def __post_init__(self):
        if any(type(x) not in (int,float) or not math.isfinite(x) or x<=0 for x in vars(self).values()):
            raise ValueError('Invalid frozen robot servo calibration')


class PhysicalServoCandidate:
    """Contact tracking persists through the ensuing physical release motion.

    A positive actual-force goal establishes contact tracking. After an
    aperture goal replaces it, the already selected tracking calibration is
    retained through moving Cartesian commands. A stationary unloaded command
    establishes the unloaded holding calibration. No task action is selected.
    """
    def __init__(self,*,unloaded,contact):
        if type(unloaded) is not ServoCalibration or type(contact) is not ServoCalibration:
            raise TypeError('Environment-registered servo calibration required')
        self.unloaded=unloaded;self.contact=contact
        self.contact_session=False;self.previous_pose=None

    def select(self,pose,linear,angular,*,force_goal_n):
        if len(pose)!=7 or len(linear)!=3 or len(angular)!=3 or any(not math.isfinite(x) for x in [*pose,*linear,*angular]):
            raise ValueError('Invalid own Cartesian reference')
        if force_goal_n is not None and (type(force_goal_n) not in (int,float) or not math.isfinite(force_goal_n) or force_goal_n<0):
            raise ValueError('Invalid own physical grip goal')
        force_active=force_goal_n is not None and force_goal_n>0
        # Compare reference changes directly. acos(dot(q,q)) can report
        # ~3e-8rad for an identical rounded unit quaternion.
        changed=False
        if self.previous_pose is not None:
            position=norm([a-b for a,b in zip(self.previous_pose[:3],pose[:3])])
            a=tuple(v/norm(self.previous_pose[3:]) for v in self.previous_pose[3:])
            b=tuple(v/norm(pose[3:]) for v in pose[3:])
            rotation=min(norm([x-y for x,y in zip(a,b)]),norm([x+y for x,y in zip(a,b)]))
            changed=position>1e-10 or rotation>1e-10
        moving=changed or any(abs(x)>1e-9 for x in [*linear,*angular])
        if force_active:self.contact_session=True
        elif self.contact_session and not moving:self.contact_session=False
        self.previous_pose=tuple(pose)
        return self.contact if self.contact_session else self.unloaded


def inertia_servo_candidate(settings):
    return PhysicalServoCandidate(unloaded=ServoCalibration(12.,8.,settings['arm_joint_acceleration_limit_rad_s2']),
        contact=ServoCalibration(120.,120.,20.))
