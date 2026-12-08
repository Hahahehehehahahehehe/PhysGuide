"""Finite damping-drive physical unloading; own contact force and robot only."""
from dataclasses import dataclass
import math


@dataclass
class DampedRelease:
    initial_force_per_jaw_n: float
    damping_ns_m: float
    duration_s: float
    dt_s: float
    effort_limit_n: float
    separation_speed_per_finger_m_s: float = 0.
    elapsed_s: float = 0.

    def __post_init__(self):
        if not all(math.isfinite(v) and v>0 for v in [self.damping_ns_m,self.duration_s,self.dt_s,self.effort_limit_n]):
            raise ValueError('Invalid finite physical release capability')
        if not math.isfinite(self.initial_force_per_jaw_n) or not 0<=2*self.initial_force_per_jaw_n<=self.effort_limit_n+1e-6:
            raise ValueError('Measured release load exceeds original native master effort')
        speed=self.separation_speed_per_finger_m_s
        if not math.isfinite(speed) or not 0<=speed<=min(.02,self.effort_limit_n/self.damping_ns_m):
            raise ValueError('Physical release separation exceeds original native velocity/effort capability')

    def next(self):
        self.elapsed_s+=self.dt_s
        u=min(1.,self.elapsed_s/self.duration_s)
        smooth=min(1.,max(0.,u*u*u*(10-15*u+6*u*u)))
        force=self.initial_force_per_jaw_n*(1-smooth)
        separating=u>=1. and self.separation_speed_per_finger_m_s>0
        velocity=self.separation_speed_per_finger_m_s if separating else -2*force/self.damping_ns_m
        return dict(force_per_jaw_n=force,velocity_per_finger_m_s=velocity,
                    ramp_complete=u>=1.,separating=separating)
