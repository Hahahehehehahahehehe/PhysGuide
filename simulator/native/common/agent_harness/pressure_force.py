"""Robot-owned continuous pressure calibration; no task/phase/object inputs."""
from dataclasses import dataclass
import math


def clip(value,lo,hi):return max(lo,min(hi,value))


@dataclass(frozen=True)
class PressureForceCapability:
    preload_force_n: float = 50.
    pressure_force_n: float = 80.
    stiffness_n_m: float = 100000.
    preload_damping_ns_m: float = 1000.
    pressure_damping_ns_m: float = 8000.
    preload_effort_cap_n: float = 50.
    pressure_effort_cap_n: float = 100.
    contact_threshold_n: float = .02
    filter_tau_s: float = .1
    seek_speed_m_s: float = .02
    admittance_gain_m_n_s: float = 2e-5
    admittance_speed_m_s: float = .001
    following_close_m: float = .003
    following_open_m: float = .001

    def __post_init__(self):
        if any(type(x) not in (int,float) or not math.isfinite(x) or x<=0 for x in vars(self).values()):
            raise ValueError('Invalid frozen pressure calibration')
        if self.pressure_force_n<=self.preload_force_n or self.pressure_effort_cap_n<self.pressure_force_n or self.preload_effort_cap_n<self.preload_force_n:
            raise ValueError('Pressure calibration exceeds native force envelope')

    def weight(self,force):
        if type(force) not in (int,float) or not math.isfinite(force) or not 0<force<=self.pressure_force_n:raise ValueError('Force outside registered pressure envelope')
        return clip((force-self.preload_force_n)/(self.pressure_force_n-self.preload_force_n),0.,1.)

    def drive(self,force):
        w=self.weight(force)
        return dict(stiffness=self.stiffness_n_m,
            damping=self.preload_damping_ns_m+w*(self.pressure_damping_ns_m-self.preload_damping_ns_m),
            effort_limits=self.preload_effort_cap_n+w*(self.pressure_effort_cap_n-self.preload_effort_cap_n))


class PressureForceServo:
    """Actual force and own bilateral contact determine a continuous drive law.

    The static force-to-drive calibration is registered before an episode.
    There is no phase, gain command, control bank, duration counter, GT pose,
    private q history or task callback in this controller.
    """
    def __init__(self,capability,dt):
        self.cap=capability;self.dt=dt;self.acquired=False
        self.reference=None;self.filtered=None;self.last_time=None;self.cached=None;self.last_force=None

    def reference_for(self,force,position,sample,*,native_reference_width,maximum_finger_open_m,now):
        c=self.cap;w=c.weight(force)
        if now-sample.time_s < -1e-8 or now-sample.time_s>2*self.dt+1e-8:raise ValueError('Stale pressure feedback')
        if len(position)!=2 or any(not math.isfinite(q) or q<0 or q>maximum_finger_open_m for q in position):raise ValueError('Invalid own finger position')
        if not math.isfinite(native_reference_width) or not 0<=native_reference_width<=2*maximum_finger_open_m+1e-7:raise ValueError('Invalid own native finger reference')
        if self.last_time is not None and now<self.last_time:raise ValueError('Pressure clock moved backwards')
        if self.last_time==now:
            if force!=self.last_force:raise ValueError('Two different pressure references for one physical interval')
            return self.cached
        mean=sum(position)/2;normal=min(sample.per_jaw_n);contact=normal>c.contact_threshold_n
        if contact and not self.acquired:
            self.acquired=True;self.reference=mean;self.filtered=normal
        if self.acquired:
            self.filtered+=-math.expm1(-self.dt/c.filter_tau_s)*(normal-self.filtered)
            speed=clip(c.admittance_gain_m_n_s*(self.filtered-force),-c.admittance_speed_m_s,c.admittance_speed_m_s)
            self.reference=clip(self.reference+speed*self.dt,max(0.,mean-c.following_close_m),min(maximum_finger_open_m,mean+c.following_open_m))
            q=w*self.reference+(1-w)*(mean-force/c.stiffness_n_m);v=0.
            if w==0. and not contact:q=native_reference_width/2-c.seek_speed_m_s*self.dt;v=-c.seek_speed_m_s
        else:q=native_reference_width/2-c.seek_speed_m_s*self.dt;v=-c.seek_speed_m_s
        q=clip(q,0.,maximum_finger_open_m)
        self.cached=((q,q),(v,v));self.last_time=now;self.last_force=force
        return self.cached


@dataclass(frozen=True)
class ForceRamp:
    start_n: float
    target_n: float
    duration_s: float
    start_time_s: float

    def __post_init__(self):
        if any(type(x) not in (int,float) or not math.isfinite(x) for x in vars(self).values()) or min(self.start_n,self.target_n,self.duration_s)<=0:
            raise ValueError('Invalid scalar physical force ramp')

    def at(self,time_s):
        fraction=clip((time_s-self.start_time_s)/self.duration_s,0.,1.)
        return self.start_n+(self.target_n-self.start_n)*fraction
