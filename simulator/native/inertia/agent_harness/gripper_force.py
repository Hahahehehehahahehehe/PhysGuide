"""Explicit generic tactile force capability; no task or object-property input."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ForceSample:
    per_jaw_n: tuple
    time_s: float
    contact_force_norms_n: tuple | None = None

    def __post_init__(self):
        if len(self.per_jaw_n)!=2 or not all(math.isfinite(x) and x>=0 for x in self.per_jaw_n) or not math.isfinite(self.time_s):
            raise ValueError('Invalid calibrated bilateral force sample')
        norms = self.contact_force_norms_n
        if norms is not None and (len(norms) != 2 or not all(math.isfinite(x) and x >= 0 for x in norms)):
            raise ValueError('Invalid calibrated bilateral contact-force norm')


@dataclass(frozen=True)
class KinematicForceCapability:
    """Frozen tactile admittance for a prescribed robot boundary, in SI.

    No task phases or object properties enter this capability. A force intent
    activates it; aperture intent deactivates it. It does not claim finite
    torque feasibility, since the original plant prescribes finger positions.
    """
    contact_threshold_n: float = .02
    filter_tau_s: float = .02
    seek_speed_per_finger_m_s: float = .003
    gain_full_width_m_per_n_s: float = .0004
    regulation_speed_full_width_m_s: float = .0008
    reacquisition_speed_per_finger_m_s: float = .003

    def __post_init__(self):
        if any(not math.isfinite(v) or v<=0 for v in vars(self).values()):
            raise ValueError('Invalid frozen kinematic tactile capability')
        if self.reacquisition_speed_per_finger_m_s>self.seek_speed_per_finger_m_s:
            raise ValueError('Contact reacquisition cannot increase native seek speed')


@dataclass(frozen=True)
class FinitePreloadCapability:
    """Frozen finite-spring preload with bilateral contact-gated gap seeking."""
    seek_speed_per_finger_m_s: float = .02
    bilateral_contact_threshold_n: float = .02

    def __post_init__(self):
        if any(not math.isfinite(v) or v<=0 for v in vars(self).values()):raise ValueError('Invalid finite preload capability')


class TactileForceServo:
    """Translate desired actual contact force into a frozen robot drive law.

    Native K/D and kinematic/dynamic boundary are robot capabilities. No E,
    object angle, target hole, release event or task phase is available here.
    """
    def __init__(self, *, dt, stiffness, damping, finger_kinematic=False,
                 seek_speed_m_s=.008, gain_full_width_m_per_n_s=.0008,
                 regulation_speed_full_width_m_s=.004,kinematic_capability=None,finite_preload_capability=None,pressure_capability=None,adaptive_capability=None):
        self.dt = dt
        self.stiffness = tuple(stiffness)
        self.damping = tuple(damping)
        self.kinematic = finger_kinematic
        self.seek_speed = seek_speed_m_s
        self.gain = gain_full_width_m_per_n_s
        self.regulation_speed = regulation_speed_full_width_m_s
        self.target = None
        self.latched = False
        self.kinematic_contact_seen = False
        self.command_width = None
        self.contact_time = None
        self.kinematic_capability=kinematic_capability
        self.filtered_force=None
        self.last_kinematic_tick=None
        self.last_kinematic_reference=None
        self.finite_preload_capability=finite_preload_capability
        self.pressure_capability=pressure_capability
        self.pressure_servo=None
        self.adaptive_capability=adaptive_capability
        self.adaptive_servo=None
        if adaptive_capability:
            if not finger_kinematic or pressure_capability or finite_preload_capability or kinematic_capability:
                raise ValueError('Adaptive tactile control requires one prescribed finger owner')
            from .adaptive_force import AdaptiveForceServo
            self.adaptive_servo=AdaptiveForceServo(adaptive_capability,dt)
        if pressure_capability:
            if finger_kinematic or finite_preload_capability or kinematic_capability:raise ValueError('Pressure control requires one finite native finger owner')
            from .pressure_force import PressureForceServo
            self.pressure_servo=PressureForceServo(pressure_capability,dt)
        if kinematic_capability and not finger_kinematic:raise ValueError('Prescribed-finger capability requires a kinematic plant')
        if finite_preload_capability and (finger_kinematic or min(self.stiffness)<=0 or kinematic_capability):
            raise ValueError('Finite preload requires native positive spring drives on both dynamic fingers')

    def set_target(self, target, measured_width):
        if target!=self.target:
            self.latched = False
            self.contact_time=None
            self.filtered_force=None
            self.last_kinematic_tick=None
        self.target = target
        if self.command_width is None:self.command_width = measured_width

    def reference(self, position, sample, *, maximum_finger_open_m, now, native_reference_width=None):
        if self.target is None:
            raise RuntimeError('No explicit public force intent')
        if now-sample.time_s < -1e-8 or now-sample.time_s > 2*self.dt+1e-8:
            raise RuntimeError('Tactile force sample is stale or from the future')
        measured = sum(sample.per_jaw_n)/2
        if self.adaptive_servo:
            return self.adaptive_servo.reference_for(self.target,position,sample,
                native_reference_width=native_reference_width,
                maximum_finger_open_m=maximum_finger_open_m,now=now)
        if self.pressure_servo:
            return self.pressure_servo.reference_for(self.target,position,sample,native_reference_width=native_reference_width,
                maximum_finger_open_m=maximum_finger_open_m,now=now)
        preload=self.finite_preload_capability
        if preload:
            if self.last_kinematic_tick==now:return self.last_kinematic_reference
            if native_reference_width is not None:
                if not math.isfinite(native_reference_width) or not 0<=native_reference_width<=2*maximum_finger_open_m+1e-7:
                    raise ValueError('Invalid own native aperture reference')
                # Continue the actual native float reference, not an unrounded
                # Python shadow integrator. This is the robot's own feedback.
                self.command_width=native_reference_width
            if min(sample.per_jaw_n)>preload.bilateral_contact_threshold_n:
                q=max(0.,min(maximum_finger_open_m,sum(position)/2-self.target/max(self.stiffness)))
                self.command_width=2*q;velocity=0.
            else:
                self.command_width=max(0.,min(2*maximum_finger_open_m,self.command_width-2*preload.seek_speed_per_finger_m_s*self.dt))
                q=self.command_width/2;velocity=-preload.seek_speed_per_finger_m_s
            self.last_kinematic_tick=now;self.last_kinematic_reference=((q,q),(velocity,velocity))
            return self.last_kinematic_reference
        capability=self.kinematic_capability
        if capability:
            # apply() and step() may request the same interval reference. The
            # native boundary previously integrated once per physics tick;
            # repeated reads must not integrate force/filter/width twice.
            if self.last_kinematic_tick==now:return self.last_kinematic_reference
            if self.last_kinematic_tick is not None and now<self.last_kinematic_tick:
                raise RuntimeError('Kinematic force clock moved backwards')
            if native_reference_width is not None:
                if not math.isfinite(native_reference_width) or not 0<=native_reference_width<=2*maximum_finger_open_m+1e-7:
                    raise RuntimeError('Invalid own native kinematic aperture')
                self.command_width=native_reference_width
            if self.filtered_force is None:self.filtered_force=measured
            self.filtered_force+=-math.expm1(-self.dt/capability.filter_tau_s)*(measured-self.filtered_force)
            self.kinematic_contact_seen |= measured>=capability.contact_threshold_n
            seek=(capability.reacquisition_speed_per_finger_m_s if self.kinematic_contact_seen else capability.seek_speed_per_finger_m_s)
            speed=(-2*seek if measured<capability.contact_threshold_n else
                max(-capability.regulation_speed_full_width_m_s,min(capability.regulation_speed_full_width_m_s,
                    capability.gain_full_width_m_per_n_s*(self.filtered_force-self.target))))
            if native_reference_width is not None:
                import struct
                f32=lambda v:struct.unpack('f',struct.pack('f',v))[0]
                # Match the original native float32 per-finger tensor add,
                # using only this live robot's completed aperture readback.
                q=f32(self.command_width/2+f32(speed*self.dt/2))
                self.command_width=2*max(0.,min(maximum_finger_open_m,q))
            else:self.command_width=min(2*maximum_finger_open_m,max(0.,self.command_width+speed*self.dt))
            self.last_kinematic_tick=now
            self.last_kinematic_reference=((self.command_width/2,)*2,(speed/2,)*2)
            return self.last_kinematic_reference
        self.latched |= max(sample.per_jaw_n)>min(.5,.25*self.target)
        if self.latched and self.contact_time is None:self.contact_time=now
        average = sum(position)/2
        if self.kinematic:
            speed = -2*self.seek_speed if not self.latched else max(-self.regulation_speed,min(self.regulation_speed,self.gain*(measured-self.target)))
            self.command_width = min(2*maximum_finger_open_m,max(0.,self.command_width+speed*self.dt))
            return (self.command_width/2,)*2, (speed/2,)*2
        if max(self.stiffness)<1e-6:
            active = [d for d in self.damping if d>1e-6]
            if not active:raise RuntimeError('No native damping drive for the declared force capability')
            # One active master + native follower shares the two-jaw load.
            active_count = len(active)
            ramp=min(1.,max(0.,(now-self.contact_time+self.dt)/.4)) if self.contact_time is not None else 0.
            total=min(8.,2*self.target)+(2*self.target-min(8.,2*self.target))*ramp
            load = total/active_count
            velocity = -self.seek_speed if not self.latched else -load/(sum(active)/active_count)
            return tuple(position), (velocity,)*2
        if not self.latched:
            q = max(0.,average-self.seek_speed*self.dt)
            return (q,)*2, (-self.seek_speed,)*2
        # Finite spring preload. The actual tactile force is still measured
        # and independently scored; force target != motor effort limit.
        stiffness = max(self.stiffness)
        q = max(0.,min(maximum_finger_open_m,average-self.target/stiffness))
        return (q,)*2, (0.,0.)
