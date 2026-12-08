"""Own tactile feedback to a bounded symmetric aperture, without material GT.

The environment registers physical actuator limits. A local contact tangent
is estimated from completed bilateral force/aperture observations; task phase,
modulus, geometry, teacher references and target-hole data are not inputs.
"""
from dataclasses import dataclass
import math


def clip(value, low, high):
    return max(low, min(high, value))


@dataclass(frozen=True)
class AdaptiveForceCapability:
    contact_threshold_n: float = .02
    force_filter_tau_s: float = .02
    tangent_filter_tau_s: float = .10
    response_time_s: float = .08
    initial_tangent_n_m: float = 2000.
    minimum_tangent_n_m: float = 50.
    maximum_tangent_n_m: float = 200000.
    minimum_observed_width_change_m: float = 2e-7
    minimum_observed_force_change_n: float = .002
    maximum_gain_m_n_s: float = .003
    maximum_full_width_speed_m_s: float = .002
    seek_full_width_speed_m_s: float = .0016

    def __post_init__(self):
        if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
               for v in vars(self).values()):
            raise ValueError('Invalid physical tactile capability')
        if not self.minimum_tangent_n_m <= self.initial_tangent_n_m <= self.maximum_tangent_n_m:
            raise ValueError('Invalid contact tangent bounds')
        if self.seek_full_width_speed_m_s > self.maximum_full_width_speed_m_s:
            raise ValueError('Contact acquisition exceeds registered aperture speed')


class AdaptiveForceServo:
    def __init__(self, capability, dt):
        if type(capability) is not AdaptiveForceCapability or not math.isfinite(dt) or dt <= 0:
            raise ValueError('Invalid native force servo registration')
        self.cap = capability
        self.dt = dt
        self.filtered = None
        self.tangent = capability.initial_tangent_n_m
        self.previous_observation = None
        self.last_time = None
        self.last_target = None
        self.cached = None
        self.diagnostics = None

    def reference_for(self, target, position, sample, *, native_reference_width,
                      maximum_finger_open_m, now):
        c = self.cap
        if type(target) not in (int, float) or not math.isfinite(target) or target < 0:
            raise ValueError('Invalid physical force target')
        if not math.isfinite(now) or now - sample.time_s < -1e-8 or now - sample.time_s > 2*self.dt + 1e-8:
            raise ValueError('Stale or future tactile feedback')
        if len(position) != 2 or any(not math.isfinite(q) or not 0 <= q <= maximum_finger_open_m for q in position):
            raise ValueError('Invalid own finger readback')
        if native_reference_width is None or not math.isfinite(native_reference_width) or not 0 <= native_reference_width <= 2*maximum_finger_open_m + 1e-7:
            raise ValueError('Missing own native aperture reference')
        if self.last_time is not None:
            if now < self.last_time:
                raise ValueError('Force servo clock moved backwards')
            if now == self.last_time:
                if target != self.last_target:
                    raise ValueError('Two force goals for one physical interval')
                return self.cached
            if abs(now - self.last_time - self.dt) > 1e-8:
                raise ValueError('Unobserved physical interval in force servo')
        mean_force = sum(sample.per_jaw_n)/2.
        width = sum(position)
        contact = min(sample.per_jaw_n) > c.contact_threshold_n
        previous = self.previous_observation
        tangent_updated = False
        if contact and previous is not None and previous['contact']:
            closure = previous['width'] - width
            rise = mean_force - previous['force']
            # Only a passive positive force/displacement tangent is admissible.
            # Duplicate FEM force frames and external unloading cannot create
            # a negative gain or select an expert control branch.
            if (sample.time_s > previous['sample_time'] and
                    abs(closure) >= c.minimum_observed_width_change_m and
                    abs(rise) >= c.minimum_observed_force_change_n and closure*rise > 0):
                observed = rise/closure
                if c.minimum_tangent_n_m <= observed <= c.maximum_tangent_n_m:
                    weight = -math.expm1(-self.dt/c.tangent_filter_tau_s)
                    self.tangent += weight*(observed - self.tangent)
                    tangent_updated = True
        if self.filtered is None:
            self.filtered = mean_force
        self.filtered += -math.expm1(-self.dt/c.force_filter_tau_s)*(mean_force - self.filtered)
        gain = min(c.maximum_gain_m_n_s, 1./(self.tangent*c.response_time_s))
        if target == 0 and mean_force <= c.contact_threshold_n:
            speed = 0.
        elif not contact and mean_force <= c.contact_threshold_n and target > 0:
            speed = -c.seek_full_width_speed_m_s
        else:
            speed = clip(gain*(self.filtered-target),
                         -c.maximum_full_width_speed_m_s, c.maximum_full_width_speed_m_s)
        reference = clip(native_reference_width + speed*self.dt, 0., 2*maximum_finger_open_m)
        # The reported velocity agrees with the bounded position reference.
        speed = (reference-native_reference_width)/self.dt
        self.cached = ((reference/2.,)*2, (speed/2.,)*2)
        self.previous_observation = dict(width=width, force=mean_force,
                                         contact=contact, sample_time=sample.time_s)
        self.last_time = now
        self.last_target = target
        self.diagnostics = dict(estimated_contact_tangent_n_m=self.tangent,
            tangent_updated=tangent_updated, filtered_mean_force_n=self.filtered,
            measured_per_jaw_n=list(sample.per_jaw_n), target_per_jaw_n=target,
            full_width_speed_m_s=speed, native_reference_width_m=native_reference_width,
            reference_width_m=reference, material_or_phase_inputs_used=False)
        return self.cached
