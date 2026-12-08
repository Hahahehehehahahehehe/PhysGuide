"""Task-independent v3-c01 single-master tactile force controller (SI)."""
import math


def clip(x, lo, hi):
    return max(lo, min(hi, x))


class CommonForceServo:
    def __init__(self, config, dt=1/120):
        self.c = config
        self.dt = dt
        self.target = None
        self.reference = 0.
        self.integral = 0.
        self.filtered = None
        self.sample_time = None
        self.integrated_sample = None
        self.contact = [False, False]
        self.ready_since = None
        self.acquired = False
        self.lost_since = None
        self.lost_width = None
        self.ramp = None
        self.last_now = None
        self.cached = None
        self.width_at_zero = None

    def set_target(self, target, now, width, ramp_s=None):
        if not math.isfinite(target) or (target != 0 and not .5 <= target <= 80):
            raise ValueError('v3 force target must be zero or within 0.5..80N per jaw')
        duration = self.c['default_force_ramp_s'] if ramp_s is None else ramp_s
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError('Invalid force ramp duration')
        if abs(target-self.reference)/duration > self.c['max_reference_force_rate_per_jaw_n_s']+1e-9:
            raise ValueError('Force ramp exceeds common 200N/s limit')
        changed = target != self.target
        self.target = target
        if changed:
            self.ready_since = None
            self.ramp = (now, self.reference, target, duration) if self.acquired or target == 0 else None
        self.requested_ramp_s = duration
        self.cached = None
        if changed:self.width_at_zero = None

    def observe(self, forces, sample_time, now):
        if len(forces) != 2 or any(not math.isfinite(x) or x < 0 for x in forces):
            raise ValueError('Invalid bilateral tactile sample')
        if sample_time > now+1e-8 or now-sample_time > 2*self.dt+1e-8:
            raise RuntimeError('v3 feedback_invalid: stale tactile sample')
        if self.sample_time is not None and sample_time < self.sample_time-1e-9:
            raise RuntimeError('v3 tactile clock moved backwards')
        if self.sample_time is None or sample_time > self.sample_time+1e-10:
            delta = self.dt if self.sample_time is None else sample_time-self.sample_time
            if self.filtered is None:
                self.filtered = list(forces)
            else:
                weight = -math.expm1(-delta/self.c['force_filter_tau_s'])
                self.filtered = [a+weight*(b-a) for a,b in zip(self.filtered, forces)]
            for i,force in enumerate(forces):
                self.contact[i] = force >= (self.c['contact_off_n'] if self.contact[i] else self.c['contact_on_n'])
            tolerance = max(.05, .1*(self.target or 0.))
            ok = self.target is not None and all(abs(f-self.target) <= tolerance for f in forces)
            ok = ok and (all(self.contact) if self.target else max(forces) <= .02)
            if not ok:
                self.ready_since = None
            elif self.ready_since is None:
                self.ready_since = sample_time
            self.sample_time = sample_time
        return self.ready_since is not None and sample_time-self.ready_since >= .1-1e-9

    def command(self, *, width, forces, sample_time, now):
        if self.target is None:
            raise RuntimeError('No public force intent')
        self.observe(forces, sample_time, now)
        if self.last_now == now and self.cached is not None:
            return self.cached
        if self.last_now is not None and now < self.last_now:
            raise RuntimeError('v3 command clock moved backwards')
        bilateral = all(self.contact)
        state = 'regulating'
        if bilateral and not self.acquired:
            self.acquired = True
            self.reference = sum(forces)/2
            self.ramp = (now, self.reference, self.target, self.requested_ramp_s)
        if self.ramp is not None:
            start, initial, target, duration = self.ramp
            self.reference = initial+(target-initial)*clip((now+self.dt-start)/duration, 0., 1.)
        if not self.acquired and self.target > 0:
            state = 'unilateral_seek' if any(self.contact) else 'seeking'
            velocity = -self.c['unilateral_seek_per_finger_m_s'] if any(self.contact) else -self.c['initial_seek_per_finger_m_s']
            cap = min(1., self.target)
            if max(forces) > self.target+max(.1,.25*self.target):
                state, velocity = 'seek_overload', .0005
        elif not bilateral and self.target > 0:
            if self.lost_since is None:
                self.lost_since, self.lost_width = now, width
            expired = now-self.lost_since >= .5 or self.lost_width-width >= .001
            state = 'contact_lost' if expired else 'reacquiring'
            velocity, cap = (0. if expired else -.0005), min(1.,self.target)
            # Losing one contact never grants permission to load the other
            # jaw beyond its current overload bound while reacquiring.
            if max(forces)>self.reference+max(.1,.25*self.reference):
                state,velocity='unloading_unilateral_overload',.0005
            self.ready_since = None
        elif self.target == 0 and max(forces) <= .02:
            state = 'zero_force_hold'
            if self.width_at_zero is None:self.width_at_zero=width
            velocity, cap = clip(30*(self.width_at_zero-width)/2,-.0005,.0005), 1.
        else:
            self.lost_since = self.lost_width = None
            cap = min(200., 2*(self.reference+max(.1,.25*self.reference)))
            overload = max(forces) > self.reference+max(.1,.25*self.reference)
            if overload:
                state, velocity = 'unloading_overload', .0005
            else:
                error = self.reference-sum(self.filtered)/2
                delta = 0. if self.integrated_sample == sample_time else (self.dt if self.integrated_sample is None else sample_time-self.integrated_sample)
                bound = min(20., .5*max(self.reference,.1))
                proposal = clip(self.integral+self.c['PI_ki_s_inv']*error*delta, -bound, bound)
                effort = 2*(self.reference+self.c['PI_kp']*error+proposal)
                if not ((effort > cap and error > 0) or (effort < 0 and error < 0)):
                    self.integral = proposal
                self.integral = clip(self.integral,-bound,bound)
                effort = clip(2*(self.reference+self.c['PI_kp']*error+self.integral),0.,cap)
                velocity = -effort/self.c['master_D_ns_m']
        # Paused seeking/overload intervals must never accumulate integration time.
        self.integrated_sample = sample_time
        self.last_now = now
        self.cached = dict(master_velocity_m_s=velocity, effective_master_effort_cap_n=cap,
                           native_master_D_ns_m=self.c['master_D_ns_m'],
                           hardware_master_effort_cap_n=200., state=state,
                           force_reference_per_jaw_n=self.reference,
                           integral_correction_per_jaw_n=self.integral)
        return self.cached

    def status(self, forces, sample_time, now):
        ready = self.observe(forces,sample_time,now)
        return dict(self.cached or {}, per_jaw_n=list(forces), sample_time_s=sample_time,
                    target_per_jaw_n=self.target, reference_per_jaw_n=self.reference,
                    contact_left=self.contact[0],contact_right=self.contact[1],force_ready=ready,
                    force_filter_per_jaw_n=self.filtered)
