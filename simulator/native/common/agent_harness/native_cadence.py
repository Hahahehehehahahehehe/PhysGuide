"""Typed internal numerical context, independent of expert fixture phases.

This is not an Agent field, device actuator or controller mode. An environment
must derive context from reviewed physical intent before enabling an actor;
the Youngs provider is intentionally not implemented or silently guessed.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class NativeCadenceContext:
    physical_intent: str

    def __post_init__(self):
        if self.physical_intent not in {'free_translation','approach','contact_motion','stationary_or_rotation'}:
            raise ValueError('Unreviewed physical numerical context')

    def numerical_settings(self):
        return dict(fem_hz=120 if self.physical_intent in {'free_translation','contact_motion'} else 60,
            free_translation=self.physical_intent=='free_translation',
            contact_motion=self.physical_intent=='contact_motion',
            warm_translation=self.physical_intent in {'free_translation','approach'},
            label=self.physical_intent)


@dataclass(frozen=True)
class PhysicalCadenceSample:
    """Own issued Cartesian reference and real environment load-cell reading."""
    time_s: float
    target_position_m: tuple
    contact_force_n: float
    contact_sample_time_s: float

    def __post_init__(self):
        if len(self.target_position_m)!=3 or any(not math.isfinite(v) for v in
                [self.time_s,*self.target_position_m,self.contact_force_n,self.contact_sample_time_s]) or self.contact_force_n<0:
            raise ValueError('Invalid physical cadence observation')


class PhysicalCadenceCandidate:
    """Isolated numerical-routing candidate; NOT the original phase protocol.

    Only own public command changes and measured environmental contact enter
    this provider. It changes switching times relative to the original expert
    labels, so it must not be enabled by a legacy qualification or silently
    used for an original-protocol replay. No Agent field can set FEM rates.
    """
    def __init__(self,*,dt=1/120,motion_threshold_m_s=.001,contact_on_n=.003,contact_off_n=.0015):
        if any(not math.isfinite(x) or x<=0 for x in [dt,motion_threshold_m_s,contact_on_n,contact_off_n]) or contact_off_n>=contact_on_n:
            raise ValueError('Invalid registered numerical-routing candidate')
        self.dt=dt;self.motion_threshold=motion_threshold_m_s
        self.contact_on=contact_on_n;self.contact_off=contact_off_n
        self.previous=None;self.contact=False;self.cached=None

    def observe(self,sample):
        if type(sample) is not PhysicalCadenceSample:raise TypeError('Physical cadence sample required')
        if sample.time_s-sample.contact_sample_time_s < -1e-8 or sample.time_s-sample.contact_sample_time_s>2*self.dt+1e-8:
            raise ValueError('Stale/future physical contact sample')
        if self.previous is not None:
            elapsed=sample.time_s-self.previous.time_s
            if elapsed==0:
                if sample!=self.previous:raise ValueError('Two numerical contexts for one physical interval')
                return self.cached
            if abs(elapsed-self.dt)>1e-8:raise ValueError('Physical cadence command clock discontinuity')
            velocity=tuple((a-b)/self.dt for a,b in zip(sample.target_position_m,self.previous.target_position_m))
        else:velocity=(0.,0.,0.)
        if sample.contact_force_n>=self.contact_on:self.contact=True
        elif sample.contact_force_n<self.contact_off:self.contact=False
        if self.contact:kind='contact_motion'
        elif math.sqrt(sum(v*v for v in velocity))>self.motion_threshold:
            kind='approach' if velocity[2]<0 and abs(velocity[2])>math.hypot(*velocity[:2]) else 'free_translation'
        else:kind='stationary_or_rotation'
        self.previous=sample;self.cached=NativeCadenceContext(kind)
        return self.cached


@dataclass(frozen=True)
class QueuedPhysicalCadenceSample(PhysicalCadenceSample):
    """Additional descriptors of commands already authorized to this executor.

    These are computed from its own queued Cartesian plan, not an expert
    phase schedule, material state, new Agent field or future policy output.
    """
    force_goal_n: object
    queued_max_translation_speed_m_s: float
    queued_max_downward_speed_m_s: float
    queued_horizon_s: float

    def __post_init__(self):
        PhysicalCadenceSample.__post_init__(self)
        if self.force_goal_n is not None and (type(self.force_goal_n) not in (int,float) or not math.isfinite(self.force_goal_n) or self.force_goal_n<0):
            raise ValueError('Invalid own public grip goal')
        if any(not math.isfinite(v) or v<0 for v in [self.queued_max_translation_speed_m_s,
                self.queued_max_downward_speed_m_s,self.queued_horizon_s]):
            raise ValueError('Invalid own queued motion description')


class QueuedPhysicalCadenceCandidate:
    """Refined, still unqualified physical routing; never receives phase tags.

    Open-hand positioning uses fine numerics. Gripped free motion can be
    recognized from the already authorized queue even at a smooth zero-speed
    boundary. A new slow axial approach after a real reference dwell can use
    contact numerics before load is measured. No robot action is selected here.
    """
    def __init__(self,*,contact_motion_speed_m_s,dt=1/120):
        if not math.isfinite(dt) or dt<=0 or not math.isfinite(contact_motion_speed_m_s) or contact_motion_speed_m_s<=0:
            raise ValueError('Invalid physical numerical registration')
        self.dt=dt;self.contact_motion_speed=contact_motion_speed_m_s
        self.previous=None;self.cached=None;self.axial_quiet_s=0.;self.contact_intent=False

    def observe(self,sample):
        if type(sample) is not QueuedPhysicalCadenceSample:raise TypeError('Own queued physical motion sample required')
        if sample.time_s-sample.contact_sample_time_s < -1e-8 or sample.time_s-sample.contact_sample_time_s>2*self.dt+1e-8:
            raise ValueError('Stale/future physical contact sample')
        if self.previous is not None:
            elapsed=sample.time_s-self.previous.time_s
            if elapsed==0:
                if sample!=self.previous:raise ValueError('Two numerical contexts for one physical interval')
                return self.cached
            if abs(elapsed-self.dt)>1e-8:raise ValueError('Physical command clock discontinuity')
            velocity=tuple((a-b)/self.dt for a,b in zip(sample.target_position_m,self.previous.target_position_m))
        else:velocity=(0.,0.,0.)
        quiet_before=self.axial_quiet_s
        self.axial_quiet_s=self.axial_quiet_s+self.dt if abs(velocity[2])*self.dt<1e-9 else 0.
        speed=math.sqrt(sum(v*v for v in velocity));moving=speed>1e-8
        if sample.force_goal_n is None or sample.force_goal_n==0:
            self.contact_intent=False;kind='stationary_or_rotation'
        else:
            if (quiet_before>=.05-1e-9 and velocity[2]<-1e-7 and
                    sample.queued_horizon_s>=.1-1e-9 and
                    # A Cartesian cursor can rebase by nanometres between
                    # chunks. Its finite difference is not axial intent.
                    # Require real descent in the already-authorized plan.
                    sample.queued_max_downward_speed_m_s>1e-7 and
                    sample.queued_max_downward_speed_m_s<=self.contact_motion_speed+1e-9):
                self.contact_intent=True
            if sample.queued_max_translation_speed_m_s>max(.001,1.25*self.contact_motion_speed) and self.contact_intent:
                self.contact_intent=False
            if sample.contact_force_n>=.003 or self.contact_intent:kind='contact_motion'
            elif moving and (sample.queued_max_translation_speed_m_s>.001 or
                    (self.cached is not None and self.cached.physical_intent in {'free_translation','approach'})):
                kind='approach' if velocity[2]<0 and abs(velocity[2])>math.hypot(*velocity[:2]) else 'free_translation'
            else:kind='stationary_or_rotation'
        self.previous=sample;self.cached=NativeCadenceContext(kind)
        return self.cached


def require_context(task):
    context=getattr(task,'_public_native_cadence_context',None)
    if type(context) is not NativeCadenceContext:
        raise RuntimeError('Public native stepping requires a reviewed physical numerical context; private fixture phase fallback is forbidden')
    return context.numerical_settings()


def advance_public_native(task,fixture,measure,*,context):
    """One pure native robot interval then original read-only measurements.

    No fixture.step, ctrl.step, policy/force selector or teacher phase is used.
    The caller must review the source and derive this context legitimately;
    a hardcoded timeline or a phase-to-context adapter is not an actor port.
    """
    import time
    if type(context) is not NativeCadenceContext:raise TypeError('Expected reviewed numerical context')
    if not getattr(task,'_public_intent_robot_boundary',False):raise RuntimeError('Public native robot boundary not enabled')
    task._public_native_cadence_context=context
    require_context(task)
    before=int(task.step_count);started=time.monotonic()
    fixture._public_register_native_cadence()
    task._step(is_save=False)
    if task.step_count!=before+1:raise RuntimeError('Public Youngs native control clock mismatch')
    row=measure(fixture,started)
    return fixture._public_measure_native_cadence(row)
