"""Robot-only motion planning from public deltas; no task controller imports."""
from dataclasses import dataclass
import math

from .contract import ContractError
from .geometry import multiply, norm, rotate, rotation_vector


ZERO = (0., 0., 0.)


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def polynomial(coefficients, x):
    result = 0.
    for a in reversed(coefficients):
        result = result*x+a
    return result


def derivative(coefficients):
    return tuple(i*a for i, a in enumerate(coefficients) if i)


def roots_unit(coefficients):
    """All real polynomial roots in [0,1], using derivative-monotone intervals."""
    c = list(coefficients)
    while len(c) > 1 and abs(c[-1]) < 1e-14:
        c.pop()
    if len(c) <= 1:
        return []
    if len(c) == 2:
        r = -c[0]/c[1]
        return [r] if 0. <= r <= 1. else []
    points = [0., *roots_unit(derivative(c)), 1.]
    result = [p for p in points if abs(polynomial(c, p)) < 1e-11]
    for a, b in zip(points, points[1:]):
        fa, fb = polynomial(c, a), polynomial(c, b)
        if fa*fb >= 0.:
            continue
        for _ in range(55):
            mid = (a+b)/2
            fm = polynomial(c, mid)
            if fa*fm <= 0.:
                b = mid
            else:
                a, fa = mid, fm
        result.append((a+b)/2)
    return sorted(set(round(p, 14) for p in result))


def bounds(coefficients):
    values = [polynomial(coefficients, p) for p in [0., 1., *roots_unit(derivative(coefficients))]]
    return min(values), max(values)


def blend_coefficients(duration, start_rate=0., end_rate=0.):
    a, b = duration*start_rate, duration*end_rate
    return (0., a, 0., 10.-6*a-4*b, -15.+8*a+7*b, 6.-3*a-3*b)


def hermite(p0, p1, v0, v1, duration):
    delta = p1-p0
    a, b = v0*duration, v1*duration
    return (p0, a, 0., 10*delta-6*a-4*b, -15*delta+8*a+7*b, 6*delta-3*a-3*b)


def tangent(a, b):
    # Component-wise monotone Hermite tangent; no target/GT-specific heuristic.
    return 2*a*b/(a+b) if a*b > 0. else 0.


def screw_axis_bounds(start, pivot, rotation, translation, axis):
    """Exact extrema of one coordinate of a monotone fixed-axis screw path.

    Rodrigues gives c + a*cos(t) + b*sin(t) + d*t/angle.
    Include every derivative root on the actual swept arc, not a full sphere.
    """
    angle=norm(rotation)
    if angle<1e-14:
        return start[axis]+min(0.,translation[axis]),start[axis]+max(0.,translation[axis])
    n=tuple(v/angle for v in rotation);radial=tuple(a-b for a,b in zip(start,pivot))
    parallel=sum(a*b for a,b in zip(n,radial))*n[axis]
    a=radial[axis]-parallel;b=cross(n,radial)[axis];d=translation[axis]
    candidates=[0.,angle];length=math.hypot(a,b)*angle
    if length>1e-14 and abs(d)<=length:
        phase=math.atan2(-a,b);offset=math.acos(max(-1.,min(1.,-d/length)))
        for root in (phase-offset,phase+offset):
            first=math.ceil(-root/(2*math.pi));last=math.floor((angle-root)/(2*math.pi))
            candidates.extend(root+2*math.pi*k for k in range(first,last+1))
    values=[pivot[axis]+parallel+a*math.cos(t)+b*math.sin(t)+d*t/angle for t in candidates]
    return min(values),max(values)


def left_jacobian(rotation, velocity, inverse=False):
    angle = norm(rotation)
    first = cross(rotation, velocity)
    second = cross(rotation, first)
    if inverse:
        coefficient = (1.-angle/2/math.tan(angle/2))/angle**2 if angle > 1e-6 else 1/12
        return tuple(v-.5*f+coefficient*s for v, f, s in zip(velocity, first, second))
    a = (1-math.cos(angle))/angle**2 if angle > 1e-6 else .5
    b = (angle-math.sin(angle))/angle**3 if angle > 1e-6 else 1/6
    return tuple(v+a*f+b*s for v, f, s in zip(velocity, first, second))


@dataclass
class Segment:
    atom: dict
    start_pose: tuple
    start_width: float
    translation: tuple
    rotation: tuple  # world axes
    pivot: tuple
    steps: int
    dt: float
    coefficients: tuple = ()
    gripper_coefficients: tuple = ()
    position_coefficients: tuple = ()
    rotation_coefficients: tuple = ()
    gripper_velocity_override: float | None = None
    velocity_start: tuple = (ZERO,ZERO)
    native_absolute_endpoint: bool = False
    blend_incoming_twist: bool = False

    @property
    def duration(self):
        return self.steps*self.dt

    @property
    def kind(self):
        return self.atom['action']

    @property
    def moving_reference(self):
        # An explicit force duration is also a prescribed reference window.
        # Its completion never claims convergence to the requested force.
        return 'duration_s' in self.atom and self.kind in {'TRACK_TCP','SET_GRIPPER'}

    @property
    def velocity_goal(self):
        return any(k in self.atom for k in ('target_linear_velocity_m_s','target_angular_velocity_rad_s'))

    @property
    def smooth_pivot(self):
        return 'pivot_m' in self.atom and 'end_angular_velocity_rad_s' in self.atom

    @property
    def terminal_twist_specified(self):
        return any(k in self.atom for k in ('end_linear_velocity_m_s','end_angular_velocity_rad_s','target_linear_velocity_m_s','target_angular_velocity_rad_s'))

    @property
    def end_width(self):
        return self.atom.get('gripper_width_m', self.start_width)

    @property
    def radius(self):
        r = tuple(a-b for a, b in zip(self.start_pose[:3], self.pivot))
        angle = norm(self.rotation)
        return norm(cross(self.rotation, r))/angle if angle else 0.

    @property
    def length_bound(self):
        return norm(self.translation)+norm(self.rotation)*self.radius

    def progress_at(self, u):
        if self.moving_reference and not self.terminal_twist_specified:
            return u, 1./self.duration
        progress = polynomial(self.coefficients, u)
        rate = polynomial(derivative(self.coefficients), u)/self.duration
        return progress, rate

    def sample(self, tick):
        u = tick/self.steps
        progress, rate = self.progress_at(u)
        rotation = tuple(polynomial(c, u) for c in self.rotation_coefficients) if self.rotation_coefficients else tuple(progress*x for x in self.rotation)
        dq = rotation_vector(rotation)
        q = multiply(dq, self.start_pose[3:])
        q = tuple(x/norm(q) for x in q)
        radial = rotate(dq, tuple(a-b for a, b in zip(self.start_pose[:3], self.pivot)))
        position = tuple(p+r+progress*d for p, r, d in zip(self.pivot, radial, self.translation))
        tangent = cross(self.rotation, radial)
        velocity = tuple(rate*(d+t) for d, t in zip(self.translation, tangent))
        angular = tuple(rate*x for x in self.rotation)
        use_pose_spline = not self.moving_reference or self.terminal_twist_specified or self.blend_incoming_twist
        if self.position_coefficients and use_pose_spline:
            position = tuple(polynomial(c, u) for c in self.position_coefficients)
            velocity = tuple(polynomial(derivative(c), u)/self.duration for c in self.position_coefficients)
        if self.rotation_coefficients and use_pose_spline:
            dr = tuple(polynomial(derivative(c), u)/self.duration for c in self.rotation_coefficients)
            angular = left_jacobian(rotation, dr)
        width = None
        if 'gripper_width_m' in self.atom:
            threshold = self.atom.get('gripper_at_fraction', 0.)
            # None leaves the native gripper mode and target untouched.
            if threshold < 1. and (threshold == 0. or progress > threshold):
                g = (progress-threshold)/(1.-threshold)
                # Smooth activation prevents a hidden velocity jump at release.
                b = polynomial(blend_coefficients(1.), g) if threshold else (u if self.moving_reference else polynomial(self.gripper_coefficients or self.coefficients, u))
                width = self.start_width+(self.end_width-self.start_width)*b
        if self.velocity_goal:
            target_v=self.atom.get('target_linear_velocity_m_s',ZERO)
            target_w=self.atom.get('target_angular_velocity_rad_s',ZERO)
            if self.atom.get('frame')=='tool':
                target_v,target_w=rotate(self.start_pose[3:],target_v),rotate(self.start_pose[3:],target_w)
            velocity=tuple(a+(b-a)*u for a,b in zip(self.velocity_start[0],target_v))
            angular=tuple(a+(b-a)*u for a,b in zip(self.velocity_start[1],target_w))
        endpoint=tuple(self.atom['target_tcp_wxyz']) if self.native_absolute_endpoint and tick==self.steps and 'target_tcp_wxyz' in self.atom else (*position,*q)
        return endpoint, width, velocity, angular

    def gripper_velocity(self,tick):
        if 'gripper_width_m' not in self.atom:return 0.
        if self.gripper_velocity_override is not None:return self.gripper_velocity_override
        u=tick/self.steps;threshold=self.atom.get('gripper_at_fraction',0.)
        if threshold:
            p,rate=self.progress_at(u)
            if p<=threshold or threshold>=1.:return 0.
            g=(p-threshold)/(1.-threshold)
            rate=polynomial(derivative(blend_coefficients(1.)),g)*rate/(1.-threshold)
        else:rate=1./self.duration if self.moving_reference else polynomial(derivative(self.gripper_coefficients or self.coefficients),u)/self.duration
        return (self.end_width-self.start_width)*rate

    def check(self, limits):
        lo, hi = bounds(self.coefficients)
        if lo < -1e-10 or hi > 1.+1e-10 or bounds(derivative(self.coefficients))[0] < -1e-9:
            raise ContractError('Planner generated a non-monotone path')
        rate = max(abs(x) for x in bounds(derivative(self.coefficients)))/self.duration
        acceleration = max(abs(x) for x in bounds(derivative(derivative(self.coefficients))))/self.duration**2
        angle = norm(self.rotation)
        requirements = {
            'translation_speed': (self.length_bound*rate, limits.max_translation_speed_m_s),
            'rotation_speed': (angle*rate, limits.max_rotation_speed_rad_s),
            'translation_acceleration': (self.length_bound*acceleration+self.radius*(angle*rate)**2, limits.max_translation_acceleration_m_s2),
            'rotation_acceleration': (angle*acceleration, limits.max_rotation_acceleration_rad_s2),
        }
        if self.position_coefficients:
            speed = norm(tuple(max(abs(x) for x in bounds(derivative(c)))/self.duration for c in self.position_coefficients))
            accel = norm(tuple(max(abs(x) for x in bounds(derivative(derivative(c))))/self.duration**2 for c in self.position_coefficients))
            requirements['translation_speed'] = (speed, limits.max_translation_speed_m_s)
            requirements['translation_acceleration'] = (accel, limits.max_translation_acceleration_m_s2)
        if self.rotation_coefficients:
            speed = norm(tuple(max(abs(x) for x in bounds(derivative(c)))/self.duration for c in self.rotation_coefficients))
            accel = norm(tuple(max(abs(x) for x in bounds(derivative(derivative(c))))/self.duration**2 for c in self.rotation_coefficients))
            # ||J_l|| <=1; the additional term bounds its directional change.
            requirements['rotation_speed'] = (speed, limits.max_rotation_speed_rad_s)
            requirements['rotation_acceleration'] = (accel+.5*speed**2, limits.max_rotation_acceleration_rad_s2)
        if 'gripper_width_m' in self.atom:
            threshold = self.atom.get('gripper_at_fraction', 0.)
            delta = abs(self.end_width-self.start_width)
            if threshold == 1. and delta > 1e-12:
                raise ContractError('Gripper change at progress 1 has no physical execution time')
            if threshold < 1.:
                gain = 1./(1.-threshold)
                # g(s) is identity at threshold0, otherwise a smooth quintic.
                if threshold == 0.:
                    gc = self.gripper_coefficients or self.coefficients
                    gr = max(abs(x) for x in bounds(derivative(gc)))/self.duration
                    ga = max(abs(x) for x in bounds(derivative(derivative(gc))))/self.duration**2
                else:
                    gr = 1.875*gain*rate
                    ga = 5.774*(gain*rate)**2+1.875*gain*acceleration
                requirements['gripper_speed'] = (delta*gr, limits.max_gripper_speed_m_s)
                requirements['gripper_acceleration'] = (delta*ga, limits.max_gripper_acceleration_m_s2)
        # A moving reference is an externally timed goal stream. Its derivative
        # need not equal the finite robot's actual acceleration. The robot
        # driver still applies joint speed/slew/effort limits, and the runtime
        # guards measured tracking lag. Point-to-point intents retain strict
        # trajectory feasibility checks and automatic timing.
        if self.moving_reference and not self.smooth_pivot:
            if not self.blend_incoming_twist:
                requirements.pop('translation_acceleration',None)
                requirements.pop('rotation_acceleration',None)
            requirements.pop('gripper_speed',None)
            requirements.pop('gripper_acceleration',None)
        if self.kind=='TRACK_TCP' and self.moving_reference and limits.native_reference_dt_s:
            # This registered plant submits one Cartesian reference per native
            # physics interval and holds the resulting finite motor reference.
            # No intermediate spline sample is executed. Bound EVERY actual
            # reference displacement and twist, retaining the same caps. A
            # split/faster physics clock cannot claim this capability.
            from .geometry import pose_error
            previous=self.sample(0)[0];linear=angular=0.
            for tick in range(1,self.steps+1):
                current,_,v,w=self.sample(tick)
                position,rotation=pose_error(previous,current)
                # An independent physical velocity goal has a pose feedback
                # anchor, which the native finite robot may reset. Its anchor
                # displacement is not a prescribed velocity. Pure pose paths
                # still require every native geometric displacement to fit.
                linear=max(linear,norm(v),0. if self.velocity_goal else position/self.dt)
                angular=max(angular,norm(w),0. if self.velocity_goal else rotation/self.dt)
                previous=current
            requirements['translation_speed']=(linear,limits.max_translation_speed_m_s)
            requirements['rotation_speed']=(angular,limits.max_rotation_speed_rad_s)
        if self.moving_reference and not self.terminal_twist_specified and not self.smooth_pivot and not self.blend_incoming_twist:
            requirements['translation_speed'] = (self.length_bound/self.duration, limits.max_translation_speed_m_s)
            requirements['rotation_speed'] = (norm(self.rotation)/self.duration, limits.max_rotation_speed_rad_s)
            if 'gripper_width_m' in self.atom:
                requirements['gripper_speed'] = (abs(self.end_width-self.start_width)/self.duration, limits.max_gripper_speed_m_s)
        violations = {k: {'required': v, 'limit': cap} for k, (v, cap) in requirements.items() if v > cap+1e-9}
        if violations:
            raise ContractError('Intent timing exceeds robot capability: '+str(violations))
        # Exact extrema of the actual straight / fixed-axis screw path.
        for axis, (p, d, low, high) in enumerate(zip(self.start_pose[:3], self.translation, limits.workspace_min_m, limits.workspace_max_m)):
            if self.position_coefficients:
                a, b = bounds(self.position_coefficients[axis])
            elif angle and self.radius:
                a,b=screw_axis_bounds(self.start_pose[:3],self.pivot,self.rotation,self.translation,axis)
            else:
                a, b = p+min(0., d), p+max(0., d)
            if a < low-1e-12 or b > high+1e-12:
                raise ContractError('Planned path enclosure outside robot workspace')


def compatible(a, b):
    if a.kind != 'TRACK_TCP' or b.kind != 'TRACK_TCP':
        return False
    # Full screw direction must agree, not just translational endpoint.
    av, bv = (*a.translation, *a.rotation), (*b.translation, *b.rotation)
    an, bn = norm(av), norm(bv)
    if min(an, bn) < 1e-14:
        return False
    if sum(x*y for x, y in zip(av, bv))/(an*bn) < 1.-1e-8:
        return False
    if max(a.radius, b.radius) > 1e-12 and norm(tuple(x-y for x, y in zip(a.pivot, b.pivot))) > 1e-9:
        return False
    return True


def plan_chunk(atoms, state, limits, *, initial_twist=None):
    segments = []
    pose, width = state.tcp_wxyz, state.gripper_width_m
    for atom in atoms:
        if atom['action'] == 'STOP':
            continue
        translation = atom.get('delta_position_m', ZERO)
        rotation = atom.get('delta_rotation_rad', ZERO)
        if 'target_tcp_wxyz' in atom:
            from .public_roundtrip import quaternion_delta
            target=atom['target_tcp_wxyz']
            translation=tuple(y-x for x,y in zip(pose[:3],target[:3]))
            rotation=quaternion_delta(pose[3:],target[3:])
            if norm(translation)>limits.max_translation_m+1e-12 or norm(rotation)>limits.max_rotation_rad+1e-12:
                raise ContractError('Absolute pose change exceeds public robot capability')
        if atom.get('frame') == 'tool':
            translation, rotation = rotate(pose[3:], translation), rotate(pose[3:], rotation)
        default_duration = limits.default_hold_s if atom['action'] == 'HOLD' else limits.control_dt_s
        if atom['action']=='SET_GRIPPER' and 'gripper_force_per_jaw_n' in atom:
            default_duration = limits.default_force_settle_s
        seconds = atom.get('duration_s', default_duration)
        explicit = 'duration_s' in atom
        segment = Segment(atom, pose, width, translation, rotation, atom.get('pivot_m', pose[:3]),
                          max(1, round(seconds/limits.control_dt_s)), limits.control_dt_s)
        segment.native_absolute_endpoint = bool(limits.native_reference_dt_s)
        for attempt in range(150):
            segment.coefficients = blend_coefficients(segment.duration)
            segment.gripper_coefficients = segment.coefficients
            try:
                segment.check(limits)
                break
            except ContractError as error:
                if 'workspace' in str(error) or 'progress 1' in str(error):
                    raise
                if explicit:
                    break
                segment.steps = max(segment.steps + 1, math.ceil(segment.steps * 1.15))
                if segment.duration > limits.max_atom_s+1e-10:
                    raise ContractError('No feasible default duration within max_atom_s') from error
        else:
            raise ContractError('Motion planning did not converge')
        segments.append(segment)
        pose = segment.sample(segment.steps)[0]
        width = segment.end_width
    # Keep same-direction strokes moving across compatible segment boundaries.
    # The public caller supplies no rates or native waypoint/reference arrays.
    for i in range(len(segments)-1):
        a, b = segments[i:i+2]
        if compatible(a, b):
            la = norm((*a.translation, *a.rotation))
            lb = norm((*b.translation, *b.rotation))
            speed = min(la/a.duration, lb/b.duration)
            ar = polynomial(derivative(a.coefficients), 0.)/a.duration
            br = polynomial(derivative(b.coefficients), 1.)/b.duration
            a.coefficients = blend_coefficients(a.duration, ar, speed/la)
            b.coefficients = blend_coefficients(b.duration, speed/lb, br)
        da, db = a.end_width-a.start_width, b.end_width-b.start_width
        if da * db > 0.0 and (not a.atom.get('gripper_at_fraction')) and (not b.atom.get('gripper_at_fraction')):
            speed = min(abs(da)/a.duration, abs(db)/b.duration)
            ar = polynomial(derivative(a.gripper_coefficients), 0.)/a.duration
            br = polynomial(derivative(b.gripper_coefficients), 1.)/b.duration
            a.gripper_coefficients = blend_coefficients(a.duration, ar, speed/abs(da))
            b.gripper_coefficients = blend_coefficients(b.duration, speed/abs(db), br)
    for index, segment in enumerate(segments):
        # General curved paths use a C2 Cartesian spline through public pose
        # endpoints. Explicit world pivots retain their exact screw path.
        # This handles tiny direction changes without stopping every30Hz atom.
        if segment.kind != 'TRACK_TCP' or 'pivot_m' in segment.atom:
            continue
        previous = segments[index-1] if index else None
        following = segments[index+1] if index+1<len(segments) else None
        def rates(neighbor, channel):
            if neighbor is None or neighbor.kind != 'TRACK_TCP' or 'pivot_m' in neighbor.atom:
                return ZERO
            values, other = getattr(segment, channel), getattr(neighbor, channel)
            return tuple(tangent(x/segment.duration, y/neighbor.duration) for x, y in zip(values, other))
        v0, v1 = rates(previous, 'translation'), rates(following, 'translation')
        w0, w1 = rates(previous, 'rotation'), rates(following, 'rotation')
        def explicit(s,key):
            if s is None:return None
            target_key=key.replace('end_','target_')
            if target_key not in s.atom and key not in s.atom:return None
            value=s.atom.get(target_key,s.atom.get(key))
            return rotate(s.start_pose[3:],value) if s.atom.get('frame')=='tool' else value
        incoming_twist = initial_twist if previous is None else (
            explicit(previous,'end_linear_velocity_m_s'), explicit(previous,'end_angular_velocity_rad_s'))
        if incoming_twist:
            incoming_linear, incoming_angular = incoming_twist
            v0 = incoming_linear or v0
            w0 = incoming_angular or w0
            # Keep timed pose streams linear unless an explicit moving
            # predecessor handed us a twist to carry across this boundary.
            segment.blend_incoming_twist = (
                segment.moving_reference and not segment.terminal_twist_specified
                and any(abs(value) > 1e-10 for rate in incoming_twist if rate is not None for value in rate))
        v1=explicit(segment,'end_linear_velocity_m_s') or v1
        w1=explicit(segment,'end_angular_velocity_rad_s') or w1
        segment.velocity_start=(v0,w0)
        segment.position_coefficients = tuple(hermite(p, p+d, a, b, segment.duration)
                                              for p, d, a, b in zip(segment.start_pose[:3], segment.translation, v0, v1))
        r1 = left_jacobian(segment.rotation, w1, inverse=True)
        segment.rotation_coefficients = tuple(hermite(0., r, a, b, segment.duration) for r, a, b in zip(segment.rotation, w0, r1))
    # One scalar time law drives BOTH position and orientation of a pivot arc.
    # Never fit independent XYZ splines to circular endpoints.
    for index, segment in enumerate(segments):
        if not segment.smooth_pivot:continue
        angle=norm(segment.rotation)
        desired=segment.atom['end_angular_velocity_rad_s']
        if segment.atom.get('frame')=='tool':desired=rotate(segment.start_pose[3:],desired)
        previous=segments[index-1].sample(segments[index-1].steps)[2:] if index else (initial_twist or (ZERO,ZERO))
        def rate(w):
            value=sum(a*b for a,b in zip(w,segment.rotation))/angle**2
            if value < -1e-10 or norm(tuple(a-value*b for a,b in zip(w,segment.rotation)))>1e-6:
                raise ContractError('Pivot endpoint/start angular velocity must follow its rotation axis; stop before changing axes')
            return max(0.,value)
        start_rate,end_rate=rate(previous[1]),rate(desired)
        segment.coefficients=blend_coefficients(segment.duration,start_rate,end_rate)
        implied=tuple(start_rate*x for x in cross(segment.rotation,tuple(a-b for a,b in zip(segment.start_pose[:3],segment.pivot))))
        if norm(tuple(a-b for a,b in zip(implied,previous[0])))>limits.linear_velocity_tolerance_m_s:
            raise ContractError('Moving pivot start is incompatible with previous TCP tangent; use a continuous path or stop first')
    for segment in segments:
        segment.check(limits)
    if sum(s.duration for s in segments) > limits.max_chunk_s+1e-10:
        raise ContractError('Planned chunk exceeds simulation-time budget')
    return segments
