"""Opt-in new-harness aperture timing; leave the frozen collection driver intact.

Only an independent SET_GRIPPER aperture window may grow. The original planner
still checks the complete chunk, geometry, step budget, speed and acceleration.
No target, drive gain, force controller, physics or task scorer is replaced.
"""
import ast
import copy
import hashlib
import inspect
import math
from dataclasses import fields
from agent_harness.v2_planner import Segment

PROFILE = dict(profile='independent_aperture_safe_duration_v1',
    closing_speed_m_s=.04, opening_speed_m_s=.4,
    explicit_duration='minimum_safe_window', coupled_TCP_duration='unchanged',
    stationary_arm_reference_only=True,preceding_aperture_only=True,
    reference_curve='native_quintic')


class ApertureSegment(Segment):
    @property
    def moving_reference(self):
        # Reuse the original planner's smooth aperture path and its analytic
        # speed/acceleration checks rather than an abrupt linear window.
        return False


def smooth_aperture(segment):
    return ApertureSegment(**{f.name:getattr(segment,f.name) for f in fields(segment)})


def aperture_atom(atom):
    return atom.get('action') == 'SET_GRIPPER' and 'gripper_width_m' in atom


def retime_allowed(atom, initial_twist, preceding):
    return aperture_atom(atom) and all(aperture_atom(s.atom) for s in preceding) and (
        not initial_twist or not any(abs(v)>1e-12 for channel in initial_twist for v in channel))


def grow_steps(segment, limits, allow):
    from agent_harness.contract import ContractError
    steps=max(segment.steps+1,math.ceil(segment.steps*1.15))
    if allow:
        steps=min(steps,math.floor(limits.max_atom_s/segment.dt+1e-9))
        if steps<=segment.steps:
            raise ContractError('No feasible default duration within max_atom_s')
    return steps


def shortest_safe(segment, requested_s, limits):
    """Find the shortest legal control-tick window using the SAME native check."""
    from agent_harness.v2_planner import blend_coefficients
    from agent_harness.contract import ContractError
    lower = max(1, math.ceil(requested_s / segment.dt - 1e-9))
    upper = segment.steps
    while lower < upper:
        middle = (lower + upper) // 2
        candidate = copy.copy(segment)
        candidate.steps = middle
        candidate.coefficients = blend_coefficients(candidate.duration)
        candidate.gripper_coefficients = candidate.coefficients
        try:
            candidate.check(limits)
            upper = middle
        except ContractError:
            lower = middle + 1
    segment.steps = lower
    segment.coefficients = blend_coefficients(segment.duration)
    segment.gripper_coefficients = segment.coefficients
    segment.check(limits)


def aperture_planner(original):
    """Opt into the existing auto-duration path for aperture commands only."""
    source = inspect.getsource(original)
    explicit = '                if explicit:\n                    break\n'
    accepted = '                segment.check(limits)\n                break\n'
    growth = '                segment.steps = max(segment.steps + 1, math.ceil(segment.steps * 1.15))'
    constructed = '        segment.native_absolute_endpoint = bool(limits.native_reference_dt_s)'
    blend = "        if da * db > 0.0 and (not a.atom.get('gripper_at_fraction')) and (not b.atom.get('gripper_at_fraction')):"
    if any(source.count(anchor)!=1 for anchor in [explicit,accepted,growth,constructed,blend]):
        raise RuntimeError('Unreviewed aperture planner boundary')
    revised = source.replace(explicit,
        '                if explicit and not _retime_allowed(atom, initial_twist, segments):\n                    break\n')
    revised = revised.replace(accepted,
        '                segment.check(limits)\n'
        '                if explicit and _retime_allowed(atom, initial_twist, segments) and segment.duration > seconds + 1e-9:\n'
        '                    _shortest_safe(segment, seconds, limits)\n'
        '                break\n')
    revised = revised.replace(growth,'                segment.steps = _grow_steps(segment, limits, explicit and _retime_allowed(atom, initial_twist, segments))')
    revised = revised.replace(constructed,'        if explicit and _retime_allowed(atom, initial_twist, segments):\n            segment = _smooth_aperture(segment)\n'+constructed)
    # A later neighbor blend must not invalidate the already-checked safe
    # window or its declared zero terminal reference speed.
    revised = revised.replace(blend,blend[:-1]+' and not isinstance(a, _ApertureSegment) and not isinstance(b, _ApertureSegment):')
    namespace = dict(original.__globals__, _retime_allowed=retime_allowed, _shortest_safe=shortest_safe,_grow_steps=grow_steps,_smooth_aperture=smooth_aperture,_ApertureSegment=ApertureSegment)
    exec(compile(ast.parse(revised), original.__code__.co_filename, 'exec'), namespace)
    result = namespace[original.__name__]
    result._aperture_safe_duration = dict(PROFILE,
        original_planner_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        revised_planner_source_sha256=hashlib.sha256(revised.encode()).hexdigest())
    return result


def install():
    from agent_harness import v2_runtime
    if getattr(v2_runtime.plan_chunk, '_aperture_safe_duration', None):
        return
    from pathlib import Path
    from agent_harness import v3_integration
    # Advertise the already-adopted directional limits only for the reviewed
    # common integration. Do not infer a new speed limit from hardware gains.
    common=Path(v3_integration.__file__).read_text(encoding='utf8')
    if common.count('speed=.4 if segment.end_width>=segment.start_width else .04')!=1:
        raise RuntimeError('Unreviewed directional aperture capability')
    v2_runtime.plan_chunk = aperture_planner(v2_runtime.plan_chunk)
    original = v2_runtime.IntentHarness.observe
    def observe(self):
        if getattr(self.backend, 'config', {}).get('architecture', {}).get('profile_id') != 'franka_gsmini_dynamic_v3_c03':
            raise RuntimeError('New aperture timing requires the registered common v3 drive')
        result = original(self)
        result['capabilities']['aperture_planning'] = dict(PROFILE)
        return result
    v2_runtime.IntentHarness.observe = observe

