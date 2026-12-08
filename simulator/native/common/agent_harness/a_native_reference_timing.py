"""Reconstruct an aperture endpoint without anticipating a fast release.

The endpoint time and original native opening-rate bound define the latest
bounded opening trajectory. Physics ticks, source actuator limits and action
deadlines remain unchanged. This applies only to an explicitly selected
profile after observed contact; ordinary opening/closing stays linear.
"""


def bounded_late_opening(start, target, tick, ticks, dt, full_width_speed):
    if not 1 <= tick <= ticks or dt <= 0 or full_width_speed <= 0:
        raise ValueError('Invalid native aperture interval')
    if target < start:
        raise ValueError('Late-opening reconstruction cannot close a gripper')
    duration = ticks*dt
    travel = (target-start)/full_width_speed
    begin = max(0., duration-travel)
    return min(target, start+full_width_speed*max(0., tick*dt-begin))


def aperture_reference(backend, start, target, tick, ticks):
    enabled = (getattr(backend, 'kind', None) == 'inertia' and
        getattr(backend, 'reference_timing', 'linear') == 'bounded-late-opening-v1' and
        getattr(getattr(backend, 'jaw', None), 'contact_seen', False) and
        target-start > .001)
    if not enabled:
        return start+(target-start)*(tick/ticks)
    # The source setting is a per-jaw bound; the public aperture is the sum.
    speed = 2*float(backend.task.settings['release_open_speed_m_s'])
    return bounded_late_opening(start, target, tick, ticks, backend.dt, speed)
