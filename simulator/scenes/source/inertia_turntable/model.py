"""SI-unit mass design, public control and independent rotary scoring.

The reference integrator is an offline calculation, never the Isaac backend.
Only assembly_properties and the evaluator know the hidden ballast radius.
The brake and velocity servo do not accept mass or inertia as inputs.
"""
import json
import math
from pathlib import Path

import numpy as np


def load_settings(path):
    s = json.loads(Path(path).read_text(encoding='utf8'))
    positive = ('physics_dt_s', 'rotor_radius_m', 'rotor_height_m', 'shell_mass_kg',
                'ballast_total_mass_kg', 'ballast_radius_m', 'ballast_height_m',
                'handle_mass_kg', 'brake_torque_nm', 'brake_regularization_rad_s',
                'velocity_servo_gain_nm_s_rad', 'motor_max_torque_nm',
                'settled_speed_rad_s', 'settled_duration_s', 'maximum_trial_s')
    for k in positive:
        if not isinstance(s[k], (float, int)) or not math.isfinite(s[k]) or s[k] <= 0:
            raise ValueError('Positive finite setting required: '+k)
    if not (0 < s['release_angle_deg'] < s['guard_start_deg'] <
            s['target_angle_deg']-s['target_half_width_deg'] <
            s['target_angle_deg']+s['target_half_width_deg'] < s['guard_end_deg'] < 360):
        raise ValueError('Release, guard and target angles must be ordered')
    if s['minimum_speed_rad_s'] <= 0 or s['minimum_speed_rad_s'] >= s['maximum_speed_rad_s']:
        raise ValueError('Invalid action range')
    for r in s['ballast_offsets_m']:
        if r < 2*s['ballast_radius_m'] or r+s['ballast_radius_m'] >= s['rotor_radius_m']:
            raise ValueError('Four separated ballast cylinders must fit inside shell')
    if s['ballast_height_m'] > s['rotor_height_m']:
        raise ValueError('Ballast must fit inside rotor')
    return s


def _cylinder_inertia(m, radius, height):
    return np.diag([m*(3*radius**2+height**2)/12]*2+[m*radius**2/2])


def _box_inertia(m, size):
    x, y, z = size
    return np.diag([m*(y*y+z*z)/12, m*(x*x+z*z)/12, m*(x*x+y*y)/12])


def assembly_properties(s, ballast_offset_m):
    """Integrate fixed shell, four equal movable masses, handle and counterweight.

    The shell is represented by an equivalent uniform cylinder; internal mass
    parts overlap its volume as an explicit composite-density rigid-body model.
    Collision geometry and rendered geometry are independent of ballast offset.
    """
    r = float(ballast_offset_m)
    if not math.isfinite(r) or not 2*s['ballast_radius_m'] <= r < s['rotor_radius_m']-s['ballast_radius_m']:
        raise ValueError('Ballast offset outside geometric range')
    components = []
    def add(name, m, center, inertia):
        components.append(dict(name=name, mass_kg=m, center_m=list(center), inertia_com_kg_m2=inertia.tolist()))
    add('equivalent_shell', s['shell_mass_kg'], [0, 0, 0],
        _cylinder_inertia(s['shell_mass_kg'], s['rotor_radius_m'], s['rotor_height_m']))
    mb = s['ballast_total_mass_kg']/4
    for i, xy in enumerate([(r, 0), (-r, 0), (0, r), (0, -r)]):
        add('hidden_ballast_'+str(i), mb, [*xy, 0],
            _cylinder_inertia(mb, s['ballast_radius_m'], s['ballast_height_m']))
    mh = s['handle_mass_kg']
    add('grasp_handle', mh, [0, -s['handle_radius_m'], s['handle_center_z_m']],
        _box_inertia(mh, s['handle_size_m']))
    add('hidden_counterweight', mh, [0, s['handle_radius_m'], 0],
        _box_inertia(mh, s['counterweight_size_m']))
    mass = sum(c['mass_kg'] for c in components)
    center = sum(c['mass_kg']*np.asarray(c['center_m']) for c in components)/mass
    inertia = np.zeros((3, 3))
    for c in components:
        d = np.asarray(c['center_m'])-center
        inertia += np.asarray(c['inertia_com_kg_m2'])+c['mass_kg']*(np.dot(d, d)*np.eye(3)-np.outer(d, d))
    principal, rotation = np.linalg.eigh(inertia)
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    # The physical shaft passes through local x=y=0, regardless of COM height.
    shaft_j = inertia[2, 2]+mass*np.dot(center[:2], center[:2])
    return dict(mass_kg=mass, center_m=center.tolist(), inertia_com_kg_m2=inertia.tolist(),
                principal_inertias_kg_m2=principal.tolist(), principal_axes_matrix=rotation.tolist(),
                shaft_inertia_kg_m2=float(shaft_j), ballast_offset_m=r, components=components)


def matrix_quaternion_wxyz(matrix):
    """Right-handed orthogonal matrix to unit quaternion, without scipy."""
    m = np.asarray(matrix, dtype=float)
    if not np.allclose(m.T@m, np.eye(3), atol=1e-9) or np.linalg.det(m) < .999999:
        raise ValueError('Proper rotation required')
    trace = np.trace(m)
    if trace > 0:
        z = math.sqrt(1+trace)*2
        q = np.array([z/4, (m[2, 1]-m[1, 2])/z, (m[0, 2]-m[2, 0])/z, (m[1, 0]-m[0, 1])/z])
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i+1)%3, (i+2)%3
        z = math.sqrt(1+m[i, i]-m[j, j]-m[k, k])*2
        q = np.zeros(4)
        q[0] = (m[k, j]-m[j, k])/z
        q[i+1], q[j+1], q[k+1] = z/4, (m[j, i]+m[i, j])/z, (m[k, i]+m[i, k])/z
    return (q/np.linalg.norm(q)).tolist()


def brake_torque(omega, s):
    # Smooth Coulomb law avoids a sign-flip limit cycle near rest. No GT input.
    return -s['brake_torque_nm']*math.tanh(float(omega)/s['brake_regularization_rad_s'])


def unwrap_angle(previous_unwrapped, previous_raw, current_raw):
    """Track encoder wraps; each physics step must rotate by less than pi."""
    delta = current_raw-previous_raw
    return previous_unwrapped+math.atan2(math.sin(delta), math.cos(delta))


def velocity_motor_torque(omega, requested_speed, s):
    if not s['minimum_speed_rad_s'] <= requested_speed <= s['maximum_speed_rad_s']:
        raise ValueError('Release speed outside public action range')
    return float(np.clip(s['velocity_servo_gain_nm_s_rad']*(requested_speed-omega),
                         -s['motor_max_torque_nm'], s['motor_max_torque_nm']))


def ideal_speed(inertia, s, target_deg=None):
    target = s['target_angle_deg'] if target_deg is None else target_deg
    return math.sqrt(2*s['brake_torque_nm']*math.radians(target-s['release_angle_deg'])/inertia)


def ideal_speed_window(inertia, s):
    return [ideal_speed(inertia, s, s['target_angle_deg']+sign*s['target_half_width_deg']) for sign in (-1, 1)]


def score_trace(trace, s):
    if not trace or not any(r['phase'] == 'coast' for r in trace):
        return dict(success=False, reason='no_release')
    end = trace[-1]
    required = int(math.ceil(s['settled_duration_s']/s['physics_dt_s']))
    coast = [r for r in trace if r['phase'] == 'coast']
    tail = coast[-required:]
    stable = len(tail) >= required and all(abs(r['omega_rad_s']) <= s['settled_speed_rad_s'] for r in tail)
    # Unwrapped angles prevent a complete extra revolution being scored as a hit.
    error = math.degrees(end['theta_rad'])-s['target_angle_deg']
    in_target = abs(error) <= s['target_half_width_deg']
    motor_off = all(r['motor_torque_nm'] == 0 for r in coast)
    return dict(success=bool(stable and in_target and motor_off), stable=stable,
                in_target=in_target, final_angle_deg=math.degrees(end['theta_rad']),
                target_error_deg=error, motor_off_after_release=motor_off,
                reason='success' if stable and in_target and motor_off else
                    'actuation_after_release' if not motor_off else 'not_settled' if not stable else
                    'undershoot' if error < 0 else 'overshoot')


def reference_rollout(s, inertia, requested_speed):
    """Offline semi-implicit Euler sensitivity check; no claimed GPU physics."""
    dt = s['physics_dt_s']
    theta = omega = 0.
    released = False
    trace = []
    for k in range(int(s['maximum_trial_s']/dt)):
        released = released or theta >= math.radians(s['release_angle_deg'])
        motor = 0. if released else velocity_motor_torque(omega, requested_speed, s)
        brake = brake_torque(omega, s)
        before_theta, before_omega = theta, omega
        omega += dt*(motor+brake)/inertia
        theta += dt*omega
        trace.append(dict(step=k+1, time_s=(k+1)*dt, theta_rad=theta, omega_rad_s=omega,
                          theta_before_rad=before_theta, omega_before_rad_s=before_omega,
                          motor_torque_nm=motor, brake_torque_nm=brake, phase='coast' if released else 'drive'))
        if released and len(trace) % 60 == 0 and score_trace(trace, s).get('stable'):
            break
    return trace
