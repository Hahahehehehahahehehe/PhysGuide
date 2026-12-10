"""Geometry, physical mass distributions, and independent trajectory scoring."""
import itertools
import json
import math
from pathlib import Path

import numpy as np


def load_settings(path):
    s = json.loads(Path(path).read_text(encoding='utf8'))
    assert s['predictor_training_enabled'] is False
    assert s['physics_hz'] in (240, 480, 960)
    assert s['episode_s'] >= s['score']['hold_s'] + 3
    assert s['spring_nm_rad'] > 0 and s['damping_nms_rad'] > 0
    return s


def box_inertia(mass, size):
    x, y, z = np.asarray(size, dtype=float)
    return mass / 12 * np.diag([y*y+z*z, x*x+z*z, x*x+y*y])


def combine(parts):
    mass = sum(p['mass_kg'] for p in parts)
    center = sum(p['mass_kg']*np.asarray(p['center_m']) for p in parts)/mass
    inertia = np.zeros((3, 3))
    for p in parts:
        d = np.asarray(p['center_m'])-center
        inertia += np.asarray(p['inertia_kg_m2']) + p['mass_kg']*(np.dot(d, d)*np.eye(3)-np.outer(d, d))
    values, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    assert mass > 0 and np.all(values > 0)
    return dict(mass_kg=mass, center_m=center.tolist(), inertia_com_kg_m2=inertia.tolist(),
                principal_inertias_kg_m2=values.tolist(), principal_axes_matrix=axes.tolist())


def cargo_properties(m, c, s):
    # A hollow shell and an internal solid ballast. Scale both densities to
    # vary total mass; shift only the ballast to vary COM. Appearance is fixed.
    size = np.asarray(s['cargo_size_m'])
    inner = size - 2*s['shell_wall_m']
    ballast = np.asarray(s['ballast_size_m'])
    f = s['ballast_mass_fraction']
    bx = c/f
    if abs(bx)+ballast[0]/2 >= inner[0]/2 or np.any(ballast[1:] >= inner[1:]):
        raise ValueError('Ballast outside shell')
    shell_mass = m*(1-f)
    density = shell_mass/(np.prod(size)-np.prod(inner))
    shell_i = box_inertia(density*np.prod(size), size)-box_inertia(density*np.prod(inner), inner)
    parts = [dict(mass_kg=shell_mass, center_m=[0, 0, 0], inertia_kg_m2=shell_i),
             dict(mass_kg=m*f, center_m=[bx, 0, 0], inertia_kg_m2=box_inertia(m*f, ballast))]
    p = combine(parts)
    assert np.allclose(p['center_m'], [c, 0, 0], atol=1e-12)
    p.update(ballast_center_x_m=bx, shell_density_kg_m3=float(density),
             ballast_density_kg_m3=float(m*f/np.prod(ballast)))
    return p


def platform_properties(s):
    parts = []
    for m, pos, size in [(s['deck_mass_kg'], [0, 0, 0], s['deck_size_m']),
                         (s['counterweight_mass_kg'], s['counterweight_center_m'], s['counterweight_size_m'])]:
        parts.append(dict(mass_kg=m, center_m=pos, inertia_kg_m2=box_inertia(m, size)))
    return combine(parts)


def ideal_position(m, c, s):
    return -s['counterweight_mass_kg']*s['counterweight_center_m'][0]/m-c


def passive_torque(theta, omega, s):
    # Fixed passive constitutive law; no cargo state or property inputs.
    return -s['spring_nm_rad']*theta-s['damping_nms_rad']*omega


def stability_margin(m, s):
    h = (s['deck_size_m'][2]+s['cargo_size_m'][2])/2
    return s['spring_nm_rad']-s['gravity_m_s2']*(m*h+s['counterweight_mass_kg']*s['counterweight_center_m'][2])


def quaternion_matrix(q):
    w, x, y, z = np.asarray(q)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def measure(row, s, origin):
    theta = row['platform_angle_rad']
    ct, st = math.cos(theta), math.sin(theta)
    deck_r = np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]])
    cargo_r = quaternion_matrix(row['cargo_quaternion_wxyz'])
    rel = deck_r.T@(np.asarray(row['cargo_position_m'])-np.asarray(origin))
    rel_r = deck_r.T@cargo_r
    corners = np.array(list(itertools.product(*[[-v/2, v/2] for v in s['cargo_size_m']])))
    vertices = corners@rel_r.T+rel
    low, high = vertices.min(0), vertices.max(0)
    bottom = vertices[[i for i, v in enumerate(corners) if v[2] < 0], 2]
    gap = bottom-s['deck_size_m'][2]/2
    supported = bool(np.max(np.abs(gap)) < s['score']['support_gap_m'])
    inside = bool(np.all(low[:2] >= -np.asarray(s['deck_size_m'][:2])/2+s['score']['edge_margin_m']) and
                  np.all(high[:2] <= np.asarray(s['deck_size_m'][:2])/2-s['score']['edge_margin_m']))
    aligned = rel_r[2, 2] >= math.cos(math.radians(s['score']['relative_tilt_deg']))
    stable = (abs(row['platform_velocity_rad_s']) <= s['score']['angular_speed_rad_s'] and
              np.linalg.norm(row['cargo_linear_velocity_m_s']) <= s['score']['linear_speed_m_s'] and
              np.linalg.norm(row['cargo_angular_velocity_rad_s']) <= s['score']['angular_speed_rad_s'])
    level = abs(theta) <= math.radians(s['score']['level_deg'])
    return dict(level=bool(level), supported=supported, inside=inside, aligned=bool(aligned), stable=bool(stable),
                cargo_deck_position_m=rel.tolist(), support_gap_m=gap.tolist(),
                success_instant=bool(level and supported and inside and aligned and stable))


def score_trace(trace, s, origin):
    measures = [measure(row, s, origin) for row in trace]
    start = trace[-1]['time_s']-s['score']['hold_s']
    indices = [i for i, row in enumerate(trace) if row['time_s'] > start+1e-9]
    success = all(measures[i]['success_instant'] for i in indices)
    last = [trace[i] for i in indices]
    theta = np.array([v['platform_angle_rad'] for v in last])
    x = np.array([measures[i]['cargo_deck_position_m'][0] for i in indices])
    return dict(success=bool(success), final_window_s=s['score']['hold_s'],
                mean_angle_deg=float(np.degrees(theta.mean())), max_abs_angle_deg=float(np.degrees(abs(theta).max())),
                mean_actual_x_m=float(x.mean()), x_drift_m=float(x.mean()-measures[0]['cargo_deck_position_m'][0]),
                final_checks={key: all(measures[i][key] for i in indices)
                              for key in ('level', 'supported', 'inside', 'aligned', 'stable')})
