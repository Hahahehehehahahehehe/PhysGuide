"""Cheap eligibility for the unchanged official Youngs scorer.

This is evaluator-only, not a verdict or a controller. The original scorer and
native floor/entering-envelope audit still decide every possible success. A
separate history for every public hole preserves the old evaluator's ability
to reassociate the current measured object with a different hole.
"""
import math

import numpy as np


class YoungsScoreGate:
    def __init__(self, settings, holes, *, first_insertion_step, control_dt):
        if control_dt <= 0 or first_insertion_step < 1 or not holes:
            raise ValueError('Missing Youngs scoring clock or public geometry')
        if abs(settings['socket_depth_m'] - .002) > 1e-12:
            raise ValueError('Official Youngs score requires original2mm socket')
        self.cap = settings['axial_force_cap_n'] * (1 + settings['axial_force_overshoot_fraction'])
        if abs(self.cap - .3125) > 1e-12:
            raise ValueError('Official Youngs absolute axial budget changed')
        self.settings = settings
        self.first = first_insertion_step
        self.dt = control_dt
        self.tolerance = max(settings['clamp_force_tolerance_n'], 4. * settings['clamp_force_tolerance_fraction'])
        self.holes = {}
        for hole in holes:
            key = hole['hole_id']
            if key in self.holes:
                raise ValueError('Duplicate public hole')
            target = np.asarray(hole['center_world_xy_m'])
            if target.shape != (2,) or not np.isfinite(target).all():
                raise ValueError('Invalid public hole center')
            self.holes[key] = dict(target=target, stable=0, maximum_stable=0,
                seated=False, first_seated_step=None)
        self.count = 0
        self.peak = 0.
        self.previous = None

    def append(self, row):
        index = self.count + 1
        if row['step'] != index:
            raise ValueError('Youngs scoring trace must retain every control interval')
        if self.previous is not None and (
            row['task_control_step'] != self.previous['task_control_step'] + 1
            or row['physics_substep'] != self.previous['physics_substep'] + 1):
            raise ValueError('Native Youngs robot clock discontinuity')
        if abs(row['time_s'] - index * self.dt) > 1e-8:
            raise ValueError('Youngs scoring time mismatch')
        if not math.isfinite(row['socket_axis_force_n']):
            raise ValueError('Nonfinite native axial force')
        self.peak = max(self.peak, row['socket_axis_force_n'])
        if index >= self.first:
            required = ('left_normal_n', 'right_normal_n', 'depth_m', 'floor_contact_n',
                'tilt_deg', 'socket_axis_force_n', 'max_vertex_speed_m_s')
            if any(row.get(k) is None or not math.isfinite(row[k]) for k in required):
                raise ValueError('Missing/nonfinite measured Youngs scoring quantity')
            error = max(abs(row['left_normal_n'] - 4.), abs(row['right_normal_n'] - 4.))
            if abs(error - row['force_error_n']) > 1e-10:
                raise ValueError('Youngs force-error measurement is not referenced to original4N')
            s = self.settings
            for state in self.holes.values():
                # Preserve the original worker's exact NumPy expression.
                xy = float(np.linalg.norm(np.asarray(row['bottom_center_xy_world_m']) - state['target']))
                if not math.isfinite(xy):
                    raise ValueError('Missing/nonfinite measured Youngs scoring quantity')
                ready = (row['depth_m'] >= .001 and row['floor_contact_n'] >= s['floor_contact_threshold_n']
                    and error <= self.tolerance and row['tilt_deg'] <= s['max_tilt_deg']
                    and xy <= s['insertion_xy_tolerance_m']
                    and row['socket_axis_force_n'] <= self.cap
                    and row['max_vertex_speed_m_s'] <= s['shape_speed_tolerance_m_s'])
                state['stable'] = state['stable'] + 1 if ready else 0
                state['maximum_stable'] = max(state['maximum_stable'], state['stable'])
                if not state['seated'] and state['stable'] * self.dt >= s['seating_hold_s']:
                    state['seated'] = True
                    state['first_seated_step'] = index
        self.previous = row
        self.count = index

    def update(self, append_only_rows):
        if len(append_only_rows) < self.count:
            raise ValueError('Youngs scoring history was truncated')
        for index in range(self.count, len(append_only_rows)):
            self.append(append_only_rows[index])

    def potential_success(self, hole_id):
        """False proves original success impossible; True requires full audit."""
        return bool(self.holes[hole_id]['seated'] and self.peak <= self.cap)

    def summary(self, hole_id):
        state = self.holes[hole_id]
        return dict(physics_steps=self.count, maximum_socket_axis_force_n=self.peak,
            maximum_ready_intervals=state['maximum_stable'], first_seated_step=state['first_seated_step'])
