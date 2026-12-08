"""Experimental public EEF wrapper and lossless fast NPZ persistence.

No solver, driver, control dt, native sensor clock or acceptance code changes.
All geometry feedback is from the unloaded robot and public fixture geometry.
"""
import hashlib
import json
import math
from pathlib import Path
import time
import zipfile

import numpy as np


def fast_npz(path, **arrays):
    path = Path(path)
    started = time.perf_counter()
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED,
                         compresslevel=1, allowZip64=True) as archive:
        for name, array in arrays.items():
            value = np.asanyarray(array)
            if value.dtype.hasobject:
                raise ValueError('Probe archives cannot contain object arrays')
            with archive.open(name + '.npy', 'w', force_zip64=True) as stream:
                np.lib.format.write_array(stream, value, allow_pickle=False)
    row = dict(file=path.name, wall_s=time.perf_counter() - started,
               bytes=path.stat().st_size, compression_level=1,
               arrays={k:dict(shape=list(np.shape(v)),dtype=str(np.asarray(v).dtype)) for k,v in arrays.items()},
               interpolation=False, padding=False, values_modified=False)
    with (path.parent / 'speed-archive-timing.jsonl').open('a') as stream:
        stream.write(json.dumps(row) + '\n')


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def enable_fast_auxiliary_archives(output):
    """Lossless level-1 encoding for existing auxiliary output archives too."""
    original = np.savez_compressed
    root = Path(output).resolve()

    def save(file, *args, **arrays):
        if not isinstance(file, (str, Path)) or not Path(file).resolve().is_relative_to(root):
            return original(file, *args, **arrays)
        fields = dict(arrays)
        for index, value in enumerate(args):
            name = 'arr_' + str(index)
            if name in fields:
                raise ValueError('Duplicate positional archive array: ' + name)
            fields[name] = value
        target = Path(file)
        if not str(target).endswith('.npz'):
            target = Path(str(target) + '.npz')
        return fast_npz(target, **fields)

    np.savez_compressed = save
    (root / 'speed-auxiliary-archive-policy.json').write_text(json.dumps(dict(
        compression_level=1, all_original_arrays_retained=True,
        native_capture_clock_unchanged=True, official20Hz_and24frames_unchanged=True,
        solver_and_driver_unchanged=True), indent=2))


def align_open(self):
    p = self.config['speed_profile']
    if self.public['task'] == 'inertia':
        raise RuntimeError('Inertia is excluded from six-task speed engineering')
    self.phase = 'setup_open'
    self.open_width = max(self.backend.read().gripper_width_m, .052)
    own = self.geometry()
    target = list(self.pose())
    target[:3] = (np.asarray(self.public['grasp_center_m']) + np.asarray(own['target_TCP_correction_world_m'])).tolist()
    if self.public['task'] == 'inhand':
        target[2] += .0031
    distance = float(np.linalg.norm(np.asarray(target[:3]) - np.asarray(self.pose()[:3])))
    self.phase = 'setup_align'
    self.move(target, max(p['setup_min_s'], distance / p['setup_speed_m_s']), width=self.open_width)
    if self.public['task'] == 'inhand':
        extent = self.gel_vertical_extent()
        ground = self.public['ground_m']
        clearance = self.pose()[2] + min(v[0] for v in extent['per_pad_z_from_TCP_m'].values()) - ground
        overlap = {name:max(0., min(self.pose()[2] + v[1], ground + self.public['size_m'][2])
                            - max(self.pose()[2] + v[0], ground)) for name,v in extent['per_pad_z_from_TCP_m'].items()}
        if clearance < .004 or min(overlap.values()) < .01:
            raise RuntimeError('Fast unloaded approach violates original hand geometry bounds')
        (self.out / 'own-pad-floor-clearance.json').write_text(json.dumps(dict(
            after_m=clearance,required_m=.004,public_reference_raise_m=.0031,
            maximum_raise_m=.004,public_vertical_overlap_m=overlap,
            own_unloaded_geometry_only=True,object_or_property_GT_used=False),indent=2))
    self.hold_pose = list(self.last_reference)
    self.support_pose = list(self.hold_pose)


def install(controller):
    controller.align_open = align_open
    original_execute = controller.execute
    original_close = controller.close
    original_settle = controller.settle

    def settle(self, target):
        p = self.config['speed_profile']
        if self.phase != 'return_level' or 'return_orientation_tolerance_deg' not in p:
            return original_settle(self, target)
        from .geometry import pose_error
        c = self.config['common']
        tolerance = min(c['rotation_tolerance_rad'], math.radians(p['return_orientation_tolerance_deg']))
        position_tolerance = min(c['position_tolerance_m'], p.get('return_position_tolerance_m', c['position_tolerance_m']))
        stable = 0
        required = max(1, math.ceil(p.get('return_stable_s', .1) / self.period))
        for _ in range(math.ceil(c['endpoint_settle_limit_s'] / self.period)):
            position, rotation = pose_error(self.pose(), target)
            stable = stable + 1 if position <= position_tolerance and rotation <= tolerance else 0
            if stable >= required:
                return
            self.send(target)
        raise RuntimeError('Fast return did not meet tighter own-EEF stability requirement')

    def execute(self, atom):
        started = time.perf_counter()
        before = self.backend.read().control_step
        try:
            return original_execute(self, atom)
        finally:
            if not hasattr(self, '_speed_phase_times'):
                self._speed_phase_times = {}
            row = self._speed_phase_times.setdefault(self.phase, dict(commands=0, control_steps=0, wall_s=0.))
            row['commands'] += 1
            row['control_steps'] += self.backend.read().control_step - before
            row['wall_s'] += time.perf_counter() - started

    def close(self):
        (self.out / 'speed-phase-timing.json').write_text(json.dumps(dict(
            phases=getattr(self, '_speed_phase_times', {}),
            capture_included=True, atom_seal_excluded=True,
            executor_and_drivers_unchanged=True), indent=2))
        return original_close(self)

    controller.execute = execute
    controller.close = close
    controller.settle = settle
