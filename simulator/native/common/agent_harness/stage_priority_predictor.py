"""Opt-in E130 sensor-only inference. Never imported by the running GT workers.

Use a separate process: the model and its preprocessing modules must come from
the returned training source, not from a simulator's existing import cache.
"""
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time

PROFILE_ID = '897b82d033a0399e5d94a6da909cbf086c3319b6eef3088e7dc1114546c706fe'
CHECKPOINT_SHA = '0d324da5b7be1d68a73db11cab53f6e4b8a57b40d944426cff20e48fb0378ac2'
SENSOR_KEYS = frozenset(('phase', 'time_s', 'camera_head', 'camera_wrist',
    'tactile_left_tactile_rgb', 'tactile_right_tactile_rgb',
    'tactile_left_tactile_marker', 'tactile_right_tactile_marker'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def profile_read(path):
    value = json.loads(Path(path).read_text(encoding='utf8'))
    if digest(value) != PROFILE_ID:
        raise ValueError('Predictor profile differs from the reviewed E130 bundle')
    return value


def exclusive_json(path, value):
    """Durable new receipt; never overwrite an earlier intent or result."""
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def bind_source(profile, base):
    """Verify every returned source file, including the separate input adapter."""
    if digest(profile) != PROFILE_ID:
        raise ValueError('Unreviewed predictor profile')
    base = Path(base).resolve(strict=True)
    checked = {}
    for relative, expected in profile['source_files'].items():
        path = (base / relative).resolve(strict=True)
        if not path.is_relative_to(base) or sha(path) != expected:
            raise ValueError('Frozen source changed: ' + relative)
        checked[relative] = expected
    for name, module in tuple(sys.modules.items()):
        relative = name.replace('.', '/') + '.py'
        expected = checked.get('source/' + relative)
        if expected and (not getattr(module, '__file__', None) or
                         Path(module.__file__).resolve() != base / 'source' / relative):
            raise ValueError('Use a separate predictor process; cached module: ' + name)
    sys.path[:0] = [str(base / 'source'), str(base / 'input-adapter')]
    adapter = importlib.import_module('stage_priority24_v2')
    parent = importlib.import_module('joint8_stage_priority_inputs')
    for name, module in [('stage_priority24_v2', adapter), ('joint8_stage_priority_inputs', parent)]:
        if Path(module.__file__).resolve() != base / 'input-adapter' / (name + '.py'):
            raise ValueError('Input adapter imported from an incompatible path')
    if adapter.VERSION != profile['input_policy'] or adapter.policy_sha256() != profile['policy_sha256']:
        raise ValueError('Wrong stage-priority input policy')
    if parent.policy_sha256() != adapter.PARENT_POLICY_SHA256:
        raise ValueError('Wrong inherited input policy')
    return adapter, parent


def load(profile, *, base=None):
    start = time.perf_counter()
    base = Path(base or profile['base']).resolve(strict=True)
    adapter, parent = bind_source(profile, base)
    checkpoint = base / 'seed-20261028' / 'best-checkpoint.pt'
    before = checkpoint.stat()
    if before.st_size != profile['checkpoint_bytes'] or sha(checkpoint) != CHECKPOINT_SHA:
        raise ValueError('Checkpoint bytes differ from the requested E130 model')
    import torch
    from joint_predictor.hierarchical_fusion import HierarchicalFusionPredictor, MODEL_TYPE, CONTRACT, PROPERTY_ROUTES
    from joint_predictor.data import TASKS
    torch.set_num_threads(1)
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if (state.get('model_type') != MODEL_TYPE or state.get('hierarchical_fusion_contract') != CONTRACT or
        state.get('hierarchical_fusion_routes') != PROPERTY_ROUTES or
        state.get('input_policy') != profile['input_policy'] or
        state.get('frame_policy_sha256') != profile['policy_sha256'] or
        state.get('epoch') != profile['epoch'] or state.get('seed') != profile['seed'] or
        state.get('identity') != profile['identity'] or TASKS != profile['tasks']):
        raise ValueError('Checkpoint architecture, source, task routes or frame policy differs')
    if sha(base / 'config.json') != profile['identity']['config_sha256']:
        raise ValueError('Training config changed')
    if sha(base / 'manifest.json') != profile['identity']['manifest_sha256']:
        raise ValueError('Training manifest changed')
    manifest = json.loads((base / 'manifest.json').read_text())
    if state['protocols'] != manifest['protocols']:
        raise ValueError('Checkpoint calibration protocols differ from the frozen manifest')
    model = HierarchicalFusionPredictor(state['config'], state['protocols'])
    model.load_state_dict(state['model'], strict=True)
    if sum(p.numel() for p in model.parameters()) != profile['parameters']:
        raise ValueError('Unexpected model parameter count')
    scalar_heads = [scalar for task_head in model.heads.values() for scalar in task_head.scalar.values()]
    if len(scalar_heads) != 11 or not all(bool(m.fitted) for m in [*model.calibrations.values(), *scalar_heads]):
        raise ValueError('Frozen normalization statistics missing; fitting is forbidden')
    model.eval().requires_grad_(False)
    after = checkpoint.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError('Checkpoint changed while loading')
    # Verify the actual imported graph too; prior imports may bypass sys.path.
    for name, module in tuple(sys.modules.items()):
        relative = name.replace('.', '/') + '.py'
        expected = profile['source_files'].get('source/' + relative)
        if expected and sha(module.__file__) != expected:
            raise ValueError('Imported graph differs from the frozen source: ' + name)
    receipt = dict(profile_id=PROFILE_ID, checkpoint_sha256=CHECKPOINT_SHA,
                   epoch=profile['epoch'], seed=profile['seed'], parameters=profile['parameters'],
                   input_policy=profile['input_policy'], policy_sha256=profile['policy_sha256'],
                   strict_state_loaded=True, calibration_refitted=False, device='cpu',
                   fitted_calibration_banks=len(model.calibrations), fitted_scalar_heads=len(scalar_heads),
                   load_wall_s=time.perf_counter() - start)
    return model, adapter, parent, receipt


def sensor_window(window, *, episode_root, task, atom, adapter, parent):
    """Select synchronized real frames from a full sensor archive, never labels."""
    import numpy as np
    if set(window) != {'path', 'sensor_sha256'}:
        raise ValueError('Only a sensor archive path and SHA may enter inference')
    root = Path(episode_root).resolve(strict=True)
    original = Path(window['path'])
    path = original.resolve(strict=True)
    if not original.is_absolute() or original.is_symlink() or not path.is_file() or not path.is_relative_to(root):
        raise ValueError('Sensor archive must be a regular file inside the admitted episode')
    before = path.stat()
    if sha(path) != window['sensor_sha256']:
        raise ValueError('Sensor archive changed')
    with np.load(path, allow_pickle=False) as raw:
        # Complete c03 acquisition archives also retain optical-depth sensors
        # and native-clock evidence. The frozen training adapter below selects
        # its fixed image/marker inputs; none of these extra arrays becomes a
        # model input. Keep an exact whitelist so evaluator/GT arrays fail shut.
        retained_evidence={'step','native_FEM_frame','native_physics_dt_s',
            'native_substeps_per_control','tactile_left_tactile_depth',
            'tactile_right_tactile_depth'}
        if not SENSOR_KEYS <= set(raw.files) or set(raw.files) - SENSOR_KEYS - retained_evidence:
            raise ValueError('Sensor window contains missing channels or non-sensor fields')
        phases, times = raw['phase'].tolist(), raw['time_s'].tolist()
        protocol = task + '__' + atom
        indices = (adapter.select_changed(phases, times, protocol) if protocol in adapter.CHANGED
                   else parent.select(phases, times, protocol))
        spec = dict(protocol=protocol, input_policy=adapter.VERSION, policy_sha256=adapter.policy_sha256(),
                    selected_indices=indices, selected_phases=[phases[i] for i in indices],
                    relative_times_s=[times[i] - times[indices[0]] for i in indices])
    values = adapter.observations(path, spec, atom)
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError('Sensor archive changed during decoding')
    return values, dict(sensor_sha256=window['sensor_sha256'], source_frames=len(times),
                        frames=24, selection=spec, interpolation=False, labels_used=False)


def predict(loaded, profile, request, *, episode_root):
    import torch
    if set(request) != {'task', 'windows'} or request['task'] not in profile['tasks']:
        raise ValueError('Only a registered task and its own probe windows are accepted')
    task, windows = request['task'], request['windows']
    if set(windows) != set(profile['tasks'][task]['atoms']):
        raise ValueError('Incomplete or foreign probe composition')
    model, adapter, parent, load_receipt = loaded
    started = time.perf_counter()
    observations, windows_receipt = {}, {}
    for atom, window in windows.items():
        values, windows_receipt[atom] = sensor_window(window, episode_root=episode_root,
            task=task, atom=atom, adapter=adapter, parent=parent)
        observations[atom] = {k: torch.from_numpy(v).unsqueeze(0) for k, v in values.items()}
    preprocessed = time.perf_counter()
    with torch.inference_mode(), torch.autocast(device_type='cpu', enabled=False):
        output = model(task, observations)[0]
    if not torch.isfinite(output).all():
        raise ValueError('Nonfinite prediction')
    result = dict(source='learned_predictor', checkpoint_sha256=CHECKPOINT_SHA, profile_id=PROFILE_ID,
        properties={k: float(output[i]) for i, k in enumerate(profile['tasks'][task]['properties'])},
        sensor_windows=windows_receipt, ground_truth_supplied=False, calibration_refitted=False,
        load_wall_s=load_receipt['load_wall_s'], preprocess_wall_s=preprocessed-started,
        inference_wall_s=time.perf_counter()-preprocessed)
    validate_prediction(profile, task, result)
    return result


def validate_prediction(profile, task, result):
    allowed = {'source', 'checkpoint_sha256', 'profile_id', 'properties', 'sensor_windows',
               'ground_truth_supplied', 'calibration_refitted', 'load_wall_s', 'preprocess_wall_s', 'inference_wall_s'}
    if (digest(profile) != PROFILE_ID or set(result) != allowed or result['source'] != 'learned_predictor' or
        result['checkpoint_sha256'] != CHECKPOINT_SHA or result['profile_id'] != PROFILE_ID or
        result['ground_truth_supplied'] is not False or result['calibration_refitted'] is not False or
        set(result['properties']) != set(profile['tasks'][task]['properties']) or
        set(result['sensor_windows']) != set(profile['tasks'][task]['atoms'])):
        raise ValueError('Unqualified learned-property evidence')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
           for v in result['properties'].values()):
        raise ValueError('Nonfinite or nonnumeric property')


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', required=True)
    parser.add_argument('--base')
    parser.add_argument('--episode-root', required=True)
    parser.add_argument('--request', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if Path(args.output).exists():
        raise FileExistsError('Do not overwrite an existing predictor receipt')
    profile = profile_read(args.profile)
    loaded = load(profile, base=args.base)
    request = json.loads(Path(args.request).read_text())
    result = predict(loaded, profile, request, episode_root=args.episode_root)
    exclusive_json(args.output, result)


if __name__ == '__main__':
    main()
