"""Read-only evaluation of measured rows using the frozen worker predicates."""
import ast
import copy
import hashlib
import math
from types import SimpleNamespace


def original_predicates(raw, expected_sha256):
    """Compile only the original interval predicates and final numerical score.

    The worker's strategy, controller calls, early exit and scene construction
    are never compiled or called. The caller supplies actual measured rows.
    """
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('Original inertia scorer source changed')
    tree = ast.parse(raw)
    run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    loops = [n for n in ast.walk(run) if isinstance(n, ast.For) and
             any(isinstance(s, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'quiet' for t in s.targets)
                 for s in n.body)]
    if len(loops) != 1:
        raise ValueError('Original free-stop predicate boundary changed')
    statements = [s for s in loops[0].body if isinstance(s, ast.Assign) and
                  len(s.targets) == 1 and isinstance(s.targets[0], ast.Name) and
                  s.targets[0].id in {'quiet', 'stopped', 'stable'}]
    if [s.targets[0].id for s in statements] != ['quiet', 'stopped', 'stable']:
        raise ValueError('Original all-native-samples predicates changed')
    finals = [n for n in ast.walk(run) if isinstance(n, ast.Call) and
              isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and
              n.func.value.id == 'outcome' and n.func.attr == 'update' and
              any(k.arg == 'target_success' for k in n.keywords)]
    if len(finals) != 1:
        raise ValueError('Original final inertia score boundary changed')
    final = finals[0]
    keys = {'full_flow_complete', 'target_success', 'final_angle_deg', 'stopped_without_handle_contact'}
    if not keys.issubset({k.arg for k in final.keywords}):
        raise ValueError('Original final score fields changed')
    # Bodies below are the exact numerical source AST. The wrapper only binds
    # the recorded native rows, timestep and last measured angle.
    interval = ast.parse('def interval(task,s,stable):\n pass\n').body[0]
    interval.body = copy.deepcopy(statements) + [ast.Return(ast.Tuple(
        elts=[ast.Name(id=k, ctx=ast.Load()) for k in ['quiet', 'stopped', 'stable']], ctx=ast.Load()))]
    finish = ast.parse('def finish(s,ctrl,stable,angle,quiet,stopped):\n pass\n').body[0]
    chosen = [k for k in final.keywords if k.arg in keys]
    finish.body = [ast.Return(ast.Dict(keys=[ast.Constant(k.arg) for k in chosen],
                                      values=[copy.deepcopy(k.value) for k in chosen]))]
    import numpy as np
    scope = {'np': np}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[interval, finish], type_ignores=[])),
                 '<frozen-inertia-numerical-predicates>', 'exec'), scope)
    return scope['interval'], scope['finish']


def score_measured(rows, settings, *, first_native_step, last_native_step,
                   decimation, control_dt, worker_raw, worker_sha256):
    """Score a complete explicitly bounded native window, without phase labels."""
    if decimation < 1 or control_dt <= 0 or last_native_step < first_native_step:
        raise ValueError('Invalid inertia scoring clock')
    selected = [r for r in rows if first_native_step <= r['step'] <= last_native_step]
    if [r['step'] for r in selected] != list(range(first_native_step, last_native_step + 1)):
        raise ValueError('Incomplete or duplicate native inertia scoring clock')
    if not selected or len(selected) % decimation:
        raise ValueError('Incomplete original native control interval')
    interval, finish = original_predicates(worker_raw, worker_sha256)
    stable = 0
    for i in range(0, len(selected), decimation):
        measured = selected[i:i + decimation]
        if any(len(r['contact']['fingers']) != 2 for r in measured):
            raise ValueError('Missing native finger contact measurement')
        quiet, stopped, stable = interval(SimpleNamespace(substep_rows=measured), settings, stable)
    result = finish(settings, SimpleNamespace(dt=control_dt), stable,
                    math.degrees(selected[-1]['theta_rad']), quiet, stopped)
    result.update(stable_control_intervals=stable, stable_duration_s=stable * control_dt,
                  first_native_step=first_native_step, last_native_step=last_native_step,
                  native_samples=len(selected), original_predicates_unchanged=True,
                  original_worker_sha256=worker_sha256)
    return result
