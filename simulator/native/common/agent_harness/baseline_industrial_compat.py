"""Baseline-only terminal score bookkeeping and bounded application teardown.

No robot, physics, material, optical guard or numerical score is modified.
The public lifecycle hook runs after native guards; a failed last tick can
therefore be present in the raw trace but absent from its phase intervals.
"""
import ast
import copy
import json
import os
from pathlib import Path
import threading
import time


def terminal_windows(session, mode):
    windows = copy.deepcopy(session.baseline_phase_windows)
    if not windows:
        return windows
    for left, right in zip(windows, windows[1:]):
        if right['first_control_step'] != left['last_control_step'] + 1:
            raise ValueError('Industrial interior scoring clock gap')
    final = session.harness.backend.read().control_step
    missing = final - windows[-1]['last_control_step']
    if missing:
        # A guard can terminate the completed native tick before polling the
        # public phase hook. It cannot justify arbitrary missing measurements.
        if missing != 1 or not session.harness.failed:
            raise ValueError('Unaccounted industrial terminal scoring ticks')
        windows[-1]['last_control_step'] = final
    out = Path(os.environ['JOINT8_PIPELINE_OUTPUT'])
    (out/'baseline-industrial-score-windows.json').write_text(json.dumps(dict(
        protocol='baseline-terminal-phase-clock-v1', windows=windows,
        terminal_failed_native_tick_inherited_phase=bool(missing),
        original_numerical_scorer_and_measurements_unchanged=True)))
    return windows


def close_app(app, *, wait_for_replicator=False, timeout_s=120.):
    """Bound only teardown after the policy's immutable terminal receipt."""
    out = Path(os.environ['JOINT8_PIPELINE_OUTPUT'])
    if not (out/'baseline-policy-result.json').exists():
        raise RuntimeError('Cannot bound pre-terminal application teardown')
    def expired():
        record = dict(protocol='baseline-terminal-cleanup-timeout-v1',
                      unix=time.time(), timeout_s=timeout_s, exit_code=70,
                      no_physical_retry=True, policy_already_terminal=True,
                      cleanup_complete=False)
        try:
            (out/'baseline-cleanup-timeout.json').write_text(json.dumps(record))
        finally:
            os._exit(70)
    timer = threading.Timer(timeout_s, expired)
    timer.daemon = True
    timer.start()
    try:
        return app.close(wait_for_replicator=wait_for_replicator)
    finally:
        timer.cancel()


def install():
    from . import live_industrial_worker as industrial
    original = industrial.source_tree
    def source_tree(raw, expected_sha):
        tree, proof = original(raw, expected_sha)
        count = 0
        class CloseOnly(ast.NodeTransformer):
            def visit_Call(self, node):
                nonlocal count
                if (isinstance(node.func, ast.Attribute) and
                    ast.unparse(node.func) == '_j8overhead.call' and
                    len(node.args) >= 2 and
                    isinstance(node.args[0], ast.Constant) and
                    node.args[0].value == 'app_close' and
                    ast.unparse(node.args[1]) == 'app.close'):
                    count += 1
                    node.args[1:2] = [ast.parse(
                        "__import__('agent_harness.baseline_industrial_compat', "
                        "fromlist=['close_app']).close_app", mode='eval').body,
                        ast.Name(id='app', ctx=ast.Load())]
                return self.generic_visit(node)
        tree = CloseOnly().visit(tree)
        if count != 1:
            raise ValueError('Industrial teardown boundary changed')
        proof = dict(proof, baseline_terminal_cleanup_bound_s=120.,
                     robot_physics_scoring_and_sensor_source_unchanged=True)
        return ast.fix_missing_locations(tree), proof
    industrial.source_tree = source_tree
    industrial.evaluation_windows = terminal_windows
