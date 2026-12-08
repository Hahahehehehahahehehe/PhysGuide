"""Original payload evaluator from measured cargo/deck/support state only."""
import ast
import hashlib
import itertools
import math
from pathlib import Path


def scoring_functions(source,source_sha256):
    import numpy as np
    raw=(Path(source)/'payload_balance/model.py').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=source_sha256:raise ValueError('Frozen payload scorer source changed')
    tree=ast.parse(raw);names={'quaternion_matrix','measure','score_trace'}
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if {n.name for n in functions}!=names:raise ValueError('Missing original payload numerical functions')
    namespace=dict(np=np,math=math,itertools=itertools)
    exec(compile(ast.Module(body=functions,type_ignores=[]),'payload_balance/model.py','exec'),namespace)
    return namespace


def evaluate(rows,settings,origin,*,source,source_sha256,functions=None):
    namespace=functions or scoring_functions(source,source_sha256)
    trace=[r for r in rows if not r['latch_enabled']]
    if not trace:return dict(success=False,reason='No actual free-latch measurements')
    complete=all(b['physics_step']==a['physics_step']+1 and b['control_step']==a['control_step']+1 for a,b in zip(trace,trace[1:]))
    score=namespace['score_trace'](trace,settings,origin)
    tail=[r for r in trace if r['time_s']>trace[-1]['time_s']-settings['score']['hold_s']]
    score['released_fingers']=all(max([p['contact_force_norm_N'] for p in r['finger_contacts'].values()] or [float('inf')])<.05 for r in tail)
    score['latch_disabled_entire_scoring_trace']=all(not r['latch_enabled'] for r in trace)
    score['success']=bool(score['success'] and score['released_fingers'] and score['latch_disabled_entire_scoring_trace'] and complete)
    score['independent_score_window']=dict(first_native_control_step=trace[0]['control_step'],
        last_native_control_step=trace[-1]['control_step'],native_intervals=len(trace),native_clock_complete=complete,
        source='actual native support latch readback; physical evaluator only',
        original_numerical_functions_SHA_verified=True,teacher_action_or_score_read=False)
    return score
