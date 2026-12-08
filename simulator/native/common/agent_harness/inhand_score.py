"""Evaluator-only original hand scoring from independent native measurements.

No controller, teacher action or private robot reference is executed/read here.
The three pure numerical functions are compiled from exact frozen source bytes.
"""
import ast
import hashlib
import json
import math
from pathlib import Path


def scoring_functions(source, hashes):
    import numpy as np
    namespace=dict(np=np,math=math)
    for relative,names in [('payload_balance/model.py',('quaternion_matrix',)),
                           ('inhand_pivot/model.py',('observe','score_trace'))]:
        raw=(Path(source)/relative).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=hashes[relative]:
            raise ValueError('Frozen hand scoring source mismatch: '+relative)
        tree=ast.parse(raw);selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
        if {n.name for n in selected}!=set(names):raise ValueError('Missing original numerical scorer')
        exec(compile(ast.Module(body=selected,type_ignores=[]),relative,'exec'),namespace)
    return namespace['observe'],namespace['score_trace']


def jaw_forces(contacts):
    import numpy as np
    pads=list(contacts.values())
    if len(pads)!=2:return [0.,0.]
    axis=np.asarray(pads[1]['body_position_world_m'],dtype=float)-pads[0]['body_position_world_m']
    axis/=max(np.linalg.norm(axis),1e-12)
    return [float(abs(np.dot(p['contact_force_world_N'],axis))) for p in pads]


def evaluate(rows, *, initial_step, main_start_tick, main_ticks, origin, settings,
             ground_height, source, source_hashes,functions=None):
    """Use native rows only; no phase tape, original action or score flags."""
    observe,score_trace=functions or scoring_functions(source,source_hashes)
    ref=dict(settings,episode_s=main_ticks/120)
    trace=[];relative_ticks=[]
    for row in rows:
        relative=int(row['control_step'])-initial_step
        if relative<=main_start_tick:continue
        relative_ticks.append(relative)
        obs=observe(row['cargo_position_m'],row['cargo_quaternion_wxyz'],
            row['cargo_linear_velocity_m_s'],row['cargo_angular_velocity_rad_s'],origin,ref)
        gap=row['cargo_min_z_m']-ground_height
        trace.append(dict(time_s=(relative-main_start_tick)/120,observation=obs,
            jaw_normal_contact_n=jaw_forces(row['finger_contacts']),
            support_gap_m=gap,external_contact_count=int(gap<=.002)))
    if not trace:return dict(success=False,checks=dict(full_duration=False),reason='No main-window measurements')
    if not any(r['time_s']>=ref['rotate_start_s'] for r in trace):
        return dict(success=False,checks=dict(full_duration=False),reason='Replay ended before active scoring window',actual_evaluated_ticks=len(trace))
    result=score_trace(trace,ref,origin)
    expected=list(range(main_start_tick+1,main_start_tick+main_ticks+1))
    if relative_ticks!=expected:
        result['checks']['full_duration']=False;result['success']=False
    result.update(scoring_protocol='inhand-early-horizon-v1',observed_horizon_s=len(trace)/120,
        original_horizon_s=settings['episode_s'],original_full_duration=len(trace)==round(settings['episode_s']*120),
        comparable_to_old_14s_score=False,physical_checks_unchanged=True,
        independent_score_window=dict(source='passive public tail after final TCP track',
            relative_start_tick=main_start_tick,duration_ticks=main_ticks,
            actual_evaluated_ticks=len(trace),native_clock_complete=relative_ticks==expected,
            original_numerical_functions_SHA_verified=True,teacher_action_or_score_read=False))
    return result
