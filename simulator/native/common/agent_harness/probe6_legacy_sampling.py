"""Original per-atom selectors with explicit semantic phase names."""
import json
from pathlib import Path
import numpy as np

SOURCES=json.loads((Path(__file__).resolve().parents[1]/'configs/probe6-legacy-selectors.json').read_text())
SELECTORS={}
for atom,source in SOURCES.items():
    scope=dict(np=np,PHASES=source['phases'])
    exec(compile(source['function'],'frozen-legacy-selector-'+atom,'exec'),scope)
    SELECTORS[atom]=scope['probe_indices']

def canonical_phase(atom,phase):
    if phase.startswith('grasp') or phase=='loaded_baseline':return 'grasp' if atom=='friction' else 'probe_grasp'
    if atom=='friction':
        return {'baseline':'baseline','forward':'probe_forward','return':'probe_return','recovery':'recovery'}[phase]
    if atom=='mass':
        return {'baseline':'initial_settle','lift':'probe_lift','hold':'probe_hold','raise':'probe_raise',
                'lower':'probe_lower','recovery':'probe_recovery'}[phase]
    if atom=='com':
        return {'baseline':'ready','lift':'probe_lift','pitch_positive':'probe_pitch_positive',
                'pitch_negative':'probe_pitch_negative','return_level':'probe_return_level','collection_complete':'probe_complete'}[phase]
    raise ValueError('Only the three retained probe atoms are collected')

def legacy_indices(phase,times,atom):
    phase=np.asarray(phase).astype(str);times=np.asarray(times,dtype=np.float64)
    if len(phase)<24 or phase.shape!=times.shape or not np.isfinite(times).all() or (np.diff(times)<=0).any():
        raise ValueError('Real synchronized20Hz observations required')
    ids=SELECTORS[atom](phase,24) if atom=='friction' else SELECTORS[atom](phase,times,24)
    if len(ids)!=24 or len(set(ids.tolist()))!=24 or (np.diff(ids)<=0).any():raise ValueError('Legacy selector duplicated frames')
    return ids
