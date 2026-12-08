"""Legacy-compatible index metadata for new c03 trial trajectories."""
import json
from pathlib import Path

def write_pending(directory):
    p=Path(directory);result=json.loads((p/'probe7-result.json').read_text());case=json.loads((p/'case.json').read_text())
    assert case['task'] in {'friction','mass','com','industrial','payload','inhand'}
    assert case['stage']=='collection' and case['split'] in {'train','validation'} and case['repeat'] in {1,2,3}
    assert result['state']=='complete' and not result['main_executed'] and not result['predictor_used']
    labels={k:result['private_native_property_readback'][k] for k in case['parameters']}
    streams={}
    for atom,seal in result['windows'].items():
        relative=Path(seal['raw_path']).relative_to(p)
        streams[atom]=dict(path=str(relative),selected_indices=seal['selected_raw_indices'],
            relative_times_s=seal['spec']['relative_times_s'],selected_phases=seal['spec']['selected_phases'],
            source_sha256=seal['raw_sha256'],frames=24,source_frame_count=seal['source_frame_count'])
    value=dict(valid=False,state='awaiting_independent_QC',case=case,labels=labels,
        qc=dict(valid=False,streams=streams,labels=labels,labels_excluded_from_sensor_inputs=True,
                main_task_executed=False,predictor_used=False),
        acquisition=dict(physics_hz=120,control_hz=120,capture_hz=20,selected_frames_per_atom=24,
                         interpolation=False,padding=False,frame_relabeling=False),
        raw_data_stays_server=True)
    (p/'collection-export-pending.json').write_text(json.dumps(value,indent=2));return value
