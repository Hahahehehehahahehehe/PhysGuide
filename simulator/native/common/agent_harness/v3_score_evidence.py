"""Private raw evaluator inputs for independent post-run seating verification."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def export_floor(fixture, *, points, idx, gradient, start, target, gels):
    output=Path(os.environ['JOINT8_PIPELINE_OUTPUT'])/'score-native'
    output.mkdir(exist_ok=True)
    stem=output/('youngs-floor-'+str(int(fixture.task.step_count)).zfill(7))
    body=fixture.bodies['cylinder']
    arrays=dict(cylinder_positions=np.asarray(points),cylinder_rest=np.asarray(body['rest']),
        cylinder_tets=np.asarray(body['tets']),bottom_ids=np.asarray(fixture.bottom_ids),
        contact_indices=np.asarray(idx),contact_gradient=np.asarray(gradient),
        **{'gel_'+str(i):np.asarray(g) for i,g in enumerate(gels)})
    np.savez_compressed(stem.with_suffix('.npz'),**arrays)
    metadata=dict(control_step=int(fixture.task.step_count),physics_dt_s=float(fixture.task.physics_dt),
        native_FEM_frame=int(fixture.task.uipc_sim.world.frame()),cylinder_vertex_offset=start,
        hole_target_xy_m=np.asarray(target).tolist(),holes=fixture.design['holes'],settings=fixture.s,
        arrays_sha256=hashlib.sha256(stem.with_suffix('.npz').read_bytes()).hexdigest(),
        task_or_robot_state_written=False,inputs_used_only_for_evaluation=True)
    stem.with_suffix('.json').write_text(json.dumps(metadata,indent=2))
