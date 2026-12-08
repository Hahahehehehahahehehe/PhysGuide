"""Read-only final native Youngs witness; no C-controller registration needed."""
import numpy as np


def export_current_floor(fixture,target):
    from .v3_score_evidence import export_floor
    task=fixture.task;points=fixture.positions('cylinder')
    idx,gradient=task.uipc_sim.get_contact_gradient()
    start=int(task.uipc_sim._system_vertex_offsets['uipc::backend::cuda::GlobalVertexManager'][task.cylinder.global_system_id])
    gels=[np.asarray(p.gelpad.geo_slot_list[0].geometry().positions().view()).reshape(-1,3).copy() for p in task._tactile_manager.tactiles.values()]
    export_floor(fixture,points=points,idx=idx,gradient=gradient,start=start,target=target,gels=gels)
