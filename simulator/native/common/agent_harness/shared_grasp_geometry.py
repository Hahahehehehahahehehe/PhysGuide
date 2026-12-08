"""Read-only observation adapter; independent of the frozen robot driver."""
import numpy as np
from .unloaded_jaw_geometry import unloaded_jaw_geometry
from .jaw_observation_geometry import jaw_channel_geometry


def observe(backend):
    state=backend.read();task=backend.task;rows=task.reaction_bridge.last
    age=getattr(task,'_multirate_pending',0)*backend.dt
    jaw=jaw_channel_geometry(state.tcp_wxyz,rows)
    if age:
        return dict(available=False,reason='Geometry is not from the current native interval',sample_age_s=age),jaw
    limit=.01
    unloaded=bool(len(rows)==2 and all(np.linalg.norm(r.get('contact_force_world_N',[float('inf')]))<=limit for r in rows.values()))
    points={}
    if unloaded:
        points={name:np.asarray(pad.gelpad.geo_slot_list[0].geometry().positions().view()).reshape(-1,3)
            for name,pad in task._tactile_manager.tactiles.items() if name in rows}
    geometry=unloaded_jaw_geometry(state.tcp_wxyz,rows,points,unloaded_limit_n=limit)
    geometry.update(control_step=state.control_step,gripper_width_m=state.gripper_width_m,sample_age_s=age,
                    observation_adapter_only=True,driver_changed=False)
    if backend.read()!=state:raise RuntimeError('Read-only jaw geometry changed robot state')
    return geometry,jaw
