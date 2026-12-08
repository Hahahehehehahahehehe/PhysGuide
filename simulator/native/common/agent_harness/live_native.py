"""Read-only continuity snapshots and isolated inference for native workers."""
import hashlib
import json
import os
from pathlib import Path
import subprocess


def snapshot(task,backend,*,entity=None):
    import numpy as np
    from uipc import builtin,view
    robot=backend.robot
    gels={}
    for name,pad in task._tactile_manager.tactiles.items():
        geometry=pad.gelpad.geo_slot_list[0].geometry()
        array=np.asarray(view(geometry.vertices().find(builtin.position)))
        gels[name]=hashlib.sha256(array.tobytes()).hexdigest()
    if entity is None:entity=getattr(task,'beam',None)
    if entity is None:entity=getattr(task,'cargo',None)
    if entity is None:raise RuntimeError('Native scene has no registered probe/main body')
    body=np.asarray(entity.vertices)
    return dict(control_step=int(task.step_count),native_step=int(task.physics_substep_count),
        positions=robot.root_physx_view.get_dof_positions().detach().cpu().tolist(),
        velocities=robot.root_physx_view.get_dof_velocities().detach().cpu().tolist(),
        position_reference=robot.data.joint_pos_target.detach().cpu().tolist(),
        velocity_reference=robot.data.joint_vel_target.detach().cpu().tolist(),
        native_drive=backend.drive_snapshot(),object_vertices_sha256=hashlib.sha256(body.tobytes()).hexdigest(),
        gel_vertices_sha256=gels)


class PredictorProcess:
    def __init__(self,directory,*,source='/predictor-code',inputs='/predictor-inputs'):
        self.directory=Path(directory);self.source=Path(source);self.inputs=Path(inputs)

    def __call__(self,task,windows):
        for window in windows.values():
            if not Path(window['path']).resolve().is_relative_to(self.directory.resolve()):
                raise ValueError('Predictor requires this live episode sensor windows')
        out=self.directory/'predictor';out.mkdir(exist_ok=True)
        request=out/'request.json';result=out/'prediction.json'
        if request.exists() or result.exists():raise FileExistsError('One frozen prediction per continuous episode')
        request.write_text(json.dumps(dict(task=task,windows=windows),indent=2))
        env=os.environ.copy();env.update(PYTHONPATH=str(self.source),CUDA_VISIBLE_DEVICES='',
            OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        command=['/isaac-sim/python.sh','-m','agent_harness.frozen_predictor',
            '--checkpoint',str(self.inputs/'best-checkpoint.pt'),'--identity',str(self.inputs/'identity.json'),
            '--request',str(request),'--output',str(result)]
        with (out/'process.log').open('w') as log:
            completed=subprocess.run(command,cwd=self.source,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=120)
        if completed.returncode or not result.exists():raise RuntimeError('Frozen sensor-only inference process failed; see server process log')
        return json.loads(result.read_text())
