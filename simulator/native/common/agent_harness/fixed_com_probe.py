"""The frozen COM trial, including its published20N grasp wrapper.

Only controller/probe functions are compiled. Original placement, scoring and
property-dependent main policies are absent from this module's call graph.
"""
import ast
import hashlib
import json
import math
from pathlib import Path

from .fixed_probe_pool import FixedProbePool


def selected(raw,*,functions=(),classes=()):
    tree=ast.parse(raw)
    nodes=[n for n in tree.body if (isinstance(n,ast.FunctionDef) and n.name in functions) or
           (isinstance(n,ast.ClassDef) and n.name in classes)]
    if {n.name for n in nodes}!=set(functions)|set(classes):raise ValueError('Frozen trial source boundary changed')
    return ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[]))


class ProbeView:
    """Expose public geometry/control settings, never unknown object properties."""
    def __init__(self,task,settings):
        object.__setattr__(self,'_task',task);object.__setattr__(self,'settings',settings)
    def __getattr__(self,name):
        if name in {'beam','can','actual_com_local','mass_kg','track_friction','physical_properties'}:
            raise RuntimeError('Fixed trial cannot inspect object ground truth')
        return getattr(self._task,name)
    def __setattr__(self,name,value):
        if name!='probe_motion_private':raise RuntimeError('Unregistered fixed trial write: '+name)
        setattr(self._task,name,value)


def build(task,backend,*,source,manifest,directory,capture):
    import numpy as np
    root=Path(source);directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    if manifest['task']!='com' or manifest['atom']!='com':raise ValueError('Wrong fixed trial registration')
    for n,h in manifest['source_sha256'].items():
        if hashlib.sha256((root/n).read_bytes()).hexdigest()!=h:raise RuntimeError('Frozen COM trial changed: '+n)
    # A standalone native check must establish this phase's actual driver.
    # Do not silently reinterpret the published force wrapper under another PD.
    drive=backend.drive_snapshot()
    for i in backend.arm_ids:
        if abs(drive['stiffness'][i]-400.)>1e-6 or abs(drive['damping'][i]-80.)>1e-6:
            raise RuntimeError('Fixed COM probe requires its registered native arm400/80 driver')
    master=backend.finger_ids[0]
    if abs(drive['stiffness'][master])>1e-6 or abs(drive['damping'][master]-8000.)>1e-6:
        raise RuntimeError('Fixed COM probe requires its registered K0/D8000 finite-force jaw driver')
    namespace=dict(np=np,math=math,__name__='registered_COM_probe_controller')
    path=root/'friction/control.py';exec(compile(selected(path.read_bytes(),classes=['Controller']),str(path),'exec'),namespace)
    namespace['FrictionController']=namespace.pop('Controller')
    path=root/'balance/control.py';exec(compile(selected(path.read_bytes(),classes=['Controller']),str(path),'exec'),namespace)
    controller=namespace['Controller']
    # Apply the exact source's private controller wrapper, without patching
    # the running main task's modules, simulator, assets or robot state.
    path=root/'deploy/com_grasp120_runtime.py';tree=ast.parse(path.read_bytes());install=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='install')
    names={'normal','initialized','command','step','aperture'};nodes=[n for n in install.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes}!=names:raise ValueError('Published COM grasp wrapper changed')
    scope=dict(np=np,json=json,out=directory,damping=8000.,normal_target=20.,original_init=controller.__init__,original_step=controller.step)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),scope)
    controller.__init__=scope['initialized'];controller.aperture=scope['aperture']
    published_step=scope['step']
    def observed_step(ctrl):
        before=backend.read();value=published_step(ctrl);after=backend.read()
        record_external_interval(backend,before,after)
        return value
    controller.step=observed_step
    path=root/'balance/actions.py';actions=dict(namespace);exec(compile(selected(path.read_bytes(),functions=['pitch','probe']),str(path),'exec'),actions)
    recipe=json.loads((root/'configs/balance-task.json').read_text())
    settings={k:task.settings[k] for k in ['max_control_steps']}
    settings.update({k:recipe[k] for k in ['gripper_target_joint_m','probe_lift_m','probe_pitch_deg','probe_pitch_duration_s']})
    view=ProbeView(task,settings)
    initial_step=task.step_count
    def run():
        ctrl=controller(view)
        ctrl.initial_step=initial_step
        actions['probe'](view,ctrl,lambda _task,force=False:capture())
        return dict(completed=True)
    registration=dict(manifest,source=str(root),reads_GT=False,resets_scene=False)
    return FixedProbePool(task='com',registrations={'com':registration},runners={'com':run})


def record_external_interval(backend,before,after):
    """Read-only accounting for native steps owned by a registered trial.

    Never reset a motion-readback gap or synthesize a position sample. Every
    completed native interval must remain visible to the same STOP verifier.
    """
    if after.control_step!=before.control_step+1 or abs(after.time_s-before.time_s-backend.dt)>1e-8:
        raise RuntimeError('Registered trial did not advance one native interval')
    backend.motion_readback.capture(after);backend.steps+=1
