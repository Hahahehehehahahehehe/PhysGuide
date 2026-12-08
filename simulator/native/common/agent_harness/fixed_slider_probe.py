"""Checkpoint-matched20Hz original slider probes in the current main plant.

Only the frozen position-recipe controllers and published finite jaw driver
are compiled. Main force wrappers, launch strategies and property labels are
never reused as probe commands.
"""
import ast
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path

from .fixed_com_probe import selected,record_external_interval
from .fixed_probe_pool import FixedProbePool
from .probe_driver_owner import native_gripper_port


@contextmanager
def registered_mass_drive(backend):
    """Use the acquisition's finite jaw drive only during its frozen probe.

    Main mass control has a4N native cap. The frozen acquisition Driver reads
    that cap to clip its position-derived load, so inheriting it changes the
    probe itself. Its registered K0/D8000/200N drive is an internal physical
    capability, restored to the exact main profile without writing q/qdot or
    references. It is never an Agent-selected gain or main-task limit.
    """
    saved=backend.drive_snapshot()
    if any(abs(saved['stiffness'][i]-400.)>1e-6 or abs(saved['damping'][i]-80.)>1e-6 for i in backend.arm_ids):
        raise RuntimeError('Checkpoint mass probe requires its original native arm400/80')
    requested={k:list(v) for k,v in saved.items()}
    for field,values in [('stiffness',(0.,0.)),('damping',(8000.,0.)),('effort_limits',(200.,0.))]:
        for i,value in zip(backend.finger_ids,values):requested[field][i]=value
    backend._change_finger_drive(requested,'registered_checkpoint709d_mass_probe')
    try:yield
    finally:backend._change_finger_drive(saved,'restore_main_after_registered_mass_probe')


class View:
    def __init__(self,task,backend,settings):
        object.__setattr__(self,'_task',task);object.__setattr__(self,'backend',backend);object.__setattr__(self,'settings',settings)
    def __getattr__(self,name):
        if name in {'mass_kg','track_friction','mass_audit','slider','striker','can','physical_properties'}:
            raise RuntimeError('A registered probe cannot read the unknown task property or object state')
        return getattr(self._task,name)
    def _step(self,**kw):
        before=self.backend.read();result=self._task._step(**kw);after=self.backend.read()
        record_external_interval(self.backend,before,after);return result


def compile_recipe(root,kind):
    import numpy as np
    root=Path(root);scope=dict(np=np,math=math,json=json,Path=Path,__name__='registered_slider_probe')
    def load(name,*,functions=(),classes=()):
        path=root/name;exec(compile(selected(path.read_bytes(),functions=functions,classes=classes),str(path),'exec'),scope)
    load('friction/control.py',classes=['Controller'])
    if kind=='mass':
        scope['FrictionController']=scope.pop('Controller')
        load('balance/control.py',classes=['Controller'])
        scope['BalanceController']=scope.pop('Controller')
        load('stiffness/actions.py',classes=['Controller'],functions=['smooth_line'])
        load('mass_collision/actions.py',functions=['probe'])
    else:load('friction/actions.py',functions=['probe'])
    path=root/'deploy/probe120_damped_driver.py'
    constants=[n for n in ast.parse(path.read_bytes()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in {'DAMPING','POSITION_STIFFNESS'} for t in n.targets)]
    exec(compile(ast.fix_missing_locations(ast.Module(body=constants,type_ignores=[])),str(path),'exec'),scope)
    load('deploy/probe120_damped_driver.py',classes=['Driver'])
    return scope


def build(task,backend,original_controller,*,kind,manifest,directory,capture,after_probe):
    import numpy as np
    directory=Path(directory);directory.mkdir(exist_ok=True)
    source=Path('/probe-source')/kind
    for name,expected in manifest['source_sha256'].items():
        if hashlib.sha256((source/name).read_bytes()).hexdigest()!=expected:raise ValueError('Checkpoint-matched probe source changed: '+name)
    code=compile_recipe(source,kind)
    config='configs/task.json' if kind=='friction' else 'configs/mass-collision-curling-impulse-servo-v5.json'
    prescription=json.loads((source/config).read_text())
    # These are frozen original hardware calibration constants (native
    # acquisition readback2000/100/200), never a fitted property or Agent knob.
    recipe=dict(task.settings,**{k:v for k,v in prescription.items() if k.startswith('probe_') or k in {'open_joint_m','grasp_joint_m','gripper_target_joint_m'}})
    recipe['gripper_actuator']=dict(stiffness_n_m=2000.,damping_ns_m=100.,effort_limit_n=200.)
    view=View(task,backend,recipe);controller=code['Controller'](view)
    native_step=controller.step
    def step():
        original_controller.phase=controller.phase
        return native_step()
    controller.step=step
    driver=None
    @contextmanager
    def owner():
        nonlocal driver
        from contextlib import nullcontext
        with registered_mass_drive(backend) if kind=='mass' else nullcontext():
            if driver is None:driver=code['Driver'](view,directory,kind)
            if kind=='mass' and driver.effort_limit!=200.:raise RuntimeError('Frozen mass probe Driver did not read its registered200N cap')
            apply=task.reaction_bridge.apply
            def applied(*a,**kw):driver.update();return apply(*a,**kw)
            task.reaction_bridge.apply=applied;task.active_controller=controller
            try:
                with native_gripper_port(task,directory):yield
            finally:task.reaction_bridge.apply=apply;driver.save()
    def prepare():
        # The main N0 recorder intentionally keeps its own30Hz stream and
        # wraps enable_capture_cadence to force30Hz. Restore only the source
        # probe's sampling clock; keep the native recorder wrapper installed.
        # Both streams capture actual sensors, never resampled pixels.
        from sim.cadence import CaptureClock
        cadence_source=Path(__import__('inspect').getsourcefile(CaptureClock))
        key='dependencies/pilot/sim/cadence.py'
        if hashlib.sha256(cadence_source.read_bytes()).hexdigest()!=manifest['source_sha256'][key]:
            raise ValueError('Frozen physical probe capture clock changed')
        task.capture_clock=CaptureClock(controller.dt,20.,task.step_count)
        task.regular_capture_step=None
        with owner():
            controller.phase='registered_probe_prelude';controller.aperture(prescription.get('open_joint_m',.026),speed=.02)
            # Align the declared20Hz clock using real unloaded native holds.
            # This prelude is outside the model window, and remains recorded.
            remaining=(-task.step_count)%6
            for _ in range(remaining):controller.step()
        # Use the completed physical handoff as the20Hz observation origin.
        task.capture_clock=CaptureClock(controller.dt,20.,task.step_count)
        task.regular_capture_step=None
        if any(p['contact_force_norm_N']>.05 for p in task.reaction_bridge.last.values()):
            raise RuntimeError('A fresh registered trial requires genuinely unloaded fingers')
    def run():
        # The source recipe receives a control-only view. Its save callback
        # is a read-only recorder owned by the real scene, and needs the
        # original task to measure body motion for independent quality QC.
        # Never hand that body-reading callback the control-only view.
        def record(_view,force=False):
            original_controller.phase=controller.phase
            return capture(task,force)
        with owner():
            if kind=='mass':
                controller.phase='initial_settle';controller.hold(.15);capture(task,True)
                code['probe'](view,controller)
            else:code['probe'](view,controller,record)
            capture(task,True)
        after_probe();original_controller.phase='public_main';return dict(completed=True)
    registration=dict(task=kind,atom=kind,source=str(source),source_id=manifest['source_id'],source_sha256=manifest['source_sha256'],
        recipe_id='checkpoint709d-original-'+kind+'-20Hz-finite-jaw',reads_GT=False,resets_scene=False)
    return FixedProbePool(task=kind,registrations={kind:registration},runners={kind:run},preparations={kind:prepare})
