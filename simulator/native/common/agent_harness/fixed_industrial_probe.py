"""Frozen mass and finite4.5N friction trials; no industrial main policy."""
import ast
from contextlib import contextmanager,nullcontext
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

from .fixed_com_probe import selected
from .fixed_payload_probe import TrialView
from .fixed_probe_pool import FixedProbePool
from .probe_driver_owner import native_gripper_port


class IndustrialView(TrialView):
    def __getattr__(self,name):
        if name in {'cargo','mass_audit','friction','cargo_table_friction'}:
            raise RuntimeError('Fixed industrial probe cannot inspect cargo truth')
        return super().__getattr__(name)
    def __setattr__(self,name,value):
        if name in {'phase','control_command','damped_gripper_command','_confirmed_friction_probe'}:
            setattr(self._task,name,value)
        else:super().__setattr__(name,value)
    def _step(self,**kwargs):
        ctrl=getattr(self._task,'active_controller',None)
        if ctrl is not None:self._task.phase=ctrl.phase
        return super()._step(**kwargs)


def compile_trial(root):
    import numpy as np
    root=Path(root);scope=dict(np=np,math=math,json=json,Path=Path,__name__='registered_industrial_probe')
    def load(name,*,functions=(),classes=(),target=None):
        target=scope if target is None else target;path=root/name
        exec(compile(selected(path.read_bytes(),functions=functions,classes=classes),str(path),'exec'),target)
        return target
    load('probe_protocol/legacy_v1/friction_control.py',classes=['Controller'])
    scope['FrictionController']=scope.pop('Controller')
    load('probe_protocol/legacy_v1/balance_control.py',classes=['Controller'])
    scope['BalanceController']=scope.pop('Controller')
    load('probe_protocol/legacy_v1/stiffness_actions.py',classes=['Controller'],functions=['smooth_line'])
    mass=dict(scope);load('probe_protocol/legacy_v1/mass_actions.py',functions=['probe'],target=mass)
    friction=dict(scope,Controller=scope['FrictionController'])
    load('probe_protocol/legacy_v1/friction_actions.py',functions=['probe'],target=friction)
    load('inertia_turntable/arm_control.py',classes=['ArmController'])
    load('probe_protocol/legacy.py',functions=['handoff'])
    # Only constant recipe definitions and duration math, never task selectors.
    path=root/'probe_protocol/recipes.py';tree=ast.parse(path.read_bytes())
    nodes=[n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in {'CONTROLLER','RECIPES'} for t in n.targets)]
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),scope)
    scope['deepcopy']=__import__('copy').deepcopy
    load('probe_protocol/recipes.py',functions=['recipe','duration'])
    path=root/'probe_protocol/runtime.py';tree=ast.parse(path.read_bytes());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Session')
    allowed={'hold','pose','aperture','move_to','supported_touchdown'}
    methods=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in allowed]
    if {n.name for n in methods}!=allowed:raise ValueError('Published supported physical handoff changed')
    scope['write']=lambda path,value:Path(path).write_text(json.dumps(value,indent=2))
    narrow=ast.ClassDef(name='PhysicalTransition',bases=[],keywords=[],body=methods,decorator_list=[])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[narrow],type_ignores=[])),str(path),'exec'),scope)
    load('probe_protocol/primitives.py',functions=['supported_reset'])
    path=root/'deploy/probe120_damped_driver.py';constants=[n for n in ast.parse(path.read_bytes()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in {'DAMPING','POSITION_STIFFNESS'} for t in n.targets)]
    exec(compile(ast.fix_missing_locations(ast.Module(body=constants,type_ignores=[])),str(path),'exec'),scope)
    load('deploy/probe120_damped_driver.py',classes=['Driver'])
    # The exact published v4 aperture wrapper, without importing a task worker.
    path=root/'deploy/probe_five_industrial_grasp.py';install=next(n for n in ast.parse(path.read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=='install')
    node=next(n for n in install.body if isinstance(n,ast.FunctionDef) and n.name=='grasp')
    wrapper=dict(scope,aperture=friction['Controller'].aperture)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(path),'exec'),wrapper)
    return scope,mass,friction,wrapper


def build(task,backend,*,source,manifest,directory,capture):
    root=Path(source);directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    if manifest['task']!='industrial' or set(manifest['atoms'])!={'mass','friction'}:
        raise ValueError('Wrong industrial fixed trial registration')
    for name,digest in manifest['source_sha256'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Frozen industrial trial changed: '+name)
    scope,mass,friction,wrapper=compile_trial(root);wrapper['out']=directory
    friction['Controller'].aperture=wrapper['grasp']
    canonical=json.loads((root/'configs/industrial-transfer-arm-factory-v1.json').read_text())
    parameters=next(n.value for n in ast.parse((root/'probe_protocol/legacy.py').read_bytes()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PARAMETERS' for t in n.targets))
    # The frozen file spells nested dictionaries as dict(...), not literals.
    # Admit only that constant syntax; never execute its module imports.
    for node in ast.walk(parameters):
        if not isinstance(node,(ast.Dict,ast.Constant,ast.Call,ast.Name,ast.Load,ast.keyword)):
            raise ValueError('Nonconstant published industrial trial parameters')
        if isinstance(node,ast.Call) and (not isinstance(node.func,ast.Name) or node.func.id!='dict' or node.args):
            raise ValueError('Unreviewed published recipe expression')
        if isinstance(node,ast.Name) and node.id!='dict':raise ValueError('Unknown recipe constant name')
    parameters=eval(compile(ast.Expression(parameters),'frozen-industrial-parameters','eval'),{'__builtins__':{},'dict':dict})
    common={k:task.settings[k] for k in ['max_control_steps','arm_joint_speed_limit_rad_s','arm_joint_acceleration_limit_rad_s2']}
    common.update({k:canonical[k] for k in ['open_joint_m','grip_normal_per_finger_n','grip_relative_tolerance','supported_reset_endpoint_settle_s']})
    views={a:IndustrialView(task,backend,{**common,**parameters[a]}) for a in ['mass','friction']}
    initial=task.step_count;done=set();controllers={};origin=None;driver=None
    @contextmanager
    def driven(atom):
        nonlocal driver
        view=views[atom];native=backend.drive_snapshot();master=backend.finger_ids[0]
        if abs(native['stiffness'][master])>1e-6 or abs(native['damping'][master]-8000)>1e-6:
            raise RuntimeError('Industrial probe requires its published K0/D8000 finger drive')
        if any(abs(native['stiffness'][i]-400)>1e-6 or abs(native['damping'][i]-80)>1e-6 for i in backend.arm_ids):
            raise RuntimeError('Industrial probe requires native arm400/80')
        if driver is None:
            calibration=manifest['original_driver_calibration']
            if calibration!={'stiffness_n_m':2000.,'damping_ns_m':100.,'effort_limit_n':200.}:
                raise RuntimeError('Unknown published industrial trial drive calibration')
            if abs(native['effort_limits'][master]-calibration['effort_limit_n'])>1e-6:
                raise RuntimeError('Published industrial trial effort limit changed')
            driver=scope['Driver'](view,directory,'industrial')
            # The current scene is already in damped mode. Restore only the
            # immutable motor calibration used in F=K*(q_contact-q_goal)/2,
            # never a contact-onset or joint reference from another episode.
            driver.original_stiffness=calibration['stiffness_n_m'];driver.original_damping=calibration['damping_ns_m']
        driver.task=view;apply=task.reaction_bridge.apply
        def applied(*a,**kw):driver.update();return apply(*a,**kw)
        task.reaction_bridge.apply=applied
        try:
            with native_gripper_port(task,directory):yield
        finally:task.reaction_bridge.apply=apply;driver.save()
    def make(atom,cls=None):
        ctrl=(cls or (mass if atom=='mass' else friction)['Controller'])(views[atom]);ctrl.initial_step=initial
        task.active_controller=ctrl;controllers[atom]=ctrl;return ctrl
    def unloaded():
        task.reaction_bridge.retrieve();pads=list(task.reaction_bridge.last.values())
        if len(pads)!=2 or max(p['contact_force_norm_N'] for p in pads)>.05:
            raise RuntimeError('Fixed industrial probe baseline is not genuinely unloaded')
    def prepare_mass():
        if done:raise ValueError('Industrial fixed order is mass then friction')
        unloaded()
    def prepare_friction():
        if done!={'mass'}:raise ValueError('Industrial friction follows the completed mass trial')
        ctrl=make('mass',scope['ArmController']);scope['handoff'](ctrl)
        transition=scope['PhysicalTransition']();transition.task=views['mass'];transition.ctrl=ctrl;transition.owner=ctrl;transition.out=directory
        transition.atomic=lambda *a,**kw:nullcontext()
        def phase(canonical,legacy=None):ctrl.phase=legacy or canonical;task.phase=ctrl.phase
        transition.phase=phase
        with driven('mass'):scope['supported_reset'](transition,origin)
        unloaded()
    def run_mass():
        nonlocal origin
        from sim.tcp import get_tcp_pose
        ctrl=make('mass')
        with driven('mass'):
            ctrl.phase='initial_settle';ctrl.hold(.15);capture();origin=get_tcp_pose(ctrl.rm)
            mass['probe'](views['mass'],ctrl);capture()
        done.add('mass');return dict(completed=True)
    def run_friction():
        ctrl=make('friction');task._confirmed_friction_probe=True
        try:
            with driven('friction'):
                ctrl.phase='ready';capture();friction['probe'](views['friction'],ctrl,lambda _task,force=False:capture())
        finally:task._confirmed_friction_probe=False
        done.add('friction');return dict(completed=True)
    return FixedProbePool(task='industrial',registrations={a:dict(manifest,atom=a,source=str(root),reads_GT=False,resets_scene=False) for a in views},
        runners={'mass':run_mass,'friction':run_friction},preparations={'mass':prepare_mass,'friction':prepare_friction})
