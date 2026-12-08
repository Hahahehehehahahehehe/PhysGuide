"""Frozen trial programs; motor references are owned by the common executor.

The legacy IK, actuator installers and per-task native drive owners are never
called. Original trial geometry, targets, phase ordering and source selectors
are read from their immutable registration. Interpolation is explicitly that
of the new executor, so this is a migration experiment, not old-driver parity.
"""
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import numpy as np


def selected(root,name,functions,scope):
    path=Path(root)/name;tree=ast.parse(path.read_bytes())
    nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in functions]
    if {n.name for n in nodes}!=set(functions):raise ValueError('Frozen trial source boundary changed: '+name)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),scope)
    return scope


def read(root,name):return json.loads((Path(root)/name).read_text())


class TrialTask:
    def __init__(self,task,settings):object.__setattr__(self,'wrapped',task);object.__setattr__(self,'settings',settings)
    def __getattr__(self,name):
        if name in {'actual_com_local','mass_audit','mass_kg','youngs_pa','physical_properties','platform_design'}:
            raise RuntimeError('Trial cannot inspect the unknown target property')
        return getattr(self.wrapped,name)
    def __setattr__(self,name,value):
        if name not in {'probe_motion_private','damped_gripper_command','active_controller','active_atom','phase','control_command'}:raise RuntimeError('Unregistered trial write: '+name)
        setattr(self.wrapped,name,value)


def constant_parameters(root):
    tree=ast.parse((Path(root)/'probe_protocol/legacy.py').read_bytes())
    value=next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PARAMETERS' for t in n.targets))
    for n in ast.walk(value):
        if not isinstance(n,(ast.Dict,ast.Constant,ast.Call,ast.Name,ast.Load,ast.keyword,ast.UnaryOp,ast.USub)):raise ValueError('Nonconstant legacy parameters')
        if isinstance(n,ast.Name) and n.id!='dict':raise ValueError('Unknown legacy parameter symbol')
        if isinstance(n,ast.Call) and (not isinstance(n.func,ast.Name) or n.func.id!='dict' or n.args):raise ValueError('Unknown legacy parameter call')
    return eval(compile(ast.Expression(value),'frozen-trial-parameters','eval'),{'__builtins__':{},'dict':dict})


def definitions(task_name,root,native_settings):
    common=dict(max_control_steps=int(native_settings['max_control_steps']),open_joint_m=.026)
    if task_name=='com':
        s=read(root,'configs/balance-task.json');s.update(max_control_steps=common['max_control_steps'])
        return [('com','balance/actions.py',s,dict(per_jaw_N=20.,duration_s=3.,maximum_closing_target_m=0.))]
    if task_name in {'mass','friction'}:
        name='configs/mass-collision-curling-impulse-servo-v5.json' if task_name=='mass' else 'configs/task.json'
        s=read(root,name);s.update(max_control_steps=common['max_control_steps']);s.setdefault('open_joint_m',.026)
        return [(task_name,task_name+'_collision/actions.py' if task_name=='mass' else 'friction/actions.py',s,None)]
    if task_name=='industrial':
        p=constant_parameters(root);base=read(root,'configs/industrial-transfer-arm-factory-v1.json')
        common.update({k:base[k] for k in ['grip_relative_tolerance','supported_reset_endpoint_settle_s'] if k in base})
        return [('mass','probe_protocol/legacy_v1/mass_actions.py',{**common,**p['mass']},None),
            ('friction','probe_protocol/legacy_v1/friction_actions.py',{**common,**p['friction']},
             dict(per_jaw_N=4.5,duration_s=float(base['grip_settle_s']),maximum_closing_target_m=p['friction']['gripper_target_joint_m'],
                 readiness_timeout_s=4.,relative_tolerance=float(base['grip_relative_tolerance'])))]
    if task_name=='payload':
        m=read(root,'configs/mass-collision-curling-impulse-servo-v5.json');c=read(root,'configs/balance-candidate-v2.json')
        return [('mass','payload_balance/atomic_v1/mass_collision_actions.py',{**m,**common},None),
                ('com','payload_balance/atomic_v1/balance_actions.py',{**c,**common},None)]
    if task_name=='inhand':
        c=read(root,'configs/balance-candidate-v2.json')
        return [('friction','probe_protocol/legacy_v1/friction_actions.py',dict(common,gripper_target_joint_m=.0075,probe_distance_m=.025,probe_speed_m_s=.08),None),
                ('com','payload_balance/atomic_v1/balance_actions.py',{**c,**common},None)]
    if task_name=='youngs':
        s=read(root,'configs/cylinder-probe-task.json');s.update(common)
        return [('youngs','deploy/probe_youngs_force_levels.py',s,None)]
    if task_name=='inertia':
        s=read(root,'configs/inertia-arm-v1.json');s.update(common)
        return [('inertia','inertia_turntable/arm_worker.py',s,None)]
    raise ValueError('Unknown registered trial task')


def selector(root,atom):
    name={'mass':'mass_collision/observations.py','friction':'friction/dataset.py','com':'balance/observations.py',
          'inertia':'inertia_turntable/observations_staged.py','youngs':'cylinder_probe/observations.py'}[atom]
    path=Path(root)/name
    if not path.exists():
        # Composite acquisition snapshots carry the same registered selectors
        # in their atomic package; use its actual frozen file, never new grids.
        alternatives={'mass':'payload_balance/atomic_v1/mass_collision_observations.py',
            'com':'payload_balance/atomic_v1/balance_observations.py','friction':'probe_protocol/legacy_v1/friction_dataset.py'}
        path=Path(root)/alternatives.get(atom,name)
    spec=importlib.util.spec_from_file_location('_registered_selection_'+atom,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    if atom=='inertia':return lambda p,t,n:m.stage_indices(p,t,n)
    return (lambda p,t,n:m.probe_indices(p,n)) if atom=='friction' else (lambda p,t,n:m.probe_indices(p,t,n))


def run_standard(atom,source,view,ctrl,capture,root,out):
    scope=dict(np=np,math=math,json=json,Path=Path,Controller=type(ctrl),__name__='registered_common_trial')
    if atom=='youngs':return run_youngs(view,ctrl,out)
    if atom=='inertia':return run_inertia(view,ctrl,capture,root,out)
    functions=['probe','pitch'] if atom=='com' else ['probe']
    scope['smooth_line']=lambda c,d,v,a:c.smooth_line(d,v,a)
    selected(root,source,functions,scope)
    if atom=='com':scope['pitch']=lambda c,a,d,o:c.pitch(a,d,o)
    if atom=='mass':
        ctrl.phase='initial_settle';ctrl.hold(.15)
        scope['probe'](view,ctrl)
    else:
        if atom=='friction' and 'inhand' in str(root):
            scope2={};exec(compile((Path(root)/'deploy/probe_hand_contact_ready.py').read_bytes(),'frozen-hand-bilateral-ready','exec'),scope2)
            scope2['install'](ctrl,out)
        scope['probe'](view,ctrl,lambda _task,force=False:capture(force=force))


def loads(ctrl):
    from .geometry import rotate
    axis=np.asarray(rotate(ctrl.backend.read().tcp_wxyz[3:],(0.,1.,0.)))
    return np.array([abs(np.dot(v['contact_force_world_N'],axis)) for v in ctrl.backend.task.reaction_bridge.last.values()])


def run_youngs(view,ctrl,out):
    # The published trial's targets, readiness tolerance, six-second loading
    # bounds, holds and unload are retained. Only the old q-feedback regulator
    # is replaced by the new executor's existing force-intent API.
    s=view.settings;ctrl.phase='initial_settle';ctrl.hold(s['initial_probe_settle_s'])
    ctrl.phase='probe_baseline';ctrl.hold(s['probe_baseline_hold_s'])
    ctrl.phase='probe_approach';ctrl.aperture(s['probe_approach_joint_m'],s['probe_approach_speed_m_s'])
    rows=[]
    try:
        for i,target in enumerate([.5,1.,1.5]):
            ctrl.phase='probe_load_'+str(i);ctrl.pending_force=target;stable=0
            for _ in range(math.ceil(6./ctrl.dt)):
                ctrl.step();v=loads(ctrl);rows.append(dict(step=view.step_count,target_per_jaw_N=target,actual_N=v.tolist()))
                if max(v)>s['probe_max_normal_force_N']:raise RuntimeError('Original Youngs actual-force limit exceeded')
                okay=min(v)>=.02 and max(abs(v-target))<=max(.03,.08*target)
                stable=stable+1 if okay else 0
                if stable*ctrl.dt>=.1:break
            if stable*ctrl.dt<.1:raise RuntimeError('Original six-second force plateau readiness bound not met')
            ctrl.phase='probe_hold_'+str(i);ctrl.hold(s['probe_hold_s'])
        ctrl.phase='probe_unload';ctrl.aperture(s['open_joint_m'],s['probe_unload_speed_m_s'])
        ctrl.phase='probe_recovery';ctrl.hold(s['probe_release_hold_s'])
    finally:(Path(out)/'youngs-force-readback.json').write_text(json.dumps(rows))


def run_inertia(view,ctrl,capture,root,out):
    # Execute only the frozen source prefix selected by the existing standard
    # trial parser. No release/energy/main policy or unknown inertia is read.
    from .fixed_inertia_probe import probe_tree,recipe_context
    scope=dict(np=np,math=math,json=json,Path=Path,time=__import__('time'))
    selected(root,'deploy/probe_inertia_compliant_excitation.py',['Excitation'],scope)
    zero={};exec(compile((Path(root)/'deploy/probe_inertia_grasp_admittance.py').read_bytes(),'frozen-zero-torque','exec'),zero)
    calibrate={};exec(compile((Path(root)/'deploy/joint8_inertia_expert_center.py').read_bytes(),'frozen-unloaded-tool-calibration','exec'),calibrate)
    from inertia_turntable import arm_control
    original=arm_control.ArmController
    arm_control.ArmController=type(ctrl)
    ctrl.native_force_phases={'grasp_handle','probe_turn','return_zero'}
    ctrl.phase_force_N=float(view.settings['grasp_target_normal_force_n'])
    try:
        outcome={};s=view.settings
        namespace=recipe_context(task=view,ctrl=ctrl,settings=s,out=out,outcome=outcome,
            warn=lambda *a,**k:None,snapshot=lambda *a,**k:capture(force=True),
            calibrate=calibrate['calibrate'],zero_torque=zero['command'],excitation=scope['Excitation'],handle_path=arm_control.handle_path)
        selected(root,'inertia_turntable/arm_worker.py',['normal_loads','native_grasp_interval_ok'],namespace)
        exec(compile(probe_tree((Path(root)/'inertia_turntable/arm_worker.py').read_bytes()),'registered-inertia-probe-prefix','exec'),namespace)
        if not outcome.get('grasp_converged') or not outcome.get('probe_returned'):raise RuntimeError('Original inertia grasp/return quality failed')
    finally:arm_control.ArmController=original
