"""Complete published hand probes inside the latest existing calibrated scene.

The main scene already inherits InhandProbeTask's matched support material.
No geometry, contact coefficient, body state or native drive is changed here.
"""
import ast
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import time

from .fixed_com_probe import selected
from .fixed_payload_probe import TrialView
from .fixed_probe_pool import FixedProbePool
from .probe_driver_owner import native_gripper_port


def calibrated_support_proof(main_raw,main_sha,probe_raw,probe_sha):
    if hashlib.sha256(main_raw).hexdigest()!=main_sha or hashlib.sha256(probe_raw).hexdigest()!=probe_sha:
        raise ValueError('Current calibrated hand scene source mismatch')
    main=ast.parse(main_raw);probe=ast.parse(probe_raw)
    classes=[n for n in ast.walk(main) if isinstance(n,ast.ClassDef) and n.name=='MainTask']
    if len(classes)!=1 or [ast.unparse(b) for b in classes[0].bases]!=['InhandProbeTask']:
        raise ValueError('Current main scene does not inherit the calibrated probe scene')
    setup=next(n for c in probe.body if isinstance(c,ast.ClassDef) and c.name=='InhandProbeTask'
               for n in c.body if isinstance(n,ast.FunctionDef) and n.name=='_setup_scene')
    text=ast.unparse(setup)
    required=["mu = self.settings['finger_object_friction']",'tab.insert(obj, pad, mu, resistance)',
              'tab.insert(obj, tab.default_element(), mu, resistance)']
    if not all(s in text for s in required):raise ValueError('Hand support/fingertip material pairing changed')
    return dict(main_source_sha256=main_sha,probe_scene_sha256=probe_sha,
        existing_calibrated_support=True,new_fixture_added=False,contact_material_changed=False,
        GT_property_read_by_control=False)


def compile_trial(root):
    import numpy as np
    root=Path(root);scope=dict(np=np,math=math,json=json,Path=Path,time=time,__name__='registered_hand_probe')
    def load(name,*,functions=(),classes=(),target=None):
        target=scope if target is None else target;path=root/name
        exec(compile(selected(path.read_bytes(),functions=functions,classes=classes),str(path),'exec'),target)
    load('probe_protocol/legacy_v1/friction_control.py',classes=['Controller'])
    scope['FrictionController']=scope.pop('Controller')
    friction=dict(scope,Controller=scope['FrictionController'])
    load('probe_protocol/legacy_v1/friction_actions.py',functions=['probe'],target=friction)
    load('payload_balance/atomic_v1/balance_control.py',classes=['Controller'])
    com=dict(scope);load('payload_balance/atomic_v1/balance_actions.py',functions=['probe','pitch'],target=com)
    load('deploy/probe_hand_contact_ready.py',functions=['install'])
    path=root/'deploy/probe_last_two_runtime.py';tree=ast.parse(path.read_bytes())
    install=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='install_hand')
    function=next(n for n in install.body if isinstance(n,ast.FunctionDef) and n.name=='finite_preload')
    loop=next(n for n in function.body if isinstance(n,ast.For))
    if not isinstance(loop.body[0],ast.If) or not isinstance(loop.body[0].body[0],ast.Continue):
        raise ValueError('Published hand finite-drive owner boundary changed')
    body=loop.body[1:]
    adapter=ast.FunctionDef(name='apply_transfer',args=ast.arguments(posonlyargs=[],args=[ast.arg(arg='task')],
        vararg=None,kwonlyargs=[],kw_defaults=[],kwarg=None,defaults=[]),body=body,decorator_list=[])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[adapter],type_ignores=[])),str(path),'exec'),scope)
    return scope,friction,com


def build(task,backend,*,source,manifest,directory,capture):
    import numpy as np
    root=Path(source);directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    if manifest['task']!='inhand' or manifest['atoms']!=['friction','com']:
        raise ValueError('Wrong complete hand probe registration')
    for name,digest in manifest['source_sha256'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Frozen hand probe changed: '+name)
    if not any(c.__name__=='InhandProbeTask' and c.__module__=='inhand_pivot.probe_task' for c in type(task).__mro__):
        raise RuntimeError('Continuous hand port lacks the original calibrated support scene')
    scope,friction,com=compile_trial(root)
    cfg=json.loads((root/'configs/inhand-probe-v1.json').read_text())
    if task.settings['object_size_m']!=cfg['object_size_m'] or task.settings['open_joint_m']!=cfg['open_joint_m']:
        raise RuntimeError('Published hand probe geometry differs from the current scene')
    common={k:task.settings[k] for k in ['max_control_steps','open_joint_m']}
    common.update({k:cfg[k] for k in ['gripper_actuator','com_gripper_actuator']})
    friction_settings=dict(common,gripper_target_joint_m=.0075,probe_distance_m=.025,probe_speed_m_s=.08)
    recipe=json.loads((root/'configs/balance-candidate-v2.json').read_text())
    com_settings={**common,**{k:recipe[k] for k in ['gripper_target_joint_m','probe_lift_m','probe_pitch_deg','probe_pitch_duration_s']}}
    views={'friction':TrialView(task,backend,friction_settings),'com':TrialView(task,backend,com_settings)}
    start=task.step_count;done=set();controllers={};baselines={}
    state=dict(nominal=float(backend.robot.data.joint_pos_target[0,backend.finger_ids].mean()),last_native=None,onset=None,rows=[])

    def make(atom):
        ctrl=(friction if atom=='friction' else com)['Controller'](views[atom]);ctrl.initial_step=start
        task.active_controller=ctrl;controllers[atom]=ctrl;return ctrl
    def unloaded():
        task.reaction_bridge.retrieve();pads=list(task.reaction_bridge.last.values())
        if len(pads)!=2 or max(p['contact_force_norm_N'] for p in pads)>.05:
            raise RuntimeError('Published hand trial requires a genuinely unloaded baseline')
        baselines['com' if done else 'friction']=dict(contact_n=[p['contact_force_norm_N'] for p in pads],
            episode_control_step=task.step_count,table_z_m=float(task.cfg.uipc_sim.ground_height))
        (directory/'unloaded-baselines.json').write_text(json.dumps(baselines,indent=2))
    @contextmanager
    def driven(atom):
        import torch
        native=backend.drive_snapshot()
        for key,expected in [('stiffness',100000.),('damping',1000.),('effort_limits',50.)]:
            if any(abs(native[key][i]-expected)>1e-6 for i in backend.finger_ids):
                raise RuntimeError('Hand probe requires its original dual finite100000/1000/50 driver')
        if any(abs(native['stiffness'][i]-800.)>1e-6 or abs(native['damping'][i]-80.)>1e-6 for i in backend.arm_ids):
            raise RuntimeError('Hand probe requires its original native arm800/80')
        scope['torch']=torch;had='_transfer_pd' in vars(task);previous=vars(task).get('_transfer_pd')
        task._transfer_pd=state;sim=task.sim;had_step='step' in vars(sim);saved_step=vars(sim).get('step');native_step=sim.step
        def step(*a,**kw):scope['apply_transfer'](views[atom]);return native_step(*a,**kw)
        sim.step=step
        try:
            with native_gripper_port(task,directory):yield
        finally:
            if had_step:sim.step=saved_step
            else:del sim.step
            if had:task._transfer_pd=previous
            else:del task._transfer_pd
            (directory/'transferred-drive-trace.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in state['rows']))
    def prepare_friction():
        if done:raise ValueError('Published hand trial order is friction then COM')
        from envs.utils.transforms import Pose
        from sim.tcp import get_tcp_pose
        # The main reset starts at its off-centre grasp. Reach the published
        # probe's public central/high grasp through actual native motion.
        ctrl=com['Controller'](views['friction']);ctrl.initial_step=start;task.active_controller=ctrl
        with driven('friction'):
            ctrl.phase='probe_public_alignment'
            target=np.asarray([*task.settings['object_origin_xy_m'],float(task.cfg.uipc_sim.ground_height)+cfg['grasp_center_height_m']])
            ctrl.line(target-get_tcp_pose(ctrl.rm).p,.04)
        unloaded()
        from friction.tactile_optics import install_fem_optics
        install_fem_optics(task)
    def prepare_com():
        if done!={'friction'}:raise ValueError('COM trial requires the completed friction trial')
        ctrl=controllers['friction'];task.active_controller=ctrl
        with driven('friction'):
            ctrl.phase='between_atoms_release';ctrl.aperture(cfg['open_joint_m'],speed=.02)
            ctrl.phase='between_atoms_settle';unloaded();state.update(onset=None,last_native=None,
                nominal=float(backend.robot.data.joint_pos_target[0,backend.finger_ids].mean()))
            ctrl.hold(.5)
        unloaded()
        from friction.tactile_optics import install_fem_optics
        install_fem_optics(task)
    def run(atom):
        ctrl=make(atom);task.active_atom=atom
        native_start=task.step_count
        try:
            with driven(atom):
                if atom=='friction':
                    ctrl.phase='ready';capture();scope['install'](ctrl,directory)
                    friction['probe'](views[atom],ctrl,lambda _task,force=False:capture())
                else:
                    com['probe'](views[atom],ctrl,lambda _task,force=False:capture())
                    (directory/'com-motion-private.json').write_text(json.dumps(task.probe_motion_private,indent=2))
                    # The published worker's end() owns the same fixed COM
                    # sensor endpoint, allowing only its original<=2tick
                    # rounding correction. This is part of the probe recipe,
                    # never an extension of the downstream task score clock.
                    grids=json.loads((root/'configs/payload-balance-atomic-grids-v1.json').read_text())
                    last=grids['atoms']['com']['capture_control_steps'][-1]
                    remaining=last-(task.step_count-native_start)
                    if abs(remaining)>2:raise RuntimeError('Atomic duration differs from trained recipe')
                    if remaining>0:ctrl.hold(remaining*ctrl.dt)
        finally:task.active_atom=None
        done.add(atom);return dict(completed=True)
    return FixedProbePool(task='inhand',registrations={a:dict(manifest,atom=a,source=str(root),reads_GT=False,resets_scene=False) for a in views},
        runners={a:lambda a=a:run(a) for a in views},preparations={'friction':prepare_friction,'com':prepare_com})
