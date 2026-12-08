"""Exact checkpoint-acquisition torsional probe, in the existing live scene.

The main controller and source remain current. Only this registered probe uses
its separately frozen acquisition recipe and robot driver. No reset or state
replay is available here; no unknown inertia is consumed by the recipe.
"""
import ast
import hashlib
import json
from pathlib import Path
import sys
import types


def recipe_context(*,task,ctrl,settings,out,outcome,warn,snapshot,calibrate,zero_torque,excitation,handle_path):
    import math
    import numpy as np
    return dict(np=np,math=math,os=__import__('os'),json=json,ctrl=ctrl,task=task,s=settings,out=out,
        initial_step=ctrl.initial_step,handle_path=handle_path,
        outcome=outcome,warn=warn,snapshot=snapshot,_calibrate=calibrate,
        _zero_torque=zero_torque,_Excitation=excitation,
        write=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)),alarm_only=True)


def probe_tree(raw):
    tree=ast.parse(raw);run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    region=next(n for n in run.body if isinstance(n,ast.Try) and n.finalbody)
    stop=next(i for i,n in enumerate(region.body) if isinstance(n,ast.If) and ast.unparse(n.test)=="a.mode == 'arm_probe'")
    class RecipeOnly(ast.NodeTransformer):
        def visit_If(self,node):
            condition=ast.unparse(node.test)
            if condition.startswith('a.mode =='):return []
            if condition=="os.environ.get('JOINT8_GT_MAIN_ONLY') != '1'":return self.visit(ast.Module(body=node.body,type_ignores=[])).body
            return self.generic_visit(node)
        def visit_ImportFrom(self,node):
            expected={'deploy.joint8_inertia_expert_center':('_calibrate','calibrate'),
                'deploy.probe_inertia_grasp_admittance':('_zero_torque','zero_torque_admittance'),
                'deploy.probe_inertia_compliant_excitation':('_Excitation','Excitation')}
            if node.module in expected:
                value,target=expected[node.module]
                return ast.Assign(targets=[ast.Name(id=target,ctx=ast.Store())],value=ast.Name(id=value,ctx=ast.Load()))
            return node
    selected=[]
    for statement in region.body[:stop]:
        node=RecipeOnly().visit(statement)
        if node is not None:selected.extend(node if isinstance(node,list) else [node])
    result=ast.fix_missing_locations(ast.Module(body=selected,type_ignores=[]))
    calls={ast.unparse(n.func) for n in ast.walk(result) if isinstance(n,ast.Call)}
    if not {'Excitation(ctrl, s, out).run','calibrate','zero_torque_admittance'}<=calls:
        raise ValueError('Unreviewed checkpoint probe recipe')
    return result


def run(*,task,controller,settings,out,capture,snapshot,warn,outcome):
    import math,time
    import numpy as np
    manifest=json.loads(Path('/fixed-probe.json').read_text());source=Path('/probe-source/inertia');out=Path(out)
    from .inertia_probe_training_guard import verify, verify_completed
    verify(Path(__file__).resolve().parent.parent, source=source, manifest_path='/fixed-probe.json', predictor_root='/predictor', settings=settings, out=out)
    names=['inertia_turntable/arm_worker.py','inertia_turntable/arm_control.py',
        'deploy/joint8_inertia_expert_center.py','deploy/probe_inertia_grasp_admittance.py',
        'deploy/probe_inertia_compliant_excitation.py','deploy/joint8_softgel_control.py']
    sources={}
    for name in names:
        raw=(source/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=manifest['source_sha256'][name]:raise ValueError('Frozen inertia probe source changed: '+name)
        sources[name]=raw
    # Scene/reset/contact/native soft-gel stepping stay those of the latest main.
    frozen=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['inertia']
    for name in ['inertia_turntable/arm_task.py','inertia_turntable/scene.py','inertia_turntable/model.py','dependencies/pilot/sim/tcp.py','deploy/joint8_softgel_control.py']:
        if manifest['source_sha256'][name]!=frozen['source_sha256'][name]:
            raise ValueError('Acquisition/main physical scene or boundary mismatch: '+name)
    arm_name='_univtac_registered_inertia_probe_arm';arm=types.ModuleType(arm_name)
    arm.__file__=str(source/'inertia_turntable/arm_control.py');sys.modules[arm_name]=arm
    exec(compile(sources['inertia_turntable/arm_control.py'],arm.__file__,'exec'),arm.__dict__)
    # Preserve the source's actual 120Hz IK submit wrapper and native aperture
    # readback after each completed interval, rather than only its class body.
    soft=ast.parse(sources['deploy/joint8_softgel_control.py']);install=next(n for n in soft.body if isinstance(n,ast.FunctionDef) and n.name=='install')
    tracked=next(n for n in install.body if isinstance(n,ast.FunctionDef) and n.name=='tracked')
    synchronize=next(n for n in ast.walk(install) if isinstance(n,ast.FunctionDef) and n.name=='synchronize_reference')
    wrapper=dict(track=arm.ArmController.track,factor=1,time=time,meta=dict(ik_calls=0,ik_wall_s=0.),control_step=arm.ArmController.step)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[tracked,synchronize],type_ignores=[])),'frozen-probe-native-driver-wrapper','exec'),wrapper)
    arm.ArmController.track=wrapper['tracked'];arm.ArmController.step=wrapper['synchronize_reference']
    probe=arm.ArmController(task)
    calibration=ast.parse(sources['deploy/joint8_inertia_expert_center.py']);rewrites=0
    for node in ast.walk(calibration):
        if isinstance(node,ast.ImportFrom) and node.module=='inertia_turntable.arm_control':node.module=arm_name;rewrites+=1
    if rewrites!=1:raise ValueError('Probe calibration driver binding changed')
    calibration_scope={};exec(compile(calibration,'frozen-probe-calibration','exec'),calibration_scope)
    zero={};exec(compile(sources['deploy/probe_inertia_grasp_admittance.py'],'frozen-probe-zero-torque','exec'),zero)
    excitation={};exec(compile(sources['deploy/probe_inertia_compliant_excitation.py'],'frozen-probe-excitation','exec'),excitation)
    def sync_logger():
        controller.phase=probe.phase;controller.last_command=probe.last_command
    contact_seen=False
    def trace(env,force=False):
        nonlocal contact_seen
        raw=list(task.reaction_bridge.last.values())
        if len(raw)==2:
            axis=np.asarray(raw[1]['body_position_world_m'])-raw[0]['body_position_world_m']
            axis/=max(float(np.linalg.norm(axis)),1e-12)
            contact_seen |= any(abs(float(np.dot(v['contact_force_world_N'],axis)))>=.02 for v in raw)
        sync_logger();return capture(env,force)
    def take_snapshot(*a,**kw):
        sync_logger();return snapshot(*a,**kw)
    scope=recipe_context(task=task,ctrl=probe,settings=settings,out=out,outcome=outcome,warn=warn,
        snapshot=take_snapshot,calibrate=calibration_scope['calibrate'],zero_torque=zero['command'],
        excitation=excitation['Excitation'],handle_path=arm.handle_path)
    worker=ast.parse(sources['inertia_turntable/arm_worker.py']);measurements=[n for n in worker.body if isinstance(n,ast.FunctionDef) and n.name in ['normal_loads','native_grasp_interval_ok']]
    if len(measurements)!=2:raise ValueError('Original probe quality measurements missing')
    exec(compile(ast.fix_missing_locations(ast.Module(body=measurements,type_ignores=[])),'frozen-probe-quality','exec'),scope)
    recipe=probe_tree(sources['inertia_turntable/arm_worker.py']);previous=task.trace_callback
    try:
        task.trace_callback=trace;exec(compile(recipe,'frozen-checkpoint-inertia-probe','exec'),scope)
    finally:task.trace_callback=previous;sync_logger()
    quality=dict(grasp_converged=outcome.get('grasp_converged') is True,probe_returned=outcome.get('probe_returned') is True,
        original_probe_end_control_step=int(task.step_count),
        checkpoint_recipe_source_id=manifest['source_id'],source_sha256={name:manifest['source_sha256'][name] for name in names},
        same_existing_task=True,main_controller_source_id=frozen['source_id'],main_source_or_physics_modified=False,
        private_main_strategy_called=False,GT_inertia_read=False)
    quality['valid']=quality['grasp_converged'] and quality['probe_returned']
    (out/'live-original-probe-quality.json').write_text(json.dumps(quality,indent=2))
    if not quality['valid']:raise RuntimeError('Registered inertia probe failed original grasp/return quality; prediction and main not admitted')
    verify_completed(out)
    return dict(completed=True,original_physical_probe_quality_passed=True,recipe_source_id=manifest['source_id'],
        actual_gripper_contact_seen=bool(contact_seen))
