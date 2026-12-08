"""Keep A setup/native hooks/finally. Replace only its privileged strategy.

Legacy live-port functions supply read-only evidence and original scoring.
Their robot factories are replaced; their B/C robot overlays are never used.
"""
import ast
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import types


def transform_entry(raw,kind):
    tree=ast.parse(raw);entry=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='entry')
    class Convert(ast.NodeTransformer):
        def visit_ImportFrom(self,node):
            if node.level==1 and node.module=='live_session':
                return ast.parse('from .live_session import serve\nfrom .gt_properties import GroundTruthSession as LiveSession, DisabledProbeRecorder, DisabledPredictor').body
            if node.level==1 and node.module=='v2_runtime':
                return ast.parse('from .a_native_runtime import NativeHarness as IntentHarness').body
            return node
        def visit_Assign(self,node):
            names=[ast.unparse(t).strip('()') for t in node.targets]
            if names==['backend, frozen, source'] and kind=='inertia':
                return ast.parse("frozen=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['inertia']\nsource=Path(__import__('importlib.util',fromlist=['find_spec']).find_spec('inertia_turntable.arm_control').origin).parents[1]\nfrom .a_native_runtime import factory\nbackend=factory(task)").body
            if names==['backend, _, _'] and kind=='inertia':return ast.parse('backend=_A_backend(task)').body
            if names==['backend']:
                return ast.copy_location(ast.Assign(targets=node.targets,value=ast.Call(func=ast.Name(id='_A_backend',ctx=ast.Load()),args=[ast.Name(id='task',ctx=ast.Load())],keywords=([k for k in node.value.keywords if k.arg=='physical_actuators'] if isinstance(node.value,ast.Call) else []))),node)
            if names in [['manifest'],['template']]:return None
            if names==['protocols']:return ast.Assign(targets=node.targets,value=ast.Dict(keys=[],values=[]))
            if names in [['pool'],['acquisition']]:return ast.Assign(targets=node.targets,value=ast.Constant(None))
            if names==['recorder']:return ast.parse('recorder=DisabledProbeRecorder()').body
            if names==['session']:
                ref='ref' if kind=='inhand' else 'None';origin='[float(v) for v in task.origin]' if kind=='payload' else 'None'
                code="(out/'GT-score-context.json').write_text(json.dumps(dict(native_settings=task.settings,reference="+ref+",fixture_origin="+origin+",entry_initial_control_step=int(task.step_count),entry_initial_physics_step=int(getattr(task,'physics_substep_count',task.step_count)),ground_height_m=float(task.cfg.uipc_sim.ground_height)),indent=2))"
                return ast.parse(code).body+[self.generic_visit(node)]
            return self.generic_visit(node)
        def visit_Call(self,node):
            if ast.unparse(node.func)=='registration.update' and kind=='inertia':return ast.Constant(None)
            if isinstance(node.func,ast.Name) and node.func.id=='PredictorProcess':return ast.parse('DisabledPredictor()',mode='eval').body
            if ast.unparse(node.func)=='pool.catalog':return ast.List(elts=[],ctx=ast.Load())
            return self.generic_visit(node)
        def visit_Compare(self,node):
            if kind=='industrial' and ast.unparse(node)=="contract.get('probe_mode') != 'registered_fixed'":return ast.Constant(False)
            return self.generic_visit(node)
    entry=Convert().visit(entry)
    entry.body[:0]=ast.parse('from .a_native_runtime import factory as _A_backend').body
    return ast.fix_missing_locations(ast.Module(body=[entry],type_ignores=[]))


def original_inertia_tree(raw,sha):
    if hashlib.sha256(raw).hexdigest()!=sha:raise ValueError('A inertia source changed')
    tree=ast.parse(raw);fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    region=next(n for n in fn.body if isinstance(n,ast.Try) and n.finalbody)
    region.body=ast.parse("from agent_harness.live_inertia_worker import entry\nreturn entry(task=task,controller=ctrl,out=out,settings=s,capture=capture,save=save,outcome=outcome,probe_runner=None)").body
    from .bounded_frame_archive import spool_inertia_frames
    tree,proof=spool_inertia_frames(tree)
    class CloseOrder(ast.NodeTransformer):
        def visit_Call(self,node):
            if ast.unparse(node.func)=='_j8overhead.call' and len(node.args)>=2 and ast.unparse(node.args[1])=='app.close':
                node.args[1]=ast.parse("__import__('agent_harness.a_native_cleanup',fromlist=['close_app']).close_app",mode='eval').body
                node.args.insert(2,ast.Name(id='app',ctx=ast.Load()))
            if ast.unparse(node.func)=='app.close':
                node.func=ast.parse("__import__('agent_harness.a_native_cleanup',fromlist=['close_app']).close_app",mode='eval').body
                node.args.insert(0,ast.Name(id='app',ctx=ast.Load()))
            return self.generic_visit(node)
    tree=CloseOrder().visit(tree)
    # The frozen collection source is resident: its main.finally contains
    # `pass # resident deadline`, not an app.close call. Standalone baseline
    # jobs must explicitly release that resident application before Python's
    # native-extension destructors run. Rewriting only existing close calls
    # silently missed this actual source path.
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    region=next(n for n in main.body if isinstance(n,ast.Try) and n.finalbody)
    region.finalbody=ast.parse("if app is not None:\n    __import__('agent_harness.a_native_cleanup',fromlist=['close_app']).close_app(app)").body
    return ast.fix_missing_locations(tree),dict(original_A_setup_and_finally=True,source_sha256=sha,archive=proof,native_task_closed_before_application=True)


def setup_module(kind):
    """Prepare reviewed scoring module, without calling any robot overlay."""
    from . import a_native_runtime as native
    module=importlib.import_module('agent_harness.live_slider_worker' if kind in {'mass','friction'} else 'agent_harness.live_'+kind+'_worker')
    if kind=='youngs':module.entry=youngs_entry
    else:
        scope=dict(module.__dict__)
        if kind=='industrial':
            from .baseline_industrial_compat import terminal_windows
            # entry is compiled in a copied namespace. Bind the evaluator in
            # that namespace before compilation, not only on the module later.
            scope['evaluation_windows']=terminal_windows
        tree=transform_entry(Path(module.__file__).read_bytes(),kind)
        exec(compile(tree,str(module.__file__),'exec'),scope)
        entry=scope['entry']
        def bound(*args,**kwargs):
            task=kwargs.get('task',args[0] if args else None)
            ctrl=kwargs.get('controller',args[1] if len(args)>1 else None)
            native.ACTIVE=(task,ctrl,kind)
            return entry(*args,**kwargs)
        module.entry=bound
    return module


def configure_baseline():
    from . import baseline_worker,gt_properties,live_session
    from .a_native_runtime import install_session
    gt_properties.GroundTruthSession=install_session()
    # Replay and real policy both call the same A adapter.
    live_session.serve=baseline_worker.serve_policy


def main():
    contract=json.loads(Path('/live-contract.json').read_text());kind=contract['task']
    if kind=='youngs':
        from .baseline_numerical_compat import install_original_a
        proof=install_original_a()
        (Path(os.environ['JOINT8_PIPELINE_OUTPUT'])/'A-warm-domain-guard.json').write_text(json.dumps(proof,indent=2))
    configure_baseline();module=setup_module(kind)
    lock=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks'][kind]
    # Reuse only the setup/finally slicers. The two B overlay loaders are
    # explicitly disabled, so A installs its own unmodified native hooks.
    if kind=='inertia':
        module.source_tree=original_inertia_tree
        import agent_harness.inertia_public_port as p
        p.load_overlay=lambda frozen:None
    if kind=='friction':
        from .native_trace_bookkeeping import idempotent_friction_capture
        original_source_tree=module.source_tree
        def source_tree(raw,expected_sha):
            tree,proof=original_source_tree(raw,expected_sha)
            return idempotent_friction_capture(tree,raw,proof)
        module.source_tree=source_tree
    if kind=='youngs':
        import agent_harness.youngs_public_port as p
        p.load_overlays=lambda frozen:None
        module.registered_probe_capture_clock=lambda task,*a,**kw:task.enable_capture_cadence(30.)
    if kind=='industrial':
        from .baseline_industrial_compat import install
        install();module.evaluation_windows=lambda session,mode:session.baseline_phase_windows
    original=runpy.run_module
    def runtime(name,init_globals=None,run_name=None,alter_sys=False):
        if name!='deploy.main8_collect_runtime':return original(name,init_globals=init_globals,run_name=run_name,alter_sys=alter_sys)
        spec=importlib.util.find_spec(name);path=Path(spec.origin);raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=lock['source_sha256']['deploy/main8_collect_runtime.py']:raise RuntimeError('A runtime SHA mismatch')
        tree=ast.parse(raw)
        # Account identity only. Preserve all original native control hooks.
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        for n in fn.body:
            if isinstance(n,ast.Assert) and 'MAIN8_COLLECTION_OWNER_UID' in ast.unparse(n.test):
                n.test=ast.parse("os.environ.get('MAIN8_COLLECTION_OWNER_UID')=='1009' and int(os.environ.get('MAIN8_COLLECTION_GPU','-1')) in range(1,7)",mode='eval').body
        scope=dict(init_globals or {},__name__=run_name or name,__file__=str(path),__package__=spec.parent,__spec__=spec)
        exec(compile(ast.fix_missing_locations(tree),str(path),'exec'),scope);return scope
    runpy.run_module=runtime
    try:module.main(kind) if kind in {'mass','friction'} else module.main()
    finally:runpy.run_module=original


def find_multirate_step(function):
    """Find ONLY the original numerical wrapper, never invoke teacher hooks."""
    seen=set()
    def find(fn):
        if not isinstance(fn,types.FunctionType) or id(fn) in seen:return None
        seen.add(id(fn))
        if fn.__code__.co_filename.endswith('/deploy/joint8_softgel_multirate.py') and fn.__name__=='step':return fn
        for cell in fn.__closure__ or ():
            try:result=find(cell.cell_contents)
            except ValueError:continue
            if result:return result
        return None
    result=find(function)
    if result is None:raise RuntimeError('Original A FEM cadence wrapper absent')
    return result


def youngs_entry(*,task,controller,probe_out,probe_function,capture,save,quality):
    import time
    import numpy as np
    from . import a_native_runtime as native
    from .runtime import Journal
    from .evaluation import ContinuousScene
    from .live_native import snapshot
    from .sensors import NativeSensorPort
    from .v2_contract import controller_motion_limits
    from .gt_properties import GroundTruthSession,DisabledProbeRecorder,DisabledPredictor
    from .live_session import serve
    from .youngs_measurement import measurement_function
    from .youngs_score import score_measurements,native_floor_measurements,nearest_physical_hole
    from cylinder_task.continuous_scene import ContinuousFixture
    from .a_native_runtime import write
    out=Path(os.environ['JOINT8_PIPELINE_OUTPUT']);contract=json.loads(Path('/live-contract.json').read_text())
    frozen=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['youngs']
    native.ACTIVE=(task,controller,'youngs');backend=native.factory(task)
    source=Path(importlib.util.find_spec('cylinder_task.continuous_scene').origin).parents[1]
    fixture=ContinuousFixture(task,controller,out);fixture.capture_callback=None;fixture.phase='A_baseline_position'
    # Bind ONLY the exact source's fixed4N pressure integrator. No GT material,
    # shape planner, hole choice, axial controller or teacher macro is called.
    source_tree=ast.parse((source/'cylinder_task/continuous_scene.py').read_bytes())
    cls=next(n for n in source_tree.body if isinstance(n,ast.ClassDef) and n.name=='ContinuousFixture')
    pressure=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='control_force')
    ns=dict(np=np);exec(compile(ast.fix_missing_locations(ast.Module(body=[pressure],type_ignores=[])),str(source/'cylinder_task/continuous_scene.py'),'exec'),ns)
    def native_pressure_hold(requested_width):
        import torch
        if getattr(backend,'previous_pressure_mode',None)!='hold':
            fixture.finger_target=float(controller.rm.robot.data.joint_pos[0,backend.finger_ids].mean())
        fixture.force_n=4.;ns['control_force'](fixture)
        q=torch.full((2,),fixture.finger_target,device=task.device)
        controller.rm.set_gripper(q,vel=torch.zeros_like(q),force=False)
        backend.previous_pressure_mode='hold'
    backend.native_pressure_hold=native_pressure_hold
    # The original A softgel/canonical clock already records real frames.
    # Reusing the probe's legacy callback here would record each frame twice.
    task.trace_callback=None
    measure,proof=measurement_function((source/'cylinder_task/continuous_scene.py').read_bytes(),expected_sha256=frozen['source_sha256']['cylinder_task/continuous_scene.py'],
        namespace=dict(np=np,time=time,write=write))
    numerical=find_multirate_step(ContinuousFixture.step)
    def step_without_teacher(f):
        began=time.monotonic();controller.step();return measure(f,began)
    closure=dict(zip(numerical.__code__.co_freevars,numerical.__closure__))
    closure['old_step'].cell_contents=step_without_teacher
    first_contact=None;score=None;contexts=[]
    def advance():
        nonlocal first_contact
        fixture.phase=controller.phase
        row=numerical(fixture)
        if first_contact is None and row['socket_axis_force_n']>1e-5:first_contact=row['step']
        contexts.append(dict(relative_tick=row['step'],contact_motion=first_contact is not None,
            phase=controller.phase,native_FEM_hz=row.get('native_FEM_hz'),
            source='own authorized reference and measured contact; no source teacher phase'))
        if fixture.force_cap_exceeded:raise RuntimeError('Original A absolute axial force cap exceeded')
    backend.advance=advance
    log=Journal(out/'live-journal');harness=native.NativeHarness(backend,limits=controller_motion_limits(frozen,max_decisions=18000),journal=log,sensors=NativeSensorPort(task,out/'live-sensors',preview_max_side=512))
    scene=ContinuousScene(task,entities=lambda:(task.cylinder,[p.gelpad for p in task._tactile_manager.tactiles.values()]),sample=lambda:snapshot(task,backend,entity=task.cylinder))
    session=GroundTruthSession(harness,scene,task_name='youngs',public_goal=dict(task='youngs',force_target_per_jaw_n=4.,official_minimum_depth_m=.001),
        recorder=DisabledProbeRecorder(),predictor=DisabledPredictor(),policy_kind=contract['policy_kind'])
    def check():
        nonlocal score
        if first_contact is None or not fixture.trace:return None
        hole=nearest_physical_hole(fixture.design['holes'],fixture.trace[-1]['bottom_center_xy_world_m'])
        target=np.asarray(hole['center_world_xy_m'])
        rows=[dict(r,bottom_xy_error_to_hole_m=float(np.linalg.norm(np.asarray(r['bottom_center_xy_world_m'])-target))) for r in fixture.trace]
        score=score_measurements(rows,fixture.s,first_insertion_step=first_contact,control_dt=backend.dt,**native_floor_measurements(fixture,hole_target_xy=target))
        score['physical_hole_id']=hole['hole_id']
        if score['success']:return dict(success=True,protocol='original-A-youngs-1mm4N',no_additional_physics=True)
    harness.environment_success_check=check
    write(out/'A-youngs-native-measurement.json',dict(measurement=proof,native_cadence_source=numerical.__code__.co_filename,
        only_strategy_body_replaced=True,GT_controller_called=False,original_A_numerics_retained=True))
    write(out/'GT-score-context.json',dict(native_settings=task.settings,reference=fixture.s,entry_initial_control_step=int(task.step_count),ground_height_m=float(task.cfg.uipc_sim.ground_height)))
    try:ended=serve(session,out/'live-mailbox',timeout_s=contract['wall_limit_s'])
    finally:
        if fixture.trace:
            from .a_native_score_evidence import export_current_floor
            hole=nearest_physical_hole(fixture.design['holes'],fixture.trace[-1]['bottom_center_xy_world_m'])
            export_current_floor(fixture,np.asarray(hole['center_world_xy_m']))
        scene.close();log.close();(out/'trace.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in fixture.trace))
        (out/'public-native-context.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in contexts))
    verdict=dict(score or dict(success=False,reason='No complete native insertion window'))
    verdict.update(original_goal_success=bool(verdict['success']),success=bool(verdict['success'] and not ended['failed']),wall_outcome=ended,
        continuous_scene_log=scene.transitions,full_native_QC_required=True)
    for name in ['live-task-score.json','score.json','score-compliant-1p0mm.json']:write(out/name,verdict)
    if hasattr(task,'_softgel_save_evidence'):task._softgel_save_evidence()
    write(out/'status.json',dict(state='complete',success=verdict['success']))
    return verdict


if __name__=='__main__':main()
