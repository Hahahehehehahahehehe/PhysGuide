"""Latest industrial plant, encapsulated trials and Agent physical main atoms."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy


def source_tree(raw,expected_sha):
    if hashlib.sha256(raw).hexdigest()!=expected_sha:raise ValueError('Latest industrial source mismatch')
    tree=ast.parse(raw);run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    regions=[n for n in run.body if isinstance(n,ast.Try) and n.finalbody]
    if len(regions)!=1:raise ValueError('Ambiguous industrial finally boundary')
    region=regions[0];index=run.body.index(region)
    if ast.unparse(run.body[index-2])!='selected_mode = a.mode' or not isinstance(run.body[index-1],ast.If):
        raise ValueError('Industrial GT selection boundary changed')
    if 'task.mass_audit()' not in ast.unparse(run.body[index-1]):raise ValueError('Missing original GT policy branch')
    starts=[i for i,n in enumerate(region.body) if isinstance(n,ast.If) and ast.unparse(n.test)=='a.diagnostic_recipe']
    if len(starts)!=1:raise ValueError('Missing industrial complete trial policy')
    start=starts[0];policy=ast.unparse(ast.Module(body=region.body[start:start+2],type_ignores=[]))
    if not all(x in policy for x in ['probe_motion_capture','property_prediction','execution_motion_capture','ctrl.open()']):
        raise ValueError('Industrial original policy region changed')
    def digest(nodes):return hashlib.sha256(ast.dump(ast.Module(body=nodes,type_ignores=[])).encode()).hexdigest()
    proof=dict(source_sha256=expected_sha,original_finally_ast_sha256=digest(region.finalbody),
        original_ready_ast_sha256=digest(region.body[:start]),entire_probe_prediction_and_main_policy_removed=True,
        GT_recipe_selection_removed=True,original_reset_setup_recording_cleanup_preserved=True,one_native_scene_for_probe_and_main=True)
    run.body[index-2:index]=ast.parse("selected_mode='live_unselected'").body
    region.body=region.body[:start]+ast.parse('selected_mode=__live_industrial_entry__(task,ctrl,out,capture)').body+region.body[start+2:]
    return ast.fix_missing_locations(tree),proof


def evaluation_windows(session,mode):
    """Infer original scoring labels after execution from public atom intent.

    Actual atom outcomes determine the native interval boundaries. Labels do
    not control the plant and are never replayed into the executor.
    """
    if mode not in {'push','lift'}:return []
    phase=mode+'_grasp';released=False;retreated=False;windows=[]
    previous=list(session.main_start.tcp_wxyz)
    for span in session.executions:
        if span['stage']!='main':continue
        cursor=span['first_control_step']
        for atom,outcome in zip(span['actions'],span.get('atom_outcomes',[])):
            if 'gripper_width_m' in atom:released=True;phase='intentional_release'
            if atom['action']=='TRACK_TCP':
                target=atom.get('target_tcp_wxyz')
                delta=atom.get('delta_position_m')
                if delta is None:delta=[a-b for a,b in zip((target or previous)[:3],previous[:3])]
                if released:phase='retreat';retreated=True
                elif mode=='push':phase='push_transfer'
                elif delta[2]>1e-8:phase='lift_raise'
                elif delta[2]<-1e-8:phase='lift_lower'
                else:phase='lift_transfer'
            elif retreated:phase='rest'
            end=outcome.get('actual',{}).get('control_step',cursor+outcome['steps_executed'])
            if end>cursor:windows.append(dict(first_control_step=cursor+1,last_control_step=end,phase=phase))
            cursor=end
            if 'actual' in outcome:previous=list(outcome['actual']['tcp_wxyz'])
        if cursor<span['last_control_step']:
            windows.append(dict(first_control_step=cursor+1,last_control_step=span['last_control_step'],phase=phase))
    return windows


def score_view(raw_path,target_path,windows):
    rows=[json.loads(line) for line in Path(raw_path).open()];count=0;seen=set();i=0
    if not windows:raise ValueError('No completed live industrial main intervals')
    with Path(target_path).open('x') as out:
        for row in rows:
            step=int(row['physics_substep'])
            if step<windows[0]['first_control_step']:continue
            while i<len(windows) and step>windows[i]['last_control_step']:i+=1
            if i>=len(windows) or step<windows[i]['first_control_step']:raise ValueError('Industrial main scoring clock gap')
            row['phase']=windows[i]['phase'];out.write(json.dumps(row)+'\n');seen.add(step);count+=1
    if seen!=set(range(windows[0]['first_control_step'],windows[-1]['last_control_step']+1)):
        raise ValueError('Incomplete live industrial native scoring measurements')
    return dict(rows=count,phase_source='public physical intent and own executed native interval boundaries',
        original_native_measurements_unchanged=True,raw_sha256=hashlib.sha256(Path(raw_path).read_bytes()).hexdigest(),
        evaluator_view_sha256=hashlib.sha256(Path(target_path).read_bytes()).hexdigest())


def entry(task,ctrl,out,capture):
    from dataclasses import asdict
    from .evaluation import CHECKPOINT_SHA,ContinuousScene
    from .live_native import snapshot,PredictorProcess
    from .live_session import LiveSession,serve
    from .probe_recorder import SealedProbeRecorder
    from .v2_backend import IntentFrankaBackend,RobotControlProfile
    from .v2_runtime import IntentHarness
    from .v2_contract import controller_motion_limits
    from .gripper_force import ForceSample
    from .inhand_score import jaw_forces
    from .runtime import Journal
    from .sensors import NativeSensorPort
    from .fixed_industrial_probe import build
    from .live_success import IndustrialSuccess
    lock=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['industrial']
    contract=json.loads(Path('/live-contract.json').read_text())
    if contract['task']!='industrial' or contract['source_id']!=lock['source_id'] or contract['checkpoint_sha256']!=CHECKPOINT_SHA or contract.get('probe_mode')!='registered_fixed':
        raise RuntimeError('Live industrial identity or complete trial registration mismatch')
    manifest=json.loads(Path('/predictor-inputs/manifest.json').read_text());template=next(x for x in manifest['episodes'] if x['task']=='industrial')
    protocols={a:{k:w[k] for k in ['protocol','relative_times_s']} for a,w in template['inputs'].items()}
    s=task.settings;profile=RobotControlProfile(pose_servo='integrated_twist',integrated_origin='hand',
        joint_speed_rad_s=s['arm_joint_speed_limit_rad_s'],joint_acceleration_rad_s2=s['arm_joint_acceleration_limit_rad_s2'],
        coupled_slew=False,initial_reference='measured_on_first_track')
    def forces():return ForceSample(tuple(jaw_forces(task.reaction_bridge.last)),task.step_count*ctrl.dt)
    backend=IntentFrankaBackend.from_task(task,control_profile=profile,jaw_force_callback=forces)
    log=Journal(out/'live-journal');limits=controller_motion_limits(lock,control_dt_s=backend.dt,max_episode_steps=s['max_control_steps'],max_decisions=128)
    harness=IntentHarness(backend,limits=limits,journal=log,sensors=NativeSensorPort(task,out/'live-sensors'))
    recorder=SealedProbeRecorder(task='industrial',protocols=protocols,dt_s=backend.dt,state=backend.read,
        capture=NativeSensorPort(task,out/'live-probes/frames'),directory=out/'live-probes')
    scene=ContinuousScene(task,entities=lambda:(task.cargo,[p.gelpad for p in task._tactile_manager.tactiles.values()]),sample=lambda:snapshot(task,backend))
    goal=dict(task='industrial',objective='Transport the entire cargo into the marked target, release, retreat clear and let it settle upright.',
        geometry={k:s[k] for k in ['object_size_m','object_origin_xy_m','target_center_xy_m','target_half_size_xy_m','lift_height_m','open_joint_m','grasp_center_height_m']},
        table_z_m=float(task.cfg.uipc_sim.ground_height),finger_object_friction=s['finger_object_friction'],
        transport_force_per_jaw_n={'push':.625,'lift':2.},selection_objective='Prefer push if both recipes are feasible from learned properties.',
        original_stable_duration_s=.5,probe_timing=protocols,
        workflow='Execute the complete registered mass then friction trials and predict. The fixed probe4.5N grasp is for sensing only. In handoff explicitly establish push0.625N or lift2N with SET_GRIPPER, then begin_main. Keep that physical force recipe for transport, release and retreat with main atoms. No reset or hidden transport macro.')
    pool=build(task,backend,source='/probe-source/industrial',manifest=json.loads(Path('/fixed-probe.json').read_text()),
        directory=out/'fixed-probe-native',capture=NativeSensorPort(task,out/'fixed-probe-observations'))
    namespace=capture.__globals__;native_analyze=namespace['analyze_trace']
    if capture.__name__!='capture' or capture.__qualname__!='run.<locals>.capture' or not Path(capture.__code__.co_filename).as_posix().endswith('/industrial_transfer/arm_worker.py'):
        raise RuntimeError('Unreviewed industrial read-only capture callback')
    session=LiveSession(harness,scene,task_name='industrial',public_goal=goal,recorder=recorder,predictor=PredictorProcess(out),
        read_only_callbacks=(capture,namespace['write']),fixed_probe_pool=pool,require_fixed_probe=True,
        main_force_choices_n=(.625,2.),policy_kind=contract['policy_kind'],
        success_monitor=IndustrialSuccess(task,out,source=Path(capture.__code__.co_filename).parents[1],
            source_sha256=lock['source_sha256']['industrial_transfer/arm_worker.py']))
    native=task._step
    def sampled(*a,**kw):
        value=native(*a,**kw);recorder.after_native_step();return value
    task._step=sampled
    (out/'live-robot-capability.json').write_text(json.dumps(dict(profile=asdict(profile),native_drive=backend.native_drive_snapshot),indent=2))
    try:outcome=serve(session,out/'live-mailbox',timeout_s=contract['wall_limit_s'])
    finally:task._step=native;scene.close();log.close()
    mode={.625:'push',2.:'lift'}.get(session.main_force_choice_n,'live_unselected')
    windows=evaluation_windows(session,mode)
    def analyze(path,settings,ground):
        if windows:
            proof=score_view(path,out/'live-main-score-trace.jsonl',windows)
            score=native_analyze(out/'live-main-score-trace.jsonl',settings,ground)
        else:proof=dict(no_main_intervals=True);score=dict(success=False)
        original=bool(score['success'])
        score.update(original_goal_success=original,selected_mode=mode,live_agent_atoms=session.policy_kind=='live_agent',
            continuous_scene_log=scene.transitions,wall_outcome=outcome,independent_score_window=proof,
            public_force_recipe_n=session.main_force_choice_n,full_native_QC_required=True)
        score['success']=bool(original and not outcome['failed'])
        (out/'live-task-score.json').write_text(json.dumps(score,indent=2));return score
    namespace['analyze_trace']=analyze
    return mode


def main():
    native=runpy.run_module;called=[]
    def execute(module,init_globals=None,run_name=None,alter_sys=False):
        if module!='industrial_transfer.arm_worker':return native(module,init_globals=init_globals,run_name=run_name,alter_sys=alter_sys)
        if called:raise RuntimeError('Live industrial cannot reconstruct a second scene')
        spec=importlib.util.find_spec(module);path=Path(spec.origin)
        lock=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['industrial']
        tree,proof=source_tree(path.read_bytes(),lock['source_sha256']['industrial_transfer/arm_worker.py'])
        out=Path(os.environ['JOINT8_PIPELINE_OUTPUT']);out.mkdir(parents=True,exist_ok=True)
        (out/'live-source-boundary.json').write_text(json.dumps(proof,indent=2))
        scope=dict(init_globals or {},__name__=run_name or module,__file__=str(path),__package__=spec.parent,__spec__=spec,__live_industrial_entry__=entry)
        called.append(str(path));exec(compile(tree,str(path),'exec'),scope);return scope
    runpy.run_module=execute
    try:native('deploy.main8_collect_runtime',run_name='__main__')
    finally:runpy.run_module=native
    if len(called)!=1:raise RuntimeError('Industrial native setup did not execute exactly once')


if __name__=='__main__':main()
