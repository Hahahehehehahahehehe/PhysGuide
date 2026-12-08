"""Complete COM live policy region inside the latest frozen native setup."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import runpy


def source_tree(raw,expected_sha):
    if hashlib.sha256(raw).hexdigest()!=expected_sha:raise ValueError('Latest COM worker source mismatch')
    tree=ast.parse(raw);main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    regions=[n for n in main.body if isinstance(n,ast.Try) and n.finalbody]
    if len(regions)!=1:raise ValueError('Ambiguous COM reset/finally boundary')
    region=regions[0]
    starts=[i for i,n in enumerate(region.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='extra' for t in n.targets)]
    if len(starts)!=1:raise ValueError('Missing complete COM policy boundary')
    start=starts[0]
    if not isinstance(region.body[start+1],ast.If):raise ValueError('COM reviewed policy branch changed')
    policy=ast.unparse(region.body[start+1])
    if not all(t in policy for t in ['placement_from_com','task.actual_com_local','probe','place']):
        raise ValueError('COM original probe/GT/place policy markers changed')
    def digest(nodes):return hashlib.sha256(ast.dump(ast.Module(body=nodes,type_ignores=[])).encode()).hexdigest()
    proof=dict(source_sha256=expected_sha,original_setup_ast_sha256=digest(region.body[:start]),
        original_cleanup_ast_sha256=digest(region.body[start+2:]),original_finally_ast_sha256=digest(region.finalbody),
        original_reset_setup_recording_cleanup_preserved=True,entire_probe_prediction_and_main_policy_removed=True,
        GT_placement_selection_removed=True,teacher_callable_available_to_policy=False,
        one_native_scene_for_probe_and_main=True)
    region.body=region.body[:start]+ast.parse('extra=__live_com_entry__(task,ctrl,out,save,capture)').body+region.body[start+2:]
    return ast.fix_missing_locations(tree),proof


def entry(task,ctrl,out,save,capture):
    import numpy as np
    from .evaluation import CHECKPOINT_SHA,ContinuousScene
    from .live_native import snapshot,PredictorProcess
    from .live_session import LiveSession,serve
    from .probe_recorder import SealedProbeRecorder
    from .runtime import Journal
    from .sensors import NativeSensorPort
    from .v2_com_roundtrip import robot_backend
    from .v2_contract import controller_motion_limits
    from .v2_runtime import IntentHarness
    from balance.contracts import score_balance
    lock=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['com']
    contract=json.loads(Path('/live-contract.json').read_text())
    if contract['task']!='com' or contract['source_id']!=lock['source_id'] or contract['checkpoint_sha256']!=CHECKPOINT_SHA:
        raise RuntimeError('Live COM source or predictor identity mismatch')
    manifest=json.loads(Path('/predictor-inputs/manifest.json').read_text())
    template=next(r for r in manifest['episodes'] if r['task']=='com')
    protocols={a:{k:w[k] for k in ['protocol','relative_times_s']} for a,w in template['inputs'].items()}
    backend=robot_backend(task,ctrl);log=Journal(out/'live-journal')
    limits=controller_motion_limits(lock,control_dt_s=backend.dt,
        max_episode_steps=int(task.settings['max_control_steps'])-(task.step_count-ctrl.initial_step),max_decisions=128)
    harness=IntentHarness(backend,limits=limits,journal=log,sensors=NativeSensorPort(
        task,out/'live-sensors',preview_max_side=contract.get('Agent_preview_max_side')))
    recorder=SealedProbeRecorder(task='com',protocols=protocols,dt_s=backend.dt,state=backend.read,
        capture=NativeSensorPort(task,out/'live-probes/frames'),directory=out/'live-probes')
    scene=ContinuousScene(task,entities=lambda:(task.beam,[p.gelpad for p in task._tactile_manager.tactiles.values()]),
                          sample=lambda:snapshot(task,backend))
    s=task.settings
    goal=dict(task='com',objective='Balance the free beam on the marked support, release and clear the gripper, and preserve the original stable rest window.',
        geometry={k:s[k] for k in ['beam_size_m','support_center_xy_m','support_size_m','beam_origin_xy_m',
            'initial_center_xy_m','support_height_m','grasp_center_height_m','open_joint_m','probe_lift_m',
            'probe_pitch_deg','gripper_target_joint_m'] if k in s},table_z_m=float(task.cfg.uipc_sim.ground_height),
        stable_duration_s=s['stable_duration_s'],probe_timing=protocols,
        workflow='start_probe(com), physically grasp/lift/pitch both ways/return level through atoms on the real clock, finish_probe, predict, physically recover if necessary, begin_main and execute the balancing goal. Lifecycle tools do not move anything.',
        probe_physics='Current admitted native plant; Agent chooses physical trial intents. Exact training-probe motion equivalence is not assumed.')
    pool=None;fixed=contract.get('probe_mode')=='registered_fixed'
    if fixed:
        from .fixed_com_probe import build
        registration=json.loads(Path('/fixed-probe.json').read_text())
        pool=build(task,backend,source='/probe-source/com',manifest=registration,directory=out/'fixed-probe-native',
                   capture=NativeSensorPort(task,out/'fixed-probe-observations'))
        goal['geometry'].pop('gripper_target_joint_m',None)
        goal['workflow']='Call execute_probe(com) once for the complete frozen standard trial, then predict. All grasp, force, lift, pitch and sampling details belong to that atom. Continue the main task with public physical intents in the same scene.'
    session=LiveSession(harness,scene,task_name='com',public_goal=goal,recorder=recorder,predictor=PredictorProcess(out),
                        read_only_callbacks=(capture,),policy_kind=contract['policy_kind'],
                        fixed_probe_pool=pool,require_fixed_probe=fixed,
                        auto_observe=contract.get('auto_observe_after_chunk',False))
    native=task._step;previous=task.beam.get_pose();stable=0.;score=None
    harness.environment_success_check=lambda:(dict(success=True,protocol='original-COM-rest-v1',no_additional_physics=True)
        if scene.stage=='main' and score and score['success'] else None)
    def sampled(*args,**kwargs):
        nonlocal previous,stable,score
        result=native(*args,**kwargs);pose=task.beam.get_pose()
        delta=previous.R.T@pose.R
        omega=float(np.arccos(np.clip((np.trace(delta)-1)/2,-1,1))/backend.dt)
        velocity=(pose.p-previous.p)/backend.dt;previous=pose
        if session.scene.stage=='main':
            score=score_balance(pose.p,pose.R,task.actual_com_local,velocity,omega,
                [v['contact_force_norm_N'] for v in task.reaction_bridge.last.values()],
                support_center=[*s['support_center_xy_m'],float(task.cfg.uipc_sim.ground_height)],support_size=s['support_size_m'],
                beam_height=s['beam_size_m'][2],table_height=float(task.cfg.uipc_sim.ground_height),stable_for=stable,settings=s)
            stable=stable+backend.dt if score['instantaneously_valid'] else 0.
            score.update(stable_for_s=stable,success=bool(score['instantaneously_valid'] and stable>=s['stable_duration_s']))
        else:stable=0.
        recorder.after_native_step();return result
    task._step=sampled
    try:outcome=serve(session,out/'live-mailbox',timeout_s=float(contract['wall_limit_s']))
    finally:task._step=native;scene.close();log.close()
    if score is None:score=dict(success=False,reason='No independent live main samples')
    native_goal=bool(score['success'])
    score['success']=native_goal and not outcome['failed']
    score.update(live_agent_atoms=session.policy_kind=='live_agent',continuous_scene_log=scene.transitions,
        original_goal_success=native_goal,wall_outcome=outcome,
        independent_score_window='Explicit live begin_main through physical termination; no teacher timing or phase tape',
        original_score_and_float_thresholds_preserved=True,full_native_QC_required=True,
        full_public_interface_qualification=False)
    (out/'live-task-score.json').write_text(json.dumps(score,indent=2))
    return dict(is_agent_evaluation=session.policy_kind=='live_agent',is_predictor_evaluation=True,task_success_tested=True,
                success=score['success'],continuous_live_public_v2=True,full_native_QC_required=True)


def main():
    import os
    lock=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['com']
    native_run=runpy.run_module;calls=[]
    def execute(module,init_globals=None,run_name=None,alter_sys=False):
        if module!='balance.worker':return native_run(module,init_globals=init_globals,run_name=run_name,alter_sys=alter_sys)
        if calls:raise RuntimeError('Live COM cannot create a second probe/main scene')
        spec=importlib.util.find_spec(module);path=Path(spec.origin)
        tree,proof=source_tree(path.read_bytes(),lock['source_sha256']['balance/worker.py'])
        out=Path(os.environ['JOINT8_PIPELINE_OUTPUT']);out.mkdir(parents=True,exist_ok=True)
        (out/'live-source-boundary.json').write_text(json.dumps(proof,indent=2))
        scope=dict(init_globals or {},__name__=run_name or module,__file__=str(path),
            __package__=spec.parent,__spec__=spec,__live_com_entry__=entry)
        calls.append(str(path));exec(compile(tree,str(path),'exec'),scope);return scope
    runpy.run_module=execute
    try:native_run('deploy.main8_collect_runtime',run_name='__main__')
    finally:runpy.run_module=native_run
    if len(calls)!=1:raise RuntimeError('Live COM setup was not executed exactly once')


if __name__=='__main__':main()
