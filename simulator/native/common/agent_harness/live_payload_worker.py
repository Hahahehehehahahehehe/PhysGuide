"""One native payload scene, real sensor trials and public support-latch intent."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import runpy


def public_fixture_description(settings):
    """Known manufactured fixture calibration, excluding the unknown cargo."""
    names=('deck_size_m','deck_mass_kg','counterweight_mass_kg','counterweight_center_m',
           'counterweight_size_m','gravity_m_s2','spring_nm_rad','finger_object_friction')
    return dict(parameters={k:settings[k] for k in names if k in settings},
        coordinate_frame='Deck-local coordinates; local+X coincides with world+X at level. Counterweight centers are relative to the platform pivot.',
        unknown_cargo_properties='mass_kg and center_of_mass_offset_x are not provided here; use learned estimates.',
        static_fixture_only=True,object_GT_supplied=False)


def source_tree(raw,expected):
    from .v2_payload_roundtrip import replace_policy
    tree,proof=replace_policy(raw,expected);found=0
    for node in ast.walk(tree):
        if isinstance(node,ast.Try) and node.finalbody:
            for i,n in enumerate(node.body):
                if isinstance(n,ast.ImportFrom) and n.module=='agent_harness.v2_payload_roundtrip':
                    if ast.unparse(node.body[i+1])!='replay(task, ctrl, out, capture)':raise ValueError('Payload actor boundary changed')
                    node.body[i:i+2]=ast.parse('__live_payload_entry__(task,ctrl,out,capture)').body;found+=1;break
    if found!=1:raise ValueError('Ambiguous complete live payload boundary')
    proof.update(one_native_scene_for_probe_and_main=True,original_expert_initial_grasp_and_transfer_removed=True)
    return ast.fix_missing_locations(tree),proof


def entry(task,ctrl,out,capture):
    from dataclasses import asdict
    from types import CodeType
    from .evaluation import CHECKPOINT_SHA,ContinuousScene
    from .live_native import snapshot,PredictorProcess
    from .live_session import LiveSession,serve
    from .probe_recorder import SealedProbeRecorder,bind_registered_capture_clocks
    from .v2_backend import IntentFrankaBackend,RobotControlProfile
    from .v2_runtime import IntentHarness
    from .v2_contract import controller_motion_limits
    from .physical_actuators import NativeSupportLatch,PhysicalActuators
    from .gripper_force import ForceSample
    from .inhand_score import jaw_forces
    from .payload_score import evaluate
    from .live_success import PayloadSuccess
    from .runtime import Journal
    from .sensors import NativeSensorPort
    lock=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['payload']
    contract=json.loads(Path('/live-contract.json').read_text())
    if contract['task']!='payload' or contract['source_id']!=lock['source_id'] or contract['checkpoint_sha256']!=CHECKPOINT_SHA:
        raise RuntimeError('Live payload source/predictor identity mismatch')
    manifest=json.loads(Path('/predictor-inputs/manifest.json').read_text());template=next(x for x in manifest['episodes'] if x['task']=='payload')
    protocols={a:{k:w[k] for k in ['protocol','relative_times_s']} for a,w in template['inputs'].items()}
    if contract.get('probe_mode')=='registered_fixed':
        import hashlib
        registered=json.loads(Path('/fixed-probe.json').read_text())
        grid_name='configs/payload-balance-atomic-grids-v1.json';grid_path=Path('/probe-source/payload')/grid_name
        if hashlib.sha256(grid_path.read_bytes()).hexdigest()!=registered['source_sha256'].get(grid_name):
            raise RuntimeError('Payload physical capture clock is not source-registered')
        protocols=bind_registered_capture_clocks(protocols,json.loads(grid_path.read_text()),ctrl.dt)
    profile=RobotControlProfile(pose_servo='integrated_twist',integrated_origin='hand',initial_reference='measured_on_first_track')
    devices=PhysicalActuators([NativeSupportLatch(task)])
    def forces():return ForceSample(tuple(jaw_forces(task.reaction_bridge.last)),task.step_count*ctrl.dt)
    backend=IntentFrankaBackend.from_task(task,control_profile=profile,physical_actuators=devices,jaw_force_callback=forces)
    log=Journal(out/'live-journal');limits=controller_motion_limits(lock,control_dt_s=backend.dt,max_episode_steps=int(task.settings['max_control_steps']),max_decisions=128)
    harness=IntentHarness(backend,limits=limits,journal=log,sensors=NativeSensorPort(task,out/'live-sensors',preview_max_side=contract.get('Agent_preview_max_side')))
    recorder=SealedProbeRecorder(task='payload',protocols=protocols,dt_s=backend.dt,state=backend.read,capture=NativeSensorPort(task,out/'live-probes/frames'),directory=out/'live-probes')
    scene=ContinuousScene(task,entities=lambda:(task.beam,[p.gelpad for p in task._tactile_manager.tactiles.values()]),sample=lambda:snapshot(task,backend))
    settings=task.settings
    goal=dict(task='payload',objective='Place and release the payload so the physical platform remains level and stable after its native support latch is disabled.',
        geometry={k:settings[k] for k in ['beam_size_m','deck_size_m','object_origin_xy_m','platform_center_xy_m','platform_height_m','platform_size_m','open_joint_m','transfer_clearance_m'] if k in settings},
        fixture_calibration=public_fixture_description(settings),
        table_z_m=float(task.cfg.uipc_sim.ground_height),original_score_rules=settings['score'],free_window_maximum_s=settings['episode_s'],minimum_free_observation_s=3.5,
        physical_devices=devices.catalog(),probe_timing=protocols,
        workflow='Execute the mass and COM sensor trials with public atoms in this scene, seal each and predict. Physically place and release, retreat clear, then explicitly disable support_latch. Preserve the original free-platform scoring hold; lifecycle calls do not move or reset anything.')
    assert capture.__name__=='capture' and Path(capture.__code__.co_filename).as_posix().endswith('/payload_balance/arm_worker.py')
    def comprehensions(code):
        result=[]
        for child in code.co_consts:
            if isinstance(child,CodeType):
                if child.co_name not in {'<listcomp>','<dictcomp>','<setcomp>','<genexpr>'}:raise RuntimeError('Unreviewed nested payload reader')
                result.extend([child,*comprehensions(child)])
        return result
    fixed=contract.get('probe_mode')=='registered_fixed';pool=None
    if fixed:
        from .fixed_payload_probe import build
        pool=build(task,backend,source='/probe-source/payload',manifest=json.loads(Path('/fixed-probe.json').read_text()),
                   directory=out/'fixed-probe-native',capture=NativeSensorPort(task,out/'fixed-probe-observations'))
        goal['workflow']='Call execute_probe(mass), then execute_probe(com). Their fixed grasp, excitation and real physical inter-probe handoff are encapsulated. After predict the environment automatically enables the main-task scorer in this same scene. Use the five public physical actions to place/release/retreat and disable support_latch. No main-stage declaration is needed; original free-platform scoring and termination are automatic.'
    goal['lifecycle']=dict(main_entry='automatic_after_prediction',success_authority='original_physical_environment',
        Agent_main_declaration_required=False,free_window_check_start_s=3.,check_period_s=.25,consecutive_valid_windows=3,
        maximum_free_window_s=float(settings['episode_s']))
    session=LiveSession(harness,scene,task_name='payload',public_goal=goal,recorder=recorder,predictor=PredictorProcess(out),
        read_only_callbacks=(capture,capture.__globals__['write']),read_only_code_objects=comprehensions(capture.__code__),policy_kind=contract['policy_kind'],
        fixed_probe_pool=pool,require_fixed_probe=fixed,auto_observe=contract.get('auto_observe_after_chunk',False),automatic_main=True,
        success_monitor=PayloadSuccess(task,out,source=Path(importlib.util.find_spec('payload_balance.model').origin).parents[1],
            source_sha256=lock['source_sha256']['payload_balance/model.py'],dt=backend.dt))
    native=task._step
    def sampled(*a,**kw):
        value=native(*a,**kw);recorder.after_native_step();return value
    task._step=sampled
    (out/'live-robot-capability.json').write_text(json.dumps(dict(profile=asdict(profile),native_drive=backend.native_drive_snapshot,devices=devices.catalog()),indent=2))
    try:outcome=serve(session,out/'live-mailbox',timeout_s=float(contract['wall_limit_s']))
    finally:task._step=native;scene.close();log.close()
    task.physics_file.flush();rows=[json.loads(line) for line in (out/'physics-trace-private.jsonl').open()]
    source=Path(importlib.util.find_spec('payload_balance.model').origin).parents[1]
    score=evaluate(rows,settings,task.origin,source=source,source_sha256=lock['source_sha256']['payload_balance/model.py'])
    free=[r for r in rows if not r['latch_enabled']]
    # The frozen source samples its unchanged score at .25s, from3s, and
    # requires three consecutive valid windows: the earliest exit is3.5s.
    # This is evaluator-only protocol evidence, never a control policy.
    raw=(source/'payload_balance/arm_worker.py').read_bytes()
    import hashlib
    if hashlib.sha256(raw).hexdigest()!=lock['source_sha256']['payload_balance/arm_worker.py']:raise RuntimeError('Payload horizon source mismatch')
    code=ast.unparse(ast.parse(raw))
    if not all(x in code for x in ['ctrl.hold(0.25)','elapsed >= 3.0','success_windows >= 3']):raise RuntimeError('Original payload horizon protocol changed')
    full=bool(free and session.main_start and free[0]['control_step']>session.main_start.control_step and
        free[-1]['control_step']==task.step_count and 3.5-1e-9<=len(free)*backend.dt<=settings['episode_s']+1e-9)
    score['original_live_free_window_protocol']=dict(passed=full,minimum_s=3.5,maximum_s=settings['episode_s'],actual_s=len(free)*backend.dt)
    score['success']=bool(score['success'] and full)
    goal_success=score['success'];score['success']=bool(goal_success and not outcome['failed'])
    score.update(original_goal_success=goal_success,live_agent_atoms=session.policy_kind=='live_agent',wall_outcome=outcome,
        continuous_scene_log=scene.transitions,independent_scoring_after_execution=True,full_native_QC_required=True,full_public_interface_qualification=False)
    for name in ['live-task-score.json','score-private.json']:(out/name).write_text(json.dumps(score,indent=2))


def main():
    native=runpy.run_module;called=[]
    def execute(module,init_globals=None,run_name=None,alter_sys=False):
        if module!='payload_balance.arm_worker':return native(module,init_globals=init_globals,run_name=run_name,alter_sys=alter_sys)
        if called:raise RuntimeError('Live payload cannot create a second probe/main scene')
        spec=importlib.util.find_spec(module);path=Path(spec.origin)
        lock=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['payload']
        tree,proof=source_tree(path.read_bytes(),lock['source_sha256']['payload_balance/arm_worker.py'])
        out=Path(os.environ['JOINT8_PIPELINE_OUTPUT']);out.mkdir(parents=True,exist_ok=True);(out/'live-source-boundary.json').write_text(json.dumps(proof,indent=2))
        scope=dict(init_globals or {},__name__=run_name or module,__file__=str(path),__package__=spec.parent,__spec__=spec,__live_payload_entry__=entry)
        called.append(str(path));exec(compile(tree,str(path),'exec'),scope);return scope
    runpy.run_module=execute
    try:native('deploy.main8_collect_runtime',run_name='__main__')
    finally:runpy.run_module=native
    if len(called)!=1:raise RuntimeError('Live payload setup did not execute exactly once')


if __name__=='__main__':main()
