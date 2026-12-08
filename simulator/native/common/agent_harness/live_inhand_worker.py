"""Continuous latest-hand scene: public probes, frozen prediction, live atoms.

This is a new environment port. It has no physical qualification until its
own native continuity, recording, scorer and exit receipts have been checked.
"""
import json
from pathlib import Path


def entry(task,ctrl,out,ref,save):
    from dataclasses import asdict,replace
    from .continuous_inhand import run_frozen_worker
    from .evaluation import ContinuousScene,CHECKPOINT_SHA
    from .gripper_force import ForceSample
    from .inhand_score import jaw_forces,evaluate
    from .live_native import snapshot,PredictorProcess
    from .live_session import LiveSession,serve
    from .pressure_force import PressureForceCapability
    from .probe_recorder import SealedProbeRecorder,RecipePhaseProbeRecorder
    from .runtime import Journal
    from .sensors import NativeSensorPort
    from .v2_backend import IntentFrankaBackend,RobotControlProfile
    from .v2_contract import controller_motion_limits
    from .v2_runtime import IntentHarness
    from deploy.main8_collect_recording import capture_n0_baseline
    lock=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['inhand']
    contract=json.loads(Path('/live-contract.json').read_text())
    if contract['task']!='inhand' or contract['source_id']!=lock['source_id'] or contract['checkpoint_sha256']!=CHECKPOINT_SHA:
        raise RuntimeError('Live scene, predictor or current controller identity mismatch')
    manifest=json.loads(Path('/predictor-inputs/manifest.json').read_text())
    template=next(r for r in manifest['episodes'] if r['task']=='inhand')
    protocols={atom:{k:window[k] for k in ['protocol','relative_times_s']} for atom,window in template['inputs'].items()}
    pressure=PressureForceCapability(**lock['pressure_force_capability'])
    profile=RobotControlProfile(pose_servo='integrated_twist',integrated_origin='hand',initial_reference='measured_on_first_track')
    def forces():return ForceSample(tuple(jaw_forces(task.reaction_bridge.last)),task.step_count*ctrl.dt)
    backend=IntentFrankaBackend.from_task(task,control_profile=profile,pressure_force_capability=pressure,jaw_force_callback=forces)
    for field,expected in [('stiffness',100000.),('damping',1000.),('effort_limits',50.)]:
        if any(abs(backend.native_drive_snapshot[field][i]-expected)>1e-8 for i in backend.finger_ids):
            raise RuntimeError('Latest hand finite physical drive differs from admitted profile')
    initial=task.step_count;baseline=False;native_step=task._step
    log=Journal(out/'live-journal')
    limits=controller_motion_limits(lock,control_dt_s=backend.dt,
        max_episode_steps=int(task.settings['max_control_steps']),max_decisions=128)
    harness=IntentHarness(backend,limits=limits,journal=log,sensors=NativeSensorPort(task,out/'live-sensors',preview_max_side=contract.get('Agent_preview_max_side')))
    fixed=contract.get('probe_mode')=='registered_fixed'
    phase_recipes={}
    if fixed:
        import hashlib
        from .fixed_com_probe import selected
        probe_manifest=json.loads(Path('/fixed-probe.json').read_text())
        selection_path=Path('/probe-source/inhand/friction/dataset.py');selection_raw=selection_path.read_bytes()
        expected=probe_manifest['source_sha256']['friction/dataset.py']
        if hashlib.sha256(selection_raw).hexdigest()!=expected:raise RuntimeError('Original phase selector changed')
        import numpy as np
        namespace=dict(np=np)
        exec(compile(selected(selection_raw,functions=['probe_indices']),str(selection_path),'exec'),namespace)
        phase_recipes={'friction':dict(phase=lambda:task.active_controller.phase,
            capture_due=lambda:task.step_count%6==0,select=namespace['probe_indices'],source_sha256=expected)}
        (out/'probe-physical-context.json').write_text(json.dumps(dict(gravity_consistency=task.gravity_private,
            sensor_only_source_selection=True,registered_probe_capture_hz=20.,native_control_hz=120.,
            new_fixture_added=False,used_for_control=False),indent=2))
    recorder=(RecipePhaseProbeRecorder if fixed else SealedProbeRecorder)(**(dict(phase_recipes=phase_recipes) if fixed else {}),task='inhand',protocols=protocols,dt_s=backend.dt,state=backend.read,
        capture=NativeSensorPort(task,out/'live-probes/frames'),directory=out/'live-probes')
    scene=ContinuousScene(task,entities=lambda:(task.beam,[p.gelpad for p in task._tactile_manager.tactiles.values()]),
                          sample=lambda:snapshot(task,backend))
    goal=dict(task='inhand',target_angle_deg=ref['target_angle_deg'],score=ref['score'],
        maximum_main_s=ref['episode_s'],minimum_main_score_s=ref['rotate_start_s']+ref['score']['hold_s'],
        fixed_design_mass_kg=.2,object_size_m=task.settings['object_size_m'],
        object_design_origin_xy_m=task.settings['object_origin_xy_m'],
        table_z_m=float(task.cfg.uipc_sim.ground_height),main_grip_x_local_m=ref['grip_x_m'],
        main_grip_height_m=ref['grip_height_m'],main_force_limit_per_jaw_n=50.,
        preparation_force_limit_per_jaw_n=limits.max_gripper_force_per_jaw_n,
        probe_timing=protocols,
        probe_physics='current admitted main scene and native drive; Agent selects probe intents; training-probe equivalence not assumed',
        workflow='Unloaded HOLD .1s; friction trial, physically release/recover, COM trial, predict; physically regrasp/lift and reduce force to50N; begin_main. All robot movement uses public atoms. No resets.')
    pool=None
    if fixed:
        import importlib.util
        from .fixed_inhand_probe import build,calibrated_support_proof
        native_root=Path(importlib.util.find_spec('inhand_pivot.probe_task').origin).parents[1]
        proof=calibrated_support_proof((native_root/'inhand_pivot/soft_main_worker.py').read_bytes(),
            lock['source_sha256']['inhand_pivot/soft_main_worker.py'],(native_root/'inhand_pivot/probe_task.py').read_bytes(),
            lock['source_sha256']['inhand_pivot/probe_task.py'])
        (out/'existing-calibrated-support-proof.json').write_text(json.dumps(proof,indent=2))
        pool=build(task,backend,source='/probe-source/inhand',manifest=json.loads(Path('/fixed-probe.json').read_text()),
            directory=out/'fixed-probe-native',capture=lambda:recorder.capture_recipe(force=True))
        goal['probe_physics']='Original existing calibrated support and published finite dual-PD probe, same task/body/gels; unknown material remains hidden.'
        goal['workflow']='Unloaded HOLD.1s, execute_probe(friction), execute_probe(com), predict. Each complete trial encapsulates alignment, grasp, excitation, release and real sensing. Recover the main off-centre grasp through physical atoms, lift and reduce force to50N, then begin_main and rotate. No reset or added fixture.'
    from .live_success import InhandSuccess
    import importlib.util
    goal['angle_convention']=dict(object_axis_local=[1,0,0],projection_plane='world XZ',
        positive_world_rotation_axis=[0,1,0],angle_definition='atan2(-object_axis_world_z, object_axis_world_x)',
        frame='world',units='degrees',zero_direction='world +X',
        TCP_increment_example='TRACK_TCP delta_rotation_rad=[0,+angle_radians,0], frame=world. Prefer rotation vectors; executor constructs quaternions.',
        initial_angle_warning='The bar may have a nonzero angle after preparation. Use visible bar orientation to command the remaining angle; TCP rotation is not the absolute object angle.')
    goal['completion_authority']='Environment checks original physical conditions each native main interval and terminates immediately on success; do not declare DONE.'
    session=LiveSession(harness,scene,task_name='inhand',public_goal=goal,recorder=recorder,
                        predictor=PredictorProcess(out),main_force_limit_n=50.,policy_kind=contract['policy_kind'],
                        fixed_probe_pool=pool,require_fixed_probe=fixed,auto_observe=contract.get('auto_observe_after_chunk',False),
                        success_monitor=InhandSuccess(task,out,source=Path(importlib.util.find_spec('inhand_pivot.model').origin).parents[1],
                            source_hashes=lock['source_sha256'],settings=ref,initial_step=initial,dt=backend.dt))
    begin_main=session.begin_main
    def bounded_main():
        result=begin_main()
        maximum=round(ref['episode_s']/backend.dt)+(backend.read().control_step-harness.initial_step)
        harness.limits=replace(harness.limits,max_episode_steps=min(harness.limits.max_episode_steps,maximum))
        return result
    session.begin_main=bounded_main
    def sampled(*args,**kwargs):
        nonlocal baseline
        result=native_step(*args,**kwargs)
        if task.step_count-initial==12:
            baseline=bool(capture_n0_baseline(task,out))
            if not baseline:raise RuntimeError('Agent did not preserve a genuine unloaded initial tactile baseline')
        recorder.after_native_step()
        return result
    task._step=sampled
    (out/'live-robot-capability.json').write_text(json.dumps(dict(profile=asdict(profile),pressure=asdict(pressure),
        source_id=lock['source_id'],native_initial=backend.native_drive_snapshot,
        task_scene_reconstruction_between_probe_and_main=False),indent=2))
    try:
        outcome=serve(session,out/'live-mailbox',timeout_s=float(contract['wall_limit_s']))
    finally:
        task._step=native_step;scene.close();log.close()
    task.physics_file.flush()
    rows=[json.loads(l) for l in (out/'physics-trace-private.jsonl').open()]
    if session.main_start is None:
        score=dict(success=False,checks=dict(full_duration=False),reason='No live main evaluation window')
    else:
        start=session.main_start.control_step-initial;ticks=task.step_count-session.main_start.control_step
        score=evaluate(rows,initial_step=initial,main_start_tick=start,main_ticks=ticks,
            origin=list(session.main_start.tcp_wxyz[:3]),settings=ref,
            ground_height=float(task.cfg.uipc_sim.ground_height),
            source=Path(__import__('importlib.util',fromlist=['find_spec']).find_spec('inhand_pivot.model').origin).parents[1],
            source_hashes=lock['source_sha256'])
        minimum=round((ref['rotate_start_s']+ref['score']['hold_s'])/backend.dt)
        if not minimum<=ticks<=round(ref['episode_s']/backend.dt):
            score['checks']['full_duration']=False;score['success']=False
        score.setdefault('independent_score_window',{})['source']='explicit live begin_main through native termination; original early-horizon numerical score'
    native_goal=bool(score['success'])
    from .inhand_preparation_score import evaluate_live
    import importlib.util
    proprio=[r['record']['measured'] for r in map(json.loads,(out/'live-journal/events.jsonl').open()) if r['record']['kind']=='executed_tick']
    preparation=evaluate_live(rows,proprio,session.executions,scene.transitions,initial_step=initial,
        main_start_step=session.main_start.control_step if session.main_start else None,
        source=Path(importlib.util.find_spec('inhand_pivot.model').origin).parents[1],source_hashes=lock['source_sha256'],
        finger_ids=backend.finger_ids,dt=backend.dt)
    score['success']=native_goal and not outcome['failed']
    score.update(native_goal_success=native_goal,live_agent_atoms=session.policy_kind=='live_agent',
        continuous_scene_log=scene.transitions,unloaded_native_baseline=baseline,
        preparation_independent_QC_pending=False,preparation_readback=preparation,full_public_interface_qualification=False,
        task_success_not_a_QC_pass=True,wall_outcome=outcome)
    for name in ['live-task-score.json','result.json']:(out/name).write_text(json.dumps(score,indent=2))
    save()
    from vla_data.n0_vtla import UPSTREAM_COMMIT
    (out/'n0-summary.json').write_text(json.dumps(dict(native_sensor_frames=json.loads((out/'vla/recording.json').read_text())['sensor_frames'],
        upstream_commit=UPSTREAM_COMMIT,canonical_input_api='vla_data.n0_vtla.canonical_sample',
        raw_native_archives_ready=True,materialized_export_on_GPU=False,requires_CPU_quality_check=True)))
    (out/'status.json').write_text(json.dumps(dict(state='complete',goal_success=score['success'],
        role='isolated continuous live Agent; original preparation and full native QC required separately')))


def main():
    from .continuous_inhand import run_frozen_worker
    import os
    out=Path(os.environ['JOINT8_PIPELINE_OUTPUT']);out.mkdir(parents=True,exist_ok=True)
    run_frozen_worker(entry,proof_path=out/'live-source-boundary.json')


if __name__=='__main__':main()
