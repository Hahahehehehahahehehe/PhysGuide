"""Continuous learned-predictor Agent ports for friction and mass collision.

Only the exact published probe is a macro. Every main motion is submitted
through the ordinary public atoms; original numerical scores stay private.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import runpy


def source_tree(raw,expected_sha):
    import ast
    if hashlib.sha256(raw).hexdigest()!=expected_sha:raise ValueError('Current slider worker source changed')
    tree=ast.parse(raw)
    if not any(isinstance(n,ast.FunctionDef) and n.name=='main' for n in tree.body):raise ValueError('Missing native setup/cleanup owner')
    return tree,dict(source_sha256=expected_sha,original_worker_setup_and_finally_preserved=True,
        original_interactive_policy_replaced_by_live_entry=True,GT_controller_or_main_macro_called=False)


def entry(task,ctrl,out,save,capture,*,kind,trace,settings,ground,physics=None):
    import numpy as np
    from .evaluation import CHECKPOINT_SHA,ContinuousScene
    from .live_native import snapshot,PredictorProcess
    from .live_session import LiveSession,serve
    from .source_probe_recorder import SourceProbeRecorder
    from .fixed_probe_pool import FixedProbePool
    from .runtime import Journal
    from .sensors import NativeSensorPort
    from .v2_backend import IntentFrankaBackend,ApertureDriveCapability
    from .v2_contract import controller_motion_limits
    from .v2_runtime import IntentHarness
    from .gripper_force import ForceSample
    out=Path(out);frozen=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks'][kind]
    worker_file='friction/worker.py' if kind=='friction' else 'mass_collision/worker.py'
    (out/'live-source-boundary.json').write_text(json.dumps(dict(source_sha256=frozen['source_sha256'][worker_file],
        source_id=frozen['source_id'],original_worker_setup_and_finally_preserved=True,
        native_interactive_entry_replaced=True,private_main_strategy_called=False,continuous_reset_count=1),indent=2))
    contract=json.loads(Path('/live-contract.json').read_text())
    assert contract['task']==kind and contract['source_id']==frozen['source_id'] and contract['checkpoint_sha256']==CHECKPOINT_SHA
    source=Path(importlib.util.find_spec('friction.actions' if kind=='friction' else 'mass_collision.actions').origin).parents[1]
    def forces():
        pads=list(task.reaction_bridge.last.values());values=[0.,0.]
        if len(pads)==2:
            axis=np.asarray(pads[1]['body_position_world_m'])-pads[0]['body_position_world_m'];axis/=max(np.linalg.norm(axis),1e-12)
            values=[float(abs(np.dot(p['contact_force_world_N'],axis))) for p in pads]
        return ForceSample(tuple(values),task.step_count*ctrl.dt)
    if kind=='mass':
        from .mass_control_capability import physical_profile,bind_native_rate_drive
        rate,native_drive=bind_native_rate_drive(task,frozen['source_sha256'])
        backend=IntentFrankaBackend.from_task(task,jaw_force_callback=forces,
            aperture_drive=ApertureDriveCapability(stiffness_n_m=(2000.,0.),damping_ns_m=(100.,0.),effort_limits_n=(200.,0.)),
            control_profile=physical_profile(),rate_reference_callback=rate)
        backend.native_reference_dt_s=backend.dt
        from mass_collision.actions import probe
        from mass_collision.observations import probe_indices
        selector=lambda p,t,n:probe_indices(p,t,n)
        body=task.striker;module='mass_collision';worker='mass_collision/worker.py'
    else:
        backend=IntentFrankaBackend.from_task(task,jaw_force_callback=forces)
        from friction.actions import probe
        from friction.dataset import probe_indices
        selector=lambda p,t,n:probe_indices(p,n)
        body=task.slider;module='friction';worker='friction/worker.py'
    for name in [module+'/actions.py',worker]:
        assert hashlib.sha256((source/name).read_bytes()).hexdigest()==frozen['source_sha256'][name]
    recorder=SourceProbeRecorder(task=kind,atom=kind,state=backend.read,archive=out/'sensors.npz',save=save,
        selector=selector,directory=out/'live-probes',source_sha256={n:frozen['source_sha256'][n] for n in [module+'/actions.py',worker]},strict_trial_start=Path('/fixed-probe.json').exists())
    registration=dict(task=kind,atom=kind,source=str(source),source_id=frozen['source_id'],
        source_sha256={module+'/actions.py':frozen['source_sha256'][module+'/actions.py']},
        recipe_id='original-'+kind+'-single-scene-probe',reads_GT=False,resets_scene=False)
    def run_probe():
        if kind=='friction':probe(task,ctrl,capture)
        else:probe(task,ctrl);capture(task,True)
        save()
        # Original physical quality is evaluated independently. No unknown
        # property or audit measurement changes any probe command.
        if kind=='friction':
            from friction.validation import assess_probe
            quality=assess_probe(trace,settings,ground)
        else:
            from mass_collision.contracts import audit_probe
            quality=audit_probe(trace,physics['bodies']['striker']['mass_kg'],ground)
        (out/'probe-quality-private.json').write_text(json.dumps(quality,indent=2))
        if not quality['valid']:raise RuntimeError('Original physical trial quality failed; preserve this attempt')
        ctrl.phase='public_main';return dict(completed=True)
    pool=FixedProbePool(task=kind,registrations={kind:registration},runners={kind:run_probe})
    if Path('/fixed-probe.json').exists():
        from .fixed_slider_probe import build
        matched=json.loads(Path('/fixed-probe.json').read_text())
        if 'sampling_grid' in matched:
            from .source_probe_recorder import registered_grid_selector
            recorder.selector=registered_grid_selector(matched['sampling_grid'],first_capture_s=.05)
        def finish_registered_probe():
            nonlocal backend
            save()
            if kind=='friction':
                from friction.validation import assess_probe
                verdict=assess_probe(trace,settings,ground)
                backend=IntentFrankaBackend.from_task(task,jaw_force_callback=forces)
            else:
                from mass_collision.contracts import audit_probe
                verdict=audit_probe(trace,physics['bodies']['striker']['mass_kg'],ground)
                rate,_=bind_native_rate_drive(task,frozen['source_sha256'])
                backend=IntentFrankaBackend.from_task(task,jaw_force_callback=forces,
                    aperture_drive=ApertureDriveCapability(stiffness_n_m=(2000.,0.),damping_ns_m=(100.,0.),effort_limits_n=(200.,0.)),
                    control_profile=physical_profile(),rate_reference_callback=rate)
                backend.native_reference_dt_s=backend.dt
            (out/'probe-quality-private.json').write_text(json.dumps(verdict,indent=2))
            if not verdict['valid']:raise RuntimeError('Checkpoint-matched probe failed original physical quality')
            harness.backend=backend;recorder.state=backend.read
            # Restore only the source camera clock. Calling the main
            # recorder's cadence wrapper would restart its independent30Hz
            # N0 clock and omit a real boundary frame.
            from sim.cadence import CaptureClock
            task.capture_clock=CaptureClock(backend.dt,settings['capture_hz'],task.step_count)
            task.regular_capture_step=None
        pool=build(task,backend,ctrl,kind=kind,manifest=matched,directory=out/'fixed-probe-native',capture=capture,after_probe=finish_registered_probe)
    scene=ContinuousScene(task,entities=lambda:(body,[p.gelpad for p in task._tactile_manager.tactiles.values()]),sample=lambda:snapshot(task,backend,entity=body))
    public=json.loads((out/'public.json').read_text())
    if kind=='friction':public={k:public[k] for k in ['task','target_interval_x_m','launch_workspace_x_max_m','launch_fixture'] if k in public}
    else:
        from mass_collision.interactive import public_fixture_settings,PUBLIC_RELEASE_SETTINGS
        public=public_fixture_settings(settings)
        public['release_control']={k:settings['release_control'][k] for k in PUBLIC_RELEASE_SETTINGS if k in settings['release_control']}
        if 'curling' in settings:public['curling']={k:v for k,v in settings['curling'].items() if k not in {'striker_mass_kg'}}
        public['fixed_target_mass_kg']=physics['task_environment_conditions']['target_mass_kg']
        public['known_table_friction']=physics['task_environment_conditions'].get('striker_table_friction_coefficient')
        from .task_goal_contracts import mass_collision_response
        public['collision_response']=mass_collision_response(settings)
    goal=dict(task=kind,objective='Release the sliding body and let it stop inside the marked target.' if kind=='friction' else 'Launch the striker so the entire target stone rests inside the designated house ring.',
        geometry=public,probe_pool=pool.catalog(),workflow='execute_probe('+kind+'), predict, then control the same physical scene with public atoms. Main scoring starts automatically after prediction.',
        table_z_m=ground,stable_duration_s=settings['stable_duration_s'])
    if kind=='mass':
        from .task_goal_contracts import mass_success_rules
        goal['original_success_rules']=mass_success_rules(settings)
    callbacks=[capture]
    if kind=='mass':
        closure={n:c.cell_contents for n,c in zip(capture.__code__.co_freevars,capture.__closure__ or ())}
        callbacks.extend([capture.__globals__['write'],closure['save_trace']])
    log=Journal(out/'live-journal');harness=IntentHarness(backend,limits=controller_motion_limits(frozen,control_dt_s=backend.dt,
        max_episode_steps=int(settings['max_control_steps'])-(task.step_count-ctrl.initial_step),max_decisions=128),journal=log,
        sensors=NativeSensorPort(task,out/'live-sensors',preview_max_side=512))
    score=None;stable=0.;previous=body.get_pose().p.copy();main_rows=[]
    session=LiveSession(harness,scene,task_name=kind,public_goal=goal,recorder=recorder,predictor=PredictorProcess(out),
        policy_kind=contract['policy_kind'],read_only_callbacks=tuple(callbacks),fixed_probe_pool=pool,require_fixed_probe=True,
        auto_observe=True,automatic_main=True)
    native=task._step;trace_position=None
    def sampled(*a,**kw):
        nonlocal score,stable,previous,trace_position
        if session.scene.stage=='main' and trace_position is None:trace_position=len(trace)
        result=native(*a,**kw)
        if session.scene.stage=='main':
            if kind=='friction':
                from friction.contracts import score_resting_slider
                position=body.get_pose().p.copy();velocity=(position-previous)/backend.dt;previous=position
                stable=stable+backend.dt if np.linalg.norm(velocity)<=settings['stable_speed_m_s'] else 0.
                score=score_resting_slider(position,velocity,target_x=settings['target_x_m'],half_width=settings['target_half_width_m'],
                    lane_half_width=settings['lane_half_width_m'],stable_for_s=stable,stable_duration_s=settings['stable_duration_s'],stable_speed=settings['stable_speed_m_s'])
            else:
                for row in trace[trace_position:]:
                    if not main_rows or row['physics_substep']>main_rows[-1]['physics_substep']:main_rows.append(dict(row))
                trace_position=len(trace)
                if main_rows:
                    from .mass_evaluation import physical_scoring_rows
                    from mass_collision.contracts import score as original_score
                    score=original_score(physical_scoring_rows(main_rows,settings),settings,ground)
        else:previous=body.get_pose().p.copy()
        return result
    def terminal():
        if scene.stage!='main' or not score:return None
        if score['success']:return dict(success=True,protocol='original-'+kind+'-live-goal',no_additional_physics=True)
        if kind=='mass':
            from .mass_evaluation import irreversible_failure
            reason=irreversible_failure(score)
            if reason:return dict(success=False,terminated=True,termination_reason=reason,original_predicates_unchanged=True)
        return None
    harness.environment_success_check=terminal
    task._step=sampled
    try:outcome=serve(session,out/'live-mailbox',timeout_s=float(contract['wall_limit_s']))
    finally:task._step=native;scene.close();log.close()
    capture(task,True);save()
    if kind=='mass' and trace_position is not None:
        for row in trace[trace_position:]:
            if not main_rows or row['physics_substep']>main_rows[-1]['physics_substep']:main_rows.append(dict(row))
        if main_rows:
            from .mass_evaluation import physical_scoring_rows
            from mass_collision.contracts import score as original_score
            main_rows=physical_scoring_rows(main_rows,settings)
            score=original_score(main_rows,settings,ground)
    verdict=dict(score or dict(success=False,reason='No complete independent main score'))
    verdict.update(original_goal_success=bool(verdict['success']),success=bool(verdict['success'] and not outcome['failed']),
        live_agent_atoms=session.policy_kind=='live_agent',wall_outcome=outcome,continuous_scene_log=scene.transitions,
        original_numerical_score_unchanged=True,full_native_QC_required=True)
    for name in ['live-task-score.json','score-private.json']:(out/name).write_text(json.dumps(verdict,indent=2))
    if kind=='mass':(out/'live-independent-score-trace.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in main_rows))
    return dict(success=verdict['success'],task_success_tested=True,is_agent_evaluation=session.policy_kind=='live_agent',
        completed_probe=bool(session.windows),ground_truth_supplied_to_agent=False,predictor_bypassed=False)


def main(kind):
    import os
    import deploy.main8_fast_expert_mailbox as mailbox
    mailbox.start=lambda *a,**kw:None
    from isaaclab.app import AppLauncher
    original=AppLauncher.__init__
    def initialized(app,*a,**kw):
        value=original(app,*a,**kw)
        if kind=='friction':
            import friction.interactive as interface
            interface.serve=lambda task,ctrl,out,save,capture,writer,checkpoint,trace,*a,**kw:entry(task,ctrl,out,save,capture,kind=kind,trace=trace,settings=task.settings,ground=float(task.cfg.uipc_sim.ground_height))
        else:
            import mass_collision.interactive as interface
            interface.run_gt_session=lambda task,ctrl,physics,settings,out,*,capture,save,trace,ground,**kw:entry(task,ctrl,out,save,capture,kind=kind,trace=trace,settings=settings,ground=ground,physics=physics)
        return value
    AppLauncher.__init__=initialized
    runpy.run_module('deploy.main8_collect_runtime',run_name='__main__')
