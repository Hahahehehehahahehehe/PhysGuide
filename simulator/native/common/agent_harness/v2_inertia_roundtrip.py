"""Frozen inertia scene, complete teacher boundary and independent scorer.

The actor remains blocked until the source's phase-driven robot boundary is
replaced with qualified, intent-driven control. No energy gate runs in actor
mode. Scene reset and native finally/recording stay in the frozen worker.
"""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import runpy

_ACTIVE_TASK=None


def score_free_stop(rows,settings,*,first_native_step,decimation,control_dt):
    """Original all-native-samples quiet/stopped predicate and final angle.

    Evaluation start belongs to the independent scorer, never to the robot
    driver. Require the entire authorized native window, with no dropped tail.
    """
    from .geometry import norm
    selected=[r for r in rows if r['step']>=first_native_step]
    if not selected or decimation<1 or len(selected)%decimation:
        raise ValueError('Incomplete inertia free-stop window')
    if [r['step'] for r in selected]!=list(range(first_native_step,first_native_step+len(selected))):
        raise ValueError('Native inertia scoring clock discontinuity')
    stable=0;quiet=False;stopped=False
    for i in range(0,len(selected),decimation):
        interval=selected[i:i+decimation]
        quiet=all(max(norm(r['contact']['handle_force_world_n']),
            *(norm(p['contact_force_world_N']) for p in r['contact']['fingers'].values()))<settings['release_force_threshold_n'] for r in interval)
        stopped=all(abs(r['omega_rad_s'])<=settings['settled_speed_rad_s'] for r in interval)
        stable=stable+1 if quiet and stopped else 0
    angle=math.degrees(selected[-1]['theta_rad']);complete=stable*control_dt>=settings['settled_duration_s']
    return dict(full_flow_complete=complete,target_success=bool(complete and abs(angle-settings['target_angle_deg'])<=settings['target_half_width_deg']),
        final_angle_deg=angle,stopped_without_handle_contact=quiet and stopped,
        stable_control_intervals=stable,stable_duration_s=stable*control_dt,
        first_native_step=first_native_step,native_samples=len(selected),original_predicates_unchanged=True)


def handoff(original_policy,task,ctrl,out,outcome,s):
    global _ACTIVE_TASK
    _ACTIVE_TASK=task
    if os.environ['AGENT_HARNESS_STAGE']=='smoke' and os.environ.get('AGENT_HARNESS_SMOKE_PURPOSE')=='stop':
        from .stop_qualification import inertia_stop
        return inertia_stop(task,ctrl,out)
    if os.environ['AGENT_HARNESS_STAGE']!='teacher':
        raise RuntimeError('Inertia actor blocked: qualify pure native boundary and intent-driven grip/servo capability first')
    from .teacher_intents import observe_friction_teacher,compile_tcp_intents
    from .v2_contract import MotionLimits
    out=Path(out)
    # The latest frozen native-arm boundary selects this physical force goal
    # by phase. Decode it only while observing the teacher; never ship a phase
    # selector, GT inertia, energy forecast or motor reference to the actor.
    aperture=[2.*ctrl.finger_reference]
    def finger_selected(*args,**kwargs):aperture[0]=2.*ctrl.finger_reference
    def grip_reader(controller):
        if controller.phase in {'grasp_handle','accelerate','probe_turn','return_zero'}:
            return dict(gripper_force_per_jaw_n=float(s['grasp_target_normal_force_n']))
        return dict(gripper_width_m=aperture[0])
    close=observe_friction_teacher(task,ctrl,out/'public-teacher',track_has_velocity_intent=True,
        class_methods=True,grip_reader=grip_reader,extra_method_observers={'finger':finger_selected})
    close_native_audit=None
    if os.environ.get('AGENT_HARNESS_NATIVE_REFERENCE_DEBUG')=='1':
        from .native_arm_audit import install
        close_native_audit=install(ctrl,out)
    completed=False
    try:
        result=original_policy();completed=True
        return result
    finally:
        if close_native_audit:close_native_audit()
        rows,initial,actual=close()
        role=dict(complete_frozen_main_policy_called_once=True,class_level_passive_before_IK_tap=True,
            measured_aperture_not_substituted_for_grip_intent=True,
            physical_grip_goal_source='reviewed native-arm force selector / pre-physics Cartesian finger reference',
            energy_release_policy_remains_teacher_only=True,teacher_completed=completed,
            native_intervals=len(rows)-1,observations=len(actual))
        (out/'teacher-intent-provenance.json').write_text(json.dumps(role,indent=2))
        if completed:
            free=[r for r in task.physics_trace if r['phase']=='free_stop']
            score=score_free_stop(task.physics_trace,s,first_native_step=free[0]['step'],
                decimation=task.cfg.decimation,control_dt=ctrl.dt)
            score['matches_original_outcome']=all(score[k]==result[k] for k in ['full_flow_complete','target_success','final_angle_deg','stopped_without_handle_contact'])
            (out/'teacher-independent-task-score.json').write_text(json.dumps(score,indent=2))
            if not score['matches_original_outcome']:raise RuntimeError('Independent inertia score disagrees with frozen teacher')
        # Preserve complete raw intents even if the public representation has
        # a gap. Export failure must not overwrite the native teacher outcome.
        try:
            payload=compile_tcp_intents(rows,initial,MotionLimits())
            (out/'teacher-public-actions.json').write_text(json.dumps(payload))
        except Exception as error:
            (out/'teacher-public-export-error.json').write_text(json.dumps(dict(error=str(error),physical_teacher_outcome_unchanged=True)))


def main():
    from .source_region import wrap_policy_region
    from isaaclab.app import AppLauncher
    launcher_init=AppLauncher.__init__;applications=[]
    def remember_application(launcher,*args,**kwargs):
        result=launcher_init(launcher,*args,**kwargs)
        applications.append(launcher.app)
        return result
    AppLauncher.__init__=remember_application
    lock=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())
    expected=lock['tasks']['inertia']['source_sha256']['inertia_turntable/arm_worker.py']
    online_mode=os.environ['AGENT_HARNESS_STAGE']=='online_expert'
    public_mode=(os.environ['AGENT_HARNESS_STAGE'] in {'replay','online_expert'} or
        os.environ['AGENT_HARNESS_STAGE']=='smoke' and os.environ.get('AGENT_HARNESS_SMOKE_PURPOSE')=='native_cleanup')
    if public_mode:
        from .inertia_public_port import load_overlay
        load_overlay(lock['tasks']['inertia'])
    original=runpy.run_module
    def intercepted(module,*args,**kwargs):
        if module!='inertia_turntable.arm_worker':return original(module,*args,**kwargs)
        if args or kwargs!={'run_name':'__main__'}:raise RuntimeError('Unreviewed inertia module invocation')
        spec=importlib.util.find_spec(module);path=Path(spec.origin);raw=path.read_bytes()
        if online_mode:
            tree,proof=wrap_policy_region(raw,expected_sha256=expected,function='run',
                boundary_module='agent_harness.inertia_online_policy',arguments=('task','ctrl','out','outcome','s'),
                required_calls=('ctrl.finger','calibrate','admittance','ctrl.track','snapshot'))
            proof.update(explicit_online_expert_strategy_outside_executor=True,
                physical_task_policy_callback_forbidden=True,ordinary_Agent_GT_access=False)
        elif public_mode:
            from .inertia_public_port import replace_policy
            tree,proof=replace_policy(raw,expected)
        else:
            tree,proof=wrap_policy_region(raw,expected_sha256=expected,function='run',
                boundary_module='agent_harness.v2_inertia_roundtrip',arguments=('task','ctrl','out','outcome','s'),
                required_calls=('ctrl.finger','calibrate','admittance','ctrl.track','snapshot'))
        out=Path(os.environ['JOINT8_PIPELINE_OUTPUT']);out.mkdir(parents=True,exist_ok=True)
        proof.update(physics_source_file_unchanged=True,worker_path=str(path),worker_file_sha256=hashlib.sha256(raw).hexdigest())
        (out/'public-v2-source-boundary.json').write_text(json.dumps(proof,indent=2))
        scope=dict(__name__='__main__',__file__=str(path),__package__=spec.parent,__spec__=spec)
        exec(compile(tree,str(path),'exec'),scope)
        return scope
    runpy.run_module=intercepted
    try:original('deploy.main8_collect_runtime',run_name='__main__')
    finally:
        runpy.run_module=original
        # -m executes this entry as __main__, while the injected handoff is
        # imported under its package name. Read the actual boundary registry.
        import sys
        boundary=sys.modules.get('agent_harness.v2_inertia_roundtrip')
        active_task=getattr(boundary,'_ACTIVE_TASK',None)
        if active_task is not None:
            # The resident worker deliberately omits task/app teardown. This
            # standalone port owns native resource cleanup, after the frozen
            # finally has saved and closed recording. Do not repeat completed
            # physics solely to turn a shutdown failure into a green marker.
            task=active_task
            if task.record_physics or not task.physics_file.closed:
                raise RuntimeError('Native recording still open before standalone cleanup')
            before=(task.step_count,task.physics_substep_count)
            task.close()
            if before!=(task.step_count,task.physics_substep_count):
                raise RuntimeError('Standalone native cleanup advanced physics')
            (Path(task.output_dir)/'public-v2-native-task-cleanup.json').write_text(json.dumps(dict(
                native_task_close_returned=True,physics_advanced=False,
                parent_exit_still_requires_external_verification=True),indent=2))
        # The frozen worker deliberately leaves app.close empty for a
        # resident process. This isolated entry owns its captured application;
        # close it after the unchanged worker finally and native task close.
        for application in applications:application.close()
        if active_task is not None:
            if before!=(active_task.step_count,active_task.physics_substep_count):
                raise RuntimeError('Standalone application cleanup advanced physics')
            (Path(active_task.output_dir)/'public-v2-application-cleanup.json').write_text(json.dumps(dict(
                application_close_returned=True,physics_advanced=False,parent_exit_requires_external_verification=True),indent=2))


if __name__=='__main__':main()
