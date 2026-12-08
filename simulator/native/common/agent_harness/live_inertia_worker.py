"""Same-scene registered torsional probe, learned estimate, public Agent.

The source prefix contains the fixed probe only. The acceleration/energy/GT
release policy is removed, rather than passed as a callable to the actor.
"""
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import runpy


def source_tree(raw,expected_sha):
    if hashlib.sha256(raw).hexdigest()!=expected_sha:raise ValueError('Latest inertia worker changed')
    tree=ast.parse(raw);worker=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    region=next(n for n in worker.body if isinstance(n,ast.Try) and n.finalbody)
    stop=next(i for i,n in enumerate(region.body) if isinstance(n,ast.If) and ast.unparse(n.test)=='a.agent_gt')
    prefix=region.body[:stop];old_finally=ast.dump(ast.Module(body=region.finalbody,type_ignores=[]))
    class FixedProbe(ast.NodeTransformer):
        def visit_If(self,node):
            condition=ast.unparse(node.test)
            if condition.startswith('a.mode =='):return []
            if condition=="os.environ.get('JOINT8_GT_MAIN_ONLY') != '1'":return node.body
            return self.generic_visit(node)
        def visit_ImportFrom(self,node):
            if node.module=='deploy.joint8_softgel_inertia_admittance':
                return ast.ImportFrom(module='agent_harness.live_inertia_worker',names=[ast.alias(name='probe_admittance',asname='admittance')],level=0)
            return node
    selected=[]
    for statement in prefix:
        result=FixedProbe().visit(statement)
        if result is not None:selected.extend(result if isinstance(result,list) else [result])
    prefix=ast.parse('''from agent_harness.fixed_inertia_probe import run
return run(task=task,controller=ctrl,settings=s,out=out,capture=capture,snapshot=snapshot,warn=warn,outcome=outcome)
''').body
    probe=ast.FunctionDef(name='_registered_physical_probe',args=ast.arguments(posonlyargs=[],args=[],kwonlyargs=[],kw_defaults=[],defaults=[]),
        body=[*prefix,*ast.parse("return {'completed': True}").body],decorator_list=[])
    region.body=[probe,*ast.parse('''from agent_harness.live_inertia_worker import entry
return entry(task=task,controller=ctrl,out=out,settings=s,capture=capture,save=save,outcome=outcome,probe_runner=_registered_physical_probe)
''').body]
    ast.fix_missing_locations(tree);assert ast.dump(ast.Module(body=region.finalbody,type_ignores=[]))==old_finally
    from .bounded_frame_archive import spool_inertia_frames
    tree,recording_proof=spool_inertia_frames(tree)
    return tree,dict(source_sha256=expected_sha,original_setup_and_finally_preserved=True,
        lossless_recording_revision=recording_proof,
        original_main_policy_prefix_retained_as_probe=False,frozen_checkpoint_acquisition_probe_called=True,
        GT_energy_acceleration_and_release_policy_removed=True,
        probe_admittance_specialized_at_speed_None_without_unused_unknown_inertia_read=True)


def probe_admittance(ctrl,settings,out):
    """Exact source's speed=None branch, without its unused GT inertia read."""
    import numpy as np
    from inertia_turntable.arm_control import handle_path
    task=ctrl.task;theta=float(task.rotor_angle);observed=float(task.pending_handle_torque[2])
    offset=float(np.clip(getattr(ctrl,'_softgel_torque_offset',0.)+.005*(0.-observed)*ctrl.dt,-.002,.002))
    ctrl._softgel_torque_offset=offset;ctrl.track(handle_path(settings,theta+offset)[0])


def stage_selection(phases,times,frames):
    import numpy as np
    quotas=[('open_baseline',1),('open_gripper',1),('approach_hover',1),('approach_handle',1),
        ('unloaded_tool_center_calibration',1),('unloaded_contact_preposition',1),('grasp_handle',4),('probe_turn',12),('return_zero',2)]
    if frames!=24:raise ValueError('The frozen common model has24 inertia slots')
    selected=[]
    for name,count in quotas:
        ids=np.flatnonzero(phases==name)
        if len(ids)<count:raise ValueError('Missing actual inertia probe phase: '+name)
        indices=[len(ids)//2] if count==1 else np.rint(np.linspace(0,len(ids)-1,count)).astype(int)
        if name=='open_baseline':indices=[0]
        selected.extend(ids[indices].tolist())
    return selected


def entry(*,task,controller,out,settings,capture,save,outcome,probe_runner):
    from .inertia_public_port import make_public_backend,read_only_callbacks
    from .v2_inertia_roundtrip import score_free_stop
    from .evaluation import ContinuousScene,CHECKPOINT_SHA
    from .live_native import snapshot,PredictorProcess
    from .live_session import LiveSession,serve
    from .source_probe_recorder import SourceProbeRecorder
    from .fixed_probe_pool import FixedProbePool
    from .runtime import Journal
    from .v2_runtime import IntentHarness
    from .v2_contract import controller_motion_limits
    from .sensors import NativeSensorPort
    out=Path(out);contract=json.loads(Path('/live-contract.json').read_text())
    phase=task.phase
    backend,frozen,source=make_public_backend(task,settings)
    assert contract['source_id']==frozen['source_id'] and contract['checkpoint_sha256']==CHECKPOINT_SHA
    task._public_intent_robot_boundary=False;task.phase=phase
    if contract.get('native_fixed_reference_comparison') is True:
        assert contract['policy_kind']=='scripted_qualification','Native driver diagnostic is forbidden in an Agent session'
        # Diagnostic only: latest native robot driver, no task strategy, GT,
        # learned policy, command tape, new control law or public qualification.
        probe_runner();save()
        contact_boundary=None
        if contract.get('contact_boundary_protocol'):
            if contract['contact_boundary_protocol']!='one-step-measured-rotor-prediction-v1':raise ValueError('Unregistered diagnostic contact boundary')
            from .inertia_contact_boundary import install_diagnostic
            contact_boundary=install_diagnostic(task,frozen)
            (out/'contact-boundary-version-diagnostic.json').write_text(json.dumps(contact_boundary,indent=2))
        from inertia_turntable.arm_control import ArmController
        from sim.tcp import get_tcp_pose
        from .geometry import pose_error
        import numpy as np
        native=ArmController(task);native.phase=controller.phase=task.phase='accelerate'
        target=get_tcp_pose(native.rm);start=int(task.step_count);errors=[];forces=[]
        for _ in range(480):
            native.track(target);controller.last_command=native.last_command;native.step()
            actual=get_tcp_pose(native.rm);errors.append(pose_error(actual.tolist(),target.tolist()))
            pads=list(task.reaction_bridge.last.values());axis=np.asarray(pads[1]['body_position_world_m'])-pads[0]['body_position_world_m'];axis/=np.linalg.norm(axis)
            forces.append([float(abs(np.dot(p['contact_force_world_N'],axis))) for p in pads])
        capture(task,True);save();task.physics_file.flush()
        if contact_boundary is not None:
            calls=int(getattr(task,'_harness_boundary_prediction_call_count',0))
            contact_boundary.update(actual_native_callback_invocations=calls,expected_native_callback_invocations=480,
                candidate_really_exercised=calls==480)
        proof=dict(scope='Native fixed-TCP/1N robot-driver diagnostic only; no Agent evaluation or public qualification',
            source_id=frozen['source_id'],original_probe_quality_passed=True,
            first_control_step=start,last_control_step=int(task.step_count),native_intervals=480,
            peak_per_jaw_force_n=max(max(v) for v in forces),
            last1s_max_force_error_n=max(abs(v-1.) for f in forces[-120:] for v in f),
            TCP_max_error_mm=1000*max(v[0] for v in errors),orientation_max_error_deg=math.degrees(max(v[1] for v in errors)),
            GT_object_angle_inertia_or_torque_controller_used=False,source_robot_driver_unchanged=True,
            native_phase_label='accelerate selects original contact robot calibration, not a task policy',
            predictor_or_Agent_started=False,all_raw_data_server_only=True,contact_boundary_diagnostic=contact_boundary)
        (out/'native-fixed-reference-check.json').write_text(json.dumps(proof,indent=2))
        outcome.update(native_fixed_reference_check=proof,success=False,target_success=False,full_flow_complete=False)
        return outcome
    callbacks,codes=read_only_callbacks(capture,frozen,source)
    registration=dict(task='inertia',atom='inertia',source=str(source),source_id=frozen['source_id'],
        source_sha256={n:frozen['source_sha256'][n] for n in ['inertia_turntable/arm_worker.py','deploy/joint8_inertia_expert_center.py','deploy/joint8_softgel_inertia_admittance.py']},
        recipe_id='original-fixed-inertia-grasp-twist-return-probe',reads_GT=False,resets_scene=False)
    acquisition=json.loads(Path('/fixed-probe.json').read_text())
    registration.update(source='/probe-source/inertia',source_id=acquisition['source_id'],source_sha256=acquisition['source_sha256'],
        recipe_id='checkpoint709d-original-noGT-compliant-torque-probe')
    def probe():
        nonlocal backend
        from sim.cadence import CaptureClock
        task.capture_clock=CaptureClock(backend.dt,20.,task.step_count);task.regular_capture_step=None
        value=probe_runner();save()
        from .inertia_contact_boundary import install_registered
        task._harness_registered_contact_boundary=install_registered(task,frozen)
        (out/'registered-contact-boundary.json').write_text(json.dumps(task._harness_registered_contact_boundary,indent=2))
        # Reuse the registered Cartesian/finger executor. The unsuccessful
        # low-level experiments r7..r13 are immutable diagnostics only; none
        # is activated in the live port or used to replace policy decisions.
        backend,_,_=make_public_backend(task,settings);harness.backend=backend
        from .workcell_collision import inertia_guard
        backend.collision_preflight=inertia_guard(task,backend)
        task.capture_clock=CaptureClock(backend.dt,settings['capture_hz'],task.step_count);task.regular_capture_step=None
        task.phase=controller.phase='public_execution'
        return value
    pool=FixedProbePool(task='inertia',registrations={'inertia':registration},runners={'inertia':probe})
    recorder=SourceProbeRecorder(task='inertia',atom='inertia',state=backend.read,archive=out/'sensors.npz',save=save,
        selector=stage_selection,directory=out/'live-probes',source_sha256=registration['source_sha256'])
    scene=ContinuousScene(task,entities=lambda:(task.handle,[p.gelpad for p in task._tactile_manager.tactiles.values()]),sample=lambda:snapshot(task,backend,entity=task.handle))
    public_keys=['target_angle_deg','target_half_width_deg','rotor_world_center_m','handle_radius_m','handle_center_z_m','handle_size_m',
        'open_joint_m','grasp_target_normal_force_n','grasp_force_ceiling_n','brake_torque_nm','brake_regularization_rad_s',
        'motor_max_torque_nm','settled_speed_rad_s','settled_duration_s','release_force_threshold_n']
    goal=dict(task='inertia',geometry={k:settings[k] for k in public_keys if k in settings},
        objective='Turn the rotor to the marked target angle, release and retreat clear, and preserve the original quiet stopped window.',
        angle_convention='The original score uses unwrapped angle from the initial zero, positive counterclockwise viewed from world+Z. Do not replace the required positive rotation by a negative rotation with the same final visual orientation.',
        fixed_obstacles=dict(guard=dict(angle_convention='same positive CCW convention from initial handle direction world-Y',
            start_angle_deg=settings['guard_start_deg'],end_angle_deg=settings['guard_end_deg'],
            roof_inner_radius_m=.080,roof_outer_radius_m=.182,
            roof_bottom_world_z_m=settings['rotor_world_center_m'][2]+settings['handle_center_z_m']+settings['handle_size_m'][2]/2+.004,
            roof_thickness_m=.008,wall_inner_radius_m=.180,wall_outer_radius_m=.185),
            source='Existing frozen USD collision meshes, no new physical obstacle or changed material'),
        probe_pool=pool.catalog(),workflow='execute_probe(inertia), predict, then public physical actions in this same scene. No main declaration or energy/turn macro.')
    log=Journal(out/'live-journal');harness=IntentHarness(backend,limits=controller_motion_limits(frozen,max_decisions=128,max_episode_steps=int(settings['max_control_steps'])),journal=log,sensors=NativeSensorPort(task,out/'live-sensors',preview_max_side=512))
    session=LiveSession(harness,scene,task_name='inertia',public_goal=goal,recorder=recorder,predictor=PredictorProcess(out),
        policy_kind=contract['policy_kind'],read_only_callbacks=callbacks,read_only_code_objects=codes,
        fixed_probe_pool=pool,require_fixed_probe=True,auto_observe=True,automatic_main=True)
    from .streaming_score import InertiaQuietScore
    first=None;score=None;online_score=None;next_index=0
    def check():
        nonlocal first,score,online_score,next_index
        if scene.stage!='main':return None
        if first is None:
            first=task.physics_substep_count+1
            next_index=len(task.physics_trace)
            online_score=InertiaQuietScore(settings,first_native_step=first,decimation=1,control_dt=backend.dt)
        while next_index<len(task.physics_trace):
            online_score.append(task.physics_trace[next_index]);next_index+=1
        if not online_score.count:return None
        score=online_score.result()
        if score['target_success']:return dict(success=True,protocol='original-inertia-quiet-stop-target',no_additional_physics=True)
        return None
    harness.environment_success_check=check
    try:ended=serve(session,out/'live-mailbox',timeout_s=contract['wall_limit_s'])
    finally:
        scene.close();log.close()
        registered=getattr(task,'_harness_registered_contact_boundary',None)
        if registered is not None:
            calls=int(task._harness_boundary_prediction_call_count);expected=int(task.physics_substep_count)-task._harness_boundary_prediction_start_tick
            registered.update(actual_native_callback_invocations=calls,completed_native_intervals=expected,
                every_native_interval_exercised=calls==expected and expected>0)
            (out/'registered-contact-boundary.json').write_text(json.dumps(registered,indent=2))
        events=getattr(backend,'native_force_timing_events',None)
        if events is not None:
            (out/'native-force-timing.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in events))
        compliance=getattr(backend,'contact_compliance',None)
        if compliance is not None:
            (out/'contact-compliance-final.json').write_text(json.dumps(dict(
                final_offset_norm_m=sum(v*v for v in compliance.offset)**.5,
                final_angle_rad=compliance.angle,capability=vars(compliance.cap)),indent=2))
    capture(task,True);save();task.physics_file.flush()
    # A sensor/recorder failure can occur after a genuine native interval was
    # completed but before the online success callback. Score that final real
    # interval too; preserve the execution failure as a separate mandatory gate.
    if first is not None and any(r['step']>=first for r in task.physics_trace):
        score=score_free_stop(task.physics_trace,settings,first_native_step=first,decimation=1,control_dt=backend.dt)
    score=dict(score or dict(target_success=False,reason='No independent main interval'))
    score.update(success=bool(score['target_success'] and not ended['failed']),original_goal_success=bool(score['target_success']),
        live_agent_atoms=contract['policy_kind']=='live_agent',wall_outcome=ended,continuous_scene_log=scene.transitions,full_native_QC_required=True)
    for name in ['live-task-score.json','score.json']:(out/name).write_text(json.dumps(score,indent=2))
    outcome.update(score);return outcome


def main():
    import os
    import agent_harness.v2_inertia_roundtrip as lifetime
    from .inertia_public_port import load_overlay
    frozen=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['inertia']
    from isaaclab.app import AppLauncher
    native_init=AppLauncher.__init__;applications=[]
    def initialized(app,*a,**kw):
        value=native_init(app,*a,**kw);applications.append(app.app);return value
    AppLauncher.__init__=initialized
    load_overlay(frozen);original=runpy.run_module
    def intercepted(module,*a,**kw):
        if module!='inertia_turntable.arm_worker':return original(module,*a,**kw)
        spec=importlib.util.find_spec(module);path=Path(spec.origin)
        tree,proof=source_tree(path.read_bytes(),frozen['source_sha256']['inertia_turntable/arm_worker.py'])
        out=Path(os.environ['JOINT8_PIPELINE_OUTPUT']);(out/'live-source-boundary.json').write_text(json.dumps(proof,indent=2))
        return exec(compile(tree,str(path),'exec'),dict(__name__='__main__',__file__=str(path),__package__=spec.parent,__spec__=spec))
    runpy.run_module=intercepted
    try:original('deploy.main8_collect_runtime',run_name='__main__')
    finally:
        runpy.run_module=original
        task=lifetime._ACTIVE_TASK
        if task is not None:
            if task.record_physics or not task.physics_file.closed:raise RuntimeError('Original inertia recording was not closed')
            before=(task.step_count,task.physics_substep_count);task.close()
            if before!=(task.step_count,task.physics_substep_count):raise RuntimeError('Native cleanup advanced physics')
        for app in applications:app.close()


if __name__=='__main__':main()
