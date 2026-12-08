"""Deferred fixed radial probe and pure same-scene public Youngs control."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import runpy


def source_tree(raw,expected_sha):
    if hashlib.sha256(raw).hexdigest()!=expected_sha:raise ValueError('Latest continuous Youngs worker changed')
    tree=ast.parse(raw);continuation=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='continue_episode')
    continuation.body=ast.parse("raise RuntimeError('Legacy expert continuation is absent from the live Agent port')").body
    return ast.fix_missing_locations(tree),dict(source_sha256=expected_sha,original_main_reset_and_finally_preserved=True,
        whole_GT_probe_prediction_grasp_hole_selection_insertion_strategy_removed=True)


def probe_source_tree(raw,expected_sha):
    if hashlib.sha256(raw).hexdigest()!=expected_sha:raise ValueError('Frozen cylinder probe worker changed')
    tree=ast.parse(raw);main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    region=next(n for n in main.body if isinstance(n,ast.Try) and n.finalbody)
    start=next(i for i,n in enumerate(region.body) if isinstance(n,ast.If) and ast.unparse(n.test)=="a.mode == 'probe'")
    assignment=next(i for i,n in enumerate(region.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='quality' for t in n.targets))
    quality_block=region.body[assignment+1]
    if not isinstance(quality_block,ast.If) or ast.unparse(quality_block.test)!="a.mode == 'probe'":raise ValueError('Original radial probe quality boundary changed')
    quality=ast.FunctionDef(name='_original_probe_quality',args=ast.arguments(posonlyargs=[],args=[],kwonlyargs=[],kw_defaults=[],defaults=[]),
        body=[*ast.parse("quality=dict(valid=False,mode='probe',completed_probe=True,rejected=[],plateaus=[])").body,
            *quality_block.body,*ast.parse('return quality').body],decorator_list=[])
    finally_hash=hashlib.sha256(ast.dump(ast.Module(body=region.finalbody,type_ignores=[])).encode()).hexdigest()
    region.body=region.body[:start]+[quality,*ast.parse('''from agent_harness.live_youngs_worker import entry
result=entry(task=task,controller=ctrl,probe_out=out,probe_function=probe,capture=capture,save=save,quality=_original_probe_quality)
evidence_complete=True
return result
''').body]
    class SourceClock(ast.NodeTransformer):
        def __init__(self):self.count=0
        def visit_Call(self,node):
            if ast.unparse(node.func)=='task.enable_capture_cadence':
                self.count+=1
                return ast.copy_location(ast.Call(func=ast.Name(id='_registered_probe_capture_clock',ctx=ast.Load()),args=[ast.Name(id='task',ctx=ast.Load()),*node.args],keywords=node.keywords),node)
            return self.generic_visit(node)
    clock=SourceClock();clock.visit(main)
    if clock.count!=3:raise ValueError('Unreviewed source probe capture-clock setup')
    main.body[:0]=ast.parse('from agent_harness.live_youngs_worker import registered_probe_capture_clock as _registered_probe_capture_clock').body
    # This runs after AppLauncher, immediately before the one original factory
    # call. An explicit probe-only check or the native-qualified500-to25
    # lifecycle may choose acquisition physics; whole-main500um is forbidden.
    bindings=[n for n in ast.walk(main) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='factory' for t in n.targets)]
    if len(bindings)!=1:raise ValueError('Original single-scene factory binding changed')
    binding=bindings[0]
    binding.value=ast.Call(func=ast.Name(id='_registered_probe_factory',ctx=ast.Load()),args=[binding.value],keywords=[])
    main.body[:0]=ast.parse('from agent_harness.live_youngs_worker import registered_probe_factory as _registered_probe_factory').body
    return ast.fix_missing_locations(tree),dict(source_sha256=expected_sha,deferred_until_execute_probe=True,
        original_setup_optics_reset_and_finally_preserved=True,original_quality_function_preserved=True,
        finally_AST_sha256=finally_hash,original_expert_continuation_not_called=True,
        source_capture_clock_calls_explicitly_bound=clock.count,independent_N0_clock_preserved=True)


def registered_contact_scope(contract):
    context=contract.get('probe_acquisition_physics')
    if contract.get('continuous_acquisition_physics') is not None:raise RuntimeError('User retained25um main physics; whole-scene500um is forbidden')
    continuous=contract.get('continuous_contact_handoff')
    if context is not None and continuous is not None:raise ValueError('Two incompatible Youngs physics registrations')
    if context is not None:
        if context!='checkpoint709d-youngs-500um-v1' or contract.get('probe_only') is not True or contract['policy_kind']!='scripted_qualification':
            raise RuntimeError('Acquisition probe-only physics cannot silently override a main task')
        return dict(protocol=context,probe_only=True,main_task_execution_forbidden=True,
            scope='User-requested acquisition-aligned probe/predict only; no main qualification')
    if continuous is not None:
        if continuous!='checkpoint709d-500um-to-main25um-v1' or not contract.get('native_contact_handoff_artifact') or contract.get('probe_only') or contract['policy_kind']!='live_agent':
            raise RuntimeError('Continuous acquisition-to-main handoff needs a registered native artifact')
        return dict(protocol=continuous,probe_only=False,main_task_execution_forbidden=False,
            scope='User-selected same-scene500um acquisition followed by original25um main; native continuity proof required')
    return None


def registered_probe_factory(factory):
    contract=json.loads(Path('/live-contract.json').read_text())
    scope=registered_contact_scope(contract)
    if scope is None:return factory
    from .checkpoint_probe_contract import CHECKPOINT,YOUNGS_ACQUISITION
    if contract['checkpoint_sha256']!=CHECKPOINT:raise ValueError('Acquisition physics checkpoint identity changed')
    def construct(*args,**kwargs):
        from cylinder_task.continuous_scene import ContinuousCylinderTask
        original=ContinuousCylinderTask.load_robot_and_sensors
        def configured(task,cfg):
            cfg=original(task,cfg);previous=float(cfg.uipc_sim.contact.d_hat)
            cfg.uipc_sim.contact.d_hat=YOUNGS_ACQUISITION['contact.d_hat']
            proof=dict(**scope,checkpoint_sha256=CHECKPOINT,previous_contact_d_hat_m=previous,
                registered_contact_d_hat_m=cfg.uipc_sim.contact.d_hat,configuration_before_scene_initialization=True,
                original_latest_task_constructor_retained=True,extra_task_or_reset=False,
                live_object_robot_or_gel_state_written=False)
            proof['main_contact_protocol_changed']=False
            proof['effective_main_contact_d_hat_m']=.000025 if contract.get('continuous_contact_handoff') else None
            import os
            (Path(os.environ['JOINT8_PIPELINE_OUTPUT'])/'live-probe-physics-registration.json').write_text(json.dumps(proof,indent=2))
            return cfg
        ContinuousCylinderTask.load_robot_and_sensors=configured
        try:return factory(*args,**kwargs)
        finally:ContinuousCylinderTask.load_robot_and_sensors=original
    return construct


def registered_probe_capture_clock(task,_requested_hz=20.):
    from .source_probe_recorder import bind_source_capture_clock
    manifest=json.loads(Path('/fixed-probe.json').read_text())
    hz=float(manifest.get('capture_hz',20.))
    if hz!=20.:raise ValueError('Checkpoint709d Youngs acquisition requires native20Hz source frames')
    return bind_source_capture_clock(task,hz,expected_cadence_sha256=manifest['source_sha256']['dependencies/pilot/sim/cadence.py'])


def entry(*,task,controller,probe_out,probe_function,capture,save,quality):
    import numpy as np
    from .evaluation import ContinuousScene,CHECKPOINT_SHA
    from .live_native import snapshot,PredictorProcess
    from .live_session import LiveSession,serve
    from .source_probe_recorder import SourceProbeRecorder
    from .fixed_probe_pool import FixedProbePool
    from .runtime import Journal
    from .sensors import NativeSensorPort
    from .v2_backend import IntentFrankaBackend,PlantBoundary,RobotControlProfile
    from .v2_contract import controller_motion_limits
    from .v2_runtime import IntentHarness
    from .adaptive_force import AdaptiveForceCapability
    from .gripper_force import ForceSample
    from .softgel_boundary import NativeFingerSlew
    from .numerical_queue import OwnCadenceQueue
    from .native_cadence import advance_public_native
    from .youngs_measurement import measurement_function
    from .youngs_score import score_measurements,native_floor_measurements,nearest_physical_hole
    from .youngs_score_gate import YoungsScoreGate
    from time import perf_counter
    from cylinder_task.continuous_scene import ContinuousFixture
    from cylinder_task.agent_contract import public_holes_from_layout
    from cylinder_probe.observations import probe_indices
    from stiffness.labels import normal_loads
    import os
    out=Path(os.environ['JOINT8_PIPELINE_OUTPUT']);probe_out=Path(probe_out)
    frozen=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['youngs']
    contract=json.loads(Path('/live-contract.json').read_text());assert contract['source_id']==frozen['source_id'] and contract['checkpoint_sha256']==CHECKPOINT_SHA
    from .selected_hole_geometry import PROTOCOL as GEOMETRY_PROTOCOL
    from .selected_hole_depth import PROTOCOL as DISTANCE_PROTOCOL
    geometry_mode=contract.get('geometry_assistance')
    if geometry_mode not in {None,GEOMETRY_PROTOCOL,DISTANCE_PROTOCOL}:raise ValueError('Unregistered Youngs geometry assistance condition')
    if contract.get('continuous_contact_handoff'):
        from .youngs_contact_handoff31 import native_port
        _,native_read=native_port(contract);admission=native_read()
        (out/'live-contact-hook-admission.json').write_text(json.dumps(admission,indent=2))
        if admission['effective_d_hat_m']!=.0005 or admission['native_hook_calls']<=0 or admission['transitions']!=0:raise RuntimeError('Native contact hook not actually exercised before Agent readiness')
    source=Path(importlib.util.find_spec('cylinder_task.continuous_scene').origin).parents[1]
    backend=IntentFrankaBackend.from_task(task);fixture=None;first_contact=None;contexts=[];latest_score=None
    initial_phase=controller.phase
    registration=dict(task='youngs',atom='youngs',source=str(source),source_id=frozen['source_id'],
        source_sha256={n:frozen['source_sha256'][n] for n in ['cylinder_probe/actions.py','cylinder_probe/worker.py','cylinder_probe/observations.py']},
        recipe_id='original-three-level-radial-position-probe',reads_GT=False,resets_scene=False)
    if Path('/fixed-probe.json').exists():
        matched=json.loads(Path('/fixed-probe.json').read_text())
        registration.update(source='/probe-source/youngs',source_id=matched['source_id'],
            source_sha256=matched['source_sha256'],recipe_id='checkpoint709d-original-0.5-1-1.5N-force-plateaus')
    def activate_main():
        nonlocal backend,fixture
        scope=registered_contact_scope(contract)
        if scope is not None and not contract.get('continuous_contact_handoff'):
            if scope['main_task_execution_forbidden']:raise RuntimeError('Probe-only experiment cannot activate a main task')
            from .checkpoint_probe_contract import require_youngs_acquisition
            require_youngs_acquisition(task,contract['checkpoint_sha256'],out)
        fixture=ContinuousFixture(task,controller,out);fixture.phase='public_execution';fixture.capture_callback=None
        task.trace_callback=None;task._public_intent_robot_boundary=True;task._public_native_finger_slew=NativeFingerSlew(.02,.02)
        measure,proof=measurement_function((source/'cylinder_task/continuous_scene.py').read_bytes(),
            expected_sha256=frozen['source_sha256']['cylinder_task/continuous_scene.py'],namespace=dict(np=np,time=__import__('time'),write=lambda p,v:Path(p).write_text(json.dumps(v))))
        def forces():
            values=normal_loads(task.reaction_bridge.last)['signed_normal_force_N'];age=getattr(task,'_multirate_pending',0)/120
            return ForceSample(tuple(max(0.,float(v)) for v in values),task.step_count*controller.dt-age)
        capability=AdaptiveForceCapability(**{k:v for k,v in frozen['adaptive_force_capability'].items() if k in AdaptiveForceCapability.__dataclass_fields__})
        backend=IntentFrankaBackend.from_task(task,boundary=PlantBoundary(arm_mode='kinematic',finger_mode='kinematic',kinematic_velocity='command',native_arm_sync=True,native_finger_sync=True),
            control_profile=RobotControlProfile(pose_servo='integrated_twist',integrated_origin='hand',initial_reference='measured_on_first_track',pose_velocity_feedforward=False),
            adaptive_force_capability=capability,jaw_force_callback=forces)
        queue=OwnCadenceQueue(dt=backend.dt,contact_motion_speed_m_s=fixture.s['insertion_speed_m_s'])
        def prepare(segments):
            state=backend.read();queue.prepare(segments,now=state.time_s,initial_position=state.tcp_wxyz[:3],initial_force=backend.force_target)
        def advance():
            nonlocal first_contact
            state=backend.read();board=fixture.board_forces();axis=max(0.,-sum(float(v[2]) for v in board.values()));age=getattr(task,'_multirate_pending',0)/120
            context=queue.next(now=state.time_s,contact_force_n=axis,contact_sample_time_s=state.time_s-age)
            row=advance_public_native(task,fixture,measure,context=context)
            if context.physical_intent=='contact_motion' and first_contact is None:first_contact=row['step']
            contexts.append(dict(relative_tick=row['step'],**context.numerical_settings()))
            if row['socket_axis_force_n']>fixture.s['axial_force_cap_n']*(1+fixture.s['axial_force_overshoot_fraction']):
                raise RuntimeError('Original absolute axial-force cap exceeded')
        backend.prepare_authorized_segments=prepare;backend.advance=advance;harness.backend=backend
        (out/'live-pure-native-boundary.json').write_text(json.dumps(dict(measurement=proof,fixture_step_called=False,
            GT_E_used_for_control=False,privileged_geometry_assistance_available=geometry_mode is not None,
            ordinary_physical_executor_reads_object_geometry=False,
            numerics_from_own_authorized_queue_and_live_contact=True),indent=2))
    def run_probe():
        from .checkpoint_probe_contract import require_youngs_acquisition
        from .fixed_com_probe import record_external_interval
        require_youngs_acquisition(task,contract['checkpoint_sha256'],out)
        task.trace_callback=capture
        registered_probe_capture_clock(task,20.)
        native_step=controller.step
        def measured_probe_interval():
            before=backend.read();value=native_step();after=backend.read()
            record_external_interval(backend,before,after);return value
        controller.step=measured_probe_interval
        try:
            if Path('/fixed-probe.json').exists():
                registration=json.loads(Path('/fixed-probe.json').read_text());root=Path('/probe-source/youngs')
                name='deploy/probe_youngs_force_levels.py';raw=(root/name).read_bytes()
                if hashlib.sha256(raw).hexdigest()!=registration['source_sha256'][name]:raise ValueError('Frozen three-force plateau recipe changed')
                namespace=dict(np=np,math=__import__('math'),json=json)
                tree=ast.parse(raw);run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
                exec(compile(ast.fix_missing_locations(ast.Module(body=[run],type_ignores=[])),str(root/name),'exec'),namespace)
                namespace['run'](task,controller)
            else:probe_function(task,controller)
        finally:controller.step=native_step
        capture(task,True);save()
        verdict=quality();(probe_out/'live-original-quality.json').write_text(json.dumps(verdict,indent=2))
        if not verdict['valid']:raise RuntimeError('Original fixed radial probe quality failed: '+','.join(verdict['rejected']))
        if task.capture_clock.hz!=20.:raise RuntimeError('Native Youngs source stream was overridden before sealing')
        (out/'live-source-probe-clocks.json').write_text(json.dumps(dict(
            checkpoint_source_hz=20.,N0_hz=30.,calls=task._registered_source_capture_clocks,
            original_optics_and_physics_unchanged=True,interpolation=False),indent=2))
        if not contract.get('probe_only',False) and not contract.get('continuous_contact_handoff'):activate_main()
        return dict(completed=True)
    def after_sealed_probe():
        from .youngs_contact_handoff31 import handoff,native_port
        from .fixed_com_probe import record_external_interval
        task.trace_callback=None
        def finish_interval():
            before=backend.read();controller.step();after=backend.read();record_external_interval(backend,before,after)
        # Complete any genuine half-FEM interval with the previous probe
        # reference. Input has already been SHA-sealed, never sampled again.
        if getattr(task,'_multirate_pending',0):finish_interval()
        initial_loads=normal_loads(task.reaction_bridge.last)['signed_normal_force_N']
        if any(abs(float(v))>.02 for v in initial_loads):raise RuntimeError('Registered contact handoff requires unloaded physical fingers')
        proof=handoff(task,contract,out);start=task.step_count
        # Real passive settling is part of the encapsulated physical handoff,
        # before prediction/main. No time/phase changes to the sealed24 input.
        for _ in range(30):finish_interval()
        _,read=native_port(contract);proof.update(post_settle_native=read(),passive_settle_control_steps=task.step_count-start)
        (out/'live-contact-handoff.json').write_text(json.dumps(proof,indent=2))
        observed=proof['post_settle_native']
        if observed.get('post_observer_calls',0)<=0 or observed.get('post_min_d_hat_m')!=.000025 or observed.get('post_max_d_hat_m')!=.000025:raise RuntimeError('Native main contact parameter not observed through real post-handoff solves')
        activate_main()
    pool=FixedProbePool(task='youngs',registrations={'youngs':registration},runners={'youngs':run_probe},
        post_seal={'youngs':after_sealed_probe} if contract.get('continuous_contact_handoff') else None)
    recorder=SourceProbeRecorder(task='youngs',atom='youngs',state=lambda:backend.read(),archive=probe_out/'sensors.npz',save=save,
        selector=lambda p,t,n:probe_indices(p,t,n),directory=out/'live-probes',source_sha256=registration['source_sha256'],expected_initial_capture_s=.05)
    scene=ContinuousScene(task,entities=lambda:(task.cylinder,[p.gelpad for p in task._tactile_manager.tactiles.values()]),sample=lambda:snapshot(task,backend,entity=task.cylinder))
    s=task.insertion
    from .task_goal_contracts import youngs_success_rules
    goal=dict(task='youngs',objective='Choose a public hole using learned stiffness and live shape; insert at least1mm, seat on the real2mm bottom and restore4N per jaw.',
        geometry=dict(holes=public_holes_from_layout(task.continuous_design['holes'],depth_m=s['socket_depth_m']),
            nominal_radius_m=task.settings['radius_m'],nominal_height_m=task.settings['height_m'],initial_xy_m=task.settings['object_origin_xy_m'],
            socket_top_world_m=task.socket_top_world),force_target_per_jaw_n=4.,absolute_axial_limit_n=.3125,
        original_score_rules={k:s[k] for k in ['insertion_speed_m_s','insertion_xy_tolerance_m','shape_speed_tolerance_m_s','seating_hold_s','max_tilt_deg']},
        original_success_rules=youngs_success_rules(s),
        probe_pool=pool.catalog(),workflow='execute_probe(youngs), predict, then physical atoms in this same cylinder/robot/gel/board scene. No insertion macro or main declaration.')
    log=Journal(out/'live-journal');harness=IntentHarness(backend,limits=controller_motion_limits(frozen,max_decisions=128),journal=log,sensors=NativeSensorPort(task,out/'live-sensors',preview_max_side=512))
    if contract.get('probe_acquisition_physics'):
        def no_main(**kwargs):raise RuntimeError('Acquisition-aligned probe-only experiment forbids public main actions')
        harness.execute=no_main
    geometry_aid=None
    if geometry_mode is not None:
        from .selected_hole_geometry import SelectedHoleAlignment,native_bottom_geometry
        arguments=dict(holes=goal['geometry']['holes'],mouth_z_m=goal['geometry']['socket_top_world_m'],measure=lambda:native_bottom_geometry(fixture))
        if geometry_mode==DISTANCE_PROTOCOL:
            from .selected_hole_depth import SelectedHoleDepthAlignment
            geometry_aid=SelectedHoleDepthAlignment(**arguments,minimum_immersion_m=goal['original_success_rules']['minimum_immersion_m'])
        else:geometry_aid=SelectedHoleAlignment(**arguments)
        goal['geometry_assistance_condition']=geometry_aid.catalog()
    session=LiveSession(harness,scene,task_name='youngs',public_goal=goal,recorder=recorder,predictor=PredictorProcess(out),
        policy_kind=contract['policy_kind'],fixed_probe_pool=pool,require_fixed_probe=True,auto_observe=True,automatic_main=True,
        geometry_assistance=geometry_aid)
    score_gate=None;latest_score_count=0
    score_performance=dict(gate_calls=0,gate_wall_s=0.,deferred_full_audits=0,
        full_score_calls=0,full_score_wall_s=0.,floor_geometry_calls=0,floor_geometry_wall_s=0.,
        original_full_scorer_retained=True,physics_or_sensor_cadence_changed=False)
    def full_score(hole=None):
        nonlocal latest_score_count
        started=perf_counter()
        hole=hole or nearest_physical_hole(fixture.design['holes'],fixture.trace[-1]['bottom_center_xy_world_m'])
        target=np.asarray(hole['center_world_xy_m'])
        rows=[dict(r,bottom_xy_error_to_hole_m=float(np.linalg.norm(np.asarray(r['bottom_center_xy_world_m'])-target))) for r in fixture.trace]
        measured=perf_counter()
        floor=native_floor_measurements(fixture,hole_target_xy=target)
        score_performance['floor_geometry_calls']+=1
        score_performance['floor_geometry_wall_s']+=perf_counter()-measured
        result=score_measurements(rows,fixture.s,first_insertion_step=first_contact,control_dt=backend.dt,**floor)
        result['physical_hole_id']=hole['hole_id'];latest_score_count=len(fixture.trace)
        score_performance['full_score_calls']+=1
        score_performance['full_score_wall_s']+=perf_counter()-started
        return result
    def check():
        nonlocal latest_score,score_gate
        if first_contact is None or not fixture.trace:return None
        # A TCP can pass several public holes during transport. Scoring must
        # not call the legacy policy's immutable select_hole method. Associate
        # the actual measured cylinder with public geometry, without changing
        # any fixture, physical state, command or numerical context.
        hole=nearest_physical_hole(fixture.design['holes'],fixture.trace[-1]['bottom_center_xy_world_m'])
        started=perf_counter()
        if score_gate is None:
            score_gate=YoungsScoreGate(fixture.s,fixture.design['holes'],first_insertion_step=first_contact,control_dt=backend.dt)
        score_gate.update(fixture.trace)
        candidate=score_gate.potential_success(hole['hole_id'])
        score_performance['gate_calls']+=1;score_performance['gate_wall_s']+=perf_counter()-started
        if not candidate:
            score_performance['deferred_full_audits']+=1
            return None
        # Eligibility never grants success. The unchanged scorer and current
        # native floor/entering-envelope audit decide on this exact interval.
        latest_score=full_score(hole)
        if latest_score['success']:return dict(success=True,protocol='original-youngs-1mm4N-absolute3125mN',no_additional_physics=True)
        return None
    harness.environment_success_check=check
    try:
        ended=serve(session,out/'live-mailbox',timeout_s=contract['wall_limit_s'])
        # A hard guard can raise before the success callback. Final reporting
        # must still include that last physical interval, without advancing it.
        if first_contact is not None and fixture.trace and latest_score_count!=len(fixture.trace):
            latest_score=full_score()
    finally:
        scene.close();log.close()
        if fixture is not None:(out/'trace.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in fixture.trace))
        (out/'public-native-context.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in contexts))
        (out/'live-score-performance.json').write_text(json.dumps(score_performance,indent=2))
    score=dict(latest_score or dict(success=False,reason='No complete native insertion window'))
    score.update(original_goal_success=bool(score['success']),success=bool(score['success'] and not ended['failed']),wall_outcome=ended,
        evaluation_condition=geometry_aid.catalog()['condition'] if geometry_aid else 'unassisted',
        privileged_geometry_assistance_used=bool(session.geometry_requests),
        live_agent_atoms=True,continuous_scene_log=scene.transitions,full_native_QC_required=True)
    for name in ['live-task-score.json','score.json']:(out/name).write_text(json.dumps(score,indent=2))
    if hasattr(task,'_softgel_save_evidence'):task._softgel_save_evidence()
    (out/'status.json').write_text(json.dumps(dict(state='complete',success=score['success'])))
    return score


def main():
    import os
    from .youngs_public_port import load_overlays
    frozen=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['youngs']
    load_overlays(frozen);original=runpy.run_module
    def install_probe():
        import cylinder_probe.worker as worker
        path=Path(worker.__file__);tree,proof=probe_source_tree(path.read_bytes(),frozen['source_sha256']['cylinder_probe/worker.py'])
        scope=dict(worker.__dict__);exec(compile(tree,str(path),'exec'),scope);worker.main=scope['main']
        out=Path(os.environ['JOINT8_PIPELINE_OUTPUT']);(out/'live-deferred-probe-boundary.json').write_text(json.dumps(proof,indent=2))
    def intercepted(module,*a,**kw):
        if module!='cylinder_task.continuous_worker':return original(module,*a,**kw)
        install_probe()
        spec=importlib.util.find_spec(module);path=Path(spec.origin);tree,proof=source_tree(path.read_bytes(),frozen['source_sha256']['cylinder_task/continuous_worker.py'])
        out=Path(os.environ['JOINT8_PIPELINE_OUTPUT']);(out/'live-source-boundary.json').write_text(json.dumps(proof,indent=2))
        return exec(compile(tree,str(path),'exec'),dict(__name__='__main__',__file__=str(path),__package__=spec.parent,__spec__=spec))
    runpy.run_module=intercepted
    try:original('deploy.main8_collect_runtime',run_name='__main__')
    finally:runpy.run_module=original


if __name__=='__main__':main()
