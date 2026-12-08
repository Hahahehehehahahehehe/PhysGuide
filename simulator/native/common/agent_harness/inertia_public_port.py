"""Pure inertia scene port candidate; no release/energy/rotor policy calls."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import types


def replace_policy(raw,expected_sha256):
    if hashlib.sha256(raw).hexdigest()!=expected_sha256:raise ValueError('Frozen inertia worker changed')
    tree=ast.parse(raw);worker=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    regions=[n for n in worker.body if isinstance(n,ast.Try) and n.finalbody]
    if len(regions)!=1 or regions[0].handlers or regions[0].orelse:raise ValueError('Ambiguous original reset/policy/finally boundary')
    region=regions[0];calls={ast.unparse(n.func) for stmt in region.body for n in ast.walk(stmt) if isinstance(n,ast.Call)}
    if not {'ctrl.finger','calibrate','admittance','ctrl.track','snapshot'}<=calls:raise ValueError('Unreviewed inertia strategy region')
    before=ast.dump(ast.Module(body=region.finalbody,type_ignores=[]));removed=ast.dump(ast.Module(body=region.body,type_ignores=[]))
    region.body=ast.parse('''from agent_harness.inertia_public_port import execute_public
return execute_public(task=task,controller=ctrl,out=out,settings=s,capture=capture,save=save,outcome=outcome)
''').body
    ast.fix_missing_locations(tree);assert ast.dump(ast.Module(body=region.finalbody,type_ignores=[]))==before
    return tree,dict(source_sha256=expected_sha256,whole_expert_strategy_removed=True,
        removed_policy_AST_sha256=hashlib.sha256(removed.encode()).hexdigest(),
        original_finally_AST_sha256=hashlib.sha256(before.encode()).hexdigest(),
        original_setup_and_finally_preserved=True,private_policy_callable_passed_to_executor=False)


def load_overlay(frozen):
    from .softgel_boundary import pure_robot_boundary_overlay
    import deploy
    module='deploy.joint8_softgel_control';spec=importlib.util.find_spec(module);path=Path(spec.origin)
    tree,proof=pure_robot_boundary_overlay(path.read_bytes(),expected_sha256=frozen['source_sha256']['deploy/joint8_softgel_control.py'])
    value=types.ModuleType(module);value.__file__=str(path);value.__package__='deploy';value.__spec__=spec
    sys.modules[module]=value;setattr(deploy,'joint8_softgel_control',value)
    exec(compile(tree,str(path),'exec'),value.__dict__)
    return proof


def free_stop_start(actions,dt):
    """Post-release stationary public references define the scoring tail."""
    from .geometry import norm
    elapsed=0;pose=None;contact=False;released=False;start=None
    for atom in actions:
        steps=round(atom['duration_s']/dt)
        if abs(steps*dt-atom['duration_s'])>1e-8:raise ValueError('Original inertia clock changed')
        if atom.get('gripper_force_per_jaw_n',0)>0:contact=True
        elif contact and 'gripper_width_m' in atom:released=True
        if atom['action']=='TRACK_TCP':
            target=atom['target_tcp_wxyz']
            same=(pose is not None and norm([x-y for x,y in zip(target[:3],pose[:3])])<1e-10 and
                min(norm([x-y for x,y in zip(target[3:],pose[3:])]),norm([x+y for x,y in zip(target[3:],pose[3:])]))<1e-9)
            twist=[*atom.get('target_linear_velocity_m_s',[0.,0.,0.]),*atom.get('target_angular_velocity_rad_s',[0.,0.,0.])]
            if released and same and all(abs(v)<1e-9 for v in twist):
                if start is None:start=elapsed+1
            else:start=None
            pose=target
        elapsed+=steps
    if start is None or start>elapsed:raise ValueError('No complete public release/free-stop window')
    return start,elapsed


def read_only_callbacks(capture,frozen,source):
    """Narrowly authorize original native measurement/logging callables."""
    import types
    path=Path(source)/'inertia_turntable/arm_worker.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==frozen['source_sha256']['inertia_turntable/arm_worker.py']
    tree=ast.parse(path.read_bytes());run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    definition=next(n for n in run.body if isinstance(n,ast.FunctionDef) and n.name=='capture')
    comprehensions=[n for n in ast.walk(definition) if isinstance(n,(ast.ListComp,ast.SetComp,ast.DictComp,ast.GeneratorExp))]
    expected={"[normal_loads(row['contact']['fingers']) for row in env.substep_rows]","(json.dumps(x) + '\\n' for x in trace)"}
    if len(comprehensions)!=2 or {ast.unparse(n) for n in comprehensions}!=expected:
        raise ValueError('Native capture nested code changed')
    closure={k:v.cell_contents for k,v in zip(capture.__code__.co_freevars,capture.__closure__ or ())}
    callbacks=[capture,capture.__globals__['write'],capture.__globals__['normal_loads'],closure['warn']]
    from inertia_turntable import arm_control
    callbacks.extend(getattr(arm_control,n) for n in ['predict_rigid_points','predict_from_displacement','predict_from_two_step_displacement'])
    codes=[v for v in capture.__code__.co_consts if isinstance(v,types.CodeType)]
    names={'<genexpr>'} if sys.version_info>=(3,12) else {'<listcomp>','<genexpr>'}
    if len(codes)!=len(names) or {c.co_name for c in codes}!=names:raise ValueError('Unreviewed capture nested code object')
    return tuple(callbacks),tuple(codes)


def make_public_backend(task,settings,*,kinematic_force_capability=None,stationary_noise_floor=False,native_force_timing=False):
    import numpy as np
    from .v2_backend import IntentFrankaBackend,PlantBoundary,RobotControlProfile
    from .v2_contract import controller_motion_limits
    from .gripper_force import ForceSample,KinematicForceCapability
    from .physical_servo import inertia_servo_candidate
    from .softgel_boundary import NativeFingerSlew
    import agent_harness.v2_inertia_roundtrip as owner
    owner._ACTIVE_TASK=task
    frozen=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['inertia']
    source=Path(importlib.util.find_spec('inertia_turntable.arm_control').origin).parents[1]
    if getattr(task,'native_step_callback',None) is not None:raise ValueError('Hidden native task policy callback retained')
    task._public_intent_robot_boundary=True
    slew=NativeFingerSlew(.02,.02,commit_bounded_native_target=True,release_opening_m_s=settings['release_open_speed_m_s'])
    task._public_native_finger_slew=slew
    task.phase='public_execution'
    def forces():
        pads=list(task.reaction_bridge.last.values());values=[0.,0.]
        if len(pads)==2:
            axis=np.asarray(pads[1]['body_position_world_m'])-pads[0]['body_position_world_m'];axis/=max(np.linalg.norm(axis),1e-12)
            values=[float(abs(np.dot(p['contact_force_world_N'],axis))) for p in pads]
        return ForceSample(tuple(values),task.step_count/120)
    profile=RobotControlProfile(pose_servo='integrated_twist',integrated_origin='hand',joint_speed_rad_s=settings['arm_joint_speed_limit_rad_s'],
        joint_acceleration_rad_s2=settings['arm_joint_acceleration_limit_rad_s2'],coupled_slew=False,native_velocity_reference='position_difference',native_hand_pose_readback=True,
        initial_reference='measured_on_first_track' if stationary_noise_floor else 'measured',
        stationary_position_noise_floor_m=1e-6 if stationary_noise_floor else 0.,stationary_rotation_noise_floor_rad=1e-5 if stationary_noise_floor else 0.)
    backend=IntentFrankaBackend.from_task(task,boundary=PlantBoundary(arm_mode='kinematic',finger_mode='kinematic',kinematic_velocity='command',native_arm_sync=True,native_finger_sync=True),
        control_profile=profile,kinematic_force_capability=kinematic_force_capability or KinematicForceCapability(),physical_servo_capability=inertia_servo_candidate(settings),native_finger_slew=slew,jaw_force_callback=forces)
    if native_force_timing:
        from dataclasses import replace
        backend.force_at_native_boundary=True
        backend.native_force_timing_events=[]
        def native_force_update():
            if backend.force_target is None:return
            native=backend.robot.root_physx_view.get_dof_positions()[0,backend.finger_ids]
            target=backend.robot.data.joint_pos_target[0,backend.finger_ids]
            event=dict(control_step=int(task.step_count),physics_step=int(task.physics_substep_count),
                completed_contact_solves=int(task.coupling_solve_count),force_per_jaw_n=list(forces().per_jaw_n),
                own_native_target_width_m=2*float(target.mean()),transient_actual_width_m=2*float(native.mean()))
            backend.native_force_reference()
            event['next_own_native_target_width_m']=2*float(backend.robot.data.joint_pos_target[0,backend.finger_ids].mean())
            backend.native_force_timing_events.append(event)
        slew=replace(slew,force_reference_callback=native_force_update)
        backend.native_finger_slew=slew;task._public_native_finger_slew=slew
    if abs(backend.dt-1/120)>1e-12 or task.cfg.decimation!=1:raise ValueError('Original pure120Hz native boundary changed')
    backend.native_reference_dt_s=backend.dt
    return backend,frozen,source


def execute_public(*,task,controller,out,settings,capture,save,outcome):
    from .runtime import Journal
    from .sensors import NativeSensorPort
    from .public_roundtrip import qualified_replay
    from .v2_contract import controller_motion_limits
    from .v2_runtime import IntentHarness
    from .v2_inertia_roundtrip import score_free_stop
    backend,frozen,source=make_public_backend(task,settings)
    out=Path(out);controller.phase='public_execution'
    callbacks,codes=read_only_callbacks(capture,frozen,source)
    if os.environ.get('AGENT_HARNESS_SMOKE_PURPOSE')=='native_cleanup':
        from .v2_quarantine import public_execution_only
        start=task.step_count;log=Journal(out/'public-v2-journal')
        harness=IntentHarness(backend,limits=controller_motion_limits(frozen),journal=log,sensors=NativeSensorPort(task,out/'public-v2-sensors'))
        try:
            observed=harness.observe()
            with public_execution_only(read_only_callbacks=callbacks,read_only_code_objects=codes):
                executed=harness.execute(observation_version=observed['observation_version'],observation_token=observed['observation_token'],
                    action_id='native-interface-cleanup-qualification',actions=[dict(action='HOLD',duration_s=.1)])
            harness.observe()
        finally:log.close()
        proof=dict(protocol='inertia-native-interface-cleanup-smoke-v1',passed=not executed['failed'] and task.step_count-start==12,
            source_id=frozen['source_id'],public_physics_intervals=task.step_count-start,public_actions=['HOLD'],
            private_task_strategy_called=False,original_task_goal_evaluated=False,full_controller_roundtrip_claimed=False,
            original_limits_or_physics_changed=False,parent_exit_requires_external_verification=True)
        (out/'native-interface-smoke.json').write_text(json.dumps(proof,indent=2))
        outcome.update(native_interface_smoke=proof,full_flow_complete=False,target_success=False)
        return outcome
    payload=json.loads(Path('/teacher-public.json').read_text());initial_native=task.physics_substep_count
    start,total=free_stop_start(payload['actions'],backend.dt)
    log=Journal(out/'public-v2-journal');harness=IntentHarness(backend,limits=controller_motion_limits(frozen),journal=log,sensors=NativeSensorPort(task,out/'public-v2-sensors'))
    try:result=qualified_replay(harness,payload,read_only_callbacks=callbacks,read_only_code_objects=codes)
    finally:log.close()
    (out/'public-v2-roundtrip-execution.json').write_text(json.dumps(result,indent=2))
    capture(task,True);save();task.physics_file.flush()
    if task.physics_substep_count-initial_native!=total:raise ValueError('Incomplete original inertia scoring clock; retain failed prefix')
    score=score_free_stop(task.physics_trace,settings,first_native_step=initial_native+start,decimation=1,control_dt=backend.dt)
    score.update(success=bool(score['target_success'] and result['all_public_actions_completed']),
        all_public_actions_completed=result['all_public_actions_completed'],public_interface_roundtrip=True,
        independent_score_window=dict(relative_start_tick=start,relative_ticks=total,native_clock_complete=True,original_predicates_unchanged=True))
    for name in ['public-v2-task-score.json','score.json']:(out/name).write_text(json.dumps(score,indent=2))
    (out/'public-v2-execution-role.json').write_text(json.dumps(dict(public_commands_only=True,whole_teacher_strategy_removed=True,
        private_teacher_inputs_consumed_by_executor=False,energy_gate_or_GT_inertia_used_for_control=False,
        own_force_reference_selects_registered_robot_servo=True,source_physics_and_scoring_unchanged=True),indent=2))
    outcome.update(score)
    return outcome
