"""Complete frozen payload teacher capture, including controller reconstruction.

Actor remains gated: the native support-latch actuator has no public intent.
The latch is recorded as an explicit representation gap, never hidden in IK.
"""
import json
import os
import ast
import hashlib
import importlib.util
from pathlib import Path
import runpy


def replace_policy(raw,expected_sha):
    if hashlib.sha256(raw).hexdigest()!=expected_sha:raise ValueError('Frozen payload worker source changed')
    tree=ast.parse(raw);main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    region=next(n for n in main.body if isinstance(n,ast.Try) and n.finalbody)
    starts=[i for i,n in enumerate(region.body) if isinstance(n,ast.If) and 'JOINT8_GT_MAIN_ONLY' in ast.unparse(n.test)]
    if len(starts)!=1:raise ValueError('Ambiguous payload policy start')
    start=starts[0]
    ends=[i for i,n in enumerate(region.body) if i>start and isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and ast.unparse(n.value)=='capture(task, True)']
    if len(ends)!=1:raise ValueError('Ambiguous payload recording cleanup boundary')
    end=ends[0];policy=region.body[start:end];text=ast.unparse(ast.Module(body=policy,type_ignores=[]))
    if not all(s in text for s in ['task.latch_enabled = False','ctrl = Controller(task)','ctrl.aperture','score_trace']):raise ValueError('Payload reviewed policy markers changed')
    def digest(nodes):return hashlib.sha256(ast.dump(ast.Module(body=nodes,type_ignores=[])).encode()).hexdigest()
    proof=dict(source_sha256=expected_sha,policy_first_line=policy[0].lineno,policy_last_line=policy[-1].end_lineno,
        setup_ast_sha256=digest(region.body[:start]),cleanup_ast_sha256=digest(region.body[end:]),
        finally_ast_sha256=digest(region.finalbody),original_reset_setup_recording_and_cleanup_preserved=True,
        complete_initial_grasp_lift_transfer_and_place_policy_removed=True,private_teacher_callable_available=False)
    region.body=region.body[:start]+ast.parse('''from agent_harness.v2_payload_roundtrip import replay
replay(task,ctrl,out,capture)
''').body+region.body[end:]
    return ast.fix_missing_locations(tree),proof


def replay(task,ctrl,out,capture):
    from dataclasses import asdict
    from types import CodeType
    from .v2_backend import IntentFrankaBackend,RobotControlProfile
    from .v2_runtime import IntentHarness
    from .v2_contract import MotionLimits
    from .physical_actuators import NativeSupportLatch,PhysicalActuators
    from .gripper_force import ForceSample
    from .inhand_score import jaw_forces
    from .payload_score import evaluate
    from .public_roundtrip import qualified_replay
    from .runtime import Journal
    from .sensors import NativeSensorPort
    out=Path(out);payload=json.loads(Path('/teacher-public.json').read_text())
    profile=RobotControlProfile(pose_servo='integrated_twist',integrated_origin='hand',initial_reference='measured_on_first_track')
    devices=PhysicalActuators([NativeSupportLatch(task)])
    def forces():return ForceSample(tuple(jaw_forces(task.reaction_bridge.last)),task.step_count*ctrl.dt)
    backend=IntentFrankaBackend.from_task(task,control_profile=profile,physical_actuators=devices,jaw_force_callback=forces)
    initial=task.step_count
    (out/'public-v2-robot-capability.json').write_text(json.dumps(dict(profile=asdict(profile),native_drive=backend.native_drive_snapshot,
        physical_devices=devices.catalog(),private_reference_stream=False),indent=2))
    # The callback is the reviewed original sensor/logging function. Its
    # comprehension code objects contain only image/trace assembly; all other
    # worker and nested task-policy functions remain quarantined.
    assert capture.__name__=='capture' and Path(capture.__code__.co_filename).as_posix().endswith('/payload_balance/arm_worker.py')
    def comprehensions(code):
        found=[]
        for child in code.co_consts:
            if isinstance(child,CodeType):
                if child.co_name not in {'<listcomp>','<dictcomp>','<setcomp>','<genexpr>'}:
                    raise RuntimeError('Unreviewed nested payload sensor function')
                found.extend([child,*comprehensions(child)])
        return found
    reader_codes=comprehensions(capture.__code__);writer=capture.__globals__['write']
    log=Journal(out/'public-v2-journal');harness=IntentHarness(backend,limits=MotionLimits(control_dt_s=backend.dt),journal=log,
        sensors=NativeSensorPort(task,out/'public-v2-sensors'))
    try:
        result=qualified_replay(harness,payload,read_only_callbacks=(capture,writer),read_only_code_objects=reader_codes)
        (out/'public-v2-roundtrip-execution.json').write_text(json.dumps(result,indent=2))
    finally:log.close()
    task.physics_file.flush()
    rows=[json.loads(line) for line in (out/'physics-trace-private.jsonl').open()]
    lock=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['payload']
    source=Path(importlib.util.find_spec('payload_balance.model').origin).parents[1]
    score=evaluate(rows,task.settings,task.origin,source=source,source_sha256=lock['source_sha256']['payload_balance/model.py'])
    elapsed=0;release=None
    for atom in payload['actions']:
        if atom['action']=='SET_ACTUATOR' and atom['device_id']=='support_latch' and atom['enabled'] is False:
            if release is not None:raise ValueError('Ambiguous public support release window')
            release=elapsed+1
        elapsed+=round(atom['duration_s']/backend.dt)
    window=score.get('independent_score_window',{})
    complete=bool(release and window.get('native_intervals')==elapsed-release+1 and
        window.get('first_native_control_step')==initial+release and window.get('last_native_control_step')==initial+elapsed)
    window.update(public_release_relative_tick=release,expected_native_intervals=elapsed-release+1 if release else None,
        original_native_measurements_unchanged=True,public_device_schedule_matches_native_window=complete)
    score.update(native_goal_success=score['success'],all_public_actions_completed=result['all_public_actions_completed'],public_interface_roundtrip=True)
    score['success']=bool(score['success'] and result['all_public_actions_completed'] and complete)
    for name in ['public-v2-task-score.json','score-private.json']:(out/name).write_text(json.dumps(score,indent=2))
    (out/'public-v2-execution-role.json').write_text(json.dumps(dict(public_commands_only=True,
        private_teacher_inputs_consumed_by_executor=False,source_oracle_CLI_not_actor_input=True,
        independent_scoring_runs_after_execution=True,physical_latch_actuation_public=True),indent=2))


def join_public_epochs(epochs,dt=1/120):
    rows=[];actual=[]
    for intent,robot in epochs:
        if len(intent)!=len(robot) or not robot:raise ValueError('Incomplete payload capture epoch')
        if actual:
            a,b=actual[-1],robot[0]
            if a['control_step']!=b['control_step'] or any(abs(x-y)>1e-9 for x,y in zip(a['tcp_wxyz'],b['tcp_wxyz'])) or abs(a['gripper_width_m']-b['gripper_width_m'])>1e-9:
                raise ValueError('Native state/clock changed across controller reconstruction')
        begin=1 if actual else 0
        rows.extend(dict(r) for r in intent[begin:]);actual.extend(dict(r) for r in robot[begin:])
    for i,row in enumerate(rows):row['time_s']=i*dt
    if any(b['control_step']-a['control_step']!=1 for a,b in zip(actual,actual[1:])):
        raise ValueError('Payload public capture missed native steps')
    return rows,actual


def install_capture(task):
    from stiffness.actions import Controller
    from .teacher_intents import observe_friction_teacher,compile_tcp_intents
    from .v2_contract import MotionLimits
    out=Path(task.output_dir);original_init=Controller.__init__;active=None;epochs=[]
    native_step=task._step;events=[];latch=bool(task.latch_enabled);initial_step=task.step_count
    def sampled(*args,**kwargs):
        nonlocal latch
        current=bool(task.latch_enabled)
        if current!=latch:
            events.append(dict(first_relative_tick=task.step_count-initial_step+1,
                actuator='support_latch',enabled=current,previous_enabled=latch,
                source='native fixture state readback; not an Agent action'))
            latch=current
        return native_step(*args,**kwargs)
    task._step=sampled
    def finish_epoch():
        nonlocal active
        if active is None:return
        rows,initial,actual=active();epochs.append((rows,actual));active=None
    def initialized(ctrl,env,*args,**kwargs):
        nonlocal active
        if env is not task:return original_init(ctrl,env,*args,**kwargs)
        finish_epoch()
        value=original_init(ctrl,env,*args,**kwargs)
        active=observe_friction_teacher(task,ctrl,out/'public-teacher-epochs'/str(len(epochs)),
            track_has_velocity_intent=True,class_methods=True)
        return value
    Controller.__init__=initialized
    close=task.close;closed=False
    def closing(*args,**kwargs):
        nonlocal closed
        try:
            if not closed:
                closed=True;finish_epoch();task._step=native_step;Controller.__init__=original_init
                rows,actual=join_public_epochs(epochs)
                target=out/'public-teacher';target.mkdir()
                for filename,data in [('teacher-public-intents.jsonl',rows),('teacher-public-robot.jsonl',actual)]:
                    (target/filename).write_text(''.join(json.dumps(r)+'\n' for r in data))
                provenance=dict(complete_initial_grasp_lift_transfer_and_placement_observed=True,
                    native_intervals=len(rows)-1,controller_epochs=len(epochs),
                    constructor_seams_checked_on_public_robot_state=True,
                    physical_fixture_events=events,public_fixture_actuator_intent_available=False,
                    public_actor_launch_eligible=False,physical_teacher_not_modified=True)
                (out/'teacher-intent-provenance.json').write_text(json.dumps(provenance,indent=2))
                try:
                    payload=compile_tcp_intents(rows,actual[0],MotionLimits())
                    # Candidate robot intentions are retained server-side, but
                    # a robot-only tape cannot reproduce the fixture actuator.
                    (out/'teacher-public-robot-intents-candidate.json').write_text(json.dumps(payload))
                    reason='Native support latch changes need an explicit public physical actuator intent' if events else 'Payload fixture protocol still unqualified'
                    (out/'teacher-public-export-error.json').write_text(json.dumps(dict(error=reason,
                        robot_actions=len(payload['actions']),unrepresented_fixture_events=len(events),
                        full_public_export_qualified=False)))
                except Exception as error:
                    (out/'teacher-public-export-error.json').write_text(json.dumps(dict(error=str(error),physical_teacher_outcome_unchanged=True)))
        finally:close(*args,**kwargs)
    task.close=closing


def main():
    stage=os.environ['AGENT_HARNESS_STAGE']
    from isaaclab.app import AppLauncher
    launched=AppLauncher.__init__
    def ready(app,*args,**kwargs):
        value=launched(app,*args,**kwargs)
        import deploy.joint8_overhead_runtime as timing
        call=timing.call;installed=False
        def intercepted(name,function,*aa,**kw):
            nonlocal installed
            result=call(name,function,*aa,**kw)
            if name=='scene_reset':
                if installed:raise RuntimeError('Unexpected second payload reset')
                installed=True
                if stage=='teacher':install_capture(function.__self__)
            return result
        timing.call=intercepted
        return value
    AppLauncher.__init__=ready
    native_run=runpy.run_module
    def intercepted(module,*args,**kwargs):
        if stage=='replay' and module=='payload_balance.arm_worker':
            spec=importlib.util.find_spec(module);path=Path(spec.origin)
            lock=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['payload']
            tree,proof=replace_policy(path.read_bytes(),lock['source_sha256']['payload_balance/arm_worker.py'])
            out=Path(os.environ['JOINT8_PIPELINE_OUTPUT']);out.mkdir(parents=True,exist_ok=True)
            (out/'public-v2-source-boundary.json').write_text(json.dumps(proof,indent=2))
            return exec(compile(tree,str(path),'exec'),dict(__name__='__main__',__file__=str(path),__package__=spec.parent,__spec__=spec))
        return native_run(module,*args,**kwargs)
    runpy.run_module=intercepted
    try:native_run('deploy.main8_collect_runtime',run_name='__main__')
    finally:runpy.run_module=native_run


if __name__=='__main__':main()
