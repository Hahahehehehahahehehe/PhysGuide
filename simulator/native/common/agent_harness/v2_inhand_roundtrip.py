"""Frozen hand teacher observation and source-gated public-only actor."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy

_FORCE={}


def replace_policy_suffix(raw,expected_sha):
    """Keep frozen reset/setup/except/finally; remove every expert policy call."""
    if hashlib.sha256(raw).hexdigest()!=expected_sha:raise ValueError('Frozen hand worker mismatch')
    tree=ast.parse(raw);main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    regions=[n for n in main.body if isinstance(n,ast.Try) and n.finalbody]
    if len(regions)!=1:raise ValueError('Ambiguous hand setup boundary')
    region=regions[0];cuts=[i for i,n in enumerate(region.body) if isinstance(n,ast.Assign) and
        any(isinstance(t,ast.Attribute) and ast.unparse(t)=='task.physics_file' for t in n.targets)]
    if len(cuts)!=1:raise ValueError('Missing native trace opening boundary')
    cut=cuts[0]+1;policy=region.body[cut:]
    calls={ast.unparse(n.func) for stmt in policy for n in ast.walk(stmt) if isinstance(n,ast.Call)}
    if not {'preload','ExpertController','score_trace','ctrl.step','measured'}<=calls:
        raise ValueError('Reviewed original hand policy markers changed')
    def digest(nodes):return hashlib.sha256(ast.dump(ast.Module(body=nodes,type_ignores=[])).encode()).hexdigest()
    proof=dict(source_sha256=expected_sha,original_setup_ast_sha256=digest(region.body[:cut]),
        original_finally_ast_sha256=digest(region.finalbody),original_handlers_ast_sha256=hashlib.sha256(ast.dump(region.handlers[0]).encode()).hexdigest(),
        policy_first_line=policy[0].lineno,policy_last_line=policy[-1].end_lineno,
        original_setup_preserved=True,original_except_and_finally_preserved=True,
        expert_policy_removed=True,teacher_private_callable_available_to_actor=False)
    replacement=ast.parse('''from agent_harness.v2_inhand_roundtrip import replay
replay(task,ctrl,out,ref,save)
''').body
    region.body=region.body[:cut]+replacement
    return ast.fix_missing_locations(tree),proof


def replay(task,ctrl,out,ref,save):
    current=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['inhand']
    if current.get('public_replay_blocked_reason'):
        raise RuntimeError(current['public_replay_blocked_reason'])
    from dataclasses import asdict
    from .runtime import Journal
    from .sensors import NativeSensorPort
    from .v2_backend import IntentFrankaBackend,RobotControlProfile
    from .gripper_force import ForceSample,FinitePreloadCapability
    from .v2_runtime import IntentHarness
    from .v2_contract import controller_motion_limits
    from .public_roundtrip import qualified_replay
    from .v2_com_roundtrip import passive_tail_start_tick
    from .inhand_score import jaw_forces,evaluate
    from sim.tcp import get_tcp_pose
    from deploy.main8_collect_recording import capture_n0_baseline
    payload=json.loads(Path('/teacher-public.json').read_text())
    profile=RobotControlProfile(pose_servo='integrated_twist',integrated_origin='hand',
        initial_reference='measured_on_first_track')
    def forces():return ForceSample(tuple(jaw_forces(task.reaction_bridge.last)),task.step_count*ctrl.dt)
    pressure=None
    if current.get('pressure_force_capability'):
        from .pressure_force import PressureForceCapability
        pressure=PressureForceCapability(**current['pressure_force_capability'])
    backend=IntentFrankaBackend.from_task(task,control_profile=profile,
        finite_preload_capability=None if pressure else FinitePreloadCapability(),pressure_force_capability=pressure,jaw_force_callback=forces)
    for name,expected in [('stiffness',100000.),('damping',1000.),('effort_limits',50.)]:
        if any(abs(backend.native_drive_snapshot[name][i]-expected)>1e-8 for i in backend.finger_ids):
            raise RuntimeError('Published hand native drive capability mismatch')
    (out/'public-v2-robot-capability.json').write_text(json.dumps(dict(profile=asdict(profile),
        finite_preload=None if pressure else asdict(FinitePreloadCapability()),pressure_force=None if pressure is None else asdict(pressure),native_drive=backend.native_drive_snapshot,
        reference_source='own live native robot state/targets only; no teacher reference history'),indent=2))
    main_start,main_ticks=passive_tail_start_tick(payload['actions'],backend.dt)
    initial=task.step_count;origin=None;native_step=task._step;baseline=False
    def sampled(*args,**kwargs):
        nonlocal origin,baseline
        result=native_step(*args,**kwargs);relative=task.step_count-initial
        # Same read-only unloaded calibration at the original 12-tick boundary.
        if relative==12:
            baseline=bool(capture_n0_baseline(task,out))
            if not baseline:raise RuntimeError('No genuine unloaded native baseline')
        if relative==main_start:origin=get_tcp_pose(task._robot_manager).p.copy().tolist()
        return result
    task._step=sampled
    log=Journal(out/'public-v2-journal')
    harness=IntentHarness(backend,limits=controller_motion_limits(current,control_dt_s=backend.dt),journal=log,
        sensors=NativeSensorPort(task,out/'public-v2-sensors'))
    try:
        execution=qualified_replay(harness,payload)
        (out/'public-v2-roundtrip-execution.json').write_text(json.dumps(execution,indent=2))
    finally:task._step=native_step;log.close()
    # Evaluation begins only after the public policy quarantine has ended.
    task.physics_file.flush()
    lock=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['inhand']
    rows=[json.loads(line) for line in (out/'physics-trace-private.jsonl').open()]
    if origin is None:score=dict(success=False,reason='Public replay ended before main score window',checks=dict(full_duration=False))
    else:score=evaluate(rows,initial_step=initial,main_start_tick=main_start,main_ticks=main_ticks,origin=origin,
        settings=ref,ground_height=float(task.cfg.uipc_sim.ground_height),
        source=Path(importlib.util.find_spec('inhand_pivot.model').origin).parents[1],source_hashes=lock['source_sha256'])
    score.update(native_goal_success=score['success'],all_public_actions_completed=execution['all_public_actions_completed'],
        public_interface_roundtrip=True,unloaded_native_baseline=baseline)
    if current.get('pressure_force_capability'):
        from .inhand_preparation_score import evaluate as preparation_score
        proprio=[e['record']['measured'] for e in map(json.loads,(out/'public-v2-journal/events.jsonl').open()) if e['record']['kind']=='executed_tick']
        score['preparation_readback']=preparation_score(rows,proprio,payload['actions'],initial_step=initial,
            source=Path(importlib.util.find_spec('inhand_pivot.model').origin).parents[1],source_hashes=lock['source_sha256'],finger_ids=backend.finger_ids,dt=backend.dt)
    score['success']=bool(score['success'] and execution['all_public_actions_completed'])
    for name in ['public-v2-task-score.json','result.json']:(out/name).write_text(json.dumps(score,indent=2))
    save()
    from vla_data.n0_vtla import UPSTREAM_COMMIT
    (out/'n0-summary.json').write_text(json.dumps(dict(native_sensor_frames=json.loads((out/'vla/recording.json').read_text())['sensor_frames'],
        upstream_commit=UPSTREAM_COMMIT,canonical_input_api='vla_data.n0_vtla.canonical_sample',
        raw_native_archives_ready=True,materialized_export_on_GPU=False,requires_CPU_quality_check=True)))
    (out/'status.json').write_text(json.dumps(dict(state='complete',goal_success=score['success'],
        role='isolated public actor; no resident collection completion claimed')))


def record_preload(task,force):
    # Observe the physical force prescription, never its private q/velocity
    # preload implementation or the GT pose/slip controller which selected it.
    value=float(force)
    _FORCE[id(task)]=value


def observe_constructor():
    from stiffness.actions import Controller
    from .teacher_intents import observe_friction_teacher,compile_tcp_intents
    from .v2_contract import MotionLimits
    original=Controller.__init__;active=set()
    def initialized(ctrl,task,*args,**kwargs):
        value=original(ctrl,task,*args,**kwargs);out=Path(os.environ['JOINT8_PIPELINE_OUTPUT'])
        if not (out/'inhand-native-drive-audit.json').exists():return value
        if id(task) in active:raise RuntimeError('Unexpected second hand controller in one teacher scene')
        active.add(id(task))
        def grip_reader(controller):
            if id(task) in _FORCE:return dict(gripper_force_per_jaw_n=_FORCE[id(task)])
            # Explicit pre-episode open reference from the frozen config.
            return dict(gripper_width_m=2.*float(task.settings['open_joint_m']),gripper_reference_active=False)
        close=observe_friction_teacher(task,ctrl,out/'public-teacher',class_methods=True,
            grip_reader=grip_reader,track_has_velocity_intent=True)
        native_close=task.close;closed=False
        def closing(*aa,**kw):
            nonlocal closed
            try:
                if not closed:
                    closed=True;rows,initial,actual=close()
                    if getattr(task,'physics_file',None):task.physics_file.flush()
                    result=json.loads((out/'result.json').read_text()) if (out/'result.json').exists() else {}
                    lock=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['inhand']
                    (out/'teacher-intent-provenance.json').write_text(json.dumps(dict(
                        source_id=lock['source_id'],complete_initial_grasp_lift_and_pivot_observed=True,
                        preparation_force_observed_after_physical_scaling=bool(lock.get('preparation_force_tap_required')),
                        native_intervals=len(rows)-1,observations=len(actual),native_goal_success=result.get('success'),
                        force_prescription_before_preload_observed=True,private_preload_references_not_exported=True,
                        GT_pose_slip_brake_and_force_selection_remain_teacher_only=True,
                        public_actor_run=False),indent=2))
                    try:
                        from .v2_contract import controller_motion_limits
                        payload=compile_tcp_intents(rows,initial,controller_motion_limits(lock),allow_force_ramps=bool(lock.get('linear_physical_force_ramps')))
                        (out/'teacher-public-actions.json').write_text(json.dumps(payload))
                    except Exception as error:
                        (out/'teacher-public-export-error.json').write_text(json.dumps(dict(error=str(error),physical_teacher_outcome_unchanged=True)))
            finally:value=native_close(*aa,**kw)
            return value
        task.close=closing
        return value
    Controller.__init__=initialized


def instrument_force_prescription(raw,expected_sha):
    if hashlib.sha256(raw).hexdigest()!=expected_sha:raise ValueError('Frozen soft-hand worker hash mismatch')
    tree=ast.parse(raw);preloads=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='preload']
    if len(preloads)!=1 or [a.arg for a in preloads[0].args.args]!=['force']:
        raise ValueError('Published hand preload interface changed')
    statements=ast.parse('''from agent_harness.v2_inhand_roundtrip import record_preload
record_preload(task,force)
''').body
    preloads[0].body=statements+preloads[0].body
    return ast.fix_missing_locations(tree)


def instrument_preparation_force(raw,expected_sha):
    """Teacher-only observation after input50 becomes physical80..50 N.

    Native feedback, gains, contact guards and handoff remain unchanged. This
    tap does not export a drive-bank selection or a preparation phase to Agent.
    """
    if hashlib.sha256(raw).hexdigest()!=expected_sha:
        raise ValueError('Frozen hand preparation hash mismatch')
    tree=ast.parse(raw)
    classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PreparationGrip']
    if len(classes)!=1:raise ValueError('Ambiguous native preparation class')
    methods=[n for n in classes[0].body if isinstance(n,ast.FunctionDef) and n.name=='command']
    if len(methods)!=1 or [a.arg for a in methods[0].args.args]!=['self','force']:
        raise ValueError('Native preparation command interface changed')
    method=methods[0]
    cuts=[i for i,n in enumerate(method.body) if isinstance(n,ast.Assign) and
          any(isinstance(t,ast.Name) and t.id=='force' for t in n.targets)]
    if len(cuts)!=1 or ast.unparse(method.body[cuts[0]].value)!='input_force * (1.6 - 0.6 * self.handoff_blend)':
        raise ValueError('Reviewed physical preparation force scaling changed')
    tap=ast.parse('''from agent_harness.v2_inhand_roundtrip import record_preload
record_preload(self.task,force)
''').body
    i=cuts[0]+1;method.body=method.body[:i]+tap+method.body[i:]
    return ast.fix_missing_locations(tree)


def install_preparation_tap(source,hashes):
    import sys
    import types
    from .inhand_preparation_score import preparation_source
    relative = preparation_source(hashes)
    name = 'deploy.' + Path(relative).stem
    if name in sys.modules:raise RuntimeError('Preparation module loaded before passive observer')
    path=Path(source)/relative
    tree=instrument_preparation_force(path.read_bytes(),hashes[relative])
    module=types.ModuleType(name);module.__file__=str(path);module.__package__='deploy'
    exec(compile(tree,str(path),'exec'),vars(module));sys.modules[name]=module


def main():
    module='inhand_pivot.soft_main_worker';spec=importlib.util.find_spec(module);path=Path(spec.origin)
    lock=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['inhand']
    if os.environ['AGENT_HARNESS_STAGE']=='teacher':
        from isaaclab.app import AppLauncher
        from .v2_inhand_roundtrip import observe_constructor as install
        original_app=AppLauncher.__init__
        def ready(app,*args,**kwargs):
            value=original_app(app,*args,**kwargs)
            if lock.get('preparation_force_tap_required'):
                install_preparation_tap(path.parents[1],lock['source_sha256'])
            install();return value
        AppLauncher.__init__=ready
        tree=instrument_force_prescription(path.read_bytes(),lock['source_sha256']['inhand_pivot/soft_main_worker.py'])
    else:
        tree,proof=replace_policy_suffix(path.read_bytes(),lock['source_sha256']['inhand_pivot/soft_main_worker.py'])
        out=Path(os.environ['JOINT8_PIPELINE_OUTPUT']);out.mkdir(parents=True,exist_ok=True)
        (out/'public-v2-source-boundary.json').write_text(json.dumps(proof,indent=2))
    scope=dict(__name__='__main__',__file__=str(path),__package__=spec.parent,__spec__=spec)
    exec(compile(tree,str(path),'exec'),scope)


if __name__=='__main__':main()
