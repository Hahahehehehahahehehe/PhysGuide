"""Pure Youngs execution: frozen reset, public intentions, native measurements.

No fixture strategy step, material-dependent gain, private phase schedule or
teacher robot state is consumed. Numeric routing uses only this executor's
already authorized chunk and its live environmental contact measurements.
"""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys
import types


def replace_continuation(raw,expected_sha256):
    if hashlib.sha256(raw).hexdigest()!=expected_sha256:raise ValueError('Frozen Youngs worker changed')
    tree=ast.parse(raw);functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='continue_episode']
    if len(functions)!=1:raise ValueError('Ambiguous Youngs continuation')
    function=functions[0];calls={ast.unparse(n.func) for n in ast.walk(function) if isinstance(n,ast.Call)}
    if not {'ContinuousFixture','fixture.grasp_fixed_force','choose','fixture.score'}<=calls:
        raise ValueError('Unreviewed Youngs worker strategy boundary')
    mains=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main']
    if len(mains)!=1:raise ValueError('Missing original reset/cleanup worker')
    before=ast.dump(mains[0]);original=ast.dump(function)
    function.body=ast.parse('''from agent_harness.youngs_public_port import execute_public
return execute_public(args,task=task,controller=controller)
''').body
    ast.fix_missing_locations(tree)
    assert ast.dump(mains[0])==before
    return tree,dict(source_sha256=expected_sha256,whole_probe_prediction_GT_and_main_strategy_removed=True,
        removed_continuation_ast_sha256=hashlib.sha256(original.encode()).hexdigest(),
        original_main_reset_cleanup_ast_sha256=hashlib.sha256(before.encode()).hexdigest(),
        original_reset_and_finally_preserved=True,teacher_callable_in_actor=False)


def load_overlays(frozen):
    from .youngs_native_port import prepare
    control_spec=importlib.util.find_spec('deploy.joint8_softgel_control')
    source=Path(control_spec.origin).parents[1]
    blocks,proof=prepare(source,frozen['source_sha256'])
    import deploy
    for module,key in [('deploy.joint8_softgel_control','robot_overlay'),('deploy.joint8_softgel_multirate','cadence_overlay')]:
        path=source/(module.replace('.','/')+'.py');value=types.ModuleType(module)
        value.__file__=str(path);value.__package__='deploy';sys.modules[module]=value
        value.__spec__=importlib.util.spec_from_file_location(module,path)
        setattr(deploy,module.rsplit('.',1)[1],value)
        exec(compile(blocks[key],str(path),'exec'),value.__dict__)
    return blocks,proof


def execute_public(args,*,task,controller):
    import math
    import numpy as np
    from cylinder_task.continuous_scene import ContinuousFixture
    from stiffness.labels import normal_loads
    from .runtime import Journal
    from .v2_backend import IntentFrankaBackend,PlantBoundary,RobotControlProfile
    from .v2_contract import controller_motion_limits
    from .v2_runtime import IntentHarness
    from .public_roundtrip import qualified_replay
    from .adaptive_force import AdaptiveForceCapability
    from .gripper_force import ForceSample
    from .softgel_boundary import NativeFingerSlew
    from .numerical_queue import OwnCadenceQueue
    from .native_cadence import advance_public_native
    from .youngs_measurement import measurement_function
    from .youngs_score import score_measurements,native_floor_measurements
    from .sensors import NativeSensorPort
    out=Path(args.output_dir)
    frozen=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['youngs']
    source=Path(importlib.util.find_spec('cylinder_task.continuous_scene').origin).parents[1]
    fixture=ContinuousFixture(task,controller,out)
    fixture.phase='public_execution';fixture.capture_callback=None
    task._public_intent_robot_boundary=True
    task._public_native_finger_slew=NativeFingerSlew(.02,.02)
    measure,measurement_proof=measurement_function((source/'cylinder_task/continuous_scene.py').read_bytes(),
        expected_sha256=frozen['source_sha256']['cylinder_task/continuous_scene.py'],
        namespace=dict(np=np,time=__import__('time'),write=lambda p,v:Path(p).write_text(json.dumps(v))))
    def jaw_forces():
        values=normal_loads(task.reaction_bridge.last)['signed_normal_force_N']
        age=getattr(task,'_multirate_pending',0)/120
        return ForceSample(tuple(max(0.,float(v)) for v in values),task.step_count*controller.dt-age)
    force_registration=frozen['adaptive_force_capability']
    assert force_registration['maximum_full_width_speed_m_s']==fixture.s['clamp_max_speed_m_s']
    force_capability=AdaptiveForceCapability(**{k:v for k,v in force_registration.items() if k in AdaptiveForceCapability.__dataclass_fields__})
    backend=IntentFrankaBackend.from_task(task,
        boundary=PlantBoundary(arm_mode='kinematic',finger_mode='kinematic',kinematic_velocity='command',native_arm_sync=True,native_finger_sync=True),
        control_profile=RobotControlProfile(pose_servo='integrated_twist',integrated_origin='hand',initial_reference='measured_on_first_track',pose_velocity_feedforward=False),
        adaptive_force_capability=force_capability,jaw_force_callback=jaw_forces)
    assert abs(backend.dt-1/120)<1e-12 and task.cfg.decimation==1
    queue=OwnCadenceQueue(dt=backend.dt,contact_motion_speed_m_s=fixture.s['insertion_speed_m_s'])
    def prepare(segments):
        state=backend.read();queue.prepare(segments,now=state.time_s,initial_position=state.tcp_wxyz[:3],initial_force=backend.force_target)
    backend.prepare_authorized_segments=prepare
    first_contact_context=None;context_log=[]
    def advance():
        nonlocal first_contact_context
        state=backend.read();forces=fixture.board_forces()
        axis=max(0.,-sum(float(v[2]) for v in forces.values()))
        age=getattr(task,'_multirate_pending',0)/120
        context=queue.next(now=state.time_s,contact_force_n=axis,contact_sample_time_s=state.time_s-age)
        row=advance_public_native(task,fixture,measure,context=context)
        if context.physical_intent=='contact_motion' and first_contact_context is None:first_contact_context=row['step']
        context_log.append(dict(relative_tick=row['step'],**context.numerical_settings()))
        if row['socket_axis_force_n']>fixture.s['axial_force_cap_n']*(1+fixture.s['axial_force_overshoot_fraction']):
            raise RuntimeError('Original absolute axial force cap exceeded; retain measured failed prefix')
        if row['step']%80==0:(out/'status.json').write_text(json.dumps(dict(state='running',physics_steps=row['step'])))
    backend.advance=advance
    payload=json.loads(Path('/teacher-public.json').read_text())
    journal=Journal(out/'public-v2-journal')
    harness=IntentHarness(backend,limits=controller_motion_limits(frozen),journal=journal,sensors=NativeSensorPort(task,out/'public-v2-sensors'))
    (out/'public-v2-execution-role.json').write_text(json.dumps(dict(public_commands_only=True,
        private_teacher_inputs_consumed_by_executor=False,fixture_policy_step_called=False,
        native_numerics_from_own_authorized_chunk_and_live_contact=True,
        GT_material_or_object_pose_used_for_control=False,measurement=measurement_proof),indent=2))
    try:
        result=qualified_replay(harness,payload)
    finally:
        journal.close()
        (out/'trace.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in fixture.trace))
        (out/'public-native-context.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in context_log))
    (out/'public-v2-roundtrip-execution.json').write_text(json.dumps(result,indent=2))
    # The independent evaluator resolves the final intended public target
    # against the public fixture catalog after all robot execution has ended.
    goal=next(a['target_tcp_wxyz'] for a in reversed(payload['actions']) if a['action']=='TRACK_TCP')
    hole=min(fixture.design['holes'],key=lambda h:math.dist(h['center_world_xy_m'],goal[:2]))
    fixture.select_hole(hole['hole_id'])
    scoring_rows=[dict(r,bottom_xy_error_to_hole_m=float(np.linalg.norm(np.asarray(r['bottom_center_xy_world_m'])-fixture.hole_target_xy))) for r in fixture.trace]
    measurements=native_floor_measurements(fixture)
    if first_contact_context is None:
        score=dict(success=False,reason='No publicly derived contact-motion window')
    else:
        score=score_measurements(scoring_rows,fixture.s,first_insertion_step=first_contact_context,control_dt=backend.dt,**measurements)
    score.update(all_public_actions_completed=result['all_public_actions_completed'],public_interface_roundtrip=True,
        independent_score_window=dict(source='own authorized motion/contact context; post-execution public goal geometry',
            relative_start_tick=first_contact_context,native_intervals=len(fixture.trace),chosen_public_hole_id=hole['hole_id']),
        success=bool(score['success'] and result['all_public_actions_completed']))
    for name in ['public-v2-task-score.json','score.json']:(out/name).write_text(json.dumps(score,indent=2))
    (out/'result.json').write_text(json.dumps(dict(state='complete',success=score['success'],public_interface_roundtrip=True)))
    (out/'status.json').write_text(json.dumps(dict(state='complete',success=score['success'])))
    return score


def main():
    frozen=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['youngs']
    load_overlays(frozen)
    original=runpy.run_module
    def intercepted(module,*args,**kwargs):
        if module!='cylinder_task.continuous_worker':return original(module,*args,**kwargs)
        spec=importlib.util.find_spec(module);path=Path(spec.origin)
        tree,proof=replace_continuation(path.read_bytes(),frozen['source_sha256']['cylinder_task/continuous_worker.py'])
        out=Path(os.environ['JOINT8_PIPELINE_OUTPUT']);out.mkdir(parents=True,exist_ok=True)
        (out/'public-v2-source-boundary.json').write_text(json.dumps(proof,indent=2))
        return exec(compile(tree,str(path),'exec'),dict(__name__='__main__',__file__=str(path),__package__=spec.parent,__spec__=spec))
    runpy.run_module=intercepted
    try:original('deploy.main8_collect_runtime',run_name='__main__')
    finally:runpy.run_module=original
