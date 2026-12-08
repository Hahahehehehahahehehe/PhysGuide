"""Current COM reset/teacher/independent-score port, with no policy in replay."""
import json
import os
from pathlib import Path
import runpy


def passive_tail_start_tick(actions,dt):
    """Evaluator clock from public intents only; no teacher phases/GT input."""
    ticks=0;last_track=None
    for atom in actions:
        duration=atom.get('duration_s')
        if duration is None or abs(duration/dt-round(duration/dt))>1e-7:
            raise ValueError('Rest-window qualification requires explicit public clock')
        ticks+=round(duration/dt)
        if atom['action']=='TRACK_TCP':last_track=ticks
        elif atom['action'] not in {'HOLD','SET_GRIPPER'}:raise ValueError('Unsupported evaluator window action')
    if last_track is None or last_track==ticks:raise ValueError('No trailing passive evaluation window')
    return last_track,ticks-last_track


def robot_backend(task,ctrl):
    """Same frozen COM robot boundary for replay and primitive qualification."""
    from .v2_backend import IntentFrankaBackend,PlantBoundary
    from .gripper_force import ForceSample
    import numpy as np
    boundary=PlantBoundary(arm_mode='kinematic',finger_mode='dynamic',arm_activate_on_track=True,
        reference='current COM arm-only boundary for TCP motion; original dynamic20N fingers')
    def forces():
        pads=list(task.reaction_bridge.last.values());values=[0.,0.]
        if len(pads)==2:
            axis=np.asarray(pads[1]['body_position_world_m'])-pads[0]['body_position_world_m'];axis/=max(np.linalg.norm(axis),1e-12)
            values=[float(abs(np.dot(p['contact_force_world_N'],axis))) for p in pads]
        return ForceSample(tuple(values),task.step_count*ctrl.dt)
    def backing():
        from uipc import builtin,view
        task.sim.forward()
        for pad in task._tactile_manager.tactiles.values():
            attach=pad.attachment;aim=np.asarray(attach._compute_aim_positions()).reshape(-1,3,1)
            geometry=pad.gelpad.geo_slot_list[0].geometry();ids=np.asarray(attach.attachment_points_idx,dtype=int)
            view(geometry.vertices().find(builtin.aim_position))[ids]=aim
    return IntentFrankaBackend.from_task(task,boundary=boundary,jaw_force_callback=forces,boundary_before_step=backing)


def handoff(original,name,function,task,ctrl,*args,**kwargs):
    out=Path(task.output_dir);mode=os.environ['AGENT_HARNESS_STAGE']
    if mode=='teacher':
        from .teacher_intents import observe_friction_teacher,compile_tcp_intents
        from .v2_contract import MotionLimits
        close=observe_friction_teacher(task,ctrl,out/'public-teacher')
        try:
            score=original(name,function,task,ctrl,*args,**kwargs)
            (out/'teacher-native-task-score.json').write_text(json.dumps(score,indent=2))
            return score
        finally:
            rows,initial,actual=close();payload=compile_tcp_intents(rows,initial,MotionLimits())
            (out/'teacher-public-actions.json').write_text(json.dumps(payload))
    from .runtime import Journal
    from .v2_backend import IntentFrankaBackend,PlantBoundary
    from .v2_runtime import IntentHarness
    from .v2_contract import MotionLimits
    from .gripper_force import ForceSample
    from .public_roundtrip import qualified_replay
    from .sensors import NativeSensorPort
    import numpy as np
    from balance.contracts import score_balance
    backend=robot_backend(task,ctrl)
    payload=json.loads(Path('/teacher-public.json').read_text())
    rest_start,rest_ticks=passive_tail_start_tick(payload['actions'],backend.dt)
    initial_step=task.step_count
    score=None;stable=0.;previous=task.beam.get_pose();step=task._step
    def sampled(*a,**kw):
        nonlocal score,stable,previous
        value=step(*a,**kw);pose=task.beam.get_pose();delta=previous.R.T@pose.R
        omega=float(np.arccos(np.clip((np.trace(delta)-1)/2,-1,1))/ctrl.dt);velocity=(pose.p-previous.p)/ctrl.dt;previous=pose
        s=task.settings
        score=score_balance(pose.p,pose.R,task.actual_com_local,velocity,omega,[v['contact_force_norm_N'] for v in task.reaction_bridge.last.values()],
            support_center=[*s['support_center_xy_m'],float(task.cfg.uipc_sim.ground_height)],support_size=s['support_size_m'],
            beam_height=s['beam_size_m'][2],table_height=float(task.cfg.uipc_sim.ground_height),stable_for=stable,settings=s)
        stable=stable+ctrl.dt if score['instantaneously_valid'] and task.step_count-initial_step>rest_start else 0.
        score.update(stable_for_s=stable,success=bool(score['instantaneously_valid'] and stable>=s['stable_duration_s']))
        return value
    task._step=sampled
    log=Journal(out/'public-v2-journal');harness=IntentHarness(backend,limits=MotionLimits(control_dt_s=backend.dt),journal=log,
        sensors=NativeSensorPort(task,out/'public-v2-sensors'))
    try:
        result=qualified_replay(harness,payload)
        (out/'public-v2-roundtrip-execution.json').write_text(json.dumps(result,indent=2))
        if score is None:raise RuntimeError('No independent native COM score samples')
        score.update(all_public_actions_completed=result['all_public_actions_completed'],public_interface_roundtrip=True)
        score['independent_score_window']=dict(source='trailing public passive window after final TCP goal',
            relative_start_tick=rest_start,duration_ticks=rest_ticks,actual_evaluated_ticks=task.step_count-initial_step-rest_start)
        score['success']=bool(score['success'] and result['all_public_actions_completed'])
        (out/'public-v2-task-score.json').write_text(json.dumps(score,indent=2))
        return score
    finally:
        task._step=step;log.close()


def main():
    from isaaclab.app import AppLauncher
    original=AppLauncher.__init__
    def initialized(app,*args,**kwargs):
        value=original(app,*args,**kwargs)
        import deploy.joint8_overhead_runtime as timing
        call=timing.call
        def intercepted(name,function,*aa,**kw):
            if name=='execution_motion_capture' and getattr(function,'__name__','')=='place':
                return handoff(call,name,function,*aa,**kw)
            return call(name,function,*aa,**kw)
        timing.call=intercepted
        return value
    AppLauncher.__init__=initialized
    runpy.run_module('deploy.main8_collect_runtime',run_name='__main__')


if __name__=='__main__':main()
