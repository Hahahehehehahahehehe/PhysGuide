"""Small public-interface STOP qualification, separate from task success."""
import json
from pathlib import Path


def qualification_actions(force=None):
    move=dict(action='TRACK_TCP',delta_position_m=[0.,0.,.006],duration_s=.4,end_linear_velocity_m_s=[0.,0.,.02])
    if force is not None:move['gripper_force_per_jaw_n']=force
    return [move,dict(action='STOP')]


def run_stop(backend,task,out,*,read_only_callbacks=(),force=None):
    from .runtime import Journal
    from .sensors import NativeSensorPort
    from .v2_contract import MotionLimits
    from .v2_runtime import IntentHarness
    from .v2_quarantine import public_execution_only
    out=Path(out);log=Journal(out/'public-v2-journal')
    harness=IntentHarness(backend,limits=MotionLimits(control_dt_s=backend.dt),journal=log,
        sensors=NativeSensorPort(task,out/'public-v2-sensors'))
    actions=qualification_actions(force)
    from .v2_contract import validate_intents
    from .v2_planner import plan_chunk
    # Validate every submitted chunk before any movement. STOP is required to
    # end its chunk; a suffix cannot be used as an accepted cancellation test.
    plan_chunk(validate_intents(actions[:1],harness.limits),backend.read(),harness.limits)
    validate_intents(actions[1:],harness.limits)
    (out/'public-v2-stop-intents.json').write_text(json.dumps(dict(public_actions_only=True,actions=actions),indent=2))
    initial=backend.read();results=[]
    try:
        with public_execution_only(read_only_callbacks=read_only_callbacks):
            observation=harness.observe()
            move=harness.execute(observation_version=observation['observation_version'],observation_token=observation['observation_token'],
                action_id='stop-qualification-moving-prefix',actions=actions[:1]);results.append(move)
            if move['failed'] or not move.get('moving_endpoint_authorized'):raise RuntimeError('Moving STOP prefix did not execute')
            moving=backend.physical_stop_status()
            if moving.get('maximum_arm_velocity_rad_s',0.)<=.01:raise RuntimeError('STOP qualification did not establish measured arm motion')
            observation=harness.observe()
            stop=harness.execute(observation_version=observation['observation_version'],observation_token=observation['observation_token'],
                action_id='stop-qualification-terminal-stop',actions=actions[1:]);results.append(stop)
            last=harness.observe();item=stop['actions'][0]
        passed=bool(not stop['failed'] and item['physical_stop']['verified'] and item['physical_stop']['stable_samples']>=3 and stop['discarded_suffix']==0)
        report=dict(scope='public STOP robot capability only; original task goal not evaluated',
            passed=passed,full_task_replay_tested=False,task_success=None,private_reference_stream_used=False,
            task_policy_called=False,arm_boundary=backend.boundary.arm_mode,finger_boundary=backend.boundary.finger_mode,
            moving_prefix_readback=moving,stop_readback=item['physical_stop'],stop_ticks=item['steps_executed'],
            stop_duration_s=item['duration_executed_s'],discarded_suffix=stop['discarded_suffix'],
            stop_terminal_chunk_contract_respected=True,queued_suffix_cancellation_tested=False,
            total_physics_ticks=backend.read().control_step-initial.control_step,sensor_observations=harness.sensors.index)
        (out/'public-v2-stop-result.json').write_text(json.dumps(report,indent=2))
        if not passed:raise RuntimeError('Physical STOP qualification failed')
        return report
    finally:log.close()


def inertia_stop(task,ctrl,out):
    from .v2_backend import IntentFrankaBackend,PlantBoundary
    import inertia_turntable.arm_control as geometry
    callback=task.trace_callback;closure={n:c.cell_contents for n,c in zip(callback.__code__.co_freevars,callback.__closure__ or ())}
    # Sensor capture and pure boundary geometry only, never ArmController,
    # calibration, the energy release gate or contact-torque admittance.
    reviewed=[callback,callback.__globals__['write'],callback.__globals__['normal_loads']]
    if 'warn' in closure:reviewed.append(closure['warn'])
    reviewed.extend(getattr(geometry,n) for n in ['predict_rigid_points','predict_from_displacement','predict_from_two_step_displacement'])
    ctrl.phase=task.phase='public_stop_qualification'
    boundary=PlantBoundary(arm_mode='kinematic',finger_mode='kinematic',kinematic_velocity='command',
        reference='current frozen inertia source prescribed robot boundary; original gels and rotor unchanged')
    backend=IntentFrankaBackend.from_task(task,boundary=boundary)
    report=run_stop(backend,task,out,read_only_callbacks=tuple(reviewed))
    return dict(public_v2_stop_passed=report['passed'],task_success_tested=False,full_flow_complete=False,
        is_agent_evaluation=False,original_task_goal_not_evaluated=True)
