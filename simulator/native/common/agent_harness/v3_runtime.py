"""Latched protocol failures for the v3 robot, separate from recoverable errors."""


def abort_backend_failure(harness,error,result,action_id):
    # An invalid native solve cannot support additional braking solves. End
    # execution on this measured interval and preserve the physical evidence.
    reason=getattr(error,'reason','backend_execution_failure')
    evidence=getattr(error,'evidence',dict(error=type(error).__name__+':'+str(error)))
    harness.failed=True;harness.terminated=True;harness.token=None
    harness.abort_reason=reason;harness.reference_tcp=None;harness.reference_width=None
    result.update(terminated=True,failed=True,termination_reason=reason,physical_goal_success=False,
        termination_authority='common v3 executor',fault_evidence=evidence)
    harness.emit('v3_protocol_abort',action_id=action_id,terminated=True,failed=True,
        termination_reason=reason,physical_goal_success=False,fault_evidence=evidence)


def abort_tracking_guard(harness, action_id, index):
    # Reuse the measured STOP path. A score reached while stopping after a
    # fatal tracking breach cannot turn that already failed execution into success.
    poll=harness._poll_environment_success
    harness._poll_environment_success=lambda:False
    ticks=0;status=dict(verified=False,reason='Stop not completed')
    try:
        harness._v3_takeover_requested=True
        ticks=harness._brake(action_id,index)
        more,status=harness._verify_stop(action_id,index)
        ticks+=more
    except Exception as error:
        status=dict(verified=False,reason='Bounded stop failed',error=type(error).__name__+':'+str(error))
    finally:
        harness._poll_environment_success=poll
        harness.failed=True;harness.terminated=True;harness.token=None
        harness.abort_reason='measured_tracking_guard'
        harness.reference_tcp=None;harness.reference_width=None
    result=dict(terminated=True,failed=True,termination_reason='measured_tracking_guard',physical_goal_success=False,
        termination_authority='common v3 executor',guard_stopping_ticks=ticks,physical_stop=status)
    harness.emit('v3_protocol_abort',action_id=action_id,action_index=index,**result)
    return result
