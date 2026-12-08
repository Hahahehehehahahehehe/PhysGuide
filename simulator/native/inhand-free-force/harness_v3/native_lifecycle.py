"""Lifecycle entry from executed public preparation, never a controller."""
import copy,functools,json,math,os
from pathlib import Path

PROFILE='uniform_gt_tools_environment_handoff_v1'
LEARNED_HAND_PROFILE='learned_hand_executed_preparation_v2'


def learned_hand(session):
    return (session.task_name=='inhand' and
            (session.prediction or {}).get('source')=='learned_predictor')

def force_command_eligible(session):
    target=getattr(session.harness.backend,'force_target',None)
    reference=getattr(session.harness.backend,'force_reference_target',None)
    if not all(isinstance(x,(int,float)) and math.isfinite(x) for x in [target,reference]):return False
    if session.main_force_limit_n is not None and max(target,reference)>session.main_force_limit_n+1e-8:return False
    if session.main_force_choices_n and (not any(abs(target-x)<1e-8 for x in session.main_force_choices_n) or abs(target-reference)>1e-8):return False
    return True

def record_executed_prefix(session,request,result,before):
    previous=before
    for atom,outcome in zip(request['actions'],result.get('actions',[])):
        ticks=outcome.get('steps_executed',0);actual=outcome.get('actual')
        if not isinstance(ticks,int) or ticks<=0 or not isinstance(actual,dict):break
        pose=actual.get('tcp_wxyz');step=actual.get('control_step')
        if not isinstance(pose,(list,tuple)) or len(pose)!=7 or step!=previous['control_step']+ticks:break
        if learned_hand(session):
            # Only commands executed after prediction belong to preparation.
            # Opening/unloading invalidates the preceding grasp/lift evidence;
            # a later downwards move cannot leave a stale lift certificate.
            if ('gripper_width_m' in atom or
                atom.get('gripper_force_per_jaw_n',1)<=0):
                session._uniform_force_start=None
                session._uniform_lift_end=None
            if atom['action']=='TRACK_TCP' and pose[2]<previous['tcp_wxyz'][2]-1e-9:
                session._uniform_lift_end=None
        force_before=getattr(session,'_uniform_force_start',None)
        if ('gripper_force_per_jaw_n' in atom and force_before is None and
            (not learned_hand(session) or atom['gripper_force_per_jaw_n']>0)):
            session._uniform_force_start=previous['control_step']
        intended_up=(atom.get('frame','world')=='world' and atom.get('delta_position_m',[0,0,0])[2]>0)
        if 'target_tcp_wxyz' in atom:intended_up=atom['target_tcp_wxyz'][2]>previous['tcp_wxyz'][2]+1e-9
        if (atom['action']=='TRACK_TCP' and force_before is not None and force_before<previous['control_step']
            and intended_up and pose[2]>previous['tcp_wxyz'][2]+1e-9):
            session._uniform_lift_end=step
        previous=dict(control_step=step,tcp_wxyz=pose)

def wrap_execute(original):
    @functools.wraps(original)
    def execute(self,request):
        if (not (learned_hand(self) or
                 ((self.prediction or {}).get('source')=='ground_truth' and self.task_name in {'inhand','industrial'}))
            or self.main_start is not None or request['action_id'] in self.requests):return original(self,request)
        state=self.harness.backend.read();before=dict(control_step=state.control_step,tcp_wxyz=list(state.tcp_wxyz))
        auto=self.auto_observe;self.auto_observe=False
        try:
            result=original(self,request)
            if not result.get('failed') and not result.get('terminated'):
                record_executed_prefix(self,request,result,before)
                prepared=self.task_name=='industrial' or getattr(self,'_uniform_lift_end',None) is not None
                if (self.scene.stage=='handoff' and prepared and getattr(self,'_uniform_force_start',None) is not None
                    and force_command_eligible(self)):
                    step=self.harness.backend.read().control_step
                    # Use the existing instance-level bounded handoff, including
                    # its original scoring origin, task limit and step budget.
                    self.begin_main()
                    assert self.harness.backend.read().control_step==step
                    self.main_entry_authority='environment_after_executed_public_preparation'
                    proof=dict(profile=LEARNED_HAND_PROFILE if learned_hand(self) else PROFILE,task=self.task_name,control_step=step,
                        force_command_start_step=self._uniform_force_start,
                        prepared_upward_command_end_step=getattr(self,'_uniform_lift_end',None),
                        physics_steps_added=0,object_state_used=False,measured_force_used=False,
                        motion_or_force_command_added=False,grasp_success_claimed=False)
                    self.harness.emit('environment_lifecycle_handoff',**proof)
                    output=os.environ.get('JOINT8_PIPELINE_OUTPUT')
                    if output:
                        p=Path(output)/'uniform-gt-handoff.json';temp=p.with_suffix('.tmp')
                        temp.write_text(json.dumps(proof,indent=2));temp.replace(p)
                if auto:result=dict(result,next_observation=self.observe())
            self.responses[request['action_id']]=copy.deepcopy(result)
            return result
        finally:self.auto_observe=auto
    execute._uniform_gt_tools=PROFILE
    return execute


def defer_learned_hand_main(session):
    """Keep the existing handoff stage until Agent preparation has executed.

    The original instance-level bounded entry still owns the 14-second main
    horizon. This only decorates request handling; it reads no object state,
    adds no motion, and never resets a previously started scoring window.
    """
    from types import MethodType
    if not learned_hand(session) or session.main_start is not None or session.scene.stage!='handoff':
        raise ValueError('Deferred hand preparation requires an unstarted learned hand scene')
    if not callable(session.__dict__.get('begin_main')):
        raise ValueError('Original bounded hand main entry is required')
    if getattr(session,'_learned_hand_preparation',False):return
    session.automatic_main=False
    session._uniform_force_start=None
    session._uniform_lift_end=None
    session.main_entry_authority='environment_after_executed_public_preparation'
    session.execute=MethodType(wrap_execute(type(session).execute),session)
    session._learned_hand_preparation=True

def install():
    from agent_harness.gt_properties import GroundTruthSession
    if getattr(GroundTruthSession.execute,'_uniform_gt_tools',None):return
    GroundTruthSession.execute=wrap_execute(GroundTruthSession.execute)
