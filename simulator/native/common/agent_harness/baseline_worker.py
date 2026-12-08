"""Vision-policy entry to the frozen common robot, with no trial or GT policy.

Environment-only score windows and the existing physical support device are
adapted to a pose/aperture policy. They never supply a robot action or a model
feature. All raw evidence remains inside the native episode directory.
"""
from pathlib import Path
from dataclasses import replace
import hashlib
import json
import os
import time
import uuid


def write(path, value):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(value, allow_nan=False)); tmp.replace(path)


def request_policy(observation, instruction, mailbox, deadline):
    import numpy as np
    from .baseline_actions import public_state
    sensors = observation['sensors']
    with np.load(sensors['archive'], allow_pickle=False) as raw:
        head = raw['camera_head'].copy()
        present = 'camera_wrist' in raw
        wrist = raw['camera_wrist'].copy() if present else np.zeros_like(head)
    def pixels(x):
        if x.dtype == np.uint8: return x[..., :3]
        return np.clip(x[..., :3] * (255 if x.max() <= 1 else 1), 0, 255).astype(np.uint8)
    ident = uuid.uuid4().hex
    name = ident + '.npz'; path = mailbox/'arrays'/name
    with path.with_suffix('.tmp').open('wb') as stream:
        np.savez(stream, head=pixels(head), wrist=pixels(wrist), wrist_present=present,
                 state=public_state(observation['robot']), prompt=np.asarray(instruction))
    path.with_suffix('.tmp').replace(path)
    before_step = observation['robot']['control_step']; before = time.perf_counter()
    write(mailbox/'requests'/(ident+'.json'), dict(id=ident, input=name,
          input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), created_unix=time.time()))
    response = mailbox/'responses'/(ident+'.json')
    while not response.exists():
        if time.monotonic() > deadline: raise TimeoutError('Policy response exceeded episode deadline')
        status = mailbox/'status.json'
        if status.exists() and time.time()-status.stat().st_mtime > 120:
            raise RuntimeError('Inference service heartbeat stale')
        time.sleep(.01)
    reply = json.loads(response.read_text())
    if not reply['ok']: raise RuntimeError('Policy service: '+reply['error'])
    output = mailbox/'arrays'/reply['actions']
    assert hashlib.sha256(output.read_bytes()).hexdigest() == reply['sha256']
    actions = np.load(output, allow_pickle=False)
    return actions, dict(request_id=ident, observed_control_step=before_step,
                         service_roundtrip_s=time.perf_counter()-before,
                         inference_s=reply['inference_s'], queue_wait_s=reply['queue_wait_s'])


def baseline_session_class():
    from .live_session import LiveSession
    from .gt_properties import DisabledProbeRecorder, DisabledPredictor
    class BaselineSession(LiveSession):
        def __init__(self, harness, scene, **kw):
            self.contract = json.loads(Path(os.environ.get('JOINT8_LIVE_CONTRACT_PATH','/live-contract.json')).read_text())
            if self.contract.get('property_mode') != 'baseline_visual':
                raise ValueError('Baseline entry must have its independent no-GT contract')
            self.original_force_limit = kw.pop('main_force_limit_n', None)
            self.original_force_choices = kw.pop('main_force_choices_n', None)
            kw.update(require_fixed_probe=False, fixed_probe_pool=None, recorder=DisabledProbeRecorder(),
                      predictor=DisabledPredictor(), automatic_main=False, auto_observe=False, geometry_assistance=None)
            goal = dict(kw['public_goal']); goal.pop('probe_timing', None); goal.pop('probe_pool', None)
            kw['public_goal'] = goal
            super().__init__(harness, scene, **kw)
            self.prediction = dict(source='vision_action_baseline', properties={}, ground_truth_supplied=False, predictor_bypassed=True)
            self.scene.stage = 'handoff'
            self.scene.transitions.append(dict(source='probe', destination='handoff', physical_steps_advanced=0,
                                                reason='Baseline has no probe or property prediction'))
            self.harness.limits = replace(self.harness.limits, max_decisions=18000)
            self.initial_public_robot = self.harness.backend.read()
            self.baseline_phase_windows = []
            self.baseline_contact_seen = False; self.baseline_released = False
            self.baseline_release_clear_ticks = 0; self.baseline_latch_disabled = False
            self.baseline_industrial_mode = None; self.baseline_phase = None
            self.baseline_last_lifecycle_step = None
            from .v3_initial_sensors import ensure_capture_cadence
            ensure_capture_cadence(scene.task, 30.)
            if self.task_name not in {'inhand', 'industrial'}: self._enter_main()
            if self.task_name == 'industrial': self._install_industrial_score_adapter()
            old = self.harness._poll_environment_success
            def poll():
                self._public_lifecycle_tick()
                return old()
            self.harness._poll_environment_success = poll
            write(Path(os.environ['JOINT8_PIPELINE_OUTPUT'])/'baseline-contract-readback.json', dict(
                model='shared13_engineering', checkpoint_step=None, GT_inputs=json.loads((Path(os.environ['JOINT8_PIPELINE_OUTPUT'])/'case.json').read_text())['shared_action_mode']=='expert', probes=0, predictor_calls=0,
                common_robot_unchanged=True, pose_aperture_force_mode=True,
                lifecycle_adapter='public-contact-lift-release-v1', original_numerical_scoring_retained=True,
                task_goal=self.public_goal, inference_mailbox=self.contract['policy_mailbox']))

        def execute_waypoints(self, observation, actions, action_id):
            """Use the complete unchanged common public intent executor.

            Infeasible predicted windows are invalid policy actions. Never
            bypass its planner, velocity/acceleration limits or native guards.
            """
            h = self.harness
            assert observation['observation_token'] == h.token and observation['observation_version'] == h.version
            before = h.backend.read(); prefix_start = before.control_step
            request=dict(observation_version=observation['observation_version'],observation_token=observation['observation_token'],
                         action_id=action_id,actions=actions)
            with self.ledger.measure('atom_execution',stage=self.scene.stage,action_id=action_id):
                answer=h.execute(**request)
            after=h.backend.read()
            self.requests.append(action_id);self.actions.extend(actions)
            self.executions.append(dict(action_id=action_id,stage=self.scene.stage,first_control_step=prefix_start,
                last_control_step=after.control_step,simulated_s=after.time_s-before.time_s,actions=actions,atom_outcomes=answer.get('actions',[])))
            if answer.get('terminated'):self.termination_reason=answer.get('termination_reason')
            if h.terminated and self.scene.stage=='main':self.scene.transition('complete')
            return answer

        def _public_lifecycle_tick(self):
            state = self.harness.backend.read(); start = self.initial_public_robot
            if self.baseline_last_lifecycle_step == state.control_step:return
            self.baseline_last_lifecycle_step = state.control_step
            measured = self.harness.backend.gripper_force_status()
            loads = measured.get('per_jaw_n') or [0., 0.]
            contact = min(loads) > .02
            self.baseline_contact_seen |= contact
            if self.main_start is None:
                # Pure evaluator handoff: no grasp, force, lift or robot
                # reference is supplied. The policy must physically prepare.
                raised = state.tcp_wxyz[2]-start.tcp_wxyz[2]
                ready = contact and (self.task_name == 'industrial' or raised >= .04)
                if ready:
                    self._enter_main()
                    if self.task_name=='inhand':
                        maximum=round(self.public_goal['maximum_main_s']/self.harness.limits.control_dt_s)
                        self.harness.limits=replace(self.harness.limits,max_episode_steps=min(self.harness.limits.max_episode_steps,
                            self.main_start.control_step-self.harness.initial_step+maximum))
            if self.task_name == 'industrial' and self.main_start is not None:
                dz = state.tcp_wxyz[2]-self.main_start.tcp_wxyz[2]
                if self.baseline_industrial_mode is None: self.baseline_industrial_mode = 'push'
                if dz >= .01 and not self.baseline_released: self.baseline_industrial_mode = 'lift'
                self.main_force_choice_n = {'push': .625, 'lift': 2.}[self.baseline_industrial_mode]
                if self.baseline_contact_seen and max(loads) < .02 and state.gripper_width_m >= .045:
                    self.baseline_released = True
                context = getattr(self.harness, 'active_intent', None)
                target = context['atom'].get('target_tcp_wxyz') if context else None
                if self.baseline_released:
                    velocity = state.linear_velocity_m_s if hasattr(state, 'linear_velocity_m_s') else ()
                    phase = 'retreat' if target and sum((a-b)**2 for a,b in zip(target[:3], state.tcp_wxyz[:3])) > 1e-8 else 'rest'
                elif self.baseline_industrial_mode == 'push': phase = 'push_transfer'
                elif target and target[2] > state.tcp_wxyz[2]+.0001: phase = 'lift_raise'
                elif target and target[2] < state.tcp_wxyz[2]-.0001: phase = 'lift_lower'
                else: phase = 'lift_transfer'
                self.baseline_phase = phase
                n = state.control_step
                if n > self.main_start.control_step:
                    if self.baseline_phase_windows and self.baseline_phase_windows[-1]['phase'] == phase:
                        self.baseline_phase_windows[-1]['last_control_step'] = n
                    else: self.baseline_phase_windows.append(dict(first_control_step=n, last_control_step=n, phase=phase))
            if self.task_name == 'payload' and not self.baseline_latch_disabled:
                geom = self.public_goal['geometry']; threshold = 2*float(geom.get('open_joint_m', .026))-.001
                clear = state.tcp_wxyz[2] >= float(geom['platform_height_m'])+.06
                released = self.baseline_contact_seen and max(loads) < .02 and state.gripper_width_m >= threshold and clear
                self.baseline_release_clear_ticks = self.baseline_release_clear_ticks+1 if released else 0
                if self.baseline_release_clear_ticks >= 30:
                    self.harness.backend.physical_actuators.command('support_latch', False, state.control_step)
                    self.baseline_latch_disabled = True
                    self.harness.emit('baseline_public_fixture_event', device_id='support_latch', enabled=False,
                        rule='30 consecutive measured release+tool-clear native ticks', private_object_state_used=False)

        def _install_industrial_score_adapter(self):
            original = self.success_monitor
            def monitor(session):
                native = original.tail.read(); start = self.main_start.control_step
                for r in native:
                    step = r.get('control_step', r.get('physics_substep'))
                    if step > start and (original.last_step is None or step > original.last_step):
                        original.rows.append(dict(r, phase=self.baseline_phase or 'push_grasp')); original.last_step = step
                if not original.rows or self.baseline_phase not in {'rest', 'retreat'}: return None
                result = original.score('native-read-only', original.task.settings, float(original.task.cfg.uipc_sim.ground_height))
                if not result['success']: return None
                write(original.out/'environment-success-private.json', result)
                return dict(success=True, protocol='original-industrial-score-baseline-public-phase-v1', no_additional_physics=True)
            self.success_monitor = monitor
        def start_probe(self, *_): raise ValueError('Baseline has no trial')
        def execute_probe(self, *_): raise ValueError('Baseline has no trial')
        def predict(self, *_): raise ValueError('Baseline has no predictor')
    return BaselineSession


def serve_policy(session, directory, *, timeout_s=2400., **_):
    from .baseline_actions import action_chunk
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    out = Path(os.environ['JOINT8_PIPELINE_OUTPUT'])
    started = time.monotonic(); deadline = started+timeout_s
    mailbox = Path('/policy-mailbox'); c = session.contract
    write(directory/'ready.json', dict(ready=True, policy_kind='pi05', GT=False, probes=0, unix=time.time()))
    ticks = []; exception = None
    try:
        while not session.harness.terminated and not session.harness.failed:
            if time.monotonic() >= deadline:
                session.abort('wall_budget_exhausted'); break
            observed = session.observe(); state = session.harness.backend.read()
            decoded, timing = request_policy(observed, c['baseline_instruction'], mailbox, deadline)
            assert session.harness.backend.read() == state, 'Policy wait advanced physics'
            timing['native_steps_advanced_during_policy_wait'] = 0
            ticks.append(timing)
            if c.get('integration_stationary_fixture'):
                import numpy as np
                from .baseline_actions import public_state
                decoded=np.tile(public_state(observed['robot']),(50,1))
                timing['independent_stationary_fixture']=True
            actions = action_chunk(decoded, count=10)
            aid = 'pi05-'+timing['request_id']; begin = time.perf_counter()
            try:result = session.execute_waypoints(observed, actions, aid)
            finally:timing.update(execute_s=time.perf_counter()-begin, after_control_step=session.harness.backend.read().control_step)
            write(out/'baseline-progress.json', dict(unix=time.time(), decisions=len(ticks), last=timing,
                  stage=session.scene.stage, goal_success=bool(session.harness.environment_success)))
            if c.get('integration_steps_limit') and len(ticks)>=c['integration_steps_limit']:
                session.harness.terminated=True;session.termination_reason='independent_integration_smoke_completed'
                break
            if result.get('terminated'): break
    except Exception as e:
        exception = type(e).__name__+': '+str(e)
        write(out/'baseline-error.json', dict(error=exception, unix=time.time(), physical_steps=session.harness.backend.read().control_step))
        session.harness.failed=True; session.harness.terminated=True
        from .contract import ContractError
        session.termination_reason='invalid_policy_action' if isinstance(e,ContractError) else 'baseline_execution_error'
    finally:
        session.write_evidence(directory)
        outcome = dict(terminated=session.harness.terminated, failed=session.harness.failed,
            termination_reason=session.termination_reason, physical_goal_success=bool(session.harness.environment_success),
            wall_s=time.monotonic()-started, exception=exception, success_claimed=False, live_server_closed=True)
        write(directory/'session-ended.json', outcome)
        write(out/'baseline-policy-result.json', dict(**outcome, model='pi05', checkpoint_step=19000,
            no_GT_inputs=True, probe_count=0, timings=ticks, common_public_executor_used=True,
            model_outputs_physically_executed=not bool(c.get('integration_stationary_fixture')),
            lifecycle_adapter='public-contact-lift-release-v1'))
    return outcome


def main():
    from . import v3_integration, live_session, live_industrial_worker
    v3_integration.install()
    v3_integration.V3GroundTruthSession = baseline_session_class()
    live_session.serve = serve_policy
    live_industrial_worker.evaluation_windows = lambda session, mode: session.baseline_phase_windows
    from .baseline_industrial_compat import install as industrial_terminal_compat
    industrial_terminal_compat()
    from . import gt_worker
    original_tree=gt_worker.gt_entry_tree
    def tree(raw,kind):
        import ast
        result,proof=original_tree(raw,kind)
        if kind=='inhand':
            class InitialBaseline(ast.NodeTransformer):
                def visit_Assign(self,node):
                    if len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='baseline' and isinstance(node.value,ast.Constant) and node.value.value is False:
                        node.value=ast.parse('bool(capture_n0_baseline(task,out))',mode='eval').body
                    return self.generic_visit(node)
                def visit_If(self,node):
                    if ast.unparse(node.test)=='task.step_count - initial == 12':
                        node.test=ast.parse('task.step_count-initial==12 and not baseline',mode='eval').body
                    return self.generic_visit(node)
            result=ast.fix_missing_locations(InitialBaseline().visit(result))
        return result,proof
    gt_worker.gt_entry_tree=tree
    from .gt_worker import main as run
    run()


if __name__ == '__main__': main()
