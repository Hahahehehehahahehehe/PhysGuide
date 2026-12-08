"""Bind the torsional probe and the closed-loop estimator to the shared executor."""
import ast,copy,hashlib,json,os,subprocess,time
from pathlib import Path

def learned_tree(raw,kind):
    if kind!='inertia':raise ValueError('This binding is inertia-only')
    entry=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='entry')
    class Bind(ast.NodeTransformer):
        def visit_ImportFrom(self,node):
            if node.level==1 and node.module=='live_session':
                return ast.parse('from .live_session import serve\nfrom .inertia_estimator_entry import InertiaSession as LiveSession').body
            if node.level==1 and node.module=='live_native':
                return ast.parse('from .live_native import snapshot\nfrom .inertia_estimator_entry import InertiaPredictor as PredictorProcess').body
            return node
        def visit_Assign(self,node):
            if [ast.unparse(x) for x in node.targets]==['backend.native_reference_dt_s']:return None
            if [ast.unparse(x) for x in node.targets]==['first'] and ast.unparse(node.value)=='task.physics_substep_count + 1':
                return [node,*ast.parse("(out/'inertia-score-context.json').write_text(json.dumps(dict(native_settings=settings,first_native_step=first,control_dt=backend.dt),indent=2))").body]
            return self.generic_visit(node)
    tree=ast.fix_missing_locations(ast.Module(body=[Bind().visit(entry)],type_ignores=[]))
    return tree,dict(source_sha256=hashlib.sha256(raw).hexdigest(),learned=True,Agent_owns_probe=True,
        recorded_estimator_only=True,GT_supplied=False,original_fixed_inertia_probe_retained=True,
        shared_main_executor=True,task_scoring_unchanged=True)

class InertiaPredictor:
    def __init__(self,directory):self.directory=Path(directory)
    def __call__(self,task,windows):
        if task!='inertia' or set(windows)!={'inertia'}:raise ValueError('Exact inertia probe required')
        from .inertia_probe_training_guard import verify_completed
        verify_completed(self.directory)
        from .stage_priority_predictor import exclusive_json,profile_read,validate_prediction
        root=Path(__file__).resolve().parent.parent;profile=root/'configs/stage-priority-predictor-profile.json'
        # The compact window is used for probe quality checks. The estimator
        # must apply its own frozen selector to the complete native prefix.
        from .inertia_probe_input import snapshot_raw_probe
        raw=snapshot_raw_probe(self.directory,windows['inertia'])
        request=dict(task=task,windows={'inertia':raw})
        d=self.directory/'learned-prelude';d.mkdir(exist_ok=True)
        exclusive_json(d/'predictor-request.json',request)
        env=dict(os.environ,PYTHONPATH=str(root),CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='void',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        started=time.perf_counter()
        r=subprocess.run(['/isaac-sim/python.sh','-m','agent_harness.stage_priority_predictor','--profile',str(profile),
            '--base','/predictor','--episode-root',str(self.directory),'--request',str(d/'predictor-request.json'),
            '--output',str(d/'predictor-result.json')],env=env,capture_output=True,text=True,timeout=180)
        (d/'predictor.stdout.log').write_text(r.stdout);(d/'predictor.stderr.log').write_text(r.stderr)
        if r.returncode:raise RuntimeError('Inertia property estimation failed: '+r.stderr[-1600:])
        result=json.loads((d/'predictor-result.json').read_bytes());validate_prediction(profile_read(profile),task,result)
        exclusive_json(d/'predictor-service-timing.json',dict(service_wall_s=time.perf_counter()-started))
        return result

from agent_harness.live_session import LiveSession
class InertiaSession(LiveSession):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        from dataclasses import replace
        self.harness.limits=replace(self.harness.limits,max_gripper_force_per_jaw_n=80.)
        from .v3_initial_sensors import ensure_capture_cadence
        ensure_capture_cadence(self.scene.task,30.)
        from .v3_config import load_config
        self.public_goal['robot_protocol']=load_config()['architecture']['profile_id']
        self.public_goal['common_robot_limits']=dict(force_target_per_jaw_n='0 or 0.5..80',force_seek_per_finger_m_s=.001,
            default_TCP_speed_m_s=.2,default_width_speed_m_s=.02,max_width_m=.078,force_stability_s=.1)
        self._prediction_attempted=False
    def observe(self):
        value=super().observe();value['episode']['required_probes']=['inertia']
        value['episode']['next_probe']=None if 'inertia' in self.windows else 'inertia'
        return value
    def predict(self):
        if self.prediction is not None:
            return self._with_current_observation(dict(prediction_completed=True,already_completed=True,model_inference_repeated=False))
        if self._prediction_attempted:raise RuntimeError('Unresolved prediction must not be replayed')
        if self.scene.stage!='probe' or self.active_probe is not None or set(self.windows)!={'inertia'}:
            raise ValueError('Complete the registered inertia probe before prediction')
        self._prediction_attempted=True;before=self.harness.backend.read()
        self.scene.transition('prediction')
        with self.ledger.measure('predictor_service'):
            result=self.scene.transition('handoff',operation=lambda:self.predictor(self.task_name,self.windows))
        if self.harness.backend.read()!=before:raise RuntimeError('Prediction changed native state')
        from .stage_priority_predictor import profile_read,validate_prediction
        validate_prediction(profile_read(Path(__file__).resolve().parent.parent/'configs/stage-priority-predictor-profile.json'),self.task_name,result)
        self.prediction=copy.deepcopy(result);self._enter_main()
        return self._with_current_observation(result)

    def write_evidence(self,directory):
        value=super().write_evidence(directory)
        value.update(single_RPC_session=True,probe_authority='Agent_execute_probe_tool',
            registered_probe_order=['inertia'],completed_probes=list(self.completed_trial_receipts),
            predictor_calls=1 if self.prediction is not None else 0,estimator_profile_id=__import__('agent_harness.stage_priority_predictor',fromlist=['PROFILE_ID']).PROFILE_ID)
        Path(directory,'live-session.json').write_text(json.dumps(value,indent=2))
        return value

def main():
    from . import evaluation,live_session
    from .stage_priority_predictor import CHECKPOINT_SHA
    # Scope is this isolated native process; older packages remain immutable.
    evaluation.CHECKPOINT_SHA=CHECKPOINT_SHA;live_session.CHECKPOINT_SHA=CHECKPOINT_SHA
    from .v3_integration import install
    install()
    from harness_v3 import native_calibration,native_motion,native_lifecycle,native_limits,native_aperture
    native_motion.install();native_lifecycle.install();native_limits.install();native_aperture.install();native_calibration.install()
    from . import gt_worker
    gt_worker.gt_entry_tree=learned_tree
    gt_worker.main()

if __name__=='__main__':main()
