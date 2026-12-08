"""Probe-only entry for a registered-reference/common-executor experiment."""
import ast,hashlib,json,os,time,traceback
from pathlib import Path
from dataclasses import replace

class ProbeOnlyComplete(BaseException):pass

class ProbeSession:
    def __init__(self,harness,scene,**kw):
        self.harness,self.scene,self.task_name=harness,scene,kw['task_name']
    def begin_main(self):raise RuntimeError('Probe-only experiment forbids main execution')

def serve(session,directory,**kwargs):
    import numpy as np
    from .common_probe_execution import ProbeController,ProbeSampler
    from .common_probe_recipes import definitions,TrialTask,run_standard,selector
    from .v2_runtime import IntentHarness
    from .source_probe_recorder import bind_source_capture_clock
    out=Path(os.environ['JOINT8_PIPELINE_OUTPUT']);task=session.scene.task;backend=session.harness.backend
    contract=json.loads(Path('/live-contract.json').read_text());assert contract['probe_only'] is True
    name=session.task_name;root=Path('/probe-source')/name;registration=json.loads(Path('/probe-recipe.json').read_text())
    result=dict(task=name,state='running',windows={},main_executed=False,agent_used=False,
        original_driver_installed=False,unified_executor_modified=False,started_unix=time.time())
    def save(): (out/'common-probe-result.json').write_text(json.dumps(result,indent=2))
    save();sampler=None
    try:
        for n,sha in registration['source_sha256'].items():
            if hashlib.sha256((root/n).read_bytes()).hexdigest()!=sha:raise RuntimeError('Legacy source changed: '+n)
        if name=='youngs':
            from .checkpoint_probe_contract import require_youngs_acquisition
            result['acquisition_physics']=require_youngs_acquisition(task,contract['checkpoint_sha256'],out)
        import sim.cadence
        sha=hashlib.sha256(Path(sim.cadence.__file__).read_bytes()).hexdigest()
        result['capture_clock']=bind_source_capture_clock(task,20.,expected_cadence_sha256=sha)
        # The bound is the existing trial's physical interval bound; internal
        # tick references do not consume an Agent's macro decision count.
        limits=replace(session.harness.limits,max_decisions=int(task.settings['max_control_steps']),
            max_episode_steps=int(task.settings['max_control_steps']))
        harness=IntentHarness(backend,limits=limits,sensors=None)
        defs=definitions(name,root,task.settings);initial_pose=backend.read().tcp_wxyz
        for index,(atom,source,settings,grasp) in enumerate(defs):
            view=TrialTask(task,settings)
            ctrl=ProbeController(view,backend,harness,settings=settings,directory=out/('trial-'+atom),grasp=grasp)
            ctrl.source_owner=getattr(task,'active_controller',None)
            if index:
                # Physical return to the original public support height; never
                # teleport an object or use its measured/private position.
                ctrl.phase='intertrial_lower';current=ctrl.pose()
                ctrl.line(np.asarray(initial_pose[:3])-current.p,.04)
                ctrl.phase='intertrial_release';ctrl.aperture(settings['open_joint_m'],.01);ctrl.hold(.5)
            if name=='inhand' and index==0:
                s=json.loads((root/'configs/inhand-probe-v1.json').read_text())
                target=[*task.settings['object_origin_xy_m'],float(task.cfg.uipc_sim.ground_height)+s['grasp_center_height_m']]
                ctrl.phase='probe_prealign';ctrl.line(np.asarray(target)-ctrl.pose().p,.04)
                initial_pose=backend.read().tcp_wxyz
            if atom in {'mass','youngs'}:ctrl.phase='initial_settle'
            elif atom=='inertia':ctrl.phase='open_baseline'
            sampler=ProbeSampler(task,backend,ctrl,out);sampler.begin(atom)
            run_standard(atom,source,view,ctrl,lambda force=False:sampler.capture(force),root,out)
            result['windows'][atom]=sampler.seal(selector(root,atom),name)
            sampler.close();sampler=None;save()
        result.update(state='complete',trial_control_steps=backend.read().control_step-harness.initial_step)
    except Exception as error:
        result.update(state='failed',error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
    finally:
        if sampler is not None:sampler.close()
        result.update(finished_unix=time.time());result['wall_s']=result['finished_unix']-result['started_unix'];save()
    raise ProbeOnlyComplete()

def main():
    # Some frozen common integration checks load the cylinder optical guard at
    # startup. Make that dependency available without replacing the task's own
    # source modules or changing the guard/executor.
    import sys
    sys.path.append('/youngs-optics-source')
    from . import v3_integration,gt_worker,live_session
    from . import fem_projection_guard
    contract=json.loads(Path('/live-contract.json').read_text())
    original_guard=fem_projection_guard.install
    if contract['task'] in {'inertia','industrial'}:
        # These native snapshots contain a different cylinder optical module.
        # Do not rewrite that module with the
        # Youngs-only source transformer. Their native optics stay untouched.
        fem_projection_guard.install=lambda:None
    try:v3_integration.install()
    finally:fem_projection_guard.install=original_guard
    original=gt_worker.gt_entry_tree
    def entry(raw,kind):
        tree,proof=original(raw,kind)
        if kind=='youngs':
            fn=tree.body[0]
            removed=[n for n in fn.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='activate_main']
            if len(removed)!=1:raise RuntimeError('Unique insertion activation boundary missing')
            fn.body=[n for n in fn.body if n not in removed]
        proof.update(probe_only=True,main_activation_removed=True)
        return ast.fix_missing_locations(tree),proof
    gt_worker.gt_entry_tree=entry
    v3_integration.V3GroundTruthSession=ProbeSession;live_session.serve=serve
    try:gt_worker.main()
    except ProbeOnlyComplete:pass

if __name__=='__main__':main()
