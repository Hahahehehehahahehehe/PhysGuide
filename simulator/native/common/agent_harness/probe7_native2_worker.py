"""Probe-only new recipes, common executor unchanged, fresh sensor windows."""
from dataclasses import replace
import ast
import hashlib
import json
import os
from pathlib import Path
import time
import traceback


class ProbeSession:
    def __init__(self,harness,scene,**kw):
        self.harness,self.scene,self.task_name=harness,scene,kw['task_name']


def probe_entry(tree):
    """Keep the physical scene setup, return normally before the main task."""
    fn=tree.body[0]
    indices=[i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and
             any(isinstance(t,ast.Name) and t.id=='session' for t in n.targets)]
    if len(indices)!=1:raise ValueError('Unique complete probe entry boundary missing')
    fn.body=fn.body[:indices[0]+1]+ast.parse('''
try:
    return serve(session,out/'live-mailbox')
finally:
    scene.close()
    log.close()
''').body
    return ast.fix_missing_locations(tree)


def serve(session,directory,**_):
    from .probe7_native2 import Controller,fixture
    from .probe7_native2_sampling import Sampler
    from .probe7_runtime import TrialView
    from .v2_runtime import IntentHarness
    from .gt_properties import read_native_properties,validate_properties
    output=Path(os.environ['JOINT8_PIPELINE_OUTPUT'])
    from .probe6_speed_profile import enable_fast_auxiliary_archives
    enable_fast_auxiliary_archives(output)
    contract=json.loads(Path('/live-contract.json').read_text())
    registration=json.loads(Path('/probe7-registration.json').read_text())
    config_path=Path('/harness-code/configs/probe7-native-v2.json');config=json.loads(config_path.read_text())
    task_name=session.task_name;task=session.scene.task;backend=session.harness.backend
    if contract.get('probe7_native2') is not True or task_name not in config['tasks']:
        raise RuntimeError('New semantic trial registration missing')
    result=dict(protocol=config['protocol'],task=task_name,state='running',windows={},
        main_executed=False,predictor_used=False,agent_used=False,legacy_recipe_executed=False,
        unified_executor_modified=False,config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        started_unix=time.time())
    def save():
        p=output/'probe7-result.json';temporary=p.with_suffix('.tmp');temporary.write_text(json.dumps(result,indent=2));temporary.replace(p)
    save();sampler=controller=None
    try:
        for name,digest in registration['common_executor_hashes'].items():
            if hashlib.sha256((Path('/harness-code')/name).read_bytes()).hexdigest()!=digest:
                raise RuntimeError('Common executor freeze differs: '+name)
        case=json.loads((output/'case.json').read_text())
        result['private_native_property_readback']=validate_properties(task_name,read_native_properties(task,task_name),case['parameters'])
        public=fixture(task_name,task.settings,task.cfg.uipc_sim.ground_height,backend.read().tcp_wxyz,
                       contact_distance_m=float(task.cfg.uipc_sim.contact.d_hat) if task_name=='inertia' else 0.)
        result['public_fixture']=public
        native_budget=int(task.settings['max_control_steps'])
        budget=int(config['atoms']['inertia'].get('control_step_budget',native_budget)) if task_name=='inertia' else native_budget
        if budget!=native_budget:
            task.settings['max_control_steps']=budget
            result['registered_probe_budget']=dict(native_original_steps=native_budget,trial_steps=budget,
                reason='Explicit setup and measured grasp/quiet preparation; physical timestep and main task unchanged')
        limits=replace(session.harness.limits,max_gripper_force_per_jaw_n=80.,
            max_decisions=budget,max_episode_steps=budget)
        harness=IntentHarness(backend,limits=limits,sensors=None)
        view=TrialView(task,dict(task.settings))
        controller=Controller(view,backend,harness,directory=output/'native2-public-references',public=public,config=config)
        controller.source_owner=getattr(task,'active_controller',None)
        task.active_controller=controller
        sampler=Sampler(task,backend,output);sampler.task_name=task_name;sampler.public=public;sampler.controller=controller
        controller.align_open()
        if task_name=='inertia':result['measured_shaft_zero_rad']=controller.theta_zero
        # Keep all pre-existing sensor schedules. This sampler reads every6
        # real ticks; it never calls enable_capture_cadence or resets a clock.
        result['native_capture_clock_untouched']=True
        for index,atom in enumerate(config['tasks'][task_name]):
            if index:controller.transition()
            controller.atom=atom;controller.phase='baseline'
            sampler.begin(atom,controller)
            controller.hold(config['common']['baseline_s'],width=controller.open_width)
            controller.run_atom(atom)
            if contract.get('collection_authorized') and atom=='com':
                controller.phase='collection_complete'
                controller.hold(config['speed_profile']['complete_hold_s'])
            result['windows'][atom]=sampler.seal(config['atoms'][atom]['phase_quotas'],task_name)
            result['grasp_audits']=controller.audit
            save()
        result.update(state='complete',trial_control_steps=backend.read().control_step-harness.initial_step)
    except Exception as error:
        result.update(state='failed',error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
    finally:
        if controller is not None:
            result['grasp_audits']=controller.audit
            controller.close()
        if sampler is not None:sampler.close()
        result['finished_unix']=time.time();result['wall_s']=result['finished_unix']-result['started_unix'];save()
    if contract.get('collection_authorized') and result['state']=='complete':
        from .probe6_collection_adapter import write_pending
        write_pending(output)
    return dict(success=False,task_success_tested=False,probe_complete=result['state']=='complete',
                failed=result['state']!='complete',main_executed=False,predictor_used=False,
                protocol=config['protocol'],qualification_required=True)
