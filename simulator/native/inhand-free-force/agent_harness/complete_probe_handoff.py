"""Execute the registered probe, estimate physical properties, then enter the main task.

The original acquisition files stay byte-identical at /harness-code. Main-only
files live under main-runtime and are loaded only after the complete worker
returns. The same backend, task, robot, object and gels survive the boundary.
"""
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())


class CapturedProbeSession:
    def __init__(self,harness,scene,**kwargs):
        self.harness,self.scene,self.task_name=harness,scene,kwargs['task_name']
        self.main_kwargs=kwargs
        self.main_start=None
        self.prediction=None
        self.windows={}

    def begin_main(self):
        if isinstance(self,CapturedProbeSession):
            raise RuntimeError('Main entry belongs to the completed probe and predictor')
        # The released hand entry wraps this bound method with its original
        # physical-horizon limit. It is called only by the environment below.
        return self._enter_main()


def learned_source_conditions(tree):
    """Use the same free-transport score for admitted GT and learned inputs."""
    import ast
    for node in ast.walk(tree):
        if (isinstance(node,ast.Compare) and len(node.ops)==1 and
            isinstance(node.ops[0],ast.Eq) and len(node.comparators)==1 and
            isinstance(node.comparators[0],ast.Constant) and node.comparators[0].value=='ground_truth' and
            'session' in ast.unparse(node.left) and 'prediction' in ast.unparse(node.left)):
            node.ops=[ast.In()]
            node.comparators=[ast.Tuple(elts=[ast.Constant('ground_truth'),ast.Constant('learned_predictor')],ctx=ast.Load())]
    return ast.fix_missing_locations(tree)


def learned_main_entry(tree):
    """Correct the two inherited GT-port summary labels, not execution code."""
    import ast
    counts=dict(ground_truth_supplied_to_agent=0,predictor_bypassed=0)
    for node in ast.walk(tree):
        if isinstance(node,ast.keyword) and node.arg in counts:
            if not isinstance(node.value,ast.Constant) or node.value.value is not True:
                raise RuntimeError('Inherited GT summary metadata boundary changed')
            counts[node.arg]+=1;node.value=ast.Constant(value=False)
    if any(v>1 for v in counts.values()):
        raise RuntimeError('Missing unique learned-mode summary metadata boundary')
    return learned_source_conditions(tree)


def bind_main_session(session,Main,harness,scene,kwargs,terminal):
    """Bind callbacks to the surviving session, including its future main clock."""
    session.__class__=Main
    Main.__init__(session,harness,scene,**kwargs)
    if kwargs.get('success_monitor') is None:
        harness.environment_success_check=terminal
    elif not callable(harness.environment_success_check):
        raise RuntimeError('Original main success monitor was not bound')
    return session


def activate_main(session, manifest, root):
    """Change only Python request handling while native physics is paused."""
    package=sys.modules['agent_harness'];main=root/'main-runtime'
    for name,digest in manifest['main_files'].items():
        assert sha(main/name)==digest,name
    backend=session.harness.backend;before=backend.read()
    # These are the actual, already instantiated robot/sensor/physics owners.
    # Their code must be identical in the two releases; never replace them.
    for name in manifest['shared_live_modules']:
        assert manifest['probe_files'][name]==manifest['main_files'][name],name
        module=sys.modules.get(name[:-3].replace('/','.'))
        if module is not None:assert sha(module.__file__)==manifest['probe_files'][name]
    package.__path__[:]=[str(main/'agent_harness')]
    sys.path.insert(0,str(main))
    for name in manifest['reload_modules']:
        sys.modules.pop(name,None)
        parent,_,leaf=name.rpartition('.')
        if parent in sys.modules and hasattr(sys.modules[parent],leaf):delattr(sys.modules[parent],leaf)
    contract=importlib.import_module('agent_harness.v2_contract')
    factory=importlib.import_module('agent_harness.v3_backend')
    factory.MotionLimits=contract.MotionLimits
    grip=importlib.import_module('agent_harness.gripper_force')
    native_backend=importlib.import_module('agent_harness.v2_backend')
    native_backend.TactileForceServo=grip.TactileForceServo
    # Same reviewed decorators as the current main launcher; no App/scene is
    # constructed here and no motor, reset or physics step is issued.
    for name in ['native_motion','native_lifecycle','native_limits','native_aperture']:
        importlib.import_module('harness_v3.'+name).install()
    sensors=importlib.import_module('agent_harness.sensors').NativeSensorPort
    if not getattr(sensors,'_equipment_v1_installed',False):
        importlib.import_module('harness_v3.native_calibration').install()
    importlib.import_module('agent_harness.v3_integration').install()
    Runtime=importlib.import_module('agent_harness.v2_runtime').IntentHarness
    old=session.harness;terminal=old.environment_success_check
    limits=factory.common_limits(max_episode_steps=int(session.scene.task.settings['max_control_steps']))
    current=Runtime(backend,limits=limits,journal=old.journal,sensors=old.sensors)
    old.__class__=type(current);old.__dict__.clear();old.__dict__.update(current.__dict__)
    old.environment_success_check=terminal
    kwargs=dict(session.main_kwargs)
    kwargs.update(require_fixed_probe=False,fixed_probe_pool=None,automatic_main=False)
    Main=importlib.import_module('agent_harness.complete_learned_session').LearnedSession
    session=bind_main_session(session,Main,old,session.scene,kwargs,terminal)
    after=backend.read()
    assert before==after,'Python handoff advanced or changed the measured robot'
    assert session.harness.backend is backend
    return session


def finish_prediction(session, manifest, root, out, quality, pending, windows, owner, identity, origin, probe_wall_s):
    scene=session.scene;backend=session.harness.backend;task=scene.task;kind=session.task_name
    phase=out/'learned-prelude'
    request=dict(task=kind,windows={atom:dict(path=seal['raw_path'],sensor_sha256=seal['raw_sha256']) for atom,seal in windows.items()})
    before=backend.read();scene.transition('prediction')
    write(phase/'predictor-request.json',request)
    predictor_start=time.perf_counter()
    env=dict(os.environ,PYTHONPATH=str(root/'main-runtime'),CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='void',
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    proc=subprocess.run(['/isaac-sim/python.sh','-m','agent_harness.stage_priority_predictor',
        '--profile',str(root/'main-runtime/configs/stage-priority-predictor-profile.json'),'--base','/predictor',
        '--episode-root',str(out),'--request',str(phase/'predictor-request.json'),'--output',str(phase/'predictor-result.json')],
        env=env,text=True,capture_output=True,timeout=180)
    (phase/'predictor.stdout.log').write_text(proc.stdout);(phase/'predictor.stderr.log').write_text(proc.stderr)
    if proc.returncode:raise RuntimeError('Property estimation failed: '+proc.stderr[-1600:])
    prediction=json.loads((phase/'predictor-result.json').read_bytes())
    scene.transition('handoff')
    assert backend.read()==before,'Prediction advanced native physics'
    task.active_controller=owner
    task.phase='public_execution'
    if owner is not None:owner.phase='public_execution'
    session=activate_main(session,manifest,root)
    from .stage_priority_predictor import profile_read,validate_prediction
    profile=profile_read(root/'main-runtime/configs/stage-priority-predictor-profile.json')
    validate_prediction(profile,kind,prediction)
    for atom,seal in windows.items():assert prediction['sensor_windows'][atom]['sensor_sha256']==seal['raw_sha256']
    session.windows=copy.deepcopy(request['windows']);session.prediction=copy.deepcopy(prediction)
    if kind=='inhand':
        from harness_v3.native_lifecycle import defer_learned_hand_main
        defer_learned_hand_main(session)
    else:
        session.automatic_main=True
        session._enter_main()
    assert backend.read()==before and scene._identity()==identity
    value=dict(task=kind,state='preparation_ready' if kind=='inhand' else 'main_ready',profile_id=manifest['predictor_profile_id'],
        checkpoint_sha256=prediction['checkpoint_sha256'],origin_control_step=origin.control_step,
        main_start_control_step=session.main_start.control_step if session.main_start else None,
        main_scoring_started=session.main_start is not None,probe_wall_s=probe_wall_s,
        predictor_wall_s=time.perf_counter()-predictor_start,scene_reset=False,
        complete_worker_used=True,probe_original_QC_passed=quality['passed'],
        probe_QC_deferred_until_native_recording_close=pending,physics_steps_during_prediction_and_binding=0,
        property_evidence=prediction)
    write(phase/'main-ready.json',value)
    return session



def initial_observation_adapter(session, root):
    """Advertise frozen main interface capabilities without changing probe drive."""
    import ast,types
    code=root/'main-runtime' if (root/'main-runtime').is_dir() else root
    name='agent_harness._agent_main_contract_preview'
    module=types.ModuleType(name);module.__package__='agent_harness';sys.modules[name]=module
    exec(compile((code/'agent_harness/v2_contract.py').read_bytes(),str(code/'agent_harness/v2_contract.py'),'exec'),module.__dict__)
    tree=ast.parse((code/'agent_harness/v3_backend.py').read_bytes())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='common_limits')
    scope=dict(MotionLimits=module.MotionLimits)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'main-interface-preview','exec'),scope)
    limits=scope['common_limits']()
    if session.task_name=='inhand':
        from dataclasses import replace
        limits=replace(limits,max_gripper_force_per_jaw_n=80.)
    contract=module.public_contract(limits)
    tree=ast.parse((code/'harness_v3/native_aperture.py').read_bytes())
    assignment=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PROFILE' for t in n.targets))
    aperture={k.arg:ast.literal_eval(k.value) for k in assignment.value.keywords}
    from harness_v3.native_limits import device_contract
    device=device_contract(session.harness.backend.config)
    def decorate(raw):
        # This contract is the calibrated device capability frozen at startup.
        # The main-stage task cap is separately stated in the task contract and
        # enforced by LiveSession._enter_main. It must not change the static
        # equipment identity when the existing physical limit narrows to 50 N.
        raw['contract']=copy.deepcopy(contract)
        raw['capabilities']['aperture_planning']=copy.deepcopy(aperture)
        raw['capabilities']['executor_interface']=copy.deepcopy(device)
        raw['remaining_decisions']=None
        return raw
    return decorate


def complete_then_main(session,directory,*,frozen_serve,manifest,**kwargs):
    from .live_session import LiveSession
    # probe7_native2 replaces the module's serve symbol. Load the immutable
    # original RPC loop from its definition, not that replaced global symbol.
    import ast
    native_module=importlib.import_module('agent_harness.live_session')
    loop_source=Path('/harness-code/main-runtime/agent_harness/live_session.py')
    assert sha(loop_source)==manifest['main_files']['agent_harness/live_session.py']
    tree=ast.parse(loop_source.read_bytes())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='serve')
    scope=dict(native_module.__dict__)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),native_module.__file__,'exec'),scope)
    rpc_serve=scope['serve']
    from .agent_probe_session import AgentProbeSession,atom_generator
    out=Path(os.environ['JOINT8_PIPELINE_OUTPUT']);root=Path('/harness-code')
    scene=session.scene;backend=session.harness.backend;task=scene.task
    owner=getattr(task,'active_controller',None);identity=scene._identity();origin=backend.read()
    phase=out/'learned-prelude';phase.mkdir(exist_ok=True)
    kw=dict(session.main_kwargs);kw.update(require_fixed_probe=False,fixed_probe_pool=None,automatic_main=False,auto_observe=True)
    initial=LiveSession(session.harness,scene,**kw)
    initial.public_goal=copy.deepcopy(initial.public_goal)
    initial.public_goal['property_mode']='learned'
    initial.public_goal['robot_protocol']='franka_gsmini_dynamic_v3_c03'
    initial.public_goal['workflow']='Agent observes, executes registered complete probes, calls predict, then controls main in this same session.'
    sensors=importlib.import_module('agent_harness.sensors').NativeSensorPort
    if not getattr(sensors,'_equipment_v1_installed',False):
        importlib.import_module('harness_v3.native_calibration').install()
    generator=None;quality=None;pending=None;windows=None;probe_wall_s=0.
    required=tuple(manifest['required_atoms']);completed=[]
    def run_probe(atom):
        nonlocal generator,quality,pending,windows,probe_wall_s
        if generator is None:
            write(phase/'prelude-intent.json',dict(protocol='probe-estimate-act',authority='Agent_tool_call',original_probe_code_id=manifest['probe_code_id'],scene_identity=identity,control_step=backend.read().control_step))
            generator=atom_generator(frozen_serve)(session,directory,**kwargs)
        start=time.perf_counter()
        value=next(generator)
        if value!={'atom':atom,'completed':True}:raise RuntimeError('Probe recipe/property mismatch')
        completed.append(atom)
        if tuple(completed)==required:
            try:next(generator)
            except StopIteration as end:result=end.value
            else:raise RuntimeError('Unexpected extra probe operation')
            write(phase/'complete-worker-return.json',dict(result=result,authority='Agent_tool_calls'))
            if result.get('probe_complete') is not True:raise RuntimeError('Canonical probe did not complete')
            from .probe7_native2_qc import inspect as inspect_probe
            quality=inspect_probe(out);write(phase/'probe-QC-before-main.json',quality)
            pending=[k for k,v in quality['checks'].items() if not v]
            if pending not in ([],['independent_30Hz_record_valid']):raise RuntimeError('Probe QC failed: '+str(pending))
            windows=json.loads((out/'probe7-result.json').read_bytes())['windows']
            for seal in windows.values():assert sha(seal['raw_path'])==seal['raw_sha256']
        probe_wall_s+=time.perf_counter()-start
        assert scene._identity()==identity
        return dict(completed=True)
    def predict_main():
        return finish_prediction(session,manifest,root,out,quality,pending,windows,owner,identity,origin,probe_wall_s)
    front=AgentProbeSession(initial,atoms=required,run_probe=run_probe,predict_main=predict_main,directory=phase,observe_adapter=initial_observation_adapter(session,root))
    try:return rpc_serve(front,directory,**kwargs)
    finally:
        if generator is not None:generator.close()


def main():
    root=Path('/harness-code');manifest=json.loads((root/'full-probe-handoff-manifest.json').read_bytes())
    kind=os.environ['JOINT8_GT_TASK'];assert kind==manifest['task'] and kind in {'friction','mass','com','industrial','payload','inhand'}
    # Frozen common optical dependency is already mounted and SHA-checked by
    # the launcher. The full probe installs it before native calibration does.
    sys.path.append('/youngs-shared-source')
    import deploy
    deploy.__path__=['/workspace/friction/deploy',*deploy.__path__]
    import cylinder_probe
    cylinder_probe.__path__=['/youngs-shared-source/cylinder_probe',*cylinder_probe.__path__]
    import sim
    # Bind only the missing pure optical helper. Reordering the whole sim
    # package would also select an older cadence module from this dependency.
    import importlib.util
    projection_path=Path('/youngs-shared-source/dependencies/pilot/sim/fem_projection.py')
    spec=importlib.util.spec_from_file_location('sim.fem_projection',projection_path)
    fem_projection=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fem_projection)
    sys.modules['sim.fem_projection']=fem_projection
    sim.fem_projection=fem_projection
    for name,digest in manifest['probe_files'].items():assert sha(root/name)==digest,name
    from . import probe7_native2_worker as worker
    original=worker.serve
    assert sha(worker.__file__)==manifest['probe_files']['agent_harness/probe7_native2_worker.py']
    worker.ProbeSession=CapturedProbeSession
    # Keep the original collection-mode completion capture, but do not enroll
    # this engineering episode into the train/validation acquisition manifest.
    # The original metadata exporter only accepts formal collection case IDs.
    from . import probe6_collection_adapter as collection
    def engineering_pending(directory):
        out=Path(directory)
        case=json.loads((out/'case.json').read_bytes())
        assert case['id'].startswith(('engineering-v31-v60-','ale61-'))
        probe=json.loads((out/'probe7-result.json').read_bytes())
        assert probe['state']=='complete' and not probe['main_executed'] and not probe['predictor_used']
        write(out/'engineering-probe-export-pending.json',dict(
            state='awaiting_independent_QC',formal_collection=False,
            complete_original_probe_used=True,case_id=case['id'],
            sensor_windows={n:dict(path=v['raw_path'],sha256=v['raw_sha256']) for n,v in probe['windows'].items()}))
    collection.write_pending=engineering_pending
    # The only change to the original worker lifecycle: keep the original
    # native main scoring/finally tail after the prelude rather than cutting it.
    worker.probe_entry=learned_main_entry
    def serve(session,directory,**kwargs):
        return complete_then_main(session,directory,frozen_serve=original,manifest=manifest,**kwargs)
    worker.serve=serve
    from . import gt_worker
    entry=gt_worker.gt_entry_tree
    def current_entry(raw,task_name):
        assert task_name==kind
        name='live_slider_worker' if kind in {'mass','friction'} else 'live_'+kind+'_worker'
        main=root/'main-runtime'
        # These pure evaluator modules belong to the current main entry. They
        # own no native plant state and are not called by the original probe.
        for leaf in ['payload_score','inhand_score','live_success']:
            relative='agent_harness/'+leaf+'.py';path=main/relative
            assert sha(path)==manifest['main_files'][relative]
            key='agent_harness.'+leaf
            spec=importlib.util.spec_from_file_location(key,path)
            module=importlib.util.module_from_spec(spec);sys.modules[key]=module
            tree=learned_source_conditions(__import__('ast').parse(path.read_bytes()))
            exec(compile(tree,str(path),'exec'),module.__dict__)
            setattr(sys.modules['agent_harness'],leaf,module)
        raw=(main/'agent_harness'/(name+'.py')).read_bytes()
        assert sha(main/'agent_harness'/(name+'.py'))==manifest['main_files']['agent_harness/'+name+'.py']
        if kind=='industrial':
            import ast
            native_module=importlib.import_module('agent_harness.live_industrial_worker')
            helpers=[n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name in {'evaluation_windows','score_view'}]
            assert len(helpers)==2
            exec(compile(ast.Module(body=helpers,type_ignores=[]),str(main/'agent_harness/live_industrial_worker.py'),'exec'),native_module.__dict__)
        return entry(raw,task_name)
    gt_worker.gt_entry_tree=current_entry
    from .complete_probe_scene_policy import install as scene_policy
    scene_policy(kind,root)
    from .probe7_native2 import main as original_main
    original_main()


if __name__=='__main__':main()
