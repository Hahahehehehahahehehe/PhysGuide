"""Explicit GT scalar evidence for the user-authorized main-only benchmark."""
import copy,hashlib,json,math,os
from pathlib import Path
from .live_session import LiveSession

FIELDS={'com':('center_of_mass_offset_x',),'friction':('track_friction',),'mass':('mass_kg',),
        'industrial':('mass_kg','track_friction'),'payload':('mass_kg','center_of_mass_offset_x'),
        'inhand':('finger_object_friction','center_of_mass_offset_x'),'inertia':('shaft_inertia_kg_m2',)}


def audited_com_score(function):
    """Readonly evaluator inputs for independent CPU recomputation; never Agent input."""
    path=Path(os.environ['JOINT8_PIPELINE_OUTPUT'])/'GT-COM-score-inputs.jsonl'
    def primitive(value):
        if hasattr(value,'tolist'):return primitive(value.tolist())
        if isinstance(value,dict):return {k:primitive(v) for k,v in value.items()}
        if isinstance(value,(tuple,list)):return [primitive(v) for v in value]
        if hasattr(value,'item'):return value.item()
        return value
    def score(*args,**kwargs):
        result=function(*args,**kwargs)
        with path.open('a') as stream:stream.write(json.dumps(primitive(dict(args=args,kwargs=kwargs,result=result)))+'\n')
        return result
    return score


class DisabledProbeRecorder:
    required_atoms=();active=None
    def after_native_step(self):pass
    def begin(self,*a,**k):raise ValueError('GT main benchmark has no probe stage')
    def seal(self,*a,**k):raise ValueError('GT main benchmark has no sensor prediction input')


class DisabledPredictor:
    def __call__(self,*a,**k):raise ValueError('Predictor is disabled in the GT benchmark')


def read_native_properties(task,kind):
    if kind=='inertia':
        matrix=task.rotor.root_physx_view.get_generalized_mass_matrices()
        return {'shaft_inertia_kg_m2':float(matrix[0,0,0])}
    from core.sim.univtac_task import read_dynamic_mass
    if kind=='friction':return {'track_friction':float(task.contact_parameters_private['slider_ground'])}
    body=getattr(task,'striker',None) if kind=='mass' else getattr(task,'cargo',None) if kind=='industrial' else task.beam
    live=read_dynamic_mass(body);result={}
    if 'mass_kg' in FIELDS[kind]:result['mass_kg']=float(live['mass_kg'])
    if 'center_of_mass_offset_x' in FIELDS[kind]:
        # Solver geometry positions can already be world coordinates. The
        # original audited mass receipt retains the object-local COM.
        local=getattr(task,'actual_com_local',None)
        if local is None and hasattr(task,'com_x'):
            # Payload/hand retain the original object's local COM parameter
            # in this native constructor. Their frozen initialization audits
            # verify the constructed mass geometry; it is not world position.
            local=[float(task.com_x),0.,0.]
        if local is None:
            physics=json.loads((Path(os.environ['JOINT8_PIPELINE_OUTPUT'])/'physics-private.json').read_text())
            candidates=[physics[k]['center_m'] for k in ['mass','cargo','beam','bar'] if isinstance(physics.get(k),dict) and 'center_m' in physics[k]]
            if len(candidates)!=1:raise ValueError('Unique original object-local COM receipt is required')
            local=candidates[0]
        result['center_of_mass_offset_x']=float(local[0])
    if kind=='industrial':result['track_friction']=float(task.contacts_private['cargo_table'])
    if kind=='inhand':result['finger_object_friction']=float(task.contacts_private['bar_fingertip'])
    return result


def validate_properties(kind,actual,expected):
    if set(actual)!=set(FIELDS[kind]) or set(expected)!=set(FIELDS[kind]):raise ValueError('GT field whitelist mismatch')
    for k,value in actual.items():
        if type(value) not in (int,float) or not math.isfinite(value):raise ValueError('Nonfinite GT property')
        tolerance=2e-6 if k=='center_of_mass_offset_x' else max(2e-7,abs(expected[k])*2e-5)
        if abs(value-expected[k])>tolerance:raise ValueError('Native realized GT differs from frozen subject: '+k)
    return actual


class GroundTruthSession(LiveSession):
    def __init__(self,harness,scene,**kwargs):
        contract=json.loads(Path('/live-contract.json').read_text());kind=kwargs['task_name']
        if contract.get('property_mode')!='ground_truth' or contract.get('GT_benchmark_authorized') is not True:
            raise ValueError('GT property mode requires its explicit frozen benchmark contract')
        actual=validate_properties(kind,read_native_properties(scene.task,kind),contract['expected_GT_parameters'])
        kwargs.update(require_fixed_probe=False,fixed_probe_pool=None,predictor=DisabledPredictor(),recorder=DisabledProbeRecorder())
        # Physical preparation/force handoff remains explicit for these two ports.
        kwargs['automatic_main']=kind not in {'industrial','inhand'}
        goal=copy.deepcopy(kwargs['public_goal']);goal.pop('probe_timing',None);goal.pop('probe_pool',None)
        goal['property_mode']='ground_truth';goal['workflow']='GT properties are already provided. Execute the physical main goal using public atoms in this scene. No trial or prediction is required.'
        if kind=='industrial':goal['workflow']+=' Establish either allowed physical transport force with SET_GRIPPER, then call begin_main before transport. The Agent chooses the recipe from GT properties.'
        if kind=='inhand':goal['workflow']+=' First preserve the original unloaded tactile baseline with HOLD .1s. Physically grasp/lift with the registered preparation force capability, reduce to50N, then call begin_main and rotate.'
        if 'fixture_calibration' in goal:
            goal['fixture_calibration']['unknown_cargo_properties']='Cargo mass and COM are provided separately as explicit GT evidence.'
            goal['fixture_calibration']['object_GT_supplied']=True
        kwargs['public_goal']=goal
        super().__init__(harness,scene,**kwargs)
        if self.main_force_choices_n:
            from dataclasses import replace
            harness.limits=replace(harness.limits,max_gripper_force_per_jaw_n=max(self.main_force_choices_n))
        self.prediction=dict(source='ground_truth',properties=actual,ground_truth_supplied=True,predictor_bypassed=True,
            coordinate_frame='Object-local x for COM offsets; mass in kg; friction dimensionless; shaft inertia in kg*m^2',
            source_controller_id=contract['source_id'],calibration_refitted=False,sensor_windows={},checkpoint_sha256=None)
        before=scene.sample();scene.paused(None)
        if scene.stage!='probe':raise RuntimeError('GT properties must bind before live physics')
        scene.transitions.append(dict(source='probe',destination='handoff',property_source='ground_truth',
            control_step=before['control_step'],native_step=before['native_step'],physical_steps_advanced=0))
        scene.stage='handoff'
        self.main_entry_authority='environment_after_GT_properties' if self.automatic_main else 'registered_preparation_handoff'
        if self.automatic_main:self._enter_main()
        out=Path(os.environ['JOINT8_PIPELINE_OUTPUT'])
        self.gt_evidence=dict(self.prediction,planned_parameters=contract['expected_GT_parameters'],
            property_readback_sources={k:('native PhysX generalized mass matrix' if k=='shaft_inertia_kg_m2' else 'original native object-local COM audit/constructor' if k=='center_of_mass_offset_x' else 'native dynamic mass' if k=='mass_kg' else 'native contact-tabular coefficient') for k in actual},
            native_control_step=before['control_step'],native_physics_step=before['native_step'],
            probes_executed=0,predictor_processes_started=0,physical_state_written=False)
        (out/'ground-truth-evidence.json').write_text(json.dumps(self.gt_evidence,indent=2))

    def start_probe(self,*a,**k):raise ValueError('GT benchmark does not expose probe execution')
    def execute_probe(self,*a,**k):raise ValueError('GT benchmark does not expose probe execution')
    def finish_probe(self,*a,**k):raise ValueError('GT benchmark does not expose probe execution')
    def predict(self):raise ValueError('GT properties are already available; predictor is disabled')

    def write_evidence(self,directory):
        value=super().write_evidence(directory)
        value.update(property_source='ground_truth',checkpoint_sha256=None,predictor_bypassed=True,
            main_start_tcp_wxyz=list(self.main_start.tcp_wxyz) if self.main_start else None,
            GT_evidence_sha256=hashlib.sha256(json.dumps(self.gt_evidence,sort_keys=True).encode()).hexdigest(),
            main_entry_authority=self.main_entry_authority,probes_executed=0,predictor_processes_started=0)
        (Path(directory)/'live-session.json').write_text(json.dumps(value,indent=2));return value
