"""Explicit v3 environment migration; robot policy lives in v3_backend only."""
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
from dataclasses import replace
from .gt_properties import GroundTruthSession, DisabledProbeRecorder, DisabledPredictor
from .v3_config import load_config


class V3GroundTruthSession(GroundTruthSession):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.harness.limits=replace(self.harness.limits,max_gripper_force_per_jaw_n=80.)
        self.public_goal['robot_protocol']=load_config()['architecture']['profile_id']
        self.public_goal['controller_qualification']='unqualified engineering diagnostic'
        self.public_goal['force_readiness']='Check both measured jaws and force_ready. A completed command window does not imply acquired force. Use width to approach before slow force seeking.'
        from .v3_initial_sensors import ensure_capture_cadence
        ensure_capture_cadence(self.scene.task, 30.)
        self.public_goal['common_robot_limits']=dict(force_target_per_jaw_n='0 or 0.5..80',force_seek_per_finger_m_s=.001,
            default_TCP_speed_m_s=.2,default_width_speed_m_s=.02,max_width_m=.078,force_stability_s=.1)

    def _enter_main(self):
        result=super()._enter_main()
        self.harness.limits=replace(self.harness.limits,max_gripper_force_per_jaw_n=80.)
        return result

    def execute(self,request):
        if self.scene.stage=='main' and self.main_force_limit_n is not None:
            if any(a.get('gripper_force_per_jaw_n',0)>self.main_force_limit_n+1e-8 for a in request.get('actions',[])):
                raise ValueError('Public task force constraint exceeded; robot hardware capability is unchanged')
        return super().execute(request)


def dynamic_softgel_tree(raw,expected_sha256):
    """Keep FEM/optics/initialisation, remove prescribed robot/reaction bypass."""
    if hashlib.sha256(raw).hexdigest()!=expected_sha256:raise ValueError('Native softgel source changed')
    tree=ast.parse(raw);changed=[]
    class Dynamic(ast.NodeTransformer):
        def visit_FunctionDef(self,node):
            if node.name in {'native_arm','fingers'}:
                changed.append(node.name);node.body=[ast.Pass()];return node
            return self.generic_visit(node)
        def visit_Assign(self,node):
            targets=[ast.unparse(t) for t in node.targets]
            if targets==['task.reaction_bridge.apply']:
                changed.append('reaction_enabled');return None
            if targets==['meta']:
                return [node,*ast.parse("meta.update(protocol='v3-finite-dynamic-common',robot_reaction_feedback=True,native_finger_effort_limit_enforced=True,expert_only=False)").body]
            return self.generic_visit(node)
        def visit_Expr(self,node):
            if isinstance(node.value,ast.Call) and ast.unparse(node.value.func)=='meta.update':
                for kw in node.value.keywords:
                    if kw.arg in {'native_finger_effort_limit_enforced','robot_reaction_feedback'}:kw.value=ast.Constant(True)
                    if kw.arg=='protocol':kw.value=ast.Constant('v3-finite-dynamic-common')
            return self.generic_visit(node)
    tree=ast.fix_missing_locations(Dynamic().visit(tree))
    if sorted(changed)!=sorted(['native_arm','fingers','reaction_enabled']):raise ValueError('Ambiguous dynamic softgel migration')
    return tree,dict(source_sha256=expected_sha256,protocol='v3-finite-dynamic-common',
        robot_state_synchronization_removed=True,contact_reaction_feedback_enabled=True,
        physical_qualification_passed=False,transformed_AST_sha256=hashlib.sha256(ast.dump(tree).encode()).hexdigest())


def migrate_gt_tree(raw,kind,original):
    if kind!='youngs':
        tree,proof=original(raw,kind)
    else:
        entry=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='entry')
        tree=ast.Module(body=[entry],type_ignores=[])
        proof=dict(live_port_sha256=hashlib.sha256(raw).hexdigest(),probes_executed=0,predictor_bypassed=True)
    class Migration(ast.NodeTransformer):
        def visit_ImportFrom(self,node):
            if node.level==1 and node.module=='gt_properties' and any(n.name=='GroundTruthSession' for n in node.names):
                return ast.parse('from .v3_integration import V3GroundTruthSession as LiveSession, DisabledProbeRecorder, DisabledPredictor').body
            if kind=='youngs' and node.level==1 and node.module=='live_session':
                return ast.parse('from .live_session import serve\nfrom .v3_integration import V3GroundTruthSession as LiveSession, DisabledProbeRecorder, DisabledPredictor').body
            return node
        def visit_Assign(self,node):
            targets=[ast.unparse(t) for t in node.targets]
            if kind=='mass' and any('bind_native_rate_drive' in ast.unparse(node.value) for _ in [0]):
                return ast.parse('rate=None\nnative_drive={}').body
            if targets==['backend.native_reference_dt_s']:return None
            if kind=='youngs' and targets==['pool']:
                return ast.Assign(targets=node.targets,value=ast.Constant(None))
            if kind=='youngs' and targets==['recorder']:
                return ast.parse('recorder=DisabledProbeRecorder()').body
            if kind=='youngs' and targets==['session']:
                return ast.parse('activate_main()\n').body+[self.generic_visit(node)]
            return self.generic_visit(node)
        def visit_For(self,node):
            if kind=='inhand' and 'Latest hand finite physical drive differs' in ast.unparse(node):return None
            return self.generic_visit(node)
        def visit_Call(self,node):
            if kind=='youngs' and isinstance(node.func,ast.Name) and node.func.id=='PredictorProcess':return ast.parse('DisabledPredictor()',mode='eval').body
            if kind=='youngs' and ast.unparse(node.func)=='pool.catalog':return ast.List(elts=[],ctx=ast.Load())
            return self.generic_visit(node)
    tree=ast.fix_missing_locations(Migration().visit(tree))
    proof.update(robot_protocol=load_config()['architecture']['profile_id'],original_physical_execution_and_score_code_retained=False,
        original_task_scoring_retained=True,robot_driver_conditions_explicitly_changed=True,
        GT_entry_AST_sha256=hashlib.sha256(ast.dump(tree).encode()).hexdigest(),physical_qualification_passed=False)
    return tree,proof


def configure_after_app():
    from sim import gripper
    from isaaclab.sim import SimulationContext, SimulationCfg
    original_init=SimulationContext.__init__
    def initialize(sim,cfg=None,*a,**kw):
        if cfg is None:cfg=SimulationCfg()
        iterations=load_config()['robot_plant']['articulation_velocity_iterations']
        cfg.physx.min_velocity_iteration_count=iterations
        cfg.physx.max_velocity_iteration_count=iterations
        return original_init(sim,cfg,*a,**kw)
    SimulationContext.__init__=initialize
    previous=gripper.configure_actuators
    def common(cfg):
        previous(cfg)
        c=load_config();arm=c['arm'];grip=c['gripper'];aperture=grip['aperture_mode']
        cfg.spawn.articulation_props.solver_position_iteration_count=c['robot_plant']['articulation_position_iterations']
        cfg.spawn.articulation_props.solver_velocity_iteration_count=c['robot_plant']['articulation_velocity_iterations']
        cfg.spawn.rigid_props.disable_gravity=True
        for name in ['panda_shoulder','panda_forearm']:
            cfg.actuators[name].stiffness=arm['K_nm_rad'][0];cfg.actuators[name].damping=arm['D_nms_rad'][0]
        master=cfg.actuators['panda_hand'];master.stiffness=aperture['master_K_n_m'];master.damping=aperture['master_D_ns_m'];master.effort_limit_sim=grip['hardware_master_effort_cap_n'];master.velocity_limit_sim=grip['hardware_per_finger_speed_cap_m_s']
        follower=cfg.actuators['panda_hand_follower'];follower.stiffness=0.;follower.damping=0.;follower.effort_limit_sim=0.
    gripper.configure_actuators=common
    from .v3_native_gripper import install_constraint
    gripper.install_constraint=install_constraint


def install():
    from .fem_projection_guard import install as install_projection_guard
    install_projection_guard()
    from . import gt_properties,gt_worker,v2_contract,v2_backend,v2_planner,v2_runtime,softgel_boundary
    from .v3_backend import from_task,common_limits
    from . import youngs_cadence
    from .v3_feedback import require_full_contact_newton_step
    original_cadence_overlay=youngs_cadence.pure_cadence_overlay
    def coupled_cadence_overlay(*args,**kwargs):
        return require_full_contact_newton_step(*original_cadence_overlay(*args,**kwargs))
    youngs_cadence.pure_cadence_overlay=coupled_cadence_overlay
    # Install before the late native imports; old per-task arguments cannot select a robot.
    from .v3_initial_sensors import prime_initial_force_sample
    def common_from_task(cls,task,**kw):
        prime_initial_force_sample(task)
        return from_task(task,**kw)
    v2_backend.IntentFrankaBackend.from_task=classmethod(common_from_task)
    v2_contract.controller_motion_limits=common_limits
    validation=Path(v2_contract.__file__).read_text()
    old_force="number(atom['gripper_force_per_jaw_n'], 1e-6, limits.max_gripper_force_per_jaw_n, 'gripper_force_per_jaw_n')"
    if validation.count(old_force)!=1:raise RuntimeError('v3 force validation boundary changed')
    validation=validation.replace(old_force,old_force.replace(', 1e-6,',', 0.,'))
    vt=ast.parse(validation);vf=next(n for n in vt.body if isinstance(n,ast.FunctionDef) and n.name=='validate_intents')
    vs=dict(v2_contract.__dict__);exec(compile(ast.fix_missing_locations(ast.Module(body=[vf],type_ignores=[])),v2_contract.__file__,'exec'),vs)
    def validate(actions,limits):
        atoms=vs['validate_intents'](actions,limits)
        for atom in atoms:
            if 'gripper_force_per_jaw_n' in atom and 0<atom['gripper_force_per_jaw_n']<.5:
                raise v2_contract.ContractError('v3 force target must be zero or at least0.5N per jaw')
        return atoms
    v2_runtime.validate_intents=validate
    softgel_boundary.pure_robot_boundary_overlay=dynamic_softgel_tree
    original_tree=gt_worker.gt_entry_tree
    gt_worker.gt_entry_tree=lambda raw,kind:migrate_gt_tree(raw,kind,original_tree)
    original_properties=gt_properties.read_native_properties
    gt_properties.FIELDS['youngs']=('youngs_modulus_pa',)
    def properties(task,kind):
        if kind!='youngs':return original_properties(task,kind)
        # Live calibrated cylinder material audit, never controller input.
        return {'youngs_modulus_pa':float(task.mass_audit()['physical_youngs_pa'])}
    gt_properties.read_native_properties=properties
    original_check=v2_planner.Segment.check
    def check(segment,limits):
        explicit='duration_s' in segment.atom
        speed=.4 if segment.end_width>=segment.start_width else .04
        tuned=replace(limits,max_gripper_speed_m_s=speed if explicit else min(.02,speed),
            max_translation_speed_m_s=limits.max_translation_speed_m_s if explicit else .2,
            max_rotation_speed_rad_s=limits.max_rotation_speed_rad_s if explicit else 1.)
        return original_check(segment,tuned)
    v2_planner.Segment.check=check
    raw=Path(v2_runtime.__file__).read_text()
    # The prescribed executor ignored velocity feedforward on explicit-duration
    # reference windows. The common finite position drive declares position AND
    # velocity tracking; submit the derivative of the same planned aperture.
    # Keep path, timing, terminal hold, gains and public fields unchanged.
    legacy_aperture_rate="rate=segment.gripper_velocity(tick) if (segment.velocity_goal or not segment.moving_reference) else 0."
    if raw.count(legacy_aperture_rate)!=1:raise RuntimeError('Common aperture feedforward boundary changed')
    raw=raw.replace(legacy_aperture_rate,'rate=segment.gripper_velocity(tick)')
    stop_anchor="                    if kind == 'STOP':"
    if raw.count(stop_anchor)!=1:raise RuntimeError('v3 explicit STOP boundary changed')
    raw=raw.replace(stop_anchor,stop_anchor+'\n                        self._v3_takeover_requested=True')
    old='force_error<=force_tolerance'
    if raw.count(old)!=2:raise RuntimeError('v3 force-readiness integration boundary changed')
    raw=raw.replace(old,"(force_error<=force_tolerance and force_status.get('force_ready',False))")
    guard_anchor='                    if self.yield_unreached_targets and not reached:'
    if raw.count(guard_anchor)!=1:raise RuntimeError('v3 tracking abort boundary changed')
    raw=raw.replace(guard_anchor,"""                    if tracking_guard:
                        from .v3_runtime import abort_tracking_guard
                        result.update(abort_tracking_guard(self,action_id,index))
                        result['discarded_suffix']=len(atoms)-index-1
                        break
"""+guard_anchor)
    failure_anchor="                self.emit('backend_failure', action_id=action_id, last_known_state=asdict(current), error=result['backend_error'])"
    if raw.count(failure_anchor)!=1:raise RuntimeError('v3 backend failure boundary changed')
    raw=raw.replace(failure_anchor,"                from .v3_runtime import abort_backend_failure\n                abort_backend_failure(self,error,result,action_id)\n"+failure_anchor)
    tree=ast.parse(raw)
    klass=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='IntentHarness')
    method=next(n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name=='execute')
    scope=dict(v2_runtime.__dict__)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),str(Path(v2_runtime.__file__)),'exec'),scope)
    v2_runtime.IntentHarness.execute=scope['execute']
    from .v3_stop import install as install_stop
    install_stop(v2_runtime.IntentHarness)
    # Remove only the old hand drive writes in the pre-policy setup.
    from . import continuous_inhand
    old_hand=continuous_inhand.source_tree
    def hand_tree(raw,expected_sha):
        tree,proof=old_hand(raw,expected_sha)
        class Hand(ast.NodeTransformer):
            def visit_For(self,node):
                code=ast.unparse(node)
                if ('write_joint_' in code or 'robot.actuators' in code) and '100000.0' in code:return None
                return self.generic_visit(node)
            def visit_Expr(self,node):
                if "'inhand-native-drive-audit.json'" in ast.unparse(node):return None
                return self.generic_visit(node)
        tree=ast.fix_missing_locations(Hand().visit(tree));proof.update(original_setup_preserved=False,common_v3_drive_setup=True)
        return tree,proof
    continuous_inhand.source_tree=hand_tree
    from . import live_youngs_worker
    from .v3_native_gripper import gt_capture_clock
    live_youngs_worker.registered_probe_capture_clock=gt_capture_clock
    from isaaclab.app import AppLauncher
    original_init=AppLauncher.__init__
    def started(app,*a,**kw):
        value=original_init(app,*a,**kw);configure_after_app();return value
    AppLauncher.__init__=started


def main():
    install()
    from .gt_worker import main as run
    run()


if __name__=='__main__':main()
