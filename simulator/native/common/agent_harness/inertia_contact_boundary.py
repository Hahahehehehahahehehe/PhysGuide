"""Isolated version diagnostic for the declared partitioned contact predictor.

Only a UIPC constraint aim is predicted from the native rotor's measured
velocity. No rotor/robot/gel state, inertia, force, time step or action changes.
This candidate is not selected by an Agent and is not promoted by this module.
"""
import ast
import hashlib
import importlib.util
from pathlib import Path
import types

def predicted_constraint_tree(raw,expected_sha):
    if hashlib.sha256(raw).hexdigest()!=expected_sha:raise ValueError('Frozen inertia physical boundary source changed')
    tree=ast.parse(raw);cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='TurntableArmTask')
    function=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_animate_handle')
    candidates=[n for n in ast.walk(function) if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='delta']
    if len(candidates)!=1 or not isinstance(candidates[0].value,ast.Constant) or candidates[0].value.value!=0.:
        raise ValueError('Reviewed current-pose handle boundary is absent')
    old=ast.dump(function);candidates[0].value=ast.parse('float(self.rotor.data.joint_vel[0, 0])*float(self.physics_dt)',mode='eval').body
    function.body[:0]=ast.parse("self._harness_boundary_prediction_call_count=getattr(self,'_harness_boundary_prediction_call_count',0)+1").body
    module=ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[]))
    return module,dict(source_sha256=expected_sha,original_boundary_AST_sha256=hashlib.sha256(old.encode()).hexdigest(),
        candidate_boundary_AST_sha256=hashlib.sha256(ast.dump(function).encode()).hexdigest(),
        original_mode='current measured rotor pose (delta=0)',candidate_mode='one-step measured angular-velocity constraint prediction',
        scope='Protocol mismatch causal diagnostic only; no Agent/full task qualification',
        live_state_writes_added=False,only_original_aim_constraint_writes_retained=True,
        motor_gains_geometry_material_mass_timestep_unchanged=True,GT_property_or_task_strategy_used=False)

def replace_registered_callback_code(registered,code):
    """Animator.insert captured this bound function at scene initialization.

    Reassigning Actor._set_pose_animate later does not replace that callback.
    Preserve the registered function object and globals; replace only its
    reviewed code, with the same empty closure. One task lives in this process.
    """
    if not isinstance(registered,types.MethodType):raise TypeError('Expected the existing bound animator callback')
    function=registered.__func__
    if function.__code__.co_freevars or code.co_freevars:raise ValueError('Unreviewed callback closure')
    function.__code__=code

def install_registered(task,frozen,*,diagnostic=False):
    import inertia_turntable.arm_task as native
    import envs.utils.actor as actor_module
    actor_source=Path(actor_module.__file__)
    actor_sha=hashlib.sha256(actor_source.read_bytes()).hexdigest()
    if actor_sha!='1ab27f26f16fd8dd5890e94d9160392d2afc20275acce2505b4e8c7a9f9055e0':
        raise RuntimeError('Pinned native animator callback registration implementation changed')
    source=Path(importlib.util.find_spec('inertia_turntable.arm_task').origin)
    tree,proof=predicted_constraint_tree(source.read_bytes(),frozen['source_sha256']['inertia_turntable/arm_task.py'])
    scope=dict(native.__dict__);exec(compile(tree,str(source)+'#one-step-contact-predictor-diagnostic','exec'),scope)
    registered=task.handle._set_pose_animate
    if not isinstance(registered,types.MethodType) or registered.__self__ is not task or registered.__func__ is not native.TurntableArmTask._animate_handle:
        raise RuntimeError('Native animator callback identity changed')
    task._harness_boundary_prediction_call_count=0
    task._harness_boundary_prediction_start_tick=int(task.physics_substep_count)
    replace_registered_callback_code(registered,scope['_animate_handle'].__code__)
    proof.update(animator_registered_function_identity_retained=True,runtime_invocation_counter_installed=True,
        actor_callback_implementation_sha256=actor_sha,registered_protocol='inertia-contact-constraint-one-step-v2',
        scope='Native causal diagnostic only' if diagnostic else 'Registered public contact boundary; qualification belongs to this exact run',
        starts_after_completed_registered_probe=True,installed_physics_step=task._harness_boundary_prediction_start_tick)
    return proof

def install_diagnostic(task,frozen):return install_registered(task,frozen,diagnostic=True)
