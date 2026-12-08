"""Detect task-policy callbacks accidentally left inside an execution port."""
from contextlib import contextmanager
import sys


POLICY_MODULES = frozenset({
    'friction.actions', 'friction.control', 'friction.interactive',
    'balance.actions', 'balance.control', 'balance.interactive',
    'mass_collision.actions', 'mass_collision.interactive',
    'industrial_transfer.arm_control', 'industrial_transfer.arm_worker',
    'payload_balance.oracle_placement', 'payload_balance.arm_worker',
    'inertia_turntable.arm_control', 'inertia_turntable.arm_worker',
    'inertia_turntable.release_control', 'inhand_pivot.soft_main_worker',
    'deploy.joint8_hand_expert_controller', 'deploy.main8_youngs_robust_expert_v2',
    'deploy.main8_com_coupled_transport_v1', 'deploy.main8_friction_gt_expert',
    'deploy.mass_model_expert', 'probe_protocol.primitives', 'probe_protocol.legacy',
    'deploy.joint8_damped120_main','deploy.joint8_gt120_fast_main',
    'deploy.joint8_drive_repair_runtime','mass_collision.worker','stiffness.actions','friction.launch',
    'deploy.joint8_softgel_inertia_admittance','deploy.joint8_inertia_expert_center',
    'deploy.main8_inhand_control_v9','deploy.main8_youngs_seating_v3',
    'deploy.joint8_youngs_entry_relief','deploy.joint8_youngs_smooth_transport',
    'deploy.joint8_softgel_youngs_motion',
})


@contextmanager
def public_execution_only(*,read_only_callbacks=(),read_only_code_objects=()):
    """Main-thread dynamic assertion, complementary to explicit port review.

    Teacher generation and independent scoring run outside this context. The
    public runtime must not invoke any of those policy functions, including a
    native release gate installed by a teacher. This is a qualification check,
    not a security sandbox or proof about unseen native extension callbacks.
    """
    previous = sys.getprofile()
    # Explicitly reviewed sensor/logging closures may live beside a policy in
    # the same worker module. Trust only their exact code object, never a module
    # or function name. Any nested task-policy call remains blocked.
    from types import CodeType
    if any(not isinstance(code,CodeType) for code in read_only_code_objects):raise TypeError('Only exact reviewed code objects may be whitelisted')
    read_only_codes=frozenset([*(function.__code__ for function in read_only_callbacks),*read_only_code_objects])
    policy_suffixes=tuple('/'+m.replace('.','/')+'.py' for m in POLICY_MODULES)
    policy_code_cache={}
    def checked(frame, event, arg):
        if event == 'call':
            module = frame.f_globals.get('__name__', '')
            if frame.f_code not in policy_code_cache:
                policy_code_cache[frame.f_code]=frame.f_code.co_filename.replace('\\','/').endswith(policy_suffixes)
            policy_source=policy_code_cache[frame.f_code]
            if (module in POLICY_MODULES or policy_source) and frame.f_code not in read_only_codes:
                raise RuntimeError('Task policy invoked inside public executor: '+module+'.'+frame.f_code.co_name)
            if module == 'cylinder_task.continuous_scene' and frame.f_code.co_name in {
                'step','control_force', 'control_axial_force', 'grasp_fixed_force', 'move_gripper',
                'move_to_selected_hole', 'insert_selected', 'align_engineering_pose'}:
                raise RuntimeError('Cylinder policy invoked inside public executor: '+frame.f_code.co_name)
        if previous:
            previous(frame, event, arg)
    sys.setprofile(checked)
    try:
        yield
    finally:
        sys.setprofile(previous)
