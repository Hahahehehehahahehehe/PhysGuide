"""Read-only device contract and pre-dispatch checks for the new harness.

Probe a COPY of the original servo, using its actual reference at atom dispatch.
Never substitute the last requested force for that reference, publish its value,
advance physics, adjust a request or alter any original controller parameter.
"""
import copy

PROFILE = 'common_v3_interface_limits_v1'


def device_contract(config):
    force = config['gripper']['force_mode']
    arm = config['arm']
    return dict(profile=PROFILE,
        force=dict(positive_range_per_jaw_n=list(force['candidate_positive_force_range_per_jaw_n']),
            zero_target_supported=True, default_ramp_s=force['default_force_ramp_s'],
            max_reference_rate_per_jaw_n_s=force['max_reference_force_rate_per_jaw_n_s'],
            initial_seek_per_finger_m_s=force['initial_seek_per_finger_m_s'],
            unilateral_seek_per_finger_m_s=force['unilateral_seek_per_finger_m_s']),
        arm=dict(joint_speed_caps_rad_s=list(arm['joint_speed_caps_rad_s']),
            joint_acceleration_cap_rad_s2=arm['joint_acceleration_cap_rad_s2'],
            joint_limit_margin_rad=arm['joint_limit_margin_rad']),
        stop=dict(arm_velocity_rad_s=config['readback_and_guards']['stop_arm_velocity_rad_s'],
            finger_velocity_m_s=config['readback_and_guards']['stop_finger_velocity_m_s'],
            consecutive_samples=config['readback_and_guards']['stop_consecutive_samples']))


def validate_force_atom(backend, atom):
    if 'gripper_force_per_jaw_n' not in atom:
        return None
    from agent_harness.v3_force import CommonForceServo
    state = backend.read()
    probe = (copy.deepcopy(backend.force_control) if backend.force_target is not None
             else CommonForceServo(backend.config['gripper']['force_mode'], backend.dt))
    try:
        probe.set_target(atom['gripper_force_per_jaw_n'], state.time_s,
                         state.gripper_width_m, atom.get('gripper_force_ramp_s'))
    except ValueError as error:
        known = {
            'Force ramp exceeds common 200N/s limit': 'force_reference_rate_exceeded',
            'v3 force target must be zero or within 0.5..80N per jaw': 'force_target_out_of_range',
            'Invalid force ramp duration': 'force_ramp_duration_invalid',
        }
        if str(error) not in known:
            raise
        # Do not publish probe.reference, measured load, or a duration derived
        # from a potentially measurement-initialised internal reference.
        return dict(code=known[str(error)], execution_status='not_started',
                    motor_commands_submitted=False)
    return None


def install():
    from agent_harness.v3_backend import CommonFrankaBackend
    from agent_harness.v2_runtime import IntentHarness
    if getattr(IntentHarness.observe, '_interface_limits_profile', None):
        return
    CommonFrankaBackend.validate_action_parameters = validate_force_atom
    original = IntentHarness.observe
    def observe(self):
        result = original(self)
        if isinstance(self.backend, CommonFrankaBackend):
            result['capabilities']['executor_interface'] = device_contract(self.backend.config)
        return result
    observe._interface_limits_profile = PROFILE
    IntentHarness.observe = observe
