"""Opt in to common motion-reference handoff without changing finite drives."""
PROFILE = 'common_motion_reference_handoff_v39'


def plan_intents(self, atoms, state, limits, *, initial_twist=None):
    from agent_harness.v3_runtime import plan_common_chunk
    return plan_common_chunk(atoms, state, limits, initial_twist=initial_twist)


def hold_arm_reference(self):
    """Clear arm rate targets only; keep grip, position targets and state."""
    previous = self.qvel.clone()
    self.qvel.zero_()
    self.robot.set_joint_velocity_target(self.qvel[None], joint_ids=self.arm_ids)
    if bool((previous.abs() > 1e-10).any()):
        self.capability_events.append(dict(
            event_type='v3_stationary_arm_reference',
            control_step=self.read().control_step,
            previous_velocity_reference_rad_s=previous.tolist(),
            robot_state_written=False, physical_steps_added=0,
            gripper_intent_preserved=True))


def install():
    from agent_harness.v3_backend import CommonFrankaBackend
    if getattr(CommonFrankaBackend, '_motion_handoff_profile', None) == PROFILE:
        return
    from agent_harness import v2_runtime, v3_runtime
    # Fail before creating a scene if a package contains the historical runtime.
    import inspect
    source = inspect.getsource(v2_runtime.IntentHarness.execute)
    if 'finish_motion_chunk' not in source or 'plan_intents' not in source:
        raise RuntimeError('Current motion handoff runtime missing from native package')
    if not callable(getattr(v3_runtime, 'plan_common_chunk', None)):
        raise RuntimeError('Current common planner missing from native package')
    CommonFrankaBackend.reference_handoff = True
    CommonFrankaBackend.plan_intents = plan_intents
    CommonFrankaBackend.hold_arm_reference = hold_arm_reference
    CommonFrankaBackend._motion_handoff_profile = PROFILE
    original_init = CommonFrankaBackend.__init__
    def initialized(self, *args, **kwargs):
        result = original_init(self, *args, **kwargs)
        import hashlib, json, os
        from pathlib import Path
        output = os.environ.get('JOINT8_PIPELINE_OUTPUT')
        if output:
            modules = {'runtime':v2_runtime, 'handoff':v3_runtime}
            proof = dict(profile=PROFILE,reference_handoff=self.reference_handoff,
                plan_intents_module=self.plan_intents.__module__,
                native_source_sha256={k:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for k,m in modules.items()},
                drive_parameters_changed=False,robot_state_written=False,
                hidden_physics_steps_added=0)
            (Path(output)/'v3-motion-reference-profile.json').write_text(json.dumps(proof,indent=2))
        return result
    CommonFrankaBackend.__init__ = initialized
