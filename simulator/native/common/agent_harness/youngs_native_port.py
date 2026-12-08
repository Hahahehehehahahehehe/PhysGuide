"""Prepare exact-source pure native Youngs building blocks, not a policy.

The two unresolved providers remain explicit gates. Numerical-context and
material/state-dependent expert force selection are never copied to an actor.
"""
from dataclasses import asdict
from pathlib import Path
from .v2_backend import RobotControlProfile,PlantBoundary
from .softgel_boundary import NativeFingerSlew,pure_robot_boundary_overlay
from .youngs_cadence import pure_cadence_overlay
from .youngs_measurement import measurement_function


def _measurement_write(path,value):
    import json
    Path(path).write_text(json.dumps(value,indent=2))


def prepare(source,hashes):
    source=Path(source)
    robot,robot_proof=pure_robot_boundary_overlay((source/'deploy/joint8_softgel_control.py').read_bytes(),
        expected_sha256=hashes['deploy/joint8_softgel_control.py'])
    clock,clock_proof=pure_cadence_overlay((source/'deploy/joint8_softgel_multirate.py').read_bytes(),
        expected_sha256=hashes['deploy/joint8_softgel_multirate.py'])
    measure,measurement_proof=measurement_function((source/'cylinder_task/continuous_scene.py').read_bytes(),
        expected_sha256=hashes['cylinder_task/continuous_scene.py'],
        namespace=dict(np=__import__('numpy'),time=__import__('time'),write=_measurement_write))
    profile=RobotControlProfile(pose_servo='integrated_twist',integrated_origin='hand',
        initial_reference='measured_on_first_track',pose_velocity_feedforward=False)
    boundary=PlantBoundary(arm_mode='kinematic',finger_mode='kinematic',kinematic_velocity='command',
        native_arm_sync=True,native_finger_sync=True)
    return dict(robot_overlay=robot,cadence_overlay=clock,measurement=measure),dict(
        robot=robot_proof,cadence=clock_proof,measurement=measurement_proof,
        robot_control_profile=asdict(profile),plant_boundary=asdict(boundary),
        native_finger_slew=asdict(NativeFingerSlew(.02,.02)),
        numerical_context_provider_qualified=False,force_regulator_qualified=False,
        material_dependent_expert_gains_not_exposed=True,private_phase_tape_not_accepted=True,
        actor_ready=False,physical_qualification_passed=False)
