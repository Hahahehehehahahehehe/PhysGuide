"""The same authored single-master physical transmission in every v3 task."""


def install_constraint(stage, robot_root):
    import json,os
    from pathlib import Path
    from pxr import Usd,UsdPhysics,PhysxSchema
    from .v3_config import load_config,config_identity
    from .v3_fixed_assembly_collisions import install as filter_fixed_assemblies
    filter_fixed_assemblies(stage,robot_root)
    names=('panda_finger_joint1','panda_finger_joint2')
    joints={p.GetName():p for p in Usd.PrimRange(robot_root) if p.GetName() in names}
    if len(joints)!=2 or any(not p.IsA(UsdPhysics.PrismaticJoint) for p in joints.values()):
        raise RuntimeError('Common v3 requires exactly two native prismatic fingers')
    master,follower=(joints[n] for n in names)
    if master.GetParent()!=follower.GetParent():raise RuntimeError('Common v3 fingers must share a hand')
    api=PhysxSchema.PhysxMimicJointAPI.Apply(follower,'rotX')
    api.CreateReferenceJointRel().SetTargets([master.GetPath()])
    api.CreateReferenceJointAxisAttr().Set('rotX');api.CreateGearingAttr().Set(-1.);api.CreateOffsetAttr().Set(0.)
    drive=UsdPhysics.DriveAPI.Get(follower,'linear')
    if drive:
        drive.GetStiffnessAttr().Set(0.);drive.GetDampingAttr().Set(0.);drive.GetMaxForceAttr().Set(0.)
    assert api.GetReferenceJointRel().GetTargets()==[master.GetPath()]
    assert api.GetGearingAttr().Get()==-1. and api.GetOffsetAttr().Get()==0.
    c=load_config();plant=c['robot_plant']
    iteration_readback={str(p.GetPath()):PhysxSchema.PhysxArticulationAPI(p).GetSolverPositionIterationCountAttr().Get()
        for p in Usd.PrimRange(robot_root) if p.HasAPI(PhysxSchema.PhysxArticulationAPI)}
    velocity_readback={str(p.GetPath()):PhysxSchema.PhysxArticulationAPI(p).GetSolverVelocityIterationCountAttr().Get()
        for p in Usd.PrimRange(robot_root) if p.HasAPI(PhysxSchema.PhysxArticulationAPI)}
    if not iteration_readback or any(v!=plant['articulation_position_iterations'] for v in iteration_readback.values()):
        raise RuntimeError('Common articulation iteration setup mismatch: '+str(iteration_readback))
    if not velocity_readback or any(v!=plant['articulation_velocity_iterations'] for v in velocity_readback.values()):
        raise RuntimeError('Common articulation velocity iteration setup mismatch: '+str(velocity_readback))
    proof=dict(protocol=c['architecture']['profile_id'],configuration=config_identity(),robot_root=str(robot_root.GetPath()),master=str(master.GetPath()),
        follower=str(follower.GetPath()),constraint='PhysxMimicJointAPI:rotX',gearing=-1.,offset=0.,command_dof=1,
        follower_motor_enabled=False,sync_tolerance_m=.0001,solver_position_iterations=plant['articulation_position_iterations'],solver_velocity_iterations=plant['articulation_velocity_iterations'],
        authored_articulation_position_iterations=iteration_readback,
        authored_articulation_velocity_iterations=velocity_readback,
        applied_before_first_physics=True,native_schema_readback_verified=True,
        motor_limit_note='Common200N master ceiling; passive physical mimic follower; unqualified engineering candidate')
    (Path(os.environ['JOINT8_PIPELINE_OUTPUT'])/'v3-coupling-setup.json').write_text(json.dumps(proof,indent=2))
    return proof


def gt_capture_clock(task,_requested_hz=30.):
    """GT has no checkpoint acquisition stage or fixed-probe manifest."""
    return task.enable_capture_cadence(30.)
