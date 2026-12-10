"""Native revolute platform and freely contacting hidden-ballast payload."""
import numpy as np

from payload_balance.model import cargo_properties, platform_properties


def author_cell(stage, s, path, origin, spec, *, include_cargo=True):
    from pxr import UsdGeom, UsdPhysics, UsdShade, PhysxSchema, Gf
    from inertia_turntable.scene import material, cube
    from inertia_turntable.model import matrix_quaternion_wxyz

    origin = np.asarray(origin, dtype=float)
    UsdGeom.Xform.Define(stage, path)
    colors = dict(blue=(.045, .28, .44), orange=(.94, .43, .07),
                  steel=(.60, .65, .68), dark=(.10, .14, .19), green=(.10, .67, .44), white=(.91, .93, .92))
    mats = {k: material(stage, path+'/Materials/'+k, v) for k, v in colors.items()}
    mu = UsdShade.Material.Define(stage, path+'/Materials/Contact')
    mat_api = UsdPhysics.MaterialAPI.Apply(mu.GetPrim())
    mat_api.CreateStaticFrictionAttr(s['cargo_platform_friction'])
    mat_api.CreateDynamicFrictionAttr(s['cargo_platform_friction'])
    mat_api.CreateRestitutionAttr(0.)
    pxm = PhysxSchema.PhysxMaterialAPI.Apply(mu.GetPrim())
    pxm.CreateFrictionCombineModeAttr('average'); pxm.CreateRestitutionCombineModeAttr('min')

    def box(name, pos, size, color, collision=False):
        obj = cube(stage, path+'/'+name, pos, size, mats[color], collision)
        if collision:
            UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(mu, UsdShade.Tokens.weakerThanDescendants, 'physics')
            api = PhysxSchema.PhysxCollisionAPI.Apply(obj.GetPrim())
            api.CreateContactOffsetAttr(.0004); api.CreateRestOffsetAttr(0.)
        return obj

    def body(name, pos, props):
        obj = UsdGeom.Xform.Define(stage, path+'/'+name)
        obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
        UsdPhysics.RigidBodyAPI.Apply(obj.GetPrim())
        rigid = PhysxSchema.PhysxRigidBodyAPI.Apply(obj.GetPrim())
        rigid.CreateLinearDampingAttr(0.); rigid.CreateAngularDampingAttr(0.)
        rigid.CreateSolverPositionIterationCountAttr(32); rigid.CreateSolverVelocityIterationCountAttr(8)
        rigid.CreateSleepThresholdAttr(0.); rigid.CreateStabilizationThresholdAttr(0.)
        mass = UsdPhysics.MassAPI.Apply(obj.GetPrim())
        mass.CreateMassAttr(props['mass_kg']); mass.CreateCenterOfMassAttr(Gf.Vec3f(*props['center_m']))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*props['principal_inertias_kg_m2']))
        q = matrix_quaternion_wxyz(props['principal_axes_matrix'])
        mass.CreatePrincipalAxesAttr(Gf.Quatf(q[0], Gf.Vec3f(*q[1:])))
        return obj

    p = platform_properties(s)
    cp = cargo_properties(spec['mass_kg'], spec['com_x_m'], s) if include_cargo else None
    base = body('Mechanism/Base', origin, dict(mass_kg=.1, center_m=[0, 0, 0],
        principal_inertias_kg_m2=[.001]*3, principal_axes_matrix=np.eye(3)))
    fixed = UsdPhysics.FixedJoint.Define(stage, path+'/Mechanism/FixedBase')
    fixed.CreateBody1Rel().SetTargets([base.GetPath()])
    fixed.CreateLocalPos0Attr(Gf.Vec3f(*origin)); fixed.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    UsdPhysics.ArticulationRootAPI.Apply(fixed.GetPrim())
    art = PhysxSchema.PhysxArticulationAPI.Apply(fixed.GetPrim())
    art.CreateEnabledSelfCollisionsAttr(False)
    art.CreateSolverPositionIterationCountAttr(32); art.CreateSolverVelocityIterationCountAttr(8)
    art.CreateSleepThresholdAttr(0.); art.CreateStabilizationThresholdAttr(0.)
    deck = body('Mechanism/Deck', origin, p)
    box('Mechanism/Deck/Surface', [0, 0, 0], s['deck_size_m'], 'steel', True)
    box('Mechanism/Deck/Counterweight', s['counterweight_center_m'], s['counterweight_size_m'], 'blue', True)
    box('Mechanism/Deck/WeightLabel', [-.12, -.046, .04], [.035, .0004, .022], 'white')
    # Ruler belongs to the deck; labels/marks are independent of hidden properties.
    for i in range(31):
        box(f'Mechanism/Deck/Tick{i}', [i*.01, -.092, .0103], [.0008, .020 if i%5 == 0 else .010, .0005], 'dark')
    joint = UsdPhysics.RevoluteJoint.Define(stage, path+'/Mechanism/Pivot')
    joint.CreateBody0Rel().SetTargets([base.GetPath()]); joint.CreateBody1Rel().SetTargets([deck.GetPath()])
    joint.CreateAxisAttr('Y'); joint.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0)); joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    joint.CreateLowerLimitAttr(-s['joint_limit_deg']); joint.CreateUpperLimitAttr(s['joint_limit_deg'])
    japi = PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim())
    japi.CreateJointFrictionAttr(0.); japi.CreateArmatureAttr(0.)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), 'angular')
    drive.CreateTypeAttr('force'); drive.CreateStiffnessAttr(0.); drive.CreateDampingAttr(0.)
    drive.CreateMaxForceAttr(s['joint_effort_limit_nm'])
    for i, y in enumerate((-.15, .15)):
        box('Stand/Pillar'+str(i), (origin+[0, y, -.13]).tolist(), [.06, .045, .26], 'blue')
    box('Stand/Base', (origin+[0, 0, -.275]).tolist(), [.40, .38, .03], 'dark')
    box('Stand/LevelReference', (origin+[0, -.124, 0]).tolist(), [.12, .003, .001], 'green')
    if not include_cargo:
        return dict(mechanism_path=path+'/Mechanism', origin=origin.tolist(), platform_properties=p)
    # Initial placement only: free payload starts 0.2 mm above the deck.
    # No pose writes, prescribed force, or attachment after simulation starts.
    z = (s['deck_size_m'][2]+s['cargo_size_m'][2])/2+s['initial_surface_gap_m']
    cargo = body('Cargo', origin+[spec['placement_x_m'], 0, z], cp)
    box('Cargo/Shell', [0, 0, 0], s['cargo_size_m'], 'orange', True)
    box('Cargo/Label', [0, -.0303, 0], [.05, .0005, .025], 'white')
    for i in range(8):
        box('Cargo/Barcode'+str(i), [-.019+i*.005, -.0307, 0], [.001, .0003, .016], 'dark')
    return dict(mechanism_path=path+'/Mechanism', cargo_path=str(cargo.GetPath()),
                origin=origin.tolist(), platform_properties=p, cargo_properties=cp)
