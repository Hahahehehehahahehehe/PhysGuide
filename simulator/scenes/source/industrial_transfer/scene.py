"""Industrial bench and native dynamic cargo with finite-effort Cartesian tools.

The lift uses an explicitly ideal rigid-grasp fixture. It is an engineering
substitute for the later Franka/UIPC gripper, not a claim of tactile grasping.
"""
import numpy as np


def author_cell(stage, s, path, origin, mode, mass_kg, friction):
    from pxr import UsdGeom, UsdPhysics, UsdShade, PhysxSchema, Gf
    from inertia_turntable.scene import material, cube, cylinder

    origin = np.asarray(origin, dtype=float)
    z = s['table_height_m']
    size = np.asarray(s['cargo_size_m'])
    start = s['start_x_m']
    UsdGeom.Xform.Define(stage, path)
    colors = dict(frame=(.18, .24, .29), steel=(.60, .65, .68), table=(.74, .76, .75),
                  blue=(.045, .28, .44), orange=(.94, .43, .07), white=(.91, .93, .92),
                  green=(.10, .67, .44), yellow=(.98, .71, .10), black=(.07, .09, .11))
    mats = {name: material(stage, path+'/Materials/'+name, color) for name, color in colors.items()}

    def box(name, center, dims, mat, collision=False):
        return cube(stage, path+'/'+name, (origin+center).tolist(), dims, mats[mat], collision)

    def contact_material(name, mu):
        mat = UsdShade.Material.Define(stage, path+'/Materials/'+name)
        api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(mu); api.CreateDynamicFrictionAttr(mu)
        api.CreateRestitutionAttr(0.)
        px = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
        px.CreateFrictionCombineModeAttr('multiply'); px.CreateRestitutionCombineModeAttr('min')
        return mat

    surface = contact_material('DeckContact', 1.)
    cargo_material = contact_material('HiddenCargoContact', float(friction))
    tool_material = contact_material('ToolContact', 0.)

    def physics_material(prim, mat):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, 'physics')
        collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        collision.CreateContactOffsetAttr(.0004)
        collision.CreateRestOffsetAttr(0.)

    deck = box('Bench/Deck', [0, 0, z-.025], [.84, .42, .05], 'table', True)
    physics_material(deck.GetPrim(), surface)
    box('Bench/Apron', [0, 0, z-.075], [.84, .42, .05], 'blue')
    for i, (x, y) in enumerate(((-.35, -.15), (-.35, .15), (.35, -.15), (.35, .15))):
        box(f'Bench/Leg{i}', [x, y, (z-.1)/2], [.045, .045, z-.1], 'frame')
        box(f'Bench/Foot{i}', [x, y, .015], [.09, .075, .03], 'black')
    for name, x, color in (('ReceivingBay', start, 'orange'), ('DispatchBay', s['goal_x_m'], 'green')):
        width, depth = s['goal_size_m']
        for k, (center, dims) in enumerate((
            ([x-width/2, 0, z+.0001], [.002, depth, .0001]),
            ([x+width/2, 0, z+.0001], [.002, depth, .0001]),
            ([x, -depth/2, z+.0001], [width, .002, .0001]),
            ([x, depth/2, z+.0001], [width, .002, .0001]))):
            box(name+'/Line'+str(k), center, dims, color)
    # Rear tooling frame and terminal are visual machine furniture, not a
    # contact gate or invisible restriction on any cargo.
    for i, x in enumerate((-.35, .35)):
        box('Machine/Post'+str(i), [x, .15, z+.20], [.035, .035, .40], 'frame')
    box('Machine/TopRail', [0, .15, z+.40], [.75, .045, .04], 'blue')
    box('Machine/SignalBase', [.35, .15, z+.44], [.025, .025, .04], 'black')
    cylinder(stage, path+'/Machine/Signal', (origin+[.35, .15, z+.48]).tolist(), .013, .035, mats['green'])
    box('Machine/ScreenFrame', [.32, -.16, z+.12], [.10, .025, .095], 'frame')
    box('Machine/Screen', [.32, -.174, z+.12], [.08, .002, .073], 'blue')
    for k in range(3):
        box('Machine/ScreenBar'+str(k), [.315, -.176, z+.14-k*.018], [.05-k*.009, .001, .004], 'green')
    # Box dimensions, colour and visible labels are independent of mass/mu.
    cargo_path = path+'/Cargo'
    cargo = UsdGeom.Xform.Define(stage, cargo_path)
    cargo.AddTranslateOp().Set(Gf.Vec3d(*(origin+[start, 0, z+size[2]/2+.0001])))
    UsdPhysics.RigidBodyAPI.Apply(cargo.GetPrim())
    rigid = PhysxSchema.PhysxRigidBodyAPI.Apply(cargo.GetPrim())
    rigid.CreateLinearDampingAttr(0.); rigid.CreateAngularDampingAttr(0.)
    rigid.CreateSolverPositionIterationCountAttr(32); rigid.CreateSolverVelocityIterationCountAttr(8)
    rigid.CreateSleepThresholdAttr(0.)
    cargo_mass = UsdPhysics.MassAPI.Apply(cargo.GetPrim())
    cargo_mass.CreateMassAttr(float(mass_kg)); cargo_mass.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, 0))
    inertia = mass_kg/12*np.array([size[1]**2+size[2]**2, size[0]**2+size[2]**2, size[0]**2+size[1]**2])
    cargo_mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
    shell = cube(stage, cargo_path+'/Shell', [0, 0, 0], size.tolist(), mats['orange'], True)
    physics_material(shell.GetPrim(), cargo_material)
    cube(stage, cargo_path+'/Lid', [0, 0, size[2]/2+.0005], [size[0]*.96, size[1]*.96, .001], mats['orange'])
    cube(stage, cargo_path+'/Label', [0, -size[1]/2-.0002, .006], [.045, .0002, .024], mats['white'])
    for k in range(7):
        cube(stage, cargo_path+'/Barcode'+str(k), [-.015+k*.005, -size[1]/2-.0004, .006],
             [.001+(k%2)*.001, .0002, .015], mats['black'])

    mechanism_path = path+'/Actuator'
    UsdGeom.Xform.Define(stage, mechanism_path)
    def body(name, position, body_mass):
        obj = UsdGeom.Xform.Define(stage, mechanism_path+'/'+name)
        obj.AddTranslateOp().Set(Gf.Vec3d(*(origin+position)))
        UsdPhysics.RigidBodyAPI.Apply(obj.GetPrim())
        api = UsdPhysics.MassAPI.Apply(obj.GetPrim())
        api.CreateMassAttr(body_mass); api.CreateDiagonalInertiaAttr(Gf.Vec3f(.0001, .0001, .0001))
        rb = PhysxSchema.PhysxRigidBodyAPI.Apply(obj.GetPrim())
        rb.CreateLinearDampingAttr(0.); rb.CreateAngularDampingAttr(0.)
        return obj
    base = body('Base', [0, 0, z], .1)
    fixed = UsdPhysics.FixedJoint.Define(stage, mechanism_path+'/FixedBase')
    fixed.CreateBody1Rel().SetTargets([base.GetPath()])
    fixed.CreateLocalPos0Attr(Gf.Vec3f(*(origin+[0, 0, z])))
    fixed.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    UsdPhysics.ArticulationRootAPI.Apply(fixed.GetPrim())
    art = PhysxSchema.PhysxArticulationAPI.Apply(fixed.GetPrim())
    art.CreateEnabledSelfCollisionsAttr(False)
    art.CreateSolverPositionIterationCountAttr(32); art.CreateSolverVelocityIterationCountAttr(8)
    art.CreateSleepThresholdAttr(0.); art.CreateStabilizationThresholdAttr(0.)

    def joint(name, first, second, axis, anchor, limits, effort):
        j = UsdPhysics.PrismaticJoint.Define(stage, mechanism_path+'/'+name)
        j.CreateBody0Rel().SetTargets([first.GetPath()]); j.CreateBody1Rel().SetTargets([second.GetPath()])
        j.CreateAxisAttr(axis); j.CreateLocalPos0Attr(Gf.Vec3f(*anchor)); j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        j.CreateLowerLimitAttr(limits[0]); j.CreateUpperLimitAttr(limits[1])
        px = PhysxSchema.PhysxJointAPI.Apply(j.GetPrim())
        px.CreateJointFrictionAttr(0.); px.CreateArmatureAttr(0.)
        drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), 'linear')
        drive.CreateTypeAttr('force'); drive.CreateStiffnessAttr(0.); drive.CreateDampingAttr(0.)
        drive.CreateMaxForceAttr(effort)
        return j

    grasp = None
    if mode == 'push':
        tool_x = start-size[0]/2-s['push_paddle_thickness_m']/2-s['initial_push_gap_m']
        carriage = body('Tool', [tool_x, 0, z+size[2]/2], s['push_carriage_mass_kg'])
        joint('SlideX', base, carriage, 'X', [tool_x, 0, size[2]/2], [-.02, .42], s['push_force_limit_n'])
        paddle = cube(stage, str(carriage.GetPath())+'/Paddle', [0, 0, 0],
                      [s['push_paddle_thickness_m'], .09, .035], mats['steel'], True)
        physics_material(paddle.GetPrim(), tool_material)
        cube(stage, str(carriage.GetPath())+'/Rod', [-.06, 0, .006], [.10, .016, .016], mats['steel'])
        box('Machine/PushCylinder', [tool_x-.14, 0, z+size[2]/2+.006], [.10, .045, .045], 'blue')
        joint_names, effort_limits = ['SlideX'], [s['push_force_limit_n']]
    else:
        xbody = body('XCarriage', [start, 0, z+.30], s['lift_x_carriage_mass_kg'])
        tool_z = size[2]+.0101
        carriage = body('Tool', [start, 0, z+tool_z], s['lift_z_carriage_mass_kg'])
        joint('SlideX', base, xbody, 'X', [start, 0, .30], [-.02, .42], s['lift_horizontal_force_limit_n'])
        total_effort = s['lift_payload_force_limit_n']+s['lift_z_carriage_mass_kg']*s['gravity_m_s2']
        joint('SlideZ', xbody, carriage, 'Z', [0, 0, tool_z-.30], [-.005, .20], total_effort)
        cube(stage, str(xbody.GetPath())+'/Motor', [0, .10, .04], [.075, .065, .07], mats['blue'])
        cube(stage, str(xbody.GetPath())+'/Crossbar', [0, .07, 0], [.032, .18, .025], mats['steel'])
        cube(stage, str(carriage.GetPath())+'/Stem', [0, 0, .09], [.018, .018, .18], mats['steel'])
        cube(stage, str(carriage.GetPath())+'/Clamp', [0, 0, 0], [.10, .10, .018], mats['blue'])
        for sign in (-1, 1):
            cube(stage, str(carriage.GetPath())+('/JawL' if sign == -1 else '/JawR'),
                 [0, sign*.045, -.018], [.035, .008, .04], mats['steel'])
        grasp = UsdPhysics.FixedJoint.Define(stage, path+'/IdealGrasp')
        grasp.CreateBody0Rel().SetTargets([carriage.GetPath()]); grasp.CreateBody1Rel().SetTargets([cargo.GetPath()])
        grasp.CreateLocalPos0Attr(Gf.Vec3f(0, 0, -.01)); grasp.CreateLocalPos1Attr(Gf.Vec3f(0, 0, size[2]/2))
        grasp.CreateExcludeFromArticulationAttr(True)
        grasp.CreateJointEnabledAttr(True)
        joint_names = ['SlideX', 'SlideZ']
        effort_limits = [s['lift_horizontal_force_limit_n'], total_effort]
    return dict(cargo_path=cargo_path, mechanism_path=mechanism_path, joint_names=joint_names,
                effort_limits=effort_limits, grasp=grasp, expected_inertia_kg_m2=inertia.tolist(),
                contact_material_path=str(cargo_material.GetPath()), deck_material_path=str(surface.GetPath()),
                origin=origin.tolist())


def author_room(stage, origins):
    from pxr import UsdLux
    from inertia_turntable.scene import material, cube
    origins = np.asarray(origins)
    center = origins.mean(axis=0)
    extents = np.ptp(origins, axis=0)+[1.3, 1., 0.]
    floor = material(stage, '/World/Materials/Floor', (.70, .74, .76))
    wall = material(stage, '/World/Materials/Wall', (.85, .88, .90))
    stripe = material(stage, '/World/Materials/Stripe', (.98, .75, .10))
    cube(stage, '/World/Factory/Floor', [center[0], center[1], -.035], [8, 8, .06], floor, True)
    cube(stage, '/World/Factory/Wall', [center[0], origins[:, 1].max()+.75, 1.4], [7, .08, 2.8], wall)
    for i, x in enumerate((center[0]-extents[0]/2, center[0]+extents[0]/2)):
        cube(stage, '/World/Factory/Aisle'+str(i), [x, center[1], -.003], [.035, extents[1]+.4, .001], stripe)
    dome = UsdLux.DomeLight.Define(stage, '/World/Lighting/Dome')
    dome.CreateIntensityAttr(650.); dome.CreateColorAttr((.93, .96, 1.))
    key = UsdLux.DistantLight.Define(stage, '/World/Lighting/Key')
    key.CreateIntensityAttr(1800.); key.CreateAngleAttr(20.)
    from pxr import UsdGeom, Gf
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(-35., -20., -20.))
