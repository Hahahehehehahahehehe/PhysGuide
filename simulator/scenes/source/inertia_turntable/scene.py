"""Actual USD/PhysX revolute assemblies; identical visible geometry per inertia."""
import math

import numpy as np

from inertia_turntable.model import assembly_properties, matrix_quaternion_wxyz


def material(stage, path, color, opacity=1.):
    from pxr import UsdShade, Sdf, Gf
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path+'/Shader')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.62)
    shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(opacity)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return mat


def bind(prim, mat):
    from pxr import UsdShade
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def cube(stage, path, center, size, mat, collision=False):
    from pxr import UsdGeom, UsdPhysics, Gf
    obj = UsdGeom.Cube.Define(stage, path)
    obj.CreateSizeAttr(1.)
    obj.AddTranslateOp().Set(Gf.Vec3d(*center))
    obj.AddScaleOp().Set(Gf.Vec3f(*size))
    bind(obj.GetPrim(), mat)
    if collision:
        UsdPhysics.CollisionAPI.Apply(obj.GetPrim())
    return obj


def cylinder(stage, path, center, radius, height, mat, collision=False):
    from pxr import UsdGeom, UsdPhysics, Gf
    obj = UsdGeom.Cylinder.Define(stage, path)
    obj.CreateAxisAttr('Z'); obj.CreateRadiusAttr(radius); obj.CreateHeightAttr(height)
    obj.AddTranslateOp().Set(Gf.Vec3d(*center)); bind(obj.GetPrim(), mat)
    if collision:
        UsdPhysics.CollisionAPI.Apply(obj.GetPrim())
    return obj


def wedge(stage, path, center, r0, r1, angle0, angle1, bottom, top, mat, collision=False):
    from pxr import UsdGeom, UsdPhysics, Gf, Vt
    points = []
    for z in (bottom, top):
        for r, a in ((r0, angle0), (r1, angle0), (r1, angle1), (r0, angle1)):
            a = math.radians(a)
            points.append([center[0]+r*math.sin(a), center[1]-r*math.cos(a), center[2]+z])
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in points]))
    mesh.CreateFaceVertexCountsAttr([4]*6)
    mesh.CreateFaceVertexIndicesAttr([v for f in faces for v in f])
    mesh.CreateSubdivisionSchemeAttr('none'); bind(mesh.GetPrim(), mat)
    if collision:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
    return mesh


def author_rotor(stage, s, path, center, ballast_offset):
    from pxr import UsdGeom, UsdPhysics, PhysxSchema, Gf
    UsdGeom.Xform.Define(stage, path)
    mats = dict(
        blue=material(stage, path+'/Materials/Blue', (.055, .28, .53)),
        silver=material(stage, path+'/Materials/Silver', (.58, .66, .70)),
        orange=material(stage, path+'/Materials/Orange', (.98, .43, .055)),
        green=material(stage, path+'/Materials/Green', (.06, .65, .30)),
        white=material(stage, path+'/Materials/White', (.88, .90, .89)),
        dark=material(stage, path+'/Materials/Dark', (.10, .14, .19)),
        glass=material(stage, path+'/Materials/Guard', (.66, .87, .92), .16))
    base = UsdGeom.Xform.Define(stage, path+'/Base')
    base.AddTranslateOp().Set(Gf.Vec3d(*center))
    UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
    mass = UsdPhysics.MassAPI.Apply(base.GetPrim()); mass.CreateMassAttr(.05)
    cylinder(stage, path+'/Base/Shaft', (0, 0, -.012), .012, .048, mats['silver'], True)
    fixed = UsdPhysics.FixedJoint.Define(stage, path+'/FixedBase')
    fixed.CreateBody1Rel().SetTargets([base.GetPath()])
    fixed.CreateLocalPos0Attr(Gf.Vec3f(*center)); fixed.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    UsdPhysics.ArticulationRootAPI.Apply(fixed.GetPrim())
    api = PhysxSchema.PhysxArticulationAPI.Apply(fixed.GetPrim())
    api.CreateEnabledSelfCollisionsAttr(False)
    api.CreateSolverPositionIterationCountAttr(32); api.CreateSolverVelocityIterationCountAttr(8)
    api.CreateSleepThresholdAttr(0.); api.CreateStabilizationThresholdAttr(0.)
    wheel = UsdGeom.Xform.Define(stage, path+'/Wheel')
    wheel.AddTranslateOp().Set(Gf.Vec3d(*center))
    UsdPhysics.RigidBodyAPI.Apply(wheel.GetPrim())
    rigid = PhysxSchema.PhysxRigidBodyAPI.Apply(wheel.GetPrim())
    rigid.CreateLinearDampingAttr(0.); rigid.CreateAngularDampingAttr(0.)
    props = assembly_properties(s, ballast_offset)
    mass = UsdPhysics.MassAPI.Apply(wheel.GetPrim())
    mass.CreateMassAttr(props['mass_kg'])
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*props['center_m']))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*props['principal_inertias_kg_m2']))
    q = matrix_quaternion_wxyz(props['principal_axes_matrix'])
    mass.CreatePrincipalAxesAttr(Gf.Quatf(q[0], Gf.Vec3f(*q[1:])))
    cylinder(stage, path+'/Wheel/Shell', (0, 0, 0), s['rotor_radius_m'], s['rotor_height_m'], mats['blue'], True)
    cube(stage, path+'/Wheel/Handle', (0, -s['handle_radius_m'], s['handle_center_z_m']),
         s['handle_size_m'], mats['orange'], True)
    cube(stage, path+'/Wheel/Pointer', (0, -.097, .010), (.008, .088, .0015), mats['white'])
    cylinder(stage, path+'/Wheel/CenterCap', (0, 0, .011), .035, .007, mats['silver'])
    shaft = UsdPhysics.RevoluteJoint.Define(stage, path+'/ShaftJoint')
    shaft.CreateBody0Rel().SetTargets([base.GetPath()]); shaft.CreateBody1Rel().SetTargets([wheel.GetPath()])
    shaft.CreateAxisAttr('Z')
    shaft.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0)); shaft.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    joint = PhysxSchema.PhysxJointAPI.Apply(shaft.GetPrim())
    joint.CreateJointFrictionAttr(0.); joint.CreateArmatureAttr(0.)
    # All bearing resistance is the explicitly logged smooth Coulomb torque.
    drive = UsdPhysics.DriveAPI.Apply(shaft.GetPrim(), 'angular')
    drive.CreateTypeAttr('force'); drive.CreateStiffnessAttr(0.); drive.CreateDampingAttr(0.)
    drive.CreateMaxForceAttr(s['motor_max_torque_nm']+s['brake_torque_nm'])
    for angle in range(0, 360, 5):
        wedge(stage, path+'/Dial/A'+str(angle), center, .154, .177, angle, angle+4.7,
              -.012, -.006, mats['white'] if angle%30 == 0 else mats['dark'])
    wedge(stage, path+'/TargetSector', center, .154, .177,
          s['target_angle_deg']-s['target_half_width_deg'],
          s['target_angle_deg']+s['target_half_width_deg'], -.0055, -.0035, mats['green'])
    wedge(stage, path+'/ReleaseMark', center, .155, .185, s['release_angle_deg']-.8,
          s['release_angle_deg']+.8, -.005, -.002, mats['orange'])
    # The hood is a real fixed collision mesh. It clears the handle by 4 mm.
    guard_bottom = s['handle_center_z_m']+s['handle_size_m'][2]/2+.004
    for i, angle in enumerate(np.arange(s['guard_start_deg'], s['guard_end_deg'], 10.)):
        wedge(stage, path+'/Guard/Roof'+str(i), center, .080, .182, float(angle),
              min(float(angle+10), s['guard_end_deg']), guard_bottom, guard_bottom+.008,
              mats['glass'], True)
        wedge(stage, path+'/Guard/Wall'+str(i), center, .180, .185, float(angle),
              min(float(angle+10), s['guard_end_deg']), -.025, guard_bottom+.008, mats['glass'], True)
        # Thin opaque trim makes the actual transparent hood readable in RGB.
        wedge(stage, path+'/Guard/OuterTrim'+str(i), center, .181, .184, float(angle),
              min(float(angle+10), s['guard_end_deg']), guard_bottom+.008, guard_bottom+.010,
              mats['silver'])
    for i, angle in enumerate((s['guard_start_deg'], s['guard_end_deg'])):
        wedge(stage, path+'/Guard/OpeningTrim'+str(i), center, .080, .184, angle-.4, angle+.4,
              guard_bottom+.008, guard_bottom+.010, mats['silver'])
    cylinder(stage, path+'/HubShield', (center[0], center[1], center[2]+.042), .078, .008, mats['glass'], True)
    return props


def author_furniture(stage, centers):
    from pxr import UsdGeom, UsdLux, Gf
    wood = material(stage, '/World/Materials/Wood', (.68, .49, .30))
    wall = material(stage, '/World/Materials/Wall', (.76, .81, .82))
    dark = material(stage, '/World/Materials/Metal', (.17, .21, .24))
    points = np.asarray(centers)
    middle = (points.min(0)+points.max(0))/2
    extent = np.ptp(points, axis=0)+[.47, .47, 0]
    cube(stage, '/World/Bench/Top', (middle[0], middle[1], middle[2]-.045),
         (extent[0], extent[1], .035), wood, True)
    for i, (sx, sy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
        cube(stage, '/World/Bench/Leg'+str(i),
             (middle[0]+sx*(extent[0]/2-.035), middle[1]+sy*(extent[1]/2-.035), .34),
             (.035, .035, .70), dark)
    cube(stage, '/World/Floor', (middle[0], middle[1], -.02), (6, 6, .03), wall)
    cube(stage, '/World/Backdrop', (middle[0], middle[1]+extent[1]/2+.22, 1.0), (4, .04, 2.), wall)
    dome = UsdLux.DomeLight.Define(stage, '/World/Light/Dome')
    dome.CreateIntensityAttr(500.); dome.CreateColorAttr(Gf.Vec3f(.85, .91, 1.))
    key = UsdLux.DistantLight.Define(stage, '/World/Light/Key')
    key.CreateIntensityAttr(1800.); key.CreateAngleAttr(25.)
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(-30., -15., -25.))
