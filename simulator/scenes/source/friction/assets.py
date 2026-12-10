"""Generate a closed cuboid with explicit tetrahedra, without online meshing."""
import numpy as np


def cuboid_mesh(size):
    size = np.asarray(size, dtype=float)
    if size.shape != (3,) or not np.isfinite(size).all() or (size <= 0).any():
        raise ValueError("Invalid cuboid size")
    points = np.asarray([[-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1],
                         [-1,-1,1], [1,-1,1], [1,1,1], [-1,1,1]], dtype=float)*size/2
    tets = np.asarray([[0,1,2,6], [0,2,3,6], [0,3,7,6],
                       [0,7,4,6], [0,4,5,6], [0,5,1,6]], dtype=np.int32)
    faces = {}
    for tet in tets:
        for face in ((tet[1],tet[2],tet[3]), (tet[0],tet[3],tet[2]),
                     (tet[0],tet[1],tet[3]), (tet[0],tet[2],tet[1])):
            key = tuple(sorted(face))
            if key in faces: del faces[key]
            else: faces[key] = face
    return points, tets, np.asarray(list(faces.values()), dtype=np.int32)


def write_cuboid(path, size, color=(0.25, 0.6, 0.9)):
    from pxr import Usd, UsdGeom, UsdPhysics, Sdf, Vt, Gf
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Slider")
    stage.SetDefaultPrim(root.GetPrim())
    # UIPC owns slider dynamics. A second native PhysX rigid body would fall
    # independently and move the visual frame twice.
    UsdPhysics.MassAPI.Apply(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/Slider/Mesh")
    p, t, f = cuboid_mesh(size)
    values = Vt.Vec3fArray([Gf.Vec3f(*x) for x in p])
    mesh.CreatePointsAttr(values)
    mesh.CreateFaceVertexCountsAttr([3]*len(f))
    mesh.CreateFaceVertexIndicesAttr(f.reshape(-1).tolist())
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    mesh.GetPrim().CreateAttribute("tet_points", Sdf.ValueTypeNames.Point3fArray).Set(values)
    mesh.GetPrim().CreateAttribute("tet_indices", Sdf.ValueTypeNames.IntArray).Set(t.reshape(-1).tolist())
    mesh.GetPrim().CreateAttribute("tet_surf_points", Sdf.ValueTypeNames.Point3fArray).Set(values)
    mesh.GetPrim().CreateAttribute("tet_surf_indices", Sdf.ValueTypeNames.IntArray).Set(f.reshape(-1).tolist())
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    stage.GetRootLayer().Save()


def visual_box(stage, name, center, size, color):
    from pxr import UsdGeom, Gf
    cube = UsdGeom.Cube.Define(stage, "/World/FrictionFixture/"+name)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return cube
