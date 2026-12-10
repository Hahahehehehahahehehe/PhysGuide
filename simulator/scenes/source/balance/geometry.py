"""A closed hollow beam and hidden ballast, integrated as ONE affine body."""
import numpy as np
from friction.assets import cuboid_mesh


def mass_properties(points, tets, density=1.):
    points=np.asarray(points,dtype=float);tets=np.asarray(tets,dtype=int)
    v=points[tets]
    volumes=np.linalg.det(np.stack([v[:,1]-v[:,0],v[:,2]-v[:,0],v[:,3]-v[:,0]],axis=-1))/6
    if not np.isfinite(volumes).all() or np.any(volumes<=1e-15):
        raise ValueError('Positive, nondegenerate tetrahedra required')
    volume=volumes.sum();centroid=np.sum(volumes[:,None]*v.mean(axis=1),axis=0)/volume
    sums=v.sum(axis=1)
    second=(np.einsum('nki,nkj->nij',v,v)+np.einsum('ni,nj->nij',sums,sums))/20
    covariance=np.sum(volumes[:,None,None]*second,axis=0)/volume-np.outer(centroid,centroid)
    mass=float(density*volume)
    inertia=mass*(np.trace(covariance)*np.eye(3)-covariance)
    return {'volume_m3':float(volume),'mass_kg':mass,'center_m':centroid.tolist(),
            'inertia_about_com_kg_m2':inertia.tolist()}


def surface_faces(tets):
    faces={}
    for tet in tets:
        for face in ((tet[1],tet[2],tet[3]),(tet[0],tet[3],tet[2]),
                     (tet[0],tet[1],tet[3]),(tet[0],tet[2],tet[1])):
            key=tuple(sorted(face))
            if key in faces:del faces[key]
            else:faces[key]=face
    return np.asarray(list(faces.values()),dtype=np.int32)


def weighted_beam(size,wall,ballast_size,com_x):
    size=np.asarray(size,dtype=float);ballast_size=np.asarray(ballast_size,dtype=float)
    if size.shape!=(3,) or ballast_size.shape!=(3,) or not np.isfinite([*size,*ballast_size,wall,com_x]).all():
        raise ValueError('Invalid beam geometry')
    if wall<=0 or np.any(size<=2*wall) or np.any(ballast_size<=0) or np.any(ballast_size>=size-2*wall):
        raise ValueError('Ballast must fit strictly inside the hollow shell')
    shell_volume=float(np.prod(size)-np.prod(size-2*wall))
    ballast_volume=float(np.prod(ballast_size))
    fraction=ballast_volume/(shell_volume+ballast_volume)
    ballast_x=float(com_x/fraction)
    if abs(ballast_x)+ballast_size[0]/2>=size[0]/2-wall:
        raise ValueError('Requested center of mass is outside the ballast workspace')
    axes=[np.array([-s/2,-s/2+wall,s/2-wall,s/2]) for s in size]
    points=[];lookup={};tets=[]
    def index(p):
        key=tuple(np.round(p,12))
        if key not in lookup:lookup[key]=len(points);points.append(np.asarray(p,dtype=float))
        return lookup[key]
    for i in range(3):
        for j in range(3):
            for k in range(3):
                if (i,j,k)==(1,1,1):continue
                low=np.array([axes[0][i],axes[1][j],axes[2][k]])
                high=np.array([axes[0][i+1],axes[1][j+1],axes[2][k+1]])
                p,t,_=cuboid_mesh(high-low);p+=(high+low)/2
                ids=np.array([index(x) for x in p]);tets.extend(ids[t])
    shell_vertices=len(points)
    p,t,_=cuboid_mesh(ballast_size);p[:,0]+=ballast_x
    offset=len(points);points.extend(p);tets.extend(t+offset)
    points=np.asarray(points);tets=np.asarray(tets,dtype=np.int32)
    props=mass_properties(points,tets)
    if not np.allclose(props['center_m'],[com_x,0,0],atol=1e-10):
        raise RuntimeError('Requested and integrated COM differ')
    return points,tets,surface_faces(tets),dict(shell_vertices=shell_vertices,
        ballast_center_x_m=ballast_x,ballast_mass_fraction=fraction,**props)


def write_mesh(path,points,tets,faces,color):
    from pxr import Usd,UsdGeom,UsdPhysics,Sdf,Vt,Gf
    path.parent.mkdir(parents=True,exist_ok=True)
    stage=Usd.Stage.CreateNew(str(path));UsdGeom.SetStageMetersPerUnit(stage,1)
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    root=UsdGeom.Xform.Define(stage,'/Body');stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim())
    mesh=UsdGeom.Mesh.Define(stage,'/Body/Mesh')
    values=Vt.Vec3fArray([Gf.Vec3f(*map(float,x)) for x in points])
    mesh.CreatePointsAttr(values);mesh.CreateFaceVertexCountsAttr([3]*len(faces))
    mesh.CreateFaceVertexIndicesAttr(faces.reshape(-1).tolist());mesh.CreateSubdivisionSchemeAttr('none')
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*map(float,color))])
    for name,value,kind in [('tet_points',values,Sdf.ValueTypeNames.Point3fArray),
                          ('tet_indices',tets.reshape(-1).tolist(),Sdf.ValueTypeNames.IntArray),
                          ('tet_surf_points',values,Sdf.ValueTypeNames.Point3fArray),
                          ('tet_surf_indices',faces.reshape(-1).tolist(),Sdf.ValueTypeNames.IntArray)]:
        mesh.GetPrim().CreateAttribute(name,kind).Set(value)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim());stage.GetRootLayer().Save()
