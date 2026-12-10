"""Opt-in render-only logistics dressing. Never authors physics or cargo poses."""
from pathlib import Path
import numpy as np

THEME = 'factory-logistics-v1'


def install_factory_visuals(stage, cargo_path, ground_height, origin_xy, target_xy,
                            half_size_xy, asset_dir=None):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt
    assets = Path(asset_dir or Path(__file__).parent / 'assets' / THEME)
    assert (assets/'carton-atlas.png').is_file(), 'Factory appearance assets missing'
    root = '/World/FactoryLogistics'
    assert not stage.GetPrimAtPath(root), 'Theme already installed'
    UsdGeom.Xform.Define(stage, root)
    z = float(ground_height)

    def material(name, rgb, rough=.65, metallic=0., texture=None, emission=None):
        path = root+'/Materials/'+name
        mat = UsdShade.Material.Define(stage, path)
        sh = UsdShade.Shader.Define(stage, path+'/Surface')
        sh.CreateIdAttr('UsdPreviewSurface')
        sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(rough)
        sh.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(metallic)
        if emission:
            sh.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emission))
        if texture:
            reader = UsdShade.Shader.Define(stage, path+'/UV')
            reader.CreateIdAttr('UsdPrimvarReader_float2')
            reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
            tex = UsdShade.Shader.Define(stage, path+'/Texture')
            tex.CreateIdAttr('UsdUVTexture')
            tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(str(assets/texture))
            tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
            tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
            sh.GetInput('diffuseColor').ConnectToSource(tex.ConnectableAPI(), 'rgb')
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')
        return mat

    m = {
        'frame': material('PowderCoatNavy', (.035,.085,.13), .42, .35),
        'blue': material('RackBlue', (.035,.20,.33), .46, .25),
        'orange': material('RackBeamOrange', (.92,.27,.035), .5, .12),
        'steel': material('BrushedSteel', (.43,.51,.55), .32, .7),
        'deck': material('WorktopMatteSteel', (.37,.43,.46), .53, .35),
        'floor': material('EpoxyFloor', (.18,.23,.25), .73),
        'wall': material('FactoryWall', (.48,.55,.58), .8),
        'panel': material('WallLowerPanel', (.12,.19,.23), .65),
        'yellow': material('SafetyYellow', (.98,.63,.055), .65),
        'green': material('DispatchGreen', (.09,.65,.40), .6),
        'white': material('WarmWhite', (.84,.87,.87), .65),
        'rubber': material('Rubber', (.022,.03,.035), .9),
        'wood': material('PalletWood', (.38,.23,.105), .9),
        'carton': material('CardboardPlain', (.49,.31,.155), .95),
        'tape': material('PackingTape', (.65,.42,.18), .6),
        'screen': material('TerminalGlass', (.02,.11,.16), .25, emission=(.02,.12,.15)),
        'cargo': material('PrintedCarton', (.55,.37,.20), .92, texture='carton-atlas.png'),
        'sign': material('StationSign', (1,1,1), .7, texture='station-sign.png'),
        'inbound': material('InboundText', (1,1,1), .7, texture='inbound.png'),
        'outbound': material('OutboundText', (1,1,1), .7, texture='outbound.png'),
    }
    authored_geometry = []

    def bind(prim, mat):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(m[mat], bindingStrength=UsdShade.Tokens.strongerThanDescendants)

    def box(name, center, size, mat, rotate=None):
        obj = UsdGeom.Cube.Define(stage, root+'/'+name)
        obj.CreateSizeAttr(1.)
        obj.AddTranslateOp().Set(Gf.Vec3d(*center))
        if rotate:
            obj.AddRotateXYZOp().Set(Gf.Vec3f(*rotate))
        obj.AddScaleOp().Set(Gf.Vec3f(*size))
        bind(obj.GetPrim(), mat)
        authored_geometry.append(str(obj.GetPath()))
        return obj

    def cylinder(name, center, radius, height, mat, axis='Z'):
        obj = UsdGeom.Cylinder.Define(stage, root+'/'+name)
        obj.CreateRadiusAttr(radius); obj.CreateHeightAttr(height); obj.CreateAxisAttr(axis)
        obj.AddTranslateOp().Set(Gf.Vec3d(*center)); bind(obj.GetPrim(),mat)
        authored_geometry.append(str(obj.GetPath()))

    def decal(name, points, mat):
        mesh = UsdGeom.Mesh.Define(stage, root+'/'+name)
        mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in points])
        mesh.CreateFaceVertexCountsAttr([4]); mesh.CreateFaceVertexIndicesAttr([0,1,2,3])
        mesh.CreateDoubleSidedAttr(True); mesh.CreateSubdivisionSchemeAttr('none')
        coords = ([(1,0),(0,0),(0,1),(1,1)] if mat == 'sign' else
                  [(1,1),(0,1),(0,0),(1,0)] if mat in ('inbound','outbound') else
                  [(0,0),(1,0),(1,1),(0,1)])
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray,
            UsdGeom.Tokens.faceVarying).Set(coords)
        bind(mesh.GetPrim(),mat); authored_geometry.append(str(mesh.GetPath()))

    # Hide only pre-existing render furniture; leave the physical plate alone.
    hidden=[]
    for path in ['/World/BalanceLab'] + [str(p.GetPath()) for p in stage.Traverse()
            if p.GetName().startswith(('IndustrialScreen','IndustrialReceiving','IndustrialDispatch'))]:
        prim=stage.GetPrimAtPath(path)
        if prim:
            UsdGeom.Imageable(prim).MakeInvisible(); hidden.append(path)
    # The legacy helper created an untyped parent, so inherited visibility on
    # that parent alone is ignored by imageable descendants. Hide furniture
    # leaves explicitly; the physical plate lives outside this subtree.
    lab=stage.GetPrimAtPath('/World/BalanceLab')
    if lab:
        for prim in Usd.PrimRange(lab):
            if prim.IsA(UsdGeom.Imageable):
                UsdGeom.Imageable(prim).MakeInvisible()

    # Deck surface remains at the exact validated table height; decoration only.
    box('Bench/Top',[.55,0,z-.022],[1.65,1.10,.044],'deck')
    box('Bench/Apron',[.55,0,z-.072],[1.63,1.08,.055],'blue')
    for i,x in enumerate((-.07,1.17)):
        for j,y in enumerate((-.44,.44)):
            box(f'Bench/Leg{i}{j}',[x,y,z-.40],[.055,.055,.70],'frame')
            box(f'Bench/Foot{i}{j}',[x,y,z-.757],[.11,.095,.025],'rubber')
    for j,y in enumerate((-.46,.46)):
        box(f'Bench/Brace{j}',[.55,y,z-.57],[1.25,.035,.04],'blue')
    # Front fascia and fasteners give the bench a manufactured finish.
    box('Bench/FrontTrim',[.55,.551,z-.048],[1.65,.012,.075],'frame')
    for i,x in enumerate(np.linspace(-.19,1.29,9)):
        cylinder('Bench/Bolt'+str(i),[float(x),.559,z-.049],.004,.003,'steel','Y')
    box('Floor/Slab',[.4,0,z-.79],[8,8,.03],'floor')
    for i,x in enumerate(np.arange(-3.,4.,.8)):
        box('Floor/JointX'+str(i),[float(x),0,z-.774],[.003,8,.0003],'panel')
    for i,y in enumerate(np.arange(-3.,4.,.8)):
        box('Floor/JointY'+str(i),[.4,float(y),z-.774],[8,.003,.0003],'panel')
    for i,x in enumerate((-.72,1.72)):
        box('Floor/AisleLine'+str(i),[x,.1,z-.772],[.035,3.5,.001],'yellow')
    box('Room/RearWall',[.4,-1.32,z+.55],[5,.05,2.6],'wall')
    box('Room/RearWainscot',[.4,-1.286,z-.25],[5,.012,1.0],'panel')
    for i,x in enumerate((-.85,.25,1.35,2.45)):
        box('Room/WallSeam'+str(i),[x,-1.278,z+.65],[.012,.012,2.1],'steel')

    # Blue warehouse shelving and boxed inventory sit well outside the work area.
    for rack,xcenter in enumerate((-.65,1.55)):
        y=-1.03
        for i,x in enumerate((xcenter-.36,xcenter+.36)):
            for j,yy in enumerate((y-.15,y+.15)):
                box(f'Rack{rack}/Upright{i}{j}',[x,yy,z+.02],[.033,.033,1.52],'blue')
        for k,h in enumerate((z-.60,z-.02,z+.55)):
            box(f'Rack{rack}/Shelf{k}',[xcenter,y,h],[.76,.38,.024],'steel')
            box(f'Rack{rack}/Beam{k}',[xcenter,y+.19,h-.022],[.79,.026,.055],'orange')
            for n,xx in enumerate((xcenter-.20,xcenter+.16)):
                box(f'Rack{rack}/Carton{k}{n}',[xx,y+.005,h+.14],[.28,.27,.25],'carton')
                box(f'Rack{rack}/Tape{k}{n}',[xx,y+.005,h+.266],[.045,.271,.001],'tape')
                box(f'Rack{rack}/Label{k}{n}',[xx,y+.141,h+.15],[.095,.001,.067],'white')

    # Small outbound roller conveyor beyond the tabletop; it has no collision.
    for i,y in enumerate((-.29,.13)):
        box('Conveyor/Rail'+str(i),[1.66,y,z-.028],[.52,.035,.07],'blue')
    for i,x in enumerate(np.linspace(1.43,1.89,12)):
        cylinder('Conveyor/Roller'+str(i),[float(x),-.08,z-.01],.017,.38,'steel','Y')
    for i,x in enumerate((1.48,1.84)):
        box('Conveyor/Leg'+str(i),[x,-.08,z-.39],[.055,.31,.72],'frame')
    # Pallet and sealed cartons placed beside the cell, below the bench.
    for i,x in enumerate((-.53,-.37,-.21)):
        box('Pallet/Runner'+str(i),[x,.12,z-.716],[.065,.58,.10],'wood')
    for i,y in enumerate(np.linspace(-.13,.37,5)):
        box('Pallet/Slat'+str(i),[-.37,float(y),z-.655],[.48,.075,.022],'wood')
    for k,(x,y) in enumerate(((-.47,-.02),(-.25,-.02),(-.47,.23),(-.25,.23))):
        box('Pallet/Carton'+str(k),[x,y,z-.51],[.20,.22,.26],'carton')
        box('Pallet/Seal'+str(k),[x,y,z-.379],[.035,.22,.001],'tape')

    # Familiar station markings use the unchanged task coordinates and dimensions.
    for name,xy,color in [('Receiving',origin_xy,'yellow'),('Dispatch',target_xy,'green')]:
        x,y=xy; hx,hy=half_size_xy
        for k,(p,dims) in enumerate([([x-hx,y,z+.0002],[.002,2*hy,.0002]),
                ([x+hx,y,z+.0002],[.002,2*hy,.0002]),([x,y-hy,z+.0002],[2*hx,.002,.0002]),
                ([x,y+hy,z+.0002],[2*hx,.002,.0002])]):
            box('Zones/'+name+str(k),p,dims,color)
        y0=y+.075
        decal('Zones/'+name+'Text',[(x-.062,y0,z+.0003),(x+.062,y0,z+.0003),
            (x+.062,y0+.027,z+.0003),(x-.062,y0+.027,z+.0003)],'inbound' if name=='Receiving' else 'outbound')
    # HMI and station sign are legible props, not task inputs or hidden labels.
    box('Terminal/Base',[.97,-.35,z+.012],[.16,.10,.024],'frame')
    box('Terminal/Stand',[.97,-.35,z+.075],[.022,.025,.13],'steel')
    box('Terminal/Bezel',[.97,-.36,z+.18],[.19,.026,.13],'frame')
    box('Terminal/Screen',[.97,-.344,z+.18],[.166,.002,.103],'screen')
    for i in range(3):
        box('Terminal/Bar'+str(i),[.955,-.342,z+.21-i*.025],[.11-i*.018,.001,.005],'green')
    cylinder('Signal/Post',[1.22,-.40,z+.17],.010,.34,'steel')
    for k,mat in enumerate(('green','yellow','orange')):
        cylinder('Signal/Light'+str(k),[1.22,-.40,z+.34+k*.026],.019,.024,mat)
    decal('Room/StationSign',[(-.07,-1.255,z+.52),(.95,-1.255,z+.52),
        (.95,-1.255,z+.82),(-.07,-1.255,z+.82)],'sign')

    # Bind a printed atlas directly to the existing cargo surface. Points, face
    # indices, tetrahedra, pose, mass, contact materials and collider APIs stay put.
    # IsaacLab configuration paths are regexes (env_.*); USD prim paths are
    # concrete (env_0). Resolve the existing actor rather than authoring a prim
    # at the configuration expression. This function dresses one environment.
    import re
    cargo_pattern = str(cargo_path)
    matches = [prim for prim in stage.Traverse()
               if str(prim.GetPath()) == cargo_pattern or
               re.fullmatch(cargo_pattern, str(prim.GetPath()))]
    assert len(matches) == 1, 'Expected one existing cargo prim: '+cargo_pattern
    cargo = matches[0]
    cargo_path = str(cargo.GetPath())
    cargo_meshes=[]
    for prim in Usd.PrimRange(cargo):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh=UsdGeom.Mesh(prim)
        pts=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
        idx=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),dtype=int)
        sizes=list(mesh.GetFaceVertexCountsAttr().Get())
        lo,hi=pts.min(0),pts.max(0); scale=np.maximum(hi-lo,1e-12)
        uv=[]; cursor=0
        for count in sizes:
            ids=idx[cursor:cursor+count]; v=pts[ids]; cursor+=count
            normal=np.cross(v[1]-v[0],v[2]-v[0]); axis=int(np.abs(normal).argmax())
            side=axis*2+int(normal[axis]>0); col,row=side%3,side//3
            axes=[j for j in range(3) if j!=axis]
            for vertex in v:
                a,b=((vertex-lo)/scale)[axes]
                if (axis == 1 and normal[axis] > 0) or (axis == 0 and normal[axis] < 0):
                    a = 1-a
                uv.append(Gf.Vec2f((col+.01+.98*a)/3,1-(row+.99-.98*b)/2))
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,
            UsdGeom.Tokens.faceVarying).Set(Vt.Vec2fArray(uv))
        bind(prim,'cargo'); cargo_meshes.append(str(prim.GetPath()))
    assert cargo_meshes
    # Soft photographic lighting, with identical camera optics and transforms.
    for prim in stage.Traverse():
        if prim.IsA(UsdLux.DomeLight):
            UsdLux.DomeLight(prim).GetIntensityAttr().Set(450.)
    key=UsdLux.RectLight.Define(stage,root+'/Lighting/Key')
    key.CreateIntensityAttr(850.); key.CreateWidthAttr(2.2); key.CreateHeightAttr(1.5)
    key.CreateColorAttr(Gf.Vec3f(1.,.94,.84)); key.AddTranslateOp().Set(Gf.Vec3d(.45,.1,z+1.9))
    fill=UsdLux.RectLight.Define(stage,root+'/Lighting/Fill')
    fill.CreateIntensityAttr(300.); fill.CreateWidthAttr(1.5); fill.CreateHeightAttr(1.)
    fill.CreateColorAttr(Gf.Vec3f(.80,.90,1.)); fill.AddTranslateOp().Set(Gf.Vec3d(1.,.7,z+1.2))
    for path in authored_geometry:
        assert not any('Collision' in x or 'RigidBody' in x for x in stage.GetPrimAtPath(path).GetAppliedSchemas())
    return dict(style=THEME,render_only=True,new_collision_prims=0,
        cargo_surface_meshes=cargo_meshes,cargo_pattern=cargo_pattern,
        resolved_cargo_path=cargo_path,hidden_render_furniture=hidden,
        task_coordinates_unchanged=True,visual_labels_independent_of_mass_and_friction=True,
        asset_directory=str(assets),decoration_geometry_count=len(authored_geometry))
