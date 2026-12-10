"""The shared bright laboratory workcell plus task-specific visual labels."""
from pathlib import Path
import hashlib
import shutil

from balance.workcell import configure_lighting


def label_texture(path,text):
    from PIL import Image,ImageDraw,ImageFont
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    baked=Path(__file__).parent/'label_assets'/(hashlib.sha256(text.encode()).hexdigest()[:16]+'.png')
    if baked.is_file():
        shutil.copyfile(baked,path);return
    image=Image.new('RGB',(640,200),(235,239,242));draw=ImageDraw.Draw(image)
    candidates=['/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf','C:/Windows/Fonts/arialbd.ttf']
    font=next((ImageFont.truetype(p,72) for p in candidates if Path(p).is_file()),ImageFont.load_default())
    box=draw.textbbox((0,0),text,font=font)
    if box[3]-box[1]<40:
        raise RuntimeError('Readable label font unavailable; stage baked label textures')
    draw.text(((640-(box[2]-box[0]))/2,(200-(box[3]-box[1]))/2-box[1]),text,font=font,fill=(28,39,49))
    image.save(path)


def install_workcell(stage,task,object_paths=None):
    from pxr import Gf,Sdf,UsdGeom,UsdShade,UsdPhysics
    from balance.workcell import install_workcell as install_shared
    s=task.settings;z=float(task.cfg.uipc_sim.ground_height)
    origin=getattr(task,'scene_origin',[.60,0.,z])
    s['support_center_xy_m']=[origin[0]+s['pad_center_xy_m'][0],origin[1]+s['pad_center_xy_m'][1]]
    before={str(p.GetPath()):p.GetAttribute('physics:collisionEnabled').Get()
            for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)}
    common=install_shared(stage,task)
    UsdGeom.Imageable(stage.GetPrimAtPath('/World/BalanceLab/SupportFoot')).MakeInvisible()
    metal=UsdShade.Material.Get(stage,'/World/BalanceLab/Materials/BenchFrame')
    # Fixed supports are bolted to the worktop. These posts visualize that
    # attachment without creating another physics/contact body.
    posts=[]
    support_xy=[s['pad_center_xy_m'],*s['rack_centers_xy_m']]
    height=s['base_top_m']-s['base_size_m'][2]
    for i,xy in enumerate(support_xy):
        box=UsdGeom.Cube.Define(stage,f'/World/GravityCompressionStyle/Pedestal{i}')
        box.CreateSizeAttr(1.)
        box.AddTranslateOp().Set(Gf.Vec3d(origin[0]+xy[0],origin[1]+xy[1],origin[2]+height/2))
        box.AddScaleOp().Set(Gf.Vec3f(.030,.030,height))
        UsdShade.MaterialBindingAPI.Apply(box.GetPrim()).Bind(metal)
        posts.append(str(box.GetPath()))
    paths=object_paths or {'soft_block':task.soft_block.cfg.prim_path,
        'pad_base':task.pad_base.cfg.prim_path,
        **{'weight_'+n:a.cfg.prim_path for n,a in task.weights.items()},
        **{'rack_'+n:a.cfg.prim_path for n,a in task.racks.items()}}
    for name,path in paths.items():
        path=path.replace('env_.*','env_0')
        prim=stage.GetPrimAtPath(path)
        if not prim.IsValid():raise RuntimeError('Missing task visual: '+path)
        color=(.10,.47,.72) if name=='soft_block' else (.93,.53,.10) if name.startswith('weight_') else (.35,.39,.45)
        mat=UsdShade.Material.Define(stage,'/World/GravityCompressionStyle/Materials/'+name)
        shader=UsdShade.Shader.Define(stage,str(mat.GetPath())+'/Shader');shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.62)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat,bindingStrength=UsdShade.Tokens.strongerThanDescendants)
    labels=[]
    for i,identifier in enumerate(s['weight_ids']):
        x,y=s['rack_centers_xy_m'][i]
        text=f'{identifier}  {s["masses_kg"][i]*1000:.0f} g'
        texture=Path(task.output_dir)/'labels'/('weight-'+identifier+'.png');label_texture(texture,text)
        plaque=UsdGeom.Mesh.Define(stage,'/World/GravityCompressionStyle/Label'+identifier)
        cx,cy,cz=origin[0]+x,origin[1]+y-.0152,origin[2]+height/2
        plaque.CreatePointsAttr([Gf.Vec3f(cx+dx,cy,cz+dz) for dx,dz in [(-.017,-.0053),(.017,-.0053),(.017,.0053),(-.017,.0053)]])
        plaque.CreateFaceVertexCountsAttr([4]);plaque.CreateFaceVertexIndicesAttr([0,1,2,3])
        plaque.CreateSubdivisionSchemeAttr('none');plaque.CreateDoubleSidedAttr(True)
        UsdGeom.PrimvarsAPI(plaque).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.vertex).Set([(0,0),(1,0),(1,1),(0,1)])
        mat=UsdShade.Material.Define(stage,str(plaque.GetPath())+'Material')
        shader=UsdShade.Shader.Define(stage,str(mat.GetPath())+'/Shader');shader.CreateIdAttr('UsdPreviewSurface')
        tex=UsdShade.Shader.Define(stage,str(mat.GetPath())+'/Texture');tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
        tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB')
        reader=UsdShade.Shader.Define(stage,str(mat.GetPath())+'/UV');reader.CreateIdAttr('UsdPrimvarReader_float2')
        reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
        tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(),'result')
        shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(),'rgb')
        shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.75)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
        UsdShade.MaterialBindingAPI.Apply(plaque.GetPrim()).Bind(mat)
        labels.append(dict(id=identifier,text=text,texture=str(texture),path=str(plaque.GetPath())))
    from .ruler import CompressionRuler
    task.compression_ruler=CompressionRuler(stage,s,origin,task.output_dir)
    after={str(p.GetPath()):p.GetAttribute('physics:collisionEnabled').Get()
           for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)}
    if before!=after:raise RuntimeError('Styling changed collision schemas or enable flags')
    return dict(shared_workcell=common,shared_module='balance.workcell',render_only=True,
        physical_collision_schemas_unchanged=True,labels=labels,pedestals=posts,
        compression_ruler=task.compression_ruler.metadata,
        appearance_uses_youngs_modulus=False)
