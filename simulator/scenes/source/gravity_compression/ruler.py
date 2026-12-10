"""Passive compression readout: measured geometry in, visual USD updates out.

No E input, collision bodies, constraints, or writes to simulated actors.
The enlarged scale reads compression; the small witness uses true world height.
"""
import math
from pathlib import Path


PIXELS=(900,1600)
SCALE_Y=(360,1340)
DISPLAY_MAX_MM=3.0


def target_mm(settings):
    return [settings['block_size_m'][2]*r*1000 for r in settings['target_compression_ratio']]


def texture_key(settings):
    lo,hi=target_mm(settings)
    return f'compression-{lo:.4f}-{hi:.4f}.png'


def panel_texture(path,settings):
    from PIL import Image,ImageDraw,ImageFont
    import shutil
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    baked=Path(__file__).parent/'label_assets'/texture_key(settings)
    if baked.is_file() and baked.resolve()!=path.resolve():
        shutil.copyfile(baked,path);return
    font_path=next((p for p in ['C:/Windows/Fonts/arialbd.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'] if Path(p).is_file()),None)
    if font_path is None:raise RuntimeError('Stage the baked ruler texture before launching')
    im=Image.new('RGB',PIXELS,(235,239,242));draw=ImageDraw.Draw(im)
    dark=(25,37,45);green=(75,190,117)
    def text(value,xy,size,anchor='mt',fill=dark):
        draw.text(xy,value,font=ImageFont.truetype(font_path,size),anchor=anchor,fill=fill)
    lo,hi=target_mm(settings)
    def y(mm):return SCALE_Y[0]+mm/DISPLAY_MAX_MM*(SCALE_Y[1]-SCALE_Y[0])
    text('COMPRESSION',(450,55),76)
    text('mm',(450,155),66)
    text(f'TARGET {lo:.1f} - {hi:.1f}',(450,250),60,fill=(17,111,52))
    draw.rounded_rectangle((140,y(lo),775,y(hi)),radius=12,fill=green)
    draw.line((610,y(0),610,y(DISPLAY_MAX_MM)),fill=dark,width=7)
    for j in range(31):
        value=j/10;major=j%5==0
        draw.line((550 if major else 580,y(value),670 if major else 645,y(value)),fill=dark,width=7 if major else 3)
        if major:text(f'{value:.1f}',(510,y(value)),76,anchor='rm')
    text('PASS',(170,1480),66)
    im.save(path)


def readout(settings,reference_top_z_m,current_top_z_m):
    if not all(math.isfinite(x) for x in [reference_top_z_m,current_top_z_m]):
        raise ValueError('Finite measured heights required')
    compression=(reference_top_z_m-current_top_z_m)*1000
    lo,hi=target_mm(settings)
    return dict(compression_mm=compression,target_compression_mm=[lo,hi],
        in_height_band=lo-1e-9<=compression<=hi+1e-9,
        target_height_world_m=[reference_top_z_m-hi/1000,reference_top_z_m-lo/1000],
        display_fraction=min(1.,max(0.,compression/DISPLAY_MAX_MM)))


class CompressionRuler:
    def __init__(self,stage,settings,origin,output_dir):
        from pxr import Gf,Sdf,UsdGeom,UsdShade
        self.stage=stage;self.settings=settings;self.reference=None;self.state=None
        self.root='/World/GravityCompressionStyle/CompressionRuler'
        self.Gf=Gf
        pad=[origin[k]+settings['pad_center_xy_m'][k] for k in range(2)]
        self.cx,self.cy=pad[0]+.065,pad[1]+.085
        self.bottom=float(origin[2])+.018;self.width=.056;self.height=.100
        def material(name,color,emission=0.):
            m=UsdShade.Material.Define(stage,self.root+'/Materials/'+name)
            sh=UsdShade.Shader.Define(stage,str(m.GetPath())+'/Shader');sh.CreateIdAttr('UsdPreviewSurface')
            sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.7)
            if emission:sh.CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(v*emission for v in color)))
            m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
            return m,sh
        metal,_=material('Frame',(.35,.39,.45));black,_=material('Needle',(.025,.035,.045))
        green,_=material('Target',(.08,.75,.25),.3);blue,_=material('HeightCursor',(.05,.55,.95),.15)
        lamp,self.lamp_shader=material('Status',(.25,.28,.3),.25)
        def box(name,center,size,mat):
            b=UsdGeom.Cube.Define(stage,self.root+'/'+name);b.CreateSizeAttr(1.)
            op=b.AddTranslateOp();op.Set(Gf.Vec3d(*center));b.AddScaleOp().Set(Gf.Vec3f(*size))
            UsdShade.MaterialBindingAPI.Apply(b.GetPrim()).Bind(mat)
            return b,op
        box('Foot',[self.cx,self.cy,float(origin[2])+.002],[.060,.028,.004],metal)
        box('Post',[self.cx,self.cy,float(origin[2])+.012],[.008,.008,.020],metal)
        box('Panel',[self.cx,self.cy,self.bottom+self.height/2],[self.width,.004,self.height],metal)
        texture=Path(output_dir)/'labels'/texture_key(settings);panel_texture(texture,settings)
        plaque=UsdGeom.Mesh.Define(stage,self.root+'/Scale')
        plaque.CreatePointsAttr([Gf.Vec3f(self.cx+dx,self.cy-.0022,self.bottom+dz)
            for dx,dz in [(-self.width/2,0),(self.width/2,0),(self.width/2,self.height),(-self.width/2,self.height)]])
        plaque.CreateFaceVertexCountsAttr([4]);plaque.CreateFaceVertexIndicesAttr([0,1,2,3])
        plaque.CreateSubdivisionSchemeAttr('none');plaque.CreateDoubleSidedAttr(True)
        UsdGeom.PrimvarsAPI(plaque).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.vertex).Set([(0,0),(1,0),(1,1),(0,1)])
        mat,shader=material('ScaleSurface',(.85,.87,.89))
        tex=UsdShade.Shader.Define(stage,self.root+'/Materials/ScaleSurface/Texture');tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
        tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB')
        uv=UsdShade.Shader.Define(stage,self.root+'/Materials/ScaleSurface/UV');uv.CreateIdAttr('UsdPrimvarReader_float2')
        uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
        tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
        shader.GetInput('diffuseColor').ConnectToSource(tex.ConnectableAPI(),'rgb')
        UsdShade.MaterialBindingAPI.Apply(plaque.GetPrim()).Bind(mat)
        self.needle,self.needle_op=box('NeedleLine',[self.cx+.006,self.cy-.0028,0],[.037,.0005,.00055],black)
        arrow=UsdGeom.Mesh.Define(stage,self.root+'/NeedleArrow')
        x=self.cx-self.width/2
        arrow.CreatePointsAttr([Gf.Vec3f(x+.002,self.cy-.0032,-.0015),
            Gf.Vec3f(x+.012,self.cy-.0032,0),Gf.Vec3f(x+.002,self.cy-.0032,.0015)])
        arrow.CreateFaceVertexCountsAttr([3]);arrow.CreateFaceVertexIndicesAttr([0,1,2]);arrow.CreateDoubleSidedAttr(True)
        arrow.CreateSubdivisionSchemeAttr('none');UsdShade.MaterialBindingAPI.Apply(arrow.GetPrim()).Bind(black)
        self.arrow_op=arrow.AddTranslateOp()
        led=UsdGeom.Sphere.Define(stage,self.root+'/PassLamp');led.CreateRadiusAttr(.003)
        led.AddTranslateOp().Set(Gf.Vec3d(self.cx+.016,self.cy-.003,self.bottom+.006))
        UsdShade.MaterialBindingAPI.Apply(led.GetPrim()).Bind(lamp)
        self.wx,self.wy=pad[0]+.030,pad[1]+.032
        box('HeightWitness/Post',[self.wx,self.wy,float(origin[2])+.0275],[.004,.003,.055],metal)
        self.height_band,self.band_op=box('HeightWitness/GreenTarget',[self.wx,self.wy-.0002,0],
            [.007,.004,settings['block_size_m'][2]*(settings['target_compression_ratio'][1]-settings['target_compression_ratio'][0])],green)
        self.cursor,self.cursor_op=box('HeightWitness/CurrentTop',[self.wx,self.wy-.0025,0],[.009,.0007,.00025],blue)
        self.tick_ops=[]
        for j in range(4):
            _,op=box('HeightWitness/Tick'+str(j),[self.wx,self.wy-.002,0],[.008,.0006,.00012],black)
            self.tick_ops.append(op)
        self.set_reference(float(origin[2])+settings['base_top_m']+settings['block_size_m'][2])
        self.metadata=dict(root=self.root,render_only=True,collisions=False,reads_true_modulus=False,
            target_compression_mm=target_mm(settings),display_max_mm=DISPLAY_MAX_MM,
            enlarged_scale_is_compression_readout=True,physical_witness_uses_true_world_height=True,
            panel_center_xy_m=[self.cx,self.cy],height_witness_xy_m=[self.wx,self.wy],
            pass_lamp_requires_actual_task_score=True,texture=str(texture))

    def set_reference(self,top_z_m):
        if not math.isfinite(top_z_m):raise ValueError('Finite unloaded reference required')
        self.reference=float(top_z_m);lo,hi=target_mm(self.settings)
        self.band_op.Set(self.Gf.Vec3d(self.wx,self.wy-.0002,self.reference-(lo+hi)/2000))
        for j,op in enumerate(self.tick_ops):op.Set(self.Gf.Vec3d(self.wx,self.wy-.002,self.reference-j*.001))
        return self.update(self.reference)

    def update(self,current_top_z_m,*,released=False,passed=False):
        d=readout(self.settings,self.reference,float(current_top_z_m))
        pixel_y=SCALE_Y[0]+d['display_fraction']*(SCALE_Y[1]-SCALE_Y[0])
        z=self.bottom+self.height*(1-pixel_y/PIXELS[1])
        self.needle_op.Set(self.Gf.Vec3d(self.cx+.006,self.cy-.0028,z))
        self.arrow_op.Set(self.Gf.Vec3d(0,0,z))
        self.cursor_op.Set(self.Gf.Vec3d(self.wx,self.wy-.0025,float(current_top_z_m)))
        success=bool(passed and released and d['in_height_band'])
        color=(.05,.78,.22) if success else (.95,.58,.05) if released else (.25,.28,.30)
        self.lamp_shader.GetInput('diffuseColor').Set(self.Gf.Vec3f(*color))
        self.lamp_shader.GetInput('emissiveColor').Set(self.Gf.Vec3f(*(v*.25 for v in color)))
        self.state=dict(d,reference_top_world_m=self.reference,current_top_world_m=float(current_top_z_m),
            released=bool(released),task_success=success)
        return self.state
