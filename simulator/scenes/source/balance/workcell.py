"""Bright, uncluttered laboratory styling. Render-only decorations."""

def configure_lighting(cfg):
    cfg.light.spawn=cfg.light.spawn.replace(texture_file='',color=(1.,.99,.97),intensity=850.)


def install_workcell(stage,task):
    from pxr import Gf,Sdf,UsdGeom,UsdShade,UsdLux
    z=task.cfg.uipc_sim.ground_height
    def material(name,color,roughness=.65):
        path='/World/BalanceLab/Materials/'+name
        m=UsdShade.Material.Define(stage,path);s=UsdShade.Shader.Define(stage,path+'/Shader')
        s.CreateIdAttr('UsdPreviewSurface');s.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        s.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(roughness)
        s.CreateOutput('surface',Sdf.ValueTypeNames.Token);m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(),'surface')
        return m
    white=material('WarmWhite',(.78,.80,.81));top=material('NaturalWoodSolid',(.58,.37,.19),.72);metal=material('BenchFrame',(.48,.54,.59))
    def box(name,center,size,mat):
        p=UsdGeom.Cube.Define(stage,'/World/BalanceLab/'+name);p.CreateSizeAttr(1.)
        p.AddTranslateOp().Set(Gf.Vec3d(*center));p.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdShade.MaterialBindingAPI.Apply(p.GetPrim()).Bind(mat)
    plate=stage.GetPrimAtPath(task.cfg.plate.prim_path.replace('env_.*','env_0'))
    if not plate.IsValid():raise RuntimeError('Physical tabletop missing')
    UsdShade.MaterialBindingAPI.Apply(plate).Bind(top,bindingStrength=UsdShade.Tokens.strongerThanDescendants)
    # Visibility changes rendering only; the original native table collider
    # and the UIPC contact plane retain exactly their validated geometry.
    UsdGeom.Imageable(plate).MakeInvisible()
    box('Worktop',[.55,0,z-.02],[1.65,1.10,.04],top)
    box('Floor',[.5,0,z-.78],[5,5,.025],white)
    box('RearWall',[.55,-.80,z+.70],[3,.035,2.5],white)
    box('LeftWall',[-.62,0,z+.70],[.035,2.0,2.5],white)
    # Decorative mounting foot; the single kinematic pillar owns contact.
    box('SupportFoot',[*task.settings['support_center_xy_m'],z+.004],[.080,.090,.008],metal)
    for i,x in enumerate((-.05,1.15)):
        for j,y in enumerate((-.43,.43)):box(f'Leg{i}_{j}',[x,y,z-.39],[.045,.045,.74],metal)
    for name,position,width,height,intensity in [('Top',[.50,.1,z+1.35],1.8,1.2,900.),('Fill',[.9,.6,z+1.0],1.2,.9,350.)]:
        light=UsdLux.RectLight.Define(stage,'/World/BalanceLab/'+name)
        light.CreateIntensityAttr(intensity);light.CreateColorAttr(Gf.Vec3f(1.,1.,1.))
        light.CreateWidthAttr(width);light.CreateHeightAttr(height)
        UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(*position))
    return {'style':'bright_laboratory_solid_wood_v1','hdr_environment_removed':True,'decorations_have_collisions':False,
            'worktop_material':'uniform matte natural wood color; no texture, grain or seams',
            'worktop_linear_rgb':[.58,.37,.19],'worktop_roughness':.72,
            'wood_texture_path':None,'appearance_uses_com':False,
            'original_table_render_hidden':True,'original_table_collider_unchanged':True,
            'background_color':[.78,.80,.81],'dome_intensity':850.}
