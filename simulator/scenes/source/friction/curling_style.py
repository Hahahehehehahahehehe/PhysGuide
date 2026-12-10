"""Curling cosmetics for the existing friction task; no physical actors or edits."""
import math
import numpy as np

ROOT = "/World/FrictionCurling"


def configure_lighting(cfg):
    # Match the mass task's bright lab without its two-material contact rink.
    cfg.light.spawn = cfg.light.spawn.replace(texture_file="", color=(1., .99, .97), intensity=850.)


def update_visuals(task):
    from pxr import Gf
    # Actor surface correspondence exists only after UIPC initialization.
    if not hasattr(task.slider, "origin_surf_pts"):
        return
    matrix = task.slider.get_pose().to_transformation_matrix()
    task.friction_curling_visual.Set(Gf.Matrix4d(*matrix.T.reshape(-1).tolist()))


def install_workcell(stage, task):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
    s = task.settings
    ground = float(task.cfg.uipc_sim.ground_height)

    def material(name, color, roughness=.65):
        path = ROOT + "/Materials/" + name
        mat = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat

    white = material("LabWhite", [.78, .80, .81])
    ice = material("Ice", [.88, .94, .98], .70)
    metal = material("BenchFrame", [.48, .54, .59])
    granite = material("Granite", [.34, .36, .38], .48)
    red = material("RedHandle", [.85, .06, .08], .43)

    def box(name, center, size, mat):
        item = UsdGeom.Cube.Define(stage, ROOT + "/" + name)
        item.CreateSizeAttr(1.)
        item.AddTranslateOp().Set(Gf.Vec3d(*center))
        item.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdShade.MaterialBindingAPI.Apply(item.GetPrim()).Bind(mat)
        return item

    def paint_box(name, center, size, color):
        return box(name, center, size, material(name + "Ink", color))

    # Hide rendering only. Keep original USD, native table collider and UIPC
    # slider mesh, volume, inertia, contact definitions and infinite plane.
    hidden = []
    for path in [task.cfg.plate.prim_path.replace("env_.*", "env_0"),
                 task.slider.cfg.prim_path.replace("env_.*", "env_0"),
                 "/World/FrictionFixture/Track", "/World/FrictionFixture/Target",
                 "/World/FrictionFixture/LaunchBoundary"]:
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise RuntimeError("Original friction visual missing: " + path)
        UsdGeom.Imageable(prim).MakeInvisible()
        hidden.append(path)

    box("Bench", [.70, 0, ground-.022], [1.75, .75, .044], white)
    box("IceSheet", [.80, 0, ground-.006+.00002], [1.20, .32, .012], ice)
    box("Floor", [.55, 0, ground-.78], [5, 5, .025], white)
    box("RearWall", [.55, -.80, ground+.70], [3, .035, 2.5], white)
    box("LeftWall", [-.62, 0, ground+.70], [.035, 2., 2.5], white)
    for i, x in enumerate((-.05, 1.40)):
        for j, y in enumerate((-.30, .30)):
            box(f"Leg{i}_{j}", [x, y, ground-.40], [.045, .045, .75], metal)
    for i, y in enumerate((-.16, .16)):
        paint_box(f"RinkEdge{i}", [.80, y, ground+.00012], [1.20, .002, .00008], [.12, .42, .68])
    # Preserve the exact rectangular center-stop region as gold brackets.
    # The colored house is decoration; it does not introduce circular scoring.
    goal = float(s["target_x_m"])
    half = float(s["target_half_width_m"])
    width = float(s["lane_half_width_m"])
    radii = [half, max(half+.020, .050), max(half+.040, .0725), max(half+.060, .095)]
    colors = [[.96, .98, 1.], [.86, .05, .08], [.96, .98, 1.], [.03, .25, .80]]
    angles = np.linspace(0, 2*math.pi, 129)
    for i, radius in enumerate(radii):
        inner = 0. if i == 0 else radii[i-1]
        points = [[goal+r*math.cos(a), r*math.sin(a), ground+.00012]
                  for a in angles for r in (inner, radius)]
        ring = UsdGeom.Mesh.Define(stage, ROOT+f"/House/Ring{i+1}")
        ring.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
        ring.CreateFaceVertexCountsAttr([4]*128)
        ring.CreateFaceVertexIndicesAttr([v for j in range(128) for v in (2*j, 2*j+1, 2*j+3, 2*j+2)])
        ring.CreateSubdivisionSchemeAttr("none")
        ring.CreateDoubleSidedAttr(True)
        ring.CreateDisplayColorAttr([Gf.Vec3f(*colors[i])])
    for i, x in enumerate((goal-half, goal+half)):
        paint_box(f"StopBoundary{i}", [x, 0, ground+.00025], [.0012, 2*width, .00008], [.96, .64, .08])
        for j, y in enumerate((-width, width)):
            paint_box(f"StopCorner{i}_{j}", [x+(.004 if i==0 else -.004), y, ground+.00025],
                      [.008, .0012, .00008], [.96, .64, .08])
    paint_box("HouseCenterX", [goal, 0, ground+.00026], [.012, .0007, .00006], [1., .9, .15])
    paint_box("HouseCenterY", [goal, 0, ground+.00026], [.0007, .012, .00006], [1., .9, .15])
    paint_box("LaunchLine", [s["launch_workspace_x_max_m"], 0, ground+.00013],
              [.002, .32, .00008], [.15, .55, .65])

    # Same bevel profile as mass_collision/curling.py, fitted to the original
    # 50 x 35 x 50 mm slider envelope. It is an elliptical visual skin only.
    stone = UsdGeom.Xform.Define(stage, ROOT+"/Stone")
    task.friction_curling_visual = stone.AddTransformOp()
    sx, sy, height = map(float, s["slider_size_m"])
    initial = np.eye(4)
    initial[:3, 3] = [*s["slider_origin_m"], ground+height/2+.0001]
    task.friction_curling_visual.Set(Gf.Matrix4d(*initial.T.reshape(-1).tolist()))
    profile = [(-.5, .75), (-.42, .92), (-.25, 1.), (.25, 1.), (.42, .92), (.5, .75)]
    theta = np.arange(48)*2*math.pi/48
    points = [[sx*.5*r*math.cos(a), sy*.5*r*math.sin(a), z*height] for z, r in profile for a in theta]
    faces = [list(reversed(range(48))), list(range(5*48, 6*48))]
    for layer in range(5):
        faces += [[layer*48+i, layer*48+(i+1)%48, (layer+1)*48+(i+1)%48, (layer+1)*48+i] for i in range(48)]
    body = UsdGeom.Mesh.Define(stage, ROOT+"/Stone/GraniteBody")
    body.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    body.CreateFaceVertexCountsAttr([len(f) for f in faces])
    body.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    body.CreateSubdivisionSchemeAttr("none")
    UsdShade.MaterialBindingAPI.Apply(body.GetPrim()).Bind(granite)
    cap = UsdGeom.Cylinder.Define(stage, ROOT+"/Stone/RedCap")
    cap.CreateRadiusAttr(1.); cap.CreateHeightAttr(.001)
    cap.AddTranslateOp().Set(Gf.Vec3d(0, 0, height/2+.0006))
    cap.AddScaleOp().Set(Gf.Vec3f(sx*.35, sy*.35, 1.))
    UsdShade.MaterialBindingAPI.Apply(cap.GetPrim()).Bind(red)
    for i, (center, size) in enumerate([([-.006, 0, height/2+.004], [.003, .004, .007]),
                                       ([.006, 0, height/2+.004], [.003, .004, .007]),
                                       ([0, 0, height/2+.008], [.015, .004, .003])]):
        box(f"Stone/Handle{i}", center, size, red)

    for name, position, w, h, intensity in [("Top", [.50, .1, ground+1.35], 1.8, 1.2, 900.),
                                            ("Fill", [.9, .6, ground+1.0], 1.2, .9, 350.)]:
        light = UsdLux.RectLight.Define(stage, ROOT+"/"+name)
        light.CreateIntensityAttr(intensity)
        light.CreateColorAttr(Gf.Vec3f(1., 1., 1.))
        light.CreateWidthAttr(w); light.CreateHeightAttr(h)
        UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(*position))

    update_visuals(task)
    decorated = list(Usd.PrimRange(stage.GetPrimAtPath(ROOT)))
    if any(p.HasAPI(api) for p in decorated for api in (UsdPhysics.CollisionAPI, UsdPhysics.RigidBodyAPI, UsdPhysics.MassAPI)):
        raise RuntimeError("Curling decoration must not carry physics schemas")
    return dict(style="friction_curling_v1", reference="mass task miniature curling lab",
                render_only=True, decoration_prims=len(decorated), decorations_have_physics_schemas=False,
                original_render_hidden=hidden, physical_slider_shape="unchanged cuboid",
                physical_slider_size_m=list(s["slider_size_m"]), physical_mass_kg=s["mass_kg"],
                visual_stone_body="bevelled elliptical granite skin within original slider bounds; red handle",
                visual_pose_driver="read-only live UIPC slider pose before sensor capture",
                target_interval_x_m=[goal-half, goal+half], lane_half_width_m=width,
                goal_visual="curling house with gold brackets for unchanged center-stop interval",
                house_radii_m=radii, physical_surface_zones="unchanged single uniform friction surface",
                original_table_collider_unchanged=True, physical_parameters_changed=False,
                appearance_depends_on_friction=False)
