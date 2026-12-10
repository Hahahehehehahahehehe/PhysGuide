"""Render-only industrial workcell; original contact geometry stays in place."""
from friction.assets import visual_box


def configure_lighting(cfg):
    # The original living room is the dome's HDRI, not task geometry.
    cfg.light.spawn = cfg.light.spawn.replace(texture_file="", color=(.68,.76,.9), intensity=1100.)


def install_workcell(stage, task):
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade
    z = task.cfg.uipc_sim.ground_height
    material = UsdShade.Material.Define(stage, "/World/FrictionStyle/Materials/Worktop")
    shader = UsdShade.Shader.Define(stage, "/World/FrictionStyle/Materials/Worktop/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.10,.15,.21))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.72)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    plate = stage.GetPrimAtPath(task.cfg.plate.prim_path.replace("env_.*", "env_0"))
    if not plate.IsValid():
        raise RuntimeError("Original physical table missing; cannot apply render-only workcell")
    UsdShade.MaterialBindingAPI.Apply(plate).Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)

    # These shapes carry no collision or rigid-body schemas.
    visual_box(stage, "ExtendedWorktop", [.8,0,z-.01996], [1.55,.75,.04], [.10,.15,.21])
    visual_box(stage, "StudioFloor", [.65,0,z-.76], [5,5,.03], [.055,.07,.095])
    visual_box(stage, "RearPanel", [.7,-.85,z+.40], [2.8,.04,2.25], [.065,.095,.14])
    visual_box(stage, "PanelStripe", [.7,-.823,z+.55], [2.65,.008,.018], [.03,.56,.68])
    for index, x in enumerate((-.1,.3,.7,1.1,1.5)):
        visual_box(stage, f"PanelSlat{index}", [x,-.82,z+.45], [.012,.012,1.65], [.13,.19,.26])
    for index, x in enumerate((.18,1.18)):
        for side, y in enumerate((-.32,.32)):
            visual_box(stage, f"BenchLeg{index}_{side}", [x,y,z-.38], [.045,.045,.72], [.08,.10,.13])
    for side, y in enumerate((-.065,.065)):
        visual_box(stage, f"LaneEdge{side}", [.85,y,z+.00018], [1.1,.004,.0001], [.03,.64,.72])
    for index in range(23):
        x = .3+.05*index
        for side, y in enumerate((-.086,.086)):
            visual_box(stage, f"Ruler{index}_{side}", [x,y,z+.00018],
                       [.0015,.018 if index%2==0 else .009,.0001], [.68,.77,.83])
    # Background instrument boxes sit outside the supported sliding lane.
    visual_box(stage, "InstrumentBase", [1.25,-.34,z+.045], [.20,.13,.09], [.12,.18,.23])
    visual_box(stage, "InstrumentDisplay", [1.25,-.269,z+.055], [.14,.003,.045], [.03,.47,.57])
    key = UsdLux.RectLight.Define(stage, "/World/FrictionStyle/KeyLight")
    key.CreateIntensityAttr(550.)
    key.CreateColorAttr(Gf.Vec3f(1.,.94,.84))
    key.CreateWidthAttr(1.4)
    key.CreateHeightAttr(1.0)
    UsdGeom.Xformable(key).AddTranslateOp().Set(Gf.Vec3d(.7,.1,z+1.5))
    return {"style":"friction_lab_v1", "hdr_living_room_removed":True,
            "original_table_material_overridden":True, "physics_geometry_changed":False,
            "initial_mass_or_relative_pose_changed":False}
