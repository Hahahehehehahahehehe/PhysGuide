"""Render-only goal markings; the scoring region and colliders are unchanged."""


def goal_marking_layout(settings, ground):
    """Return native-box geometry plus the exact meaning of each visible mark."""
    x, y = map(float, settings['target_center_xy_m'])
    hx, hy = map(float, settings['target_half_size_xy_m'])
    sx, sy = (float(v) / 2 for v in settings['target_size_m'][:2])
    cx, cy = hx - sx, hy - sy
    if min(cx, cy) <= 0:
        raise ValueError('The nominal target footprint must fit inside the goal')

    cyan = [.02, .95, .95]
    amber = [1., .55, .03]
    yellow = [1., .95, .05]
    white = [1., 1., 1.]
    boxes = []
    height = .0002
    z = float(ground) + .0005

    def box(name, center, size, color, meaning):
        boxes.append(dict(name=name, center_m=center, size_m=size,
                          color_linear_rgb=color, meaning=meaning))

    # The inner edges of the broad outer strokes coincide with the scoring
    # rectangle. The strokes extend outward, without visually shrinking it.
    width = .0025
    for name, center, size in [
        ('GoalOuterLeft', [x - hx - width / 2, y, z], [width, 2 * hy + 2 * width, height]),
        ('GoalOuterRight', [x + hx + width / 2, y, z], [width, 2 * hy + 2 * width, height]),
        ('GoalOuterFront', [x, y - hy - width / 2, z], [2 * hx, width, height]),
        ('GoalOuterRear', [x, y + hy + width / 2, z], [2 * hx, width, height]),
    ]:
        box(name, center, size, cyan, 'whole_target_scoring_boundary')

    # Amber dash centre lines show nominal centre limits for an unrotated
    # block. Actual success continues to use the live min/max of all vertices.
    dash_width = .0008
    dash_length = .003
    gap = .0015

    def dashes(name, axis, low, high, fixed):
        length = high - low
        count = max(1, int((length + gap) / (dash_length + gap)))
        actual = (length - (count - 1) * gap) / count
        for i in range(count):
            variable = low + actual / 2 + i * (actual + gap)
            center = [variable, fixed, z] if axis == 0 else [fixed, variable, z]
            size = [actual, dash_width, height] if axis == 0 else [dash_width, actual, height]
            box(f'{name}{i}', center, size, amber, 'nominal_axis_aligned_center_boundary')

    dashes('GoalCenterFrontDash', 0, x - cx, x + cx, y - cy)
    dashes('GoalCenterRearDash', 0, x - cx, x + cx, y + cy)
    dashes('GoalCenterLeftDash', 1, y - cy, y + cy, x - cx)
    dashes('GoalCenterRightDash', 1, y - cy, y + cy, x + cx)
    box('GoalCenterCrossX', [x, y, z + height], [.008, .0012, height], yellow, 'goal_center')
    box('GoalCenterCrossY', [x, y, z + height], [.0012, .008, height], yellow, 'goal_center')
    box('GoalCenterPoint', [x, y, z + 2 * height], [.0016, .0016, height], white, 'goal_center')

    return dict(
        schema_version=1, render_only=True, collision_api_applied=False,
        physical_geometry_or_contact_parameters_modified=False,
        cover_visibility_changed=False,
        goal_center_xy_m=[x, y], goal_size_xy_m=[2 * hx, 2 * hy],
        goal_bounds_xy_m=dict(min=[x - hx, y - hy], max=[x + hx, y + hy]),
        nominal_target_size_xy_m=[2 * sx, 2 * sy],
        nominal_center_half_range_xy_m=[cx, cy],
        nominal_center_bounds_xy_m=dict(min=[x - cx, y - cy], max=[x + cx, y + cy]),
        nominal_center_range_condition='Axis-aligned, unrotated target with its nominal footprint; not a separate success rule',
        scoring_condition='All live target vertices inside the original goal rectangle and stable for the configured duration',
        outer_border_width_m=width, nominal_center_dash_width_m=dash_width,
        ground_height_m=float(ground), boxes=boxes,
    )


def install_goal_markings(stage, settings, ground):
    from pxr import Gf, Sdf, UsdShade
    from friction.assets import visual_box

    layout = goal_marking_layout(settings, ground)
    materials = {}
    for mark in layout['boxes']:
        color = tuple(mark['color_linear_rgb'])
        if color not in materials:
            path = f'/World/MassGoalVisuals/Materials/Color{len(materials)}'
            material = UsdShade.Material.Define(stage, path)
            shader = UsdShade.Shader.Define(stage, path + '/Shader')
            shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(v * .65 for v in color)))
            shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.8)
            shader.CreateOutput('surface', Sdf.ValueTypeNames.Token)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
            materials[color] = material
        prim = visual_box(stage, mark['name'], mark['center_m'], mark['size_m'], color).GetPrim()
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(materials[color])
        mark['prim_path'] = str(prim.GetPath())
    return layout
