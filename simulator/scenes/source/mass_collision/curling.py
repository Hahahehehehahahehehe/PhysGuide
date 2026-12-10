"""Miniature curling geometry, segmented ice and whole-stone house scoring."""
import math
import numpy as np
from balance.geometry import mass_properties, surface_faces, write_mesh


def validate_curling(settings):
    c = settings['curling']
    radii = np.asarray(c['house_radii_m'], dtype=float)
    ring = c['success_ring']
    if (radii.ndim != 1 or len(radii) != 4 or not np.isfinite(radii).all()
            or np.any(np.diff(radii) <= 0) or radii[0] <= c['stone_radius_m']
            or isinstance(ring, bool) or not isinstance(ring, int) or not 1 <= ring <= len(radii)):
        raise ValueError('Four increasing house radii and success ring 1..4 required')
    if c['success_rule'] != 'whole_stone_inside':
        raise ValueError('Curling requires the whole live stone inside the selected ring')
    low, high = c['rink_x_bounds_m']
    boundary = c['rough_start_x_m']
    if not low < boundary < high or c['smooth_friction'] != 0 or c['rough_friction'] <= 0:
        raise ValueError('Ice requires a zero-friction launch segment and positive-friction collision segment')
    if not np.isfinite([low, high, boundary, c['rough_friction'], c['rink_half_width_m']]).all():
        raise ValueError('Nonfinite rink geometry')
    r = float(c['stone_radius_m'])
    if not .005 < r < .04 or not .005 < c['stone_height_m'] < .06:
        raise ValueError('Invalid miniature stone geometry')
    if not np.isfinite(c['body_rigidity_Pa']) or c['body_rigidity_Pa']<=0:
        raise ValueError('An explicit positive affine-body rigidity is required')
    # Frozen gsmini housing extends 16.213 mm below its sensing-face TCP.
    # A 30 mm stone's geometric centre would put that housing in the table.
    grasp_height=settings['grasp_center_height_m']
    if not .0213<=grasp_height<c['stone_height_m']:
        raise ValueError('Curling grasp height must keep the native sensor case at least 5 mm above ice')
    expected = [2*r, 2*r, c['stone_height_m']]
    if not all(np.allclose(settings[k], expected) for k in ('striker_size_m', 'target_size_m')):
        raise ValueError('Public stone bounds must match the collision mesh')
    # The target and both stones at first contact are entirely on rough ice.
    target_x = settings['target_initial_xy_m'][0]
    if target_x-3*r <= boundary or settings['release_control']['nominal_release_center_x_m']+r >= boundary:
        raise ValueError('Release must be on smooth ice, first impact entirely on rough ice')
    center = np.asarray(settings['target_center_xy_m'])
    if center[0]-radii[-1] <= boundary or center[0]+radii[-1] >= high or abs(center[1])+radii[-1] >= c['rink_half_width_m']:
        raise ValueError('The complete house must fit on rough ice')
    if np.linalg.norm(np.asarray(settings['target_initial_xy_m'])-center)+r <= radii[-1]:
        raise ValueError('Initial target must not already fit inside the outermost ring')
    return c


def stone_mesh(radius, height, segments=48):
    """Convex, bevelled round granite body with positive conforming tetrahedra."""
    if not np.isfinite([radius, height]).all() or min(radius, height) <= 0 or segments < 16 or segments % 4:
        raise ValueError('Invalid stone mesh')
    angles = np.arange(segments)*2*math.pi/segments
    profile = [(-.5, .75), (-.42, .92), (-.25, 1), (.25, 1), (.42, .92), (.5, .75)]
    points = [[0., 0., 0.], [0., 0., -height/2], [0., 0., height/2]]
    for z, r in profile:
        points.extend(np.column_stack([radius*r*np.cos(angles), radius*r*np.sin(angles), np.full(segments, z*height)]))
    faces = []
    for i in range(segments):
        j = (i+1) % segments
        faces += [(1, 3+j, 3+i), (2, 3+(len(profile)-1)*segments+i, 3+(len(profile)-1)*segments+j)]
        for layer in range(len(profile)-1):
            a, b = 3+layer*segments+i, 3+layer*segments+j
            d, e = a+segments, b+segments
            faces += [(a, b, e), (a, e, d)]
    points = np.asarray(points, dtype=float)
    tets = np.asarray([(0, *f) for f in faces], dtype=np.int32)
    v = points[tets]
    negative = np.linalg.det(np.moveaxis(v[:, 1:]-v[:, :1], 1, 2)) < 0
    tets[negative, 1], tets[negative, 2] = tets[negative, 2].copy(), tets[negative, 1].copy()
    return points, tets, surface_faces(tets), mass_properties(points, tets)


def public_curling(settings):
    c = validate_curling(settings)
    return dict(stone_shape='bevelled_round_curling_stone', stone_radius_m=c['stone_radius_m'],
        stone_height_m=c['stone_height_m'], body_rigidity_Pa=c['body_rigidity_Pa'],
        grasp_center_height_m=settings['grasp_center_height_m'],handles='render_only_no_collision_or_mass',
        house_center_xy_m=settings['target_center_xy_m'], house_radii_m=c['house_radii_m'],
        ring_numbering='1 innermost, 4 outermost', success_ring=c['success_ring'],
        success_radius_m=c['house_radii_m'][c['success_ring']-1], success_rule=c['success_rule'],
        stable_duration_s=settings['stable_duration_s'], stable_speed_m_s=settings['stable_speed_m_s'],
        surface_zones=[dict(name='smooth_launch', x_bounds_m=[c['rink_x_bounds_m'][0], c['rough_start_x_m']], friction_coefficient=0.),
                       dict(name='rough_collision_and_house', x_bounds_m=[c['rough_start_x_m'], c['rink_x_bounds_m'][1]], friction_coefficient=c['rough_friction'])],
        transition='Coplanar fixed contact meshes; contacts crossing the seam may involve both materials',
        simplified_task='Straight delivery without sweeping or a prescribed curling spin')


def validate_public_rink(value):
    import copy
    keys={'stone_shape','stone_radius_m','stone_height_m','body_rigidity_Pa','grasp_center_height_m','handles','house_center_xy_m','house_radii_m',
          'ring_numbering','success_ring','success_radius_m','success_rule','stable_duration_s',
          'stable_speed_m_s','surface_zones','transition','simplified_task'}
    if not isinstance(value,dict) or set(value)!=keys:
        raise ValueError('Invalid public curling rink fields')
    if value['stone_shape']!='bevelled_round_curling_stone' or value['success_rule']!='whole_stone_inside':
        raise ValueError('Unsupported curling shape or score rule')
    radii=np.asarray(value['house_radii_m'],dtype=float);ring=value['success_ring']
    if (radii.shape!=(4,) or not np.isfinite(radii).all() or np.any(np.diff(radii)<=0)
            or isinstance(ring,bool) or not isinstance(ring,int) or not 1<=ring<=4
            or radii[0]<=value['stone_radius_m'] or value['success_radius_m']!=radii[ring-1]):
        raise ValueError('Invalid public curling rings')
    for key in ['stone_radius_m','stone_height_m','body_rigidity_Pa','grasp_center_height_m','stable_duration_s','stable_speed_m_s']:
        if isinstance(value[key],bool) or not np.isfinite(value[key]) or value[key]<=0:
            raise ValueError('Invalid public curling quantity '+key)
    center=np.asarray(value['house_center_xy_m'],dtype=float)
    if center.shape!=(2,) or not np.isfinite(center).all():raise ValueError('Invalid house center')
    zones=value['surface_zones']
    if not isinstance(zones,list) or len(zones)!=2:raise ValueError('Two ice zones required')
    for i,z in enumerate(zones):
        if set(z)!={'name','x_bounds_m','friction_coefficient'} or z['name']!=['smooth_launch','rough_collision_and_house'][i]:
            raise ValueError('Invalid public ice zone')
        bounds=np.asarray(z['x_bounds_m'],dtype=float);mu=z['friction_coefficient']
        if bounds.shape!=(2,) or not np.isfinite(bounds).all() or bounds[0]>=bounds[1] or not np.isfinite(mu):
            raise ValueError('Invalid public ice bounds/friction')
        if (i==0 and mu!=0) or (i==1 and mu<=0):raise ValueError('Wrong ice material')
    if zones[0]['x_bounds_m'][1]!=zones[1]['x_bounds_m'][0]:raise ValueError('Ice seam gap/overlap')
    for key in ['handles','ring_numbering','transition','simplified_task']:
        if not isinstance(value[key],str):raise ValueError('Invalid public rink description')
    return copy.deepcopy(value)


def create_actors(task, stage):
    from tacex_uipc import UipcObjectCfg
    from envs.utils.transforms import Pose
    from friction.assets import write_cuboid
    from sim.coupling import disable_native_collisions
    from pxr import UsdGeom, Gf
    s = task.settings; c = validate_curling(s); ground = task.cfg.uipc_sim.ground_height
    p, t, f, props = stone_mesh(c['stone_radius_m'], c['stone_height_m'])
    task.fixtures = []; task.ice_fixtures = [];task.curling_visual_followers=[]
    for name, mass, xy, color in [('striker', task.mass_kg, s['object_origin_xy_m'], [.85,.06,.08]),
                                  ('target', s['target_mass_kg'], s['target_initial_xy_m'], [.04,.25,.85])]:
        asset = task.output_dir/'assets'/(name+'.usda')
        write_mesh(asset, p, t, f, [.34,.36,.38])
        obj = task._actor_manager.add_from_usd_file(name=name, asset_path=str(asset),
            pose=Pose([*xy, ground+c['stone_height_m']/2+s['initial_ground_gap_m']], [1,0,0,0]),
            density=mass/props['volume_m3'], constitution_cfg=UipcObjectCfg.AffineBodyConstitutionCfg(
                kinematic=False,m_kappa=c['body_rigidity_Pa']/1e6))
        if name == 'striker': task.striker = task.can = obj
        else: task.target = obj
        task.uipc_collision_ownership.extend(disable_native_collisions(stage, obj.cfg.prim_path))
        # The frozen UIPC renderer uploads body vertices in world coordinates;
        # it does NOT move the original actor's USD root. Keep decorations in
        # a separate render-only Xform and explicitly follow the live pose.
        root='/World/CurlingStoneVisuals/'+name
        visual=UsdGeom.Xform.Define(stage,root);op=visual.AddTransformOp()
        initial=Pose([*xy,ground+c['stone_height_m']/2+s['initial_ground_gap_m']],[1,0,0,0])
        op.Set(Gf.Matrix4d(*initial.to_transformation_matrix().T.reshape(-1).tolist()))
        task.curling_visual_followers.append((obj,op))
        lid = UsdGeom.Cylinder.Define(stage, root+'/ColoredCap')
        lid.CreateRadiusAttr(c['stone_radius_m']*.70); lid.CreateHeightAttr(.001)
        lid.AddTranslateOp().Set(Gf.Vec3d(0,0,c['stone_height_m']/2+.0006))
        lid.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        for i, (center, size) in enumerate([([-.006,0,c['stone_height_m']/2+.004],[.003,.004,.007]),
                                           ([.006,0,c['stone_height_m']/2+.004],[.003,.004,.007]),
                                           ([0,0,c['stone_height_m']/2+.008],[.015,.004,.003])]):
            handle = UsdGeom.Cube.Define(stage, root+f'/Handle{i}'); handle.CreateSizeAttr(1.)
            handle.AddTranslateOp().Set(Gf.Vec3d(*center)); handle.AddScaleOp().Set(Gf.Vec3f(*size))
            handle.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    low, high = c['rink_x_bounds_m']; seam = c['rough_start_x_m']
    for name, a, b, mu in [('smooth', low, seam, 0.), ('rough', seam, high, c['rough_friction'])]:
        size = [b-a, 2*c['rink_half_width_m'], .012]
        asset = task.output_dir/'assets'/('ice-'+name+'.usda'); write_cuboid(asset,size,[.88,.94,.98])
        obj = task._actor_manager.add_from_usd_file(name='ice_'+name, asset_path=str(asset),
            pose=Pose([(a+b)/2,0,ground-size[2]/2], [1,0,0,0]), density=1000.,
            constitution_cfg=UipcObjectCfg.AffineBodyConstitutionCfg(kinematic=True))
        task.uipc_collision_ownership.extend(disable_native_collisions(stage, obj.cfg.prim_path))
        task.ice_fixtures.append((name,obj,mu))
    from balance.workcell import install_workcell
    task.settings['support_center_xy_m'] = s['target_center_xy_m']
    task.workcell_private = install_workcell(stage,task)
    for name in ['SupportFoot','Worktop']:
        UsdGeom.Imageable(stage.GetPrimAtPath('/World/BalanceLab/'+name)).MakeInvisible()
    task.goal_visuals_private = install_house(stage,s,ground)
    task.appearance_private = dict(striker_color='red',target_color='blue',mass_used_to_select_appearance=False,
        shape_model='miniature bevelled granite cylinder; decorative handle',mesh_volume_m3=props['volume_m3'],
        handle_pose_driver='render-only live affine actor pose; no writes to physical body')


def update_visuals(task):
    from pxr import Gf
    for obj,op in task.curling_visual_followers:
        op.Set(Gf.Matrix4d(*obj.get_pose().to_transformation_matrix().T.reshape(-1).tolist()))


def native_case_clearance(task):
    """Private actual PhysX housing geometry audit, independent of control."""
    import omni.usd
    from pxr import UsdGeom,Gf
    from envs.utils.transforms import Pose
    import itertools
    stage=omni.usd.get_context().get_stage();cache=UsdGeom.XformCache()
    robot=task._robot_manager.robot;result={}
    for name in ['gelsight_mini_case_left','gelsight_mini_case_right']:
        root=stage.GetPrimAtPath('/World/envs/env_0/Robot/'+name)
        if not root.IsValid():raise RuntimeError('Native sensor case missing')
        inverse=cache.GetLocalToWorldTransform(root).GetInverse();local=[]
        from pxr import Usd
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdGeom.Mesh):continue
            points=UsdGeom.Mesh(prim).GetPointsAttr().Get()
            transform=cache.GetLocalToWorldTransform(prim)*inverse
            local.extend(transform.Transform(Gf.Vec3d(*p)) for p in points)
        if not local:raise RuntimeError('Native case has no auditable mesh')
        local=np.asarray(local);corners=np.asarray(list(itertools.product(*zip(local.min(0),local.max(0)))))
        i=robot.body_names.index(name)
        pose=Pose(robot.data.body_pos_w[0,i].detach().cpu().numpy(),robot.data.body_quat_w[0,i].detach().cpu().numpy())
        matrix=pose.to_transformation_matrix();world=corners@matrix[:3,:3].T+matrix[:3,3]
        result[name]=float(world[:,2].min()-task.cfg.uipc_sim.ground_height)
    if min(result.values())<.005:raise RuntimeError('Native sensor housing is too close to ice: '+str(result))
    return result


def install_house(stage, settings, ground):
    from pxr import UsdGeom, Gf
    c = validate_curling(settings); center = settings['target_center_xy_m']
    colors = [[.96,.98,1.],[.86,.05,.08],[.96,.98,1.],[.03,.25,.80]]
    # Planar annuli avoid depth-fighting overlapping disks and have no collider.
    for i, radius in enumerate(c['house_radii_m']):
        inner = 0. if i == 0 else c['house_radii_m'][i-1]
        angles = np.arange(129)*2*math.pi/128
        points = [[center[0]+r*math.cos(a),center[1]+r*math.sin(a),ground+.00012]
                  for a in angles for r in [inner,radius]]
        mesh = UsdGeom.Mesh.Define(stage,f'/World/CurlingHouse/Ring{i+1}')
        mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in points]);mesh.CreateFaceVertexCountsAttr([4]*128)
        mesh.CreateFaceVertexIndicesAttr([v for j in range(128) for v in (2*j,2*j+1,2*j+3,2*j+2)])
        mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateDoubleSidedAttr(True)
        mesh.CreateDisplayColorAttr([Gf.Vec3f(*colors[i])])
    from friction.assets import visual_box
    visual_box(stage,'IceTransition',[c['rough_start_x_m'],0,ground+.0002],[.001,2*c['rink_half_width_m'],.0001],[.15,.55,.65])
    for axis in range(2):
        size=[.012,.0007,.0001] if axis==0 else [.0007,.012,.0001]
        visual_box(stage,'HouseCenter'+str(axis),[*center,ground+.00025],size,[1.,.9,.15])
    # A gold outline unambiguously identifies the configured success ring.
    radius = c['house_radii_m'][c['success_ring']-1]
    angles=np.arange(129)*2*math.pi/128
    outline=UsdGeom.Mesh.Define(stage,'/World/CurlingHouse/SelectedRingOutline')
    outline.CreatePointsAttr([Gf.Vec3f(center[0]+r*math.cos(a),center[1]+r*math.sin(a),ground+.00032)
        for a in angles for r in [radius,radius+.0008]])
    outline.CreateFaceVertexCountsAttr([4]*128)
    outline.CreateFaceVertexIndicesAttr([v for j in range(128) for v in (2*j,2*j+1,2*j+3,2*j+2)])
    outline.CreateSubdivisionSchemeAttr('none');outline.CreateDoubleSidedAttr(True)
    outline.CreateDisplayColorAttr([Gf.Vec3f(1.,.75,.02)])
    return dict(render_only=True,collision_api_applied=False,**public_curling(settings))
