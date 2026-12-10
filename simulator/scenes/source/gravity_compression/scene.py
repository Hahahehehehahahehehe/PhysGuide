"""Portable USD assets and a public pick/place layout (no solved soft geometry)."""
import json
from pathlib import Path
import numpy as np
from .geometry import soft_mesh, weight_mesh, validate_settings
from preload.geometry import block_mesh, MaterialMetrics


def _array(values):
    return '['+', '.join('('+', '.join(format(float(v), '.10g') for v in row)+')' for row in values)+']'


def write_asset(path, points, tets, faces, color, *, mass_kg=None):
    """The tet_* names are the existing TacEx USD loader's mesh contract."""
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    attrs=''
    if mass_kg is not None:
        attrs='    float physics:mass = '+format(mass_kg,'.10g')+'\n'
    text='#usda 1.0\n( defaultPrim = "Body"\n metersPerUnit = 1\n upAxis = "Z"\n)\n'
    text+='def Xform "Body" (prepend apiSchemas = ["PhysicsMassAPI"])\n{\n'+attrs
    text+='    def Mesh "Mesh" (prepend apiSchemas = ["PhysicsCollisionAPI"])\n    {\n'
    fields={'point3f[] points':_array(points), 'int[] faceVertexCounts':str([3]*len(faces)),
        'int[] faceVertexIndices':str(np.asarray(faces).ravel().tolist()),
        'point3f[] tet_points':_array(points), 'int[] tet_indices':str(np.asarray(tets).ravel().tolist()),
        'point3f[] tet_surf_points':_array(points), 'int[] tet_surf_indices':str(np.asarray(faces).ravel().tolist()),
        'color3f[] primvars:displayColor':_array([color]), 'uniform token subdivisionScheme':'"none"',
        'bool doubleSided':'true'}
    for name,value in fields.items(): text+='        '+name+' = '+value+'\n'
    text+='    }\n}\n'; path.write_text(text,encoding='utf8')


def public_layout(settings):
    s=validate_settings(settings); h=s['block_size_m'][2]; foot=s['weight_foot_size_m']; handle=s['weight_handle_size_m']
    # The real GelSight casing is ~32 mm tall, exceeding the 30 mm handle.
    # Grasp 4 mm above handle center to clear the foot by ~2.8 mm; do not
    # alter the already calibrated rigid geometry or total assembly masses.
    grasp_z=foot[2]+handle[2]/2+.004
    return dict(task=s['task'], units='m, kg, N, s', target_compression_ratio=s['target_compression_ratio'],
        soft_block=dict(center_xy_m=s['pad_center_xy_m'],rest_size_m=s['block_size_m'],base_top_m=s['base_top_m'],
                        bottom_face_bonded=True,poisson_ratio=s['poisson_ratio'],material_symmetry='isotropic',
                        directional_youngs_moduli_equal=True,
                        material_note='Homogeneous isotropic soft block. Youngs modulus is the same in every direction; lateral squeeze and vertical loading probe the same material E.'),
        weights=[dict(id=n,mass_kg=s['masses_kg'][i],rack_center_xy_m=s['rack_centers_xy_m'][i],
            foot_size_m=foot,handle_size_m=handle,
            grasp_center_m=[*s['rack_centers_xy_m'][i],s['base_top_m']+grasp_z],
            grasp_above_handle_center_m=.004,
            nominal_place_grasp_center_m=[*s['pad_center_xy_m'],s['base_top_m']+h+grasp_z+s['release_gap_m']])
            for i,n in enumerate(s['weight_ids'])],
        protocol='Choose one weight; grasp the upper rigid handle; place centrally with foot above the recovered unloaded top by the release gap; open jaws; retreat; wait for physical success.',
        evaluation='Released-load compression and pose stability; no correctness lookup by E band.',
        success_indicator=dict(compression_mm=[h*r*1000 for r in s['target_compression_ratio']],
            reference='Recovered unloaded top material mean height',
            display='Green target window, live compression needle and true-height witness; PASS lamp uses full task score.'),
        private_modulus_and_band_mapping_included=False)


def export_scene(settings, directory):
    s=validate_settings(settings); out=Path(directory); out.mkdir(parents=True,exist_ok=True)
    if s['masses_kg'] is None: raise ValueError('Mass design required')
    write_asset(out/'assets/soft-block.usda',*soft_mesh(s),[.10,.47,.72])
    geometry=weight_mesh(s); volume=MaterialMetrics(geometry[0],geometry[1]).volume
    for i,n in enumerate(s['weight_ids']):
        write_asset(out/('assets/weight-'+n+'.usda'),*geometry,[.95,.61,.12],mass_kg=s['masses_kg'][i])
    base=block_mesh(s['base_size_m'],[1,1,1]);write_asset(out/'assets/base.usda',*base,[.35,.39,.45],mass_kg=.2)
    lines=['#usda 1.0','( defaultPrim = "GravityCompression"','  metersPerUnit = 1','  upAxis = "Z"',')',
        'def Xform "GravityCompression"','{',
        '    custom string simulationBackend = "UniVTAC/TacEx UIPC; instantiate gravity_compression.task.GravityCompressionTask"']
    def instance(name,asset,position,extra=''):
        lines.extend([f'    def Xform "{name}" (prepend references = @assets/{asset}.usda@)', '    {',
            '        double3 xformOp:translate = '+_array([position])[1:-1],
            '        uniform token[] xformOpOrder = ["xformOp:translate"]',extra,'    }'])
    instance('SoftBlock','soft-block', [*s['pad_center_xy_m'],s['base_top_m']],
        '        custom string constitution = "stable_neo_hookean; bottom bonded; E set by episode"')
    instance('PadBase','base', [*s['pad_center_xy_m'],s['base_top_m']-s['base_size_m'][2]/2])
    for i,n in enumerate(s['weight_ids']):
        instance('Weight_'+n,'weight-'+n,[*s['rack_centers_xy_m'][i],s['base_top_m']+s['contact_d_hat_m']*1.2])
        instance('Rack_'+n,'base',[*s['rack_centers_xy_m'][i],s['base_top_m']-s['base_size_m'][2]/2])
    lines.append('}');(out/'scene.usda').write_text('\n'.join(lines)+'\n',encoding='utf8')
    layout=public_layout(s);(out/'public-layout.json').write_text(json.dumps(layout,indent=2),encoding='utf8')
    manifest=dict(scene='scene.usda',backend='UIPC FEM/ABD via Python task, USD is the layout/assets',
        identical_external_weight_geometry=True,weight_volume_m3=volume,
        equivalent_densities_kg_m3=[m/volume for m in s['masses_kg']],
        weight_masses_include_foot_and_handle=True,robot_execution_tested=False)
    (out/'scene-manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    return manifest
