"""Conforming meshes shared by CPU reference, native scene and robot adapter."""
import numpy as np
from preload.geometry import block_mesh, grid_mesh, MaterialMetrics


def weight_mesh(settings):
    foot = np.asarray(settings['weight_foot_size_m'], float)
    handle = np.asarray(settings['weight_handle_size_m'], float)
    if np.any(foot <= 0) or np.any(handle <= 0) or np.any(handle[:2] >= foot[:2]):
        raise ValueError('A narrower centered handle and a positive flat foot are required')
    axes = [np.array([-foot[k]/2, -handle[k]/2, handle[k]/2, foot[k]/2]) for k in (0, 1)]
    axes.append(np.array([0., foot[2], foot[2]+handle[2]]))
    return grid_mesh(axes, keep=lambda p: p[2] < foot[2] or
                     (abs(p[0]) < handle[0]/2 and abs(p[1]) < handle[1]/2))


def soft_mesh(settings):
    points, tets, faces = block_mesh(settings['block_size_m'], settings['mesh_cells'])
    points[:, 2] += settings['block_size_m'][2]/2
    return points, tets, faces


def plane_lumped_weights(points, triangles, height):
    """Surface-area quadrature on original material top triangles."""
    weights = np.zeros(len(points))
    selected = triangles[np.all(np.isclose(points[triangles, 2], height, atol=1e-12), axis=1)]
    if not len(selected):
        raise ValueError('No material top face')
    p = points[selected]
    area = np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1)/2
    np.add.at(weights, selected.ravel(), np.repeat(area/3, 3))
    return weights/weights.sum()


def validate_settings(s):
    if s.get('material_symmetry','isotropic')!='isotropic':
        raise ValueError('This task uses homogeneous isotropic elasticity: equal Youngs modulus in every direction')
    size = np.asarray(s['block_size_m'], float)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError('Positive finite block dimensions required')
    bands = np.asarray(s['youngs_bands_pa'], float)
    if bands.shape != (3, 2) or not np.isfinite(bands).all() or np.any(bands <= 0):
        raise ValueError('Three positive finite E intervals required')
    if np.any(bands[:, 0] >= bands[:, 1]) or np.any(bands[:-1, 1] >= bands[1:, 0]):
        raise ValueError('E intervals must be ordered and separated')
    lo, hi = s['target_compression_ratio']
    if not 0 < lo < s['nominal_compression_ratio'] < hi < s['maximum_safe_compression_ratio'] < 1:
        raise ValueError('Invalid deformation windows')
    if not -1 < s['poisson_ratio'] < .5 or s['soft_density_kg_m3'] <= 0:
        raise ValueError('Invalid soft material')
    if s['masses_kg'] is not None:
        m = np.asarray(s['masses_kg'], float)
        if m.shape != (3,) or not np.isfinite(m).all() or np.any(m <= 0) or np.any(np.diff(m) <= 0):
            raise ValueError('Three increasing positive total masses required')
    if len(set(s['weight_ids'])) != 3 or len(s['rack_centers_xy_m']) != 3:
        raise ValueError('Three distinct rack weights required')
    if len(s['gravity_m_s2']) != 3 or not np.allclose(s['gravity_m_s2'][:2], 0) or s['gravity_m_s2'][2] >= 0:
        raise ValueError('Vertical downward gravity required')
    if s['physics_dt_s'] <= 0 or s['stable_duration_s'] <= 0:
        raise ValueError('Positive physical time parameters required')
    if np.any(np.asarray(s['weight_foot_size_m'][:2]) < size[:2]+2*s['max_weight_center_error_m']):
        raise ValueError('The foot must fully cover the soft top at the accepted centering error')
    weight_mesh(s)
    return s
