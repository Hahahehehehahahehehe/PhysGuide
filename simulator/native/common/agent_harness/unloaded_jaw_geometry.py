"""Read-only closing-axis geometry of this robot's unloaded gel surfaces."""
import math

from .geometry import rotate
from .jaw_observation_geometry import jaw_channel_geometry


def unloaded_jaw_geometry(tcp_wxyz, reaction_rows, surface_points, *, unloaded_limit_n):
    """Report a nominal-TCP residual; never redefine a frame or move the robot.

    Surface points belong only to the two robot gels. No object position,
    fixture geometry, material property, task identity or controller is used.
    """
    result = dict(available=False, source='own unloaded native gel surfaces',
                  object_state_used=False, physics_advanced=False,
                  nominal_TCP_changed=False, correction_applied=False,
                  stationary_tool_required_for_calibration=True,
                  geometric_gap_alone_does_not_prove_no_contact=True,
                  unloaded_limit_n=unloaded_limit_n,
                  scope='Closing-axis inner-surface midplane only; not full 3D object alignment')
    if not math.isfinite(unloaded_limit_n) or unloaded_limit_n <= 0:
        raise ValueError('Invalid unloaded geometry qualification limit')
    channels = jaw_channel_geometry(tcp_wxyz, reaction_rows)['channels']
    if len(channels) != 2 or not all(c['geometry_available'] for c in channels):
        return dict(result, reason='Two known own-jaw poses are required')
    if {c['side_of_TCP_local_Y'] for c in channels} != {-1, 1}:
        return dict(result, reason='Jaw sides do not bracket the nominal TCP')
    axis = rotate(tcp_wxyz[3:], (0., 1., 0.))
    planes = {}
    rows = []
    for channel in channels:
        name = channel['sensor_name']
        force = reaction_rows[name].get('contact_force_world_N')
        if force is None or len(force) != 3 or not all(math.isfinite(v) for v in force):
            return dict(result, reason='Complete finite own-jaw contact forces are required')
        norm = math.sqrt(sum(v*v for v in force))
        if norm > unloaded_limit_n:
            return dict(result, reason='Gel is loaded; use measured tactile feedback for contact centering')
        points = surface_points.get(name)
        if points is None or len(points) == 0:
            return dict(result, reason='Own gel surface geometry is unavailable')
        projections = []
        for point in points:
            if len(point) != 3 or not all(math.isfinite(v) for v in point):
                return dict(result, reason='Own gel geometry is nonfinite')
            projections.append(sum((v-o)*a for v, o, a in zip(point, tcp_wxyz[:3], axis)))
        side = channel['side_of_TCP_local_Y']
        plane = min(projections) if side > 0 else max(projections)
        planes[side] = plane
        rows.append(dict(sensor_name=name, per_jaw_index=channel['per_jaw_index'],
                         side_of_TCP_local_Y=side, inner_plane_from_TCP_m=plane,
                         measured_contact_force_norm_n=norm))
    gap = planes[1]-planes[-1]
    if gap <= 0:
        return dict(result, reason='Unloaded inner surfaces do not form a positive gap')
    offset = (planes[1]+planes[-1])/2
    return dict(result, available=True, channels=rows, sensing_gap_m=gap,
                jaw_axis_world=list(axis), midplane_offset_TCP_local_Y_m=offset,
                TCP_to_midplane_world_m=[offset*v for v in axis],
                target_TCP_correction_world_m=[-offset*v for v in axis],
                correction_meaning='Subtract the measured TCP-to-midplane offset from an independently observed desired contact centre; no correction is executed',
                valid_only_at_observed_pose_and_aperture=True)
