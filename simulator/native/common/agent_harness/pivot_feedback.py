"""Own TCP endpoint motion qualification for any smooth pivot; no object state."""
from .geometry import norm
from .v2_planner import cross


def pivot_velocity_status(segment, state, readback, limits):
    _,_,target_v,target_w=segment.sample(segment.steps)
    result=dict(readback=readback,target_reached=False,source='Own measured TCP; not object motion',
                target_linear_velocity_m_s=target_v,target_angular_velocity_rad_s=target_w)
    if not readback.get('valid'):return result
    v,w=readback['linear_velocity_m_s'],readback['angular_velocity_rad_s']
    linear=norm(tuple(a-b for a,b in zip(v,target_v)))
    angular=norm(tuple(a-b for a,b in zip(w,target_w)))
    axis=tuple(x/norm(segment.rotation) for x in segment.rotation)
    r=tuple(a-b for a,b in zip(state.tcp_wxyz[:3],segment.pivot))
    axial=sum(a*b for a,b in zip(axis,r))
    radial=tuple(a-axial*b for a,b in zip(r,axis));radius=norm(radial)
    return dict(result,linear_error_m_s=linear,angular_error_rad_s=angular,
                measured_orbital_speed_rad_s=sum(a*b for a,b in zip(cross(radial,v),axis))/radius**2 if radius>1e-9 else None,
                measured_radial_velocity_m_s=sum(a*b for a,b in zip(radial,v))/radius if radius>1e-9 else None,
                target_reached=linear<=limits.linear_velocity_tolerance_m_s and angular<=limits.angular_velocity_tolerance_rad_s)
