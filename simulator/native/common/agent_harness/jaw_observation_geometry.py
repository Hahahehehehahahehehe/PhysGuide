"""Read-only jaw channel geometry; no task state or control decisions."""
import math

from .geometry import rotate


def jaw_channel_geometry(tcp_wxyz, reaction_rows):
    """Retain the exact iteration order used to publish per_jaw_n."""
    axis = rotate(tcp_wxyz[3:], (0., 1., 0.))
    channels = []
    for index, (name, row) in enumerate(reaction_rows.items()):
        position = row.get('body_position_world_m')
        channel = dict(per_jaw_index=index, sensor_name=name, body_id=row.get('body_id'))
        if position is None or len(position) != 3 or not all(math.isfinite(v) for v in position):
            channel['geometry_available'] = False
        else:
            side = sum((a-b)*v for a, b, v in zip(position, tcp_wxyz[:3], axis))
            channel['geometry_available'] = abs(side) > 1e-6
            if channel['geometry_available']:
                sign = 1. if side > 0 else -1.
                channel.update(body_position_world_m=list(position),
                    side_of_TCP_local_Y=int(sign),
                    outward_axis_world=[sign*v for v in axis])
        channels.append(channel)
    return dict(channels=channels, source='Own native robot jaw poses in the same order as per_jaw_n',
        outward_axis_meaning='Unit direction from TCP toward that jaw along the jaw axis; not image left/right',
        object_state_used=False, physics_advanced=False)
