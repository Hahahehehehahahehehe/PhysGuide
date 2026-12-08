"""World angular velocity from two observed rotations, without task state.

Use the shortest quaternion delta. Unlike eigenvector selection near the
identity matrix, this remains well conditioned for tiny observed rotations.
No filtering, deadband, clipping or score threshold is applied.
"""
import math
import numpy as np


def world_angular_velocity(current_wxyz, previous_wxyz, dt):
    dt = float(dt)
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError('Angular velocity requires a finite positive interval')
    quaternions = []
    for value in (current_wxyz, previous_wxyz):
        q = np.asarray(value, dtype=np.float64)
        if q.shape != (4,) or not np.isfinite(q).all():
            raise ValueError('Observed rotation must be a finite wxyz quaternion')
        norm = float(np.linalg.norm(q))
        if norm == 0:
            raise ValueError('Observed quaternion cannot have zero norm')
        quaternions.append(q / norm)
    current, previous = quaternions
    a, b = current[0], previous[0]
    x, y = current[1:], previous[1:]
    # current * conjugate(previous): rotation delta in the world frame.
    scalar = float(a * b + np.dot(x, y))
    vector = b * x - a * y - np.cross(x, y)
    if scalar < 0:
        scalar, vector = -scalar, -vector
    sine = float(np.linalg.norm(vector))
    if sine == 0:
        return np.zeros(3, dtype=np.float64)
    return vector * (2 * math.atan2(sine, scalar) / (sine * dt))
