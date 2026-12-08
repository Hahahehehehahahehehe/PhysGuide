"""Public 30Hz EEF/aperture endpoints; no task label or property input."""
import math
import numpy as np


def rotation6d_to_matrix(value):
    a, b = np.asarray(value, dtype=np.float64).reshape(2, 3)
    n = np.linalg.norm(a)
    if not np.isfinite(a).all() or not np.isfinite(b).all() or n < 1e-8:
        raise ValueError('Degenerate predicted rotation first column')
    a = a / n
    b = b - np.dot(a, b) * a
    n = np.linalg.norm(b)
    if n < 1e-8:
        raise ValueError('Degenerate predicted rotation second column')
    b = b / n
    return np.column_stack((a, b, np.cross(a, b)))


def matrix_to_wxyz(m):
    m = np.asarray(m, dtype=np.float64)
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.) * 2
        q = [s / 4, (m[2, 1]-m[1, 2])/s, (m[0, 2]-m[2, 0])/s, (m[1, 0]-m[0, 1])/s]
    else:
        i = int(np.argmax(np.diag(m))); j = (i+1) % 3; k = (i+2) % 3
        s = math.sqrt(max(0., 1. + m[i, i]-m[j, j]-m[k, k])) * 2
        if s < 1e-10:
            raise ValueError('Invalid projected rotation')
        q = [0., 0., 0., 0.]
        q[0] = (m[k, j]-m[j, k])/s
        q[i+1] = s/4; q[j+1] = (m[j, i]+m[i, j])/s; q[k+1] = (m[k, i]+m[i, k])/s
    q = np.asarray(q); q /= np.linalg.norm(q)
    return q.tolist()


def public_state(robot):
    from .geometry import rotate
    pose = robot['tcp_wxyz']
    state = np.zeros(32, dtype=np.float32)
    state[:10] = [*pose[:3], *rotate(pose[3:], (1., 0., 0.)),
                  *rotate(pose[3:], (0., 1., 0.)), robot['gripper_width_m']]
    if not np.isfinite(state).all():
        raise ValueError('Nonfinite public robot state')
    return state


def action_chunk(decoded, count=10):
    a = np.asarray(decoded)
    if a.shape != (50, 32) or not np.isfinite(a).all() or np.any(a[:, 10:]):
        raise ValueError('Expected finite decoded50x32 actions with zero padding')
    if type(count) is not int or not 1 <= count <= 50:
        raise ValueError('Invalid execution horizon')
    result = []
    for row in a[:count]:
        # Projection changes only the redundant rotation representation. No
        # task-dependent pose, aperture, force or duration repair is applied.
        q = matrix_to_wxyz(rotation6d_to_matrix(row[3:9]))
        width = float(np.clip(row[9], 0., .078))
        result.append(dict(action='TRACK_TCP', target_tcp_wxyz=[*map(float, row[:3]), *q],
                           gripper_width_m=width, duration_s=1/30))
    return result
