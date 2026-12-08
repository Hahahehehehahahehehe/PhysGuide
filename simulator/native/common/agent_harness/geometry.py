"""SI, wxyz quaternions, TCP-centred world/tool-frame increments."""
import math


def norm(v):
    return math.sqrt(sum(x*x for x in v))


def multiply(a, b):
    w, x, y, z = a
    v, i, j, k = b
    return (w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
            w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v)


def rotation_vector(v):
    angle = norm(v)
    scale = math.sin(angle/2)/angle if angle > 1e-12 else .5
    return (math.cos(angle/2), *(x*scale for x in v))


def rotate(q, v):
    return multiply(multiply(q, (0., *v)), (q[0], -q[1], -q[2], -q[3]))[1:]


def increment(pose, translation, rotation, frame='world', fraction=1.):
    q = pose[3:]
    displacement = rotate(q, translation) if frame == 'tool' else translation
    delta = rotation_vector(tuple(x*fraction for x in rotation))
    orientation = multiply(q, delta) if frame == 'tool' else multiply(delta, q)
    orientation = tuple(x/norm(orientation) for x in orientation)
    return (*[x+fraction*d for x, d in zip(pose[:3], displacement)], *orientation)


def pose_error(actual, target):
    position = norm(tuple(a-b for a, b in zip(actual[:3], target[:3])))
    denominator=norm(actual[3:])*norm(target[3:])
    if denominator<1e-12:raise ValueError('Invalid quaternion in physical pose error')
    dot = abs(sum(a*b for a, b in zip(actual[3:], target[3:])))/denominator
    return position, 2*math.acos(min(1., dot))
