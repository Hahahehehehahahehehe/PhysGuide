"""Small conforming tetrahedral meshes and material-point dimensions."""
import itertools
import numpy as np


def surface_faces(tets):
    faces = {}
    for tet in tets:
        for face in ((tet[1], tet[2], tet[3]), (tet[0], tet[3], tet[2]),
                     (tet[0], tet[1], tet[3]), (tet[0], tet[2], tet[1])):
            key = tuple(sorted(face))
            if key in faces:
                del faces[key]
            else:
                faces[key] = face
    return np.asarray(list(faces.values()), dtype=np.int32)


def grid_mesh(axes, keep=None):
    points = np.asarray(list(itertools.product(*axes)), dtype=float)
    shape = tuple(len(axis) for axis in axes)
    tets = []
    for cell in itertools.product(*(range(n-1) for n in shape)):
        low = np.array([axes[i][cell[i]] for i in range(3)])
        high = np.array([axes[i][cell[i]+1] for i in range(3)])
        if keep is not None and not keep((low+high)/2):
            continue
        for order in itertools.permutations(range(3)):
            vertex = np.array(cell)
            ids = [np.ravel_multi_index(tuple(vertex), shape)]
            for axis in order:
                vertex = vertex.copy(); vertex[axis] += 1
                ids.append(np.ravel_multi_index(tuple(vertex), shape))
            tetra = points[ids]
            if np.linalg.det((tetra[1:]-tetra[0]).T) < 0:
                ids[1], ids[2] = ids[2], ids[1]
            tets.append(ids)
    used = np.unique(tets)
    remap = np.full(len(points), -1, dtype=int); remap[used] = np.arange(len(used))
    points, tets = points[used], remap[np.asarray(tets, dtype=np.int32)]
    return points, tets, surface_faces(tets)


def block_mesh(size, cells):
    return grid_mesh([np.linspace(-s/2, s/2, n+1) for s, n in zip(size, cells)])


def frame_mesh(size, wall, wall_layers=1):
    if (isinstance(wall_layers, (bool, np.bool_))
            or not isinstance(wall_layers, (int, np.integer)) or wall_layers < 1):
        raise ValueError('Frame wall layers must be a positive integer')
    sx, sy, sz = map(float, size)
    if wall <= 0 or 2*wall >= min(sx, sz):
        raise ValueError('Frame wall must leave a real aperture')
    ix, iz = sx/2-wall, sz/2-wall
    def wall_axis(extent, inner):
        return np.concatenate((np.linspace(-extent/2, -inner, wall_layers+1)[:-1],
                               np.array([-inner, -inner/2, 0., inner/2, inner]),
                               np.linspace(inner, extent/2, wall_layers+1)[1:]))
    axes = [wall_axis(sx, ix), np.linspace(-sy/2, sy/2, 3), wall_axis(sz, iz)]
    return grid_mesh(axes, keep=lambda center: abs(center[0]) >= ix or abs(center[2]) >= iz)


class MaterialMetrics:
    def __init__(self, points, tets, *, aperture=None):
        self.rest = np.asarray(points, dtype=float)
        self.tets = np.asarray(tets, dtype=int)
        v = self.rest[self.tets]
        matrices = np.moveaxis(v[:, 1:]-v[:, :1], 1, 2)
        volumes = np.linalg.det(matrices)/6
        if np.any(volumes <= 0):
            raise ValueError('Positive tetrahedra required')
        self.volume = float(volumes.sum())
        self.inverse_rest = np.linalg.inv(matrices)
        self.weights = np.zeros(len(points))
        np.add.at(self.weights, self.tets.ravel(), np.repeat(volumes/4, 4))
        self.weights /= self.volume
        self.width_pairs, self.height_pairs = [], []
        if aperture is not None:
            ix, iz = np.asarray(aperture)/2
            lookup = {tuple(np.round(point, 10)): i for i, point in enumerate(self.rest)}
            for i, point in enumerate(self.rest):
                if np.isclose(point[0], -ix) and abs(point[2]) <= iz+1e-10:
                    other = point.copy(); other[0] = ix
                    self.width_pairs.append((i, lookup[tuple(np.round(other, 10))]))
                if np.isclose(point[2], -iz) and abs(point[0]) <= ix+1e-10:
                    other = point.copy(); other[2] = iz
                    self.height_pairs.append((i, lookup[tuple(np.round(other, 10))]))

    def measure(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        v = points[self.tets]
        deformation = np.moveaxis(v[:, 1:]-v[:, :1], 1, 2) @ self.inverse_rest
        # Register the live material frame, then project opposed wall points
        # on its axes. Euclidean diagonals could hide narrowing under shear.
        rest_centered = self.rest-(self.rest*self.weights[:, None]).sum(0)
        centered = points-(points*self.weights[:, None]).sum(0)
        u, _, vt = np.linalg.svd(rest_centered.T @ (centered*self.weights[:, None]))
        rotation = vt.T @ u.T
        if np.linalg.det(rotation) < 0:
            vt[-1] *= -1; rotation = vt.T @ u.T
        widths = [float(np.dot(points[b]-points[a], rotation[:, 0])) for a, b in self.width_pairs]
        heights = [float(np.dot(points[b]-points[a], rotation[:, 2])) for a, b in self.height_pairs]
        return dict(centroid_world_m=(points*self.weights[:, None]).sum(0).tolist(),
                    min_volume_ratio=float(np.linalg.det(deformation).min()),
                    key_width_m=min(widths) if widths else None,
                    key_height_m=min(heights) if heights else None,
                    key_widths_m=widths, key_heights_m=heights,
                    material_frame_rotation=rotation.tolist())
