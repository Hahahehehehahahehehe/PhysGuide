"""Robot tool / registered fixed convex obstacle preflight, with no task policy.

Only own measured tool geometry and public, fixed collision geometry are used.
The check rejects before submitting a motor command; it never moves a body.
"""
from dataclasses import dataclass

import numpy as np

from .contract import ContractError
from .geometry import rotate


def rotation(q):
    return np.stack([rotate(q, axis) for axis in np.eye(3)], axis=1)


FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
         (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


@dataclass
class ConvexObstacle:
    name: str
    vertices: np.ndarray
    faces: tuple = FACES

    def __post_init__(self):
        self.vertices = np.asarray(self.vertices, dtype=float)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3 or not np.isfinite(self.vertices).all():
            raise ValueError('Invalid fixed obstacle geometry')
        self.low, self.high = self.vertices.min(0), self.vertices.max(0)
        normals, edges = [], []
        for face in self.faces:
            points = self.vertices[list(face)]
            normals.append(np.cross(points[1]-points[0], points[2]-points[0]))
            edges.extend(points[(i+1) % len(points)]-point for i, point in enumerate(points))
        self.normals = np.asarray(normals)
        self.edges = np.asarray(edges)

    def intersects_box(self, center, axes, half_size):
        # Separating-axis theorem for an oriented box and a convex polyhedron.
        radius = np.abs(axes) @ half_size
        if np.any(center+radius < self.low) or np.any(center-radius > self.high):
            return False
        directions = np.concatenate((self.normals, axes.T,
            np.cross(self.edges[:, None, :], axes.T[None, :, :]).reshape(-1, 3)))
        lengths = np.linalg.norm(directions, axis=1)
        directions = directions[lengths > 1e-10] / lengths[lengths > 1e-10, None]
        projected = self.vertices @ directions.T
        middle = center @ directions.T
        extent = np.abs(directions @ axes) @ half_size
        return not bool(np.any((middle+extent < projected.min(0)) | (middle-extent > projected.max(0))))


class ToolCollisionPreflight:
    def __init__(self, obstacles, tool_boxes, *, reference_width, jaw_axis, margin_m=.0005):
        self.obstacles = tuple(obstacles)
        self.tool_boxes = tuple(tool_boxes)  # Own TCP-local center, half-size, jaw side.
        self.reference_width = float(reference_width)
        self.jaw_axis = np.asarray(jaw_axis, dtype=float)
        self.jaw_axis /= np.linalg.norm(self.jaw_axis)
        self.margin_m = float(margin_m)

    def validate(self, segments):
        for segment in segments:
            if segment.kind not in {'TRACK_TCP', 'SET_GRIPPER'}:
                continue
            previous = None
            for tick in range(segment.steps+1):
                pose, width, _, _ = segment.sample(tick)
                axes = rotation(pose[3:]); origin = np.asarray(pose[:3])
                aperture = segment.start_width if width is None else width
                boxes = []
                for center, half_size, side in self.tool_boxes:
                    local = np.asarray(center)+side*.5*(aperture-self.reference_width)*self.jaw_axis
                    boxes.append((origin+axes@local, np.asarray(half_size)))
                for index, (center, half_size) in enumerate(boxes):
                    # Inflate by the maximum corner displacement of this native
                    # interval, conservatively covering translation and rotation.
                    sweep = 0.
                    if previous is not None:
                        old_center, old_axes = previous[index]
                        sweep = float(np.linalg.norm(center-old_center)+
                            np.linalg.norm(axes-old_axes, ord=2)*np.linalg.norm(half_size))
                    for obstacle in self.obstacles:
                        if obstacle.intersects_box(center, axes, half_size+self.margin_m+sweep):
                            raise ContractError('Planned tool collision with registered fixed obstacle '+
                                obstacle.name+' at native interval '+str(tick)+
                                '; no motor command submitted. Use the public obstacle geometry to choose a clear path.')
                previous = [(center, axes) for center, _ in boxes]


def inertia_guard(task, backend):
    """Register the exact, already existing USD roof/wall meshes and own pads."""
    from pxr import Usd, UsdGeom
    state = backend.read(); axes = rotation(state.tcp_wxyz[3:])
    origin = np.asarray(state.tcp_wxyz[:3]); boxes = []; centers = []
    for pad in task._tactile_manager.tactiles.values():
        nodes = np.asarray(pad.gelpad.geo_slot_list[0].geometry().positions().view()).reshape(-1, 3)
        local = (nodes-origin)@axes
        low, high = local.min(0), local.max(0)
        centers.append((low+high)/2)
        boxes.append(((low+high)/2, (high-low)/2, 0.))
    if len(boxes) != 2:
        raise ValueError('Tool calibration requires two actual pads')
    jaw_axis = centers[1]-centers[0]; jaw_axis /= np.linalg.norm(jaw_axis)
    boxes = [(center, half, side) for (center, half, _), side in zip(boxes, (-1., 1.))]
    import omni.usd
    stage = omni.usd.get_context().get_stage(); obstacles = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(task.rotor_path+'/Guard')):
        if prim.IsA(UsdGeom.Mesh) and any(v in prim.GetName() for v in ('Roof', 'Wall')):
            mesh = UsdGeom.Mesh(prim)
            obstacles.append(ConvexObstacle(prim.GetName(), np.asarray(mesh.GetPointsAttr().Get(), dtype=float)))
    if not obstacles:
        raise ValueError('Registered fixed guard collision geometry unavailable')
    return ToolCollisionPreflight(obstacles, boxes, reference_width=state.gripper_width_m, jaw_axis=jaw_axis)
