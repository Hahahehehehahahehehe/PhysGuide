"""Declared frictionless rigid-disk pair impacts; other contacts remain IPC.

The pinned libuipc build lacks a velocity setter. Its documented checkpoint
primitive is used as a same-frame state-write adapter: only the two bodies'
translational q_v entries change. No frame is replayed or advanced by the writer.
Positions, previous positions, affine rates and every other body are preserved.
Actual motion on the following steps is audited independently from vertices.
"""
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


MODEL = 'rigid_disk_normal_impulse'
PAIR_KEYS = {'model', 'restitution_coefficient', 'tangential_friction_coefficient',
             'collision_radius_m', 'activation_gap_m', 'maximum_events'}
MAGIC = 0xc2663291fdf3


def validate_pair(settings):
    value = settings['stone_pair_collision']
    if not isinstance(value, dict) or set(value) != PAIR_KEYS or value['model'] != MODEL:
        raise ValueError('Explicit rigid stone-pair collision settings are required')
    for key in PAIR_KEYS - {'model', 'maximum_events'}:
        if type(value[key]) not in (int, float) or not np.isfinite(value[key]):
            raise ValueError('Invalid stone-pair setting: ' + key)
    if not 0 <= value['restitution_coefficient'] <= 1 or value['tangential_friction_coefficient'] != 0:
        raise ValueError('This pair model requires e in [0,1] and zero tangential impulse')
    if value['collision_radius_m'] <= 0 or not 0 <= value['activation_gap_m'] <= 1e-5:
        raise ValueError('Invalid rigid-disk radius or contact gap')
    if type(value['maximum_events']) is not int or not 1 <= value['maximum_events'] <= 8:
        raise ValueError('A bounded pair event count is required')
    if 'curling' not in settings or value['collision_radius_m'] != settings['curling']['stone_radius_m']:
        raise ValueError('Rigid pair collider must match the public curling radius')
    return dict(value)


def normal_impulse(m1, m2, v1, v2, normal, e):
    """Centre-normal impulse, no torque or tangential impulse; SI units."""
    v1, v2, n = (np.asarray(v, dtype=float) for v in (v1, v2, normal))
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in (v1, v2, n)):
        raise ValueError('Finite three-dimensional velocity and normal required')
    if not all(np.isfinite(v) and v > 0 for v in (m1, m2)) or not np.isfinite(e) or not 0 <= e <= 1:
        raise ValueError('Invalid mass or restitution')
    if not np.isclose(np.linalg.norm(n), 1., atol=1e-10):
        raise ValueError('Collision normal must be a unit vector')
    closing = float(np.dot(v1-v2, n))
    j = (1+e)*max(closing, 0.)/(1/m1+1/m2)
    return v1-j*n/m1, v2+j*n/m2, j


def read_buffer(path):
    data = Path(path).read_bytes()
    if len(data) < 16:
        raise RuntimeError('Truncated UIPC checkpoint')
    magic, size = struct.unpack('<QQ', data[:16])
    if magic != MAGIC or size != len(data)-16 or size % (12*8):
        raise RuntimeError('Pinned UIPC Vector12 checkpoint ABI mismatch')
    value = np.frombuffer(data, dtype='<f8', offset=16).reshape(-1, 12).copy()
    if not np.isfinite(value).all():
        raise RuntimeError('Nonfinite UIPC state')
    return value


def encode_buffer(value):
    payload = np.asarray(value, dtype='<f8').tobytes()
    return struct.pack('<QQ', MAGIC, len(payload)) + payload


def point_velocity(qv, rest_center):
    return qv[:3] + qv[3:].reshape(3, 3) @ np.asarray(rest_center)


class SameFrameVelocityWriter:
    """Auditable adapter for this pinned backend's q/q_prev/q_v checkpoint ABI."""
    def __init__(self, task):
        self.task = task
        self.world = task.uipc_sim.world
        self.workspace = Path(task.uipc_sim.cfg.workspace)
        self.objects = (task.striker, task.target)
        self.ids = [int(o.local_system_id)-1 for o in self.objects]
        if len(set(self.ids)) != 2 or min(self.ids) < 0:
            raise RuntimeError('Invalid affine-body identity for impulse writer')
        self.centers = []
        for obj in self.objects:
            _, rest = task.uipc_sim.scene.geometries().find(obj.obj_id)
            self.centers.append(np.asarray(rest.geometry().positions().view()).reshape(-1,3).mean(0))
        self.snapshot()  # Validate the ABI before any launch, without changing state.

    def snapshot(self):
        frame = int(self.world.frame())
        if not self.world.dump():
            raise RuntimeError('Cannot checkpoint current UIPC state for pair impulse')
        files = [p for p in self.workspace.rglob('*') if p.is_file()
                 and p.name.endswith('q_v.'+str(frame)) and 'affine_body' in str(p)]
        if len(files) != 1:
            raise RuntimeError('Ambiguous affine velocity checkpoint: '+str(files))
        velocity = files[0]
        prefix = velocity.name[:-len('q_v.'+str(frame))]
        positions = velocity.with_name(prefix+'q.'+str(frame))
        previous = velocity.with_name(prefix+'q_prev.'+str(frame))
        q, qv = read_buffer(positions), read_buffer(velocity)
        if q.shape != qv.shape or max(self.ids) >= len(q):
            raise RuntimeError('Affine checkpoint body count mismatch')
        for index, obj in zip(self.ids, self.objects):
            transform = np.asarray(obj.geo_slot_list[0].geometry().transforms().view()).reshape(-1,4,4)[0]
            expected = np.r_[transform[:3,3], transform[:3,:3].reshape(-1)]
            if not np.allclose(q[index], expected, atol=1e-10, rtol=1e-10):
                raise RuntimeError('Affine checkpoint body mapping mismatch')
        return frame, velocity, positions, previous, qv

    def apply(self, masses, normal, e, directory):
        frame, path, qpath, prevpath, before = self.snapshot()
        incoming = [point_velocity(before[i], c) for i,c in zip(self.ids,self.centers)]
        outgoing1, outgoing2, impulse = normal_impulse(*masses, *incoming, normal, e)
        if impulse <= 0:
            raise RuntimeError('Pair impact must be approaching')
        outgoing = (outgoing1, outgoing2)
        after = before.copy()
        for i, vin, vout in zip(self.ids, incoming, outgoing):
            after[i,:3] += vout-vin
        directory.mkdir(parents=True, exist_ok=False)
        for name, value in [('q_v-before.bin',encode_buffer(before)),('q_v-after.bin',encode_buffer(after)),
                            ('q-unchanged.bin',qpath.read_bytes()),('q_prev-unchanged.bin',prevpath.read_bytes())]:
            (directory/name).write_bytes(value)
        unchanged = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (qpath,prevpath)}
        temporary = path.with_name(path.name+'.impulse.tmp')
        temporary.write_bytes(encode_buffer(after));temporary.replace(path)
        if not self.world.recover(frame) or int(self.world.frame()) != frame:
            raise RuntimeError('Same-frame impulse state write failed')
        self.world.retrieve()
        if not self.world.dump():
            raise RuntimeError('Cannot independently read back applied impulse state')
        actual = read_buffer(path)
        if not np.array_equal(actual, after) or any(hashlib.sha256(p.read_bytes()).hexdigest()!=h for p,h in unchanged.items()):
            raise RuntimeError('Impulse writer changed an unexpected state entry')
        readback = [point_velocity(actual[i],c) for i,c in zip(self.ids,self.centers)]
        result = dict(backend_frame=frame,affine_body_indices=self.ids,masses_kg=list(masses),normal=np.asarray(normal).tolist(),
                      prescribed_restitution_coefficient=e,normal_impulse_N_s=impulse,
                      pre_velocity_m_s=[v.tolist() for v in incoming],post_velocity_m_s=[v.tolist() for v in readback],
                      state_write='same_frame_checkpoint_velocity_only',frames_advanced_or_replayed=0,
                      positions_unchanged=True,other_bodies_and_affine_rates_unchanged=True)
        (directory/'state-write-private.json').write_text(json.dumps(result,indent=2),encoding='utf8')
        return result


class RigidPairCollision:
    def __init__(self, task, read_mass):
        self.task = task
        self.settings = validate_pair(task.settings)
        self.masses = tuple(float(read_mass(o)['mass_kg']) for o in (task.striker,task.target))
        self.writer = SameFrameVelocityWriter(task)
        self.events = []

    def before_step(self):
        previous = getattr(self.task,'previous_substep_nodes_private',{})
        older = getattr(self.task,'older_substep_nodes_private',{})
        if not all(k in previous and k in older for k in ('striker','target')):
            return
        centers = [previous[k].mean(0) for k in ('striker','target')]
        sampled_dt=getattr(self.task,'previous_substep_duration_s',self.task.physics_dt)
        velocities = [(previous[k]-older[k]).mean(0)/sampled_dt for k in ('striker','target')]
        difference = centers[1]-centers[0];difference[2]=0.
        distance = np.linalg.norm(difference)
        if distance <= 0:
            raise RuntimeError('Coincident rigid disk centres')
        normal = difference/distance
        closing = float(np.dot(velocities[0]-velocities[1],normal))
        gap = distance-2*self.settings['collision_radius_m']
        threshold = max(0.,closing)*self.task.physics_dt+self.settings['activation_gap_m']
        if closing <= 1e-8 or gap > threshold:
            return
        if abs(centers[1][2]-centers[0][2]) > self.task.settings['curling']['stone_height_m']/2:
            raise RuntimeError('Rigid planar impact requires vertically overlapping stones')
        if gap < -1e-5:
            raise RuntimeError('Rigid pair overlap exceeds permitted integration gap')
        contacts = list(self.task.reaction_bridge.last.values())
        if max((r['contact_force_norm_N'] for r in contacts),default=0)>self.task.settings['released_contact_max_N']:
            raise RuntimeError('Rigid impact occurred while robot still contacts a stone')
        if len(self.events)>=self.settings['maximum_events']:
            raise RuntimeError('Rigid pair impact budget exceeded')
        event = self.writer.apply(self.masses,normal,self.settings['restitution_coefficient'],
            self.task.output_dir/'pair-impulse-state-private'/f'event-{len(self.events):02d}')
        event.update(index=len(self.events),physics_substep_before=self.task.physics_substep_count,
                     center_gap_m=float(gap),early_activation_bound_m=float(threshold),
                     collision_radius_m=self.settings['collision_radius_m'],uipc_pair_contact_enabled=False)
        self.events.append(event)
        (self.task.output_dir/'pair-impulses-private.json').write_text(json.dumps(self.events,indent=2),encoding='utf8')

