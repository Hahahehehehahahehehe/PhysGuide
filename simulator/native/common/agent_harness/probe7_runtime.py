"""Reference and sensor adapters; all robot control belongs to common v3.

The adapter submits public Cartesian/aperture/force intentions. It contains no
IK, drive gains, native effort commands, state writes or property feedback.
"""
import json
import math
from pathlib import Path
import numpy as np


class TrialView:
    def __init__(self, task, settings):
        object.__setattr__(self, 'wrapped', task)
        object.__setattr__(self, 'settings', settings)

    def __getattr__(self, name):
        if name in {'actual_com_local','mass_audit','mass_kg','youngs_pa',
                    'physical_properties','platform_design','physical_inertia'}:
            raise RuntimeError('Unknown property is unavailable to the trial')
        return getattr(self.wrapped, name)

    def __setattr__(self, name, value):
        if name not in {'probe_motion_private','active_controller','active_atom','phase','control_command'}:
            raise RuntimeError('Unregistered trial write: ' + name)
        setattr(self.wrapped, name, value)


class ReadOnlyRobot:
    def __init__(self, original):
        self.original = original

    def __getattr__(self, name):
        if name.startswith(('set_', 'write_', 'configure', 'reset')) or name=='robot':
            raise RuntimeError('Trial cannot submit native robot commands: ' + name)
        return getattr(self.original, name)


class Controller:
    def __init__(self, task, backend, harness, *, directory, grasp=None):
        self.task, self.backend, self.harness = task, backend, harness
        self.rm = ReadOnlyRobot(task._robot_manager)
        self.dt = backend.dt
        self.initial_step = task.step_count
        self.phase = 'ready'
        self.out = Path(directory)
        self.out.mkdir(parents=True, exist_ok=True)
        self.grasp = grasp
        self.pending = None
        self.pending_width = None
        self.native_force_phases = set()
        self.phase_force_N = None
        self.last_reference = list(backend.read().tcp_wxyz)
        self.target_pose = self.pose()
        self.finger_reference = backend.read().gripper_width_m / 2
        self.last_command = {}
        self.calls = (self.out/'public-intents.jsonl').open('x')

    def pose(self):
        from envs.utils.transforms import Pose
        p = self.backend.read().tcp_wxyz
        return Pose(np.asarray(p[:3]), np.asarray(p[3:]))

    def execute(self, atom):
        if self.task.step_count-self.initial_step >= self.task.settings['max_control_steps']:
            raise RuntimeError('Original probe control-step budget exhausted')
        # One request identity belongs to the shared harness, including across
        # successive atoms. It never restarts at a controller handoff.
        before = self.backend.read()
        self.task.phase = self.phase
        owner = getattr(self.task.wrapped, 'active_controller', None)
        source_owner = getattr(self, 'source_owner', None)
        if source_owner is not None:
            source_owner.phase = self.phase
        if owner is not None and owner is not self:
            owner.phase = self.phase
        o = self.harness.observe()
        answer = self.harness.execute(observation_version=o['observation_version'],
            observation_token=o['observation_token'],
            action_id='probe7-reference-'+str(self.harness.version), actions=[atom])
        after = self.backend.read()
        row = dict(phase=self.phase, first_control_step=before.control_step,
                   last_control_step=after.control_step, atom=atom,
                   outcomes=answer.get('actions', []), failed=answer.get('failed', False))
        self.calls.write(json.dumps(row)+'\n')
        self.calls.flush()
        if answer.get('failed') or answer.get('terminated'):
            raise RuntimeError('Common executor stopped registered trial: '+json.dumps(answer))
        self.last_command = dict(target_tcp_pose_wxyz=list(self.last_reference))
        return answer

    def command(self, pose, seconds, *, width=None, force=None, linear=(0.,0.,0.), angular=(0.,0.,0.)):
        target = pose.tolist() if hasattr(pose, 'tolist') else list(pose)
        atom = dict(action='TRACK_TCP', target_tcp_wxyz=target, duration_s=float(seconds),
                    end_linear_velocity_m_s=list(linear), end_angular_velocity_rad_s=list(angular))
        if width is not None and force is not None:
            raise ValueError('One gripper mode per reference')
        if width is not None:
            atom['gripper_width_m'] = float(width)
        if force is not None:
            atom['gripper_force_per_jaw_n'] = float(force)
        result = self.execute(atom)
        self.last_reference = target
        return result

    def track(self, pose, velocity=None, angular_velocity=None):
        self.pending = (pose, velocity, angular_velocity)
        self.target_pose = pose

    def step(self):
        if self.pending is None:
            p, v, w = self.last_reference, (0.,0.,0.), (0.,0.,0.)
        else:
            p, v, w = self.pending
            v = (0.,0.,0.) if v is None else v
            w = (0.,0.,0.) if w is None else w
        self.pending = None
        force = self.phase_force_N if self.phase in self.native_force_phases else None
        width = None if force is not None else self.pending_width
        self.command(p, self.dt, width=width, force=force, linear=v, angular=w)
        self.pending_width = None

    def hold(self, seconds, **_):
        # The original motor position references remain active during dwell.
        # Explicit zero-twist TRACK also clears the last moving feedforward.
        for _ in range(math.ceil(seconds/self.dt)):
            self.step()

    def hold_joint_reference(self):
        self.last_reference = self.target_pose.tolist()
        self.pending = None

    def aperture(self, target, speed=.02):
        if not 0 <= target <= self.task.settings['open_joint_m'] or speed <= 0:
            raise ValueError('Original aperture command outside recipe travel')
        if self.grasp and target <= self.grasp['maximum_closing_target_m']:
            for _ in range(math.ceil(self.grasp['duration_s']/self.dt)):
                self.command(self.last_reference, self.dt, force=self.grasp['per_jaw_N'])
            if self.grasp.get('readiness_timeout_s'):
                stable = 0
                for _ in range(math.ceil(self.grasp['readiness_timeout_s']/self.dt)):
                    self.step()
                    f = jaw_loads(self.backend)
                    good = max(abs(f-self.grasp['per_jaw_N'])) <= self.grasp['relative_tolerance']*self.grasp['per_jaw_N']
                    stable = stable+1 if good else 0
                    if stable*self.dt >= .3:
                        break
                if stable*self.dt < .3:
                    raise RuntimeError('Original industrial 0.3s bilateral grasp gate failed')
            return
        reference = self.finger_reference if getattr(self,'continuous_aperture_reference',False) else self.backend.read().gripper_width_m/2
        count = max(1,math.ceil(abs(target-reference)/(speed*self.dt)))
        if getattr(self, 'continuous_aperture_reference', False):
            values = np.linspace(reference,target,count+1)[1:]
        else:
            values = np.linspace(reference,target,count)
        for value in values:
            self.pending_width = 2*float(value)
            self.step()
        self.finger_reference = target
        self.hold(.15)

    def finger(self, target, speed):
        self.finger_reference += float(np.clip(target-self.finger_reference,-speed*self.dt,speed*self.dt))
        self.pending_width = 2*self.finger_reference

    def line(self, displacement, speed, *, settle=True):
        from envs.utils.transforms import Pose
        start = self.pose()
        if hasattr(displacement, 'p'):
            # Inertia's original line(Pose, seconds), including its terminal
            # quarter-second tracking dwell, is extracted from frozen source.
            target = displacement
            count = max(1,math.ceil(float(speed)/self.dt))
            delta = np.asarray(target.p)-start.p
        else:
            delta = np.asarray(displacement,dtype=float)
            target = Pose(start.p+delta,start.q)
            count = max(1,math.ceil(np.linalg.norm(delta)/(speed*self.dt)))
        velocity = delta/(count*self.dt)
        for fraction in np.linspace(1/count,1,count):
            self.track(Pose(start.p+delta*fraction,start.q),velocity)
            self.step()
        self.target_pose = target
        self.last_reference = target.tolist()
        if settle:
            for _ in range(30 if hasattr(displacement,'p') else 24):
                self.track(target)
                self.step()
        return dict(requested_displacement_m=delta.tolist(), actual_tcp_pose_wxyz=self.pose().tolist())

    def close(self):
        self.calls.close()


def jaw_loads(backend):
    from .geometry import rotate
    axis = np.asarray(rotate(backend.read().tcp_wxyz[3:],(0.,1.,0.)))
    rows = list(backend.task.reaction_bridge.last.values())
    if len(rows)!=2:
        raise RuntimeError('Both measured jaw channels are required')
    result = np.abs([np.dot(v['contact_force_world_N'],axis) for v in rows])
    if not np.isfinite(result).all():
        raise RuntimeError('Nonfinite native contact load')
    return result


class Sampler:
    def __init__(self, task, backend, output):
        self.task, self.backend, self.out = task, backend, Path(output)
        self.frames = []
        self.atom = None
        self.trace = (self.out/'probe-native-readback.jsonl').open('x')
        self.original_step = backend.step
        self.controller = None
        def step():
            result = self.original_step()
            self.tick()
            if self.atom is not None and (task.step_count-self.origin)%6==0:
                self.capture()
            return result
        backend.step = step

    def tick(self):
        state = self.backend.read()
        channels = list(self.task.reaction_bridge.last.values())
        private = {}
        kind = getattr(self, 'task_name', None)
        if kind=='inertia':
            private = dict(rotor_angle_rad=float(self.task.rotor_angle),
                           rotor_speed_rad_s=float(self.task.rotor.data.joint_vel[0,0]))
        elif kind:
            body = getattr(self.task,dict(friction='slider',mass='striker',industrial='cargo',com='beam',payload='beam',inhand='beam')[kind])
            pose = body.get_pose()
            axis = np.asarray(pose.R)[:,0]
            private = dict(object_position_m=np.asarray(pose.p).tolist(),
                           object_pitch_rad=float(np.arctan2(-axis[2],axis[0])))
        self.trace.write(json.dumps(dict(atom=self.atom,phase=self.controller.phase if self.controller else 'handoff',
            step=state.control_step,time_s=state.time_s,tcp_wxyz=state.tcp_wxyz,
            aperture_m=state.gripper_width_m,normal_N=jaw_loads(self.backend).tolist(),
            force_norm_N=[r['contact_force_norm_N'] for r in channels],private_evaluator=private))+'\n')

    def begin(self, atom, controller):
        self.atom, self.controller, self.frames = atom, controller, []
        self.origin = self.task.step_count
        self.capture_initial = atom != 'mass'
        if self.capture_initial:
            self.capture()

    def capture(self, force=False):
        if self.atom is None:
            return
        step = self.task.step_count
        # A phase boundary without a physics step is not a new image. Preserve
        # the actual captured phase; never relabel an existing frame in place.
        if self.frames and self.frames[-1]['step']==step:
            return
        if not force and self.frames and (step-self.origin)%6:
            return
        self.task.ensure_fresh_observation()
        raw = self.task._get_observations()
        row = dict(step=step,time_s=(step-self.origin)*self.backend.dt,phase=self.controller.phase)
        def cpu(x):
            return x.detach().cpu().numpy().copy() if hasattr(x,'detach') else np.asarray(x).copy()
        def rgb(x):
            x = cpu(x)[...,:3]
            return x if x.dtype==np.uint8 else np.clip(x*(255 if x.max()<=1 else 1),0,255).astype(np.uint8)
        for name,v in raw['observation'].items():
            row['camera_'+name] = rgb(v['rgb'])
        for name,v in raw['tactile'].items():
            row['tactile_'+name+'_rgb'] = rgb(v['rgb'])
            row['tactile_'+name+'_marker'] = cpu(v['marker'])
        if step != self.task.step_count:
            raise RuntimeError('Reading sensors advanced physics')
        self.frames.append(row)

    def seal(self, selector, task_name):
        import hashlib
        self.capture(force=True)
        phase = np.asarray([r['phase'] for r in self.frames])
        times = np.asarray([r['time_s'] for r in self.frames])
        indices = np.asarray(selector(phase,times,24),dtype=int)
        if indices.shape!=(24,) or (np.diff(indices)<=0).any():
            raise RuntimeError('Original selector needs 24 distinct actual observations')
        folder = self.out/'probe-windows'
        folder.mkdir(exist_ok=True)
        arrays = {k:np.stack([r[k] for r in self.frames]) for k in self.frames[0]}
        raw_path = folder/(self.atom+'-raw.npz')
        path = folder/(self.atom+'-sensors.npz')
        if raw_path.exists() or path.exists():
            raise FileExistsError('Probe archive already exists')
        np.savez_compressed(raw_path,**arrays)
        selected = {k:v[indices] for k,v in arrays.items()}
        # Compact RGB is a separate view; raw native images above stay intact.
        from PIL import Image
        for k,v in list(selected.items()):
            if k.startswith(('camera_','tactile_')) and v.ndim==4 and v.shape[-1]==3:
                selected[k] = np.stack([np.asarray(Image.fromarray(f).resize((128,128),Image.Resampling.BILINEAR)) for f in v])
        np.savez_compressed(path,**selected)
        proof = dict(atom=self.atom,task=task_name,path=str(path),raw_path=str(raw_path),
            sensor_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            raw_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),
            selected_raw_indices=indices.tolist(),source_frame_count=len(self.frames),
            spec=dict(protocol=task_name+'__'+self.atom,selected_indices=list(range(24)),
                      relative_times_s=(times[indices]-times[indices[0]]).tolist(),
                      selected_phases=phase[indices].tolist()),
            raw_spatial_resolution_preserved=True,temporal_interpolation=False,padding=False,labels_used=False)
        (folder/(self.atom+'-seal.json')).write_text(json.dumps(proof,indent=2))
        self.atom = None
        return proof

    def close(self):
        self.backend.step = self.original_step
        if self.atom and self.frames:
            np.savez_compressed(self.out/(self.atom+'-incomplete-sensors.npz'),
                **{k:np.stack([r[k] for r in self.frames]) for k in self.frames[0]})
        self.trace.close()
