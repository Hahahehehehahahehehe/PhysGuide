from .probe6_speed_profile import fast_npz,file_sha256
from .probe6_legacy_sampling import canonical_phase,legacy_indices
"""New phase-position inputs; real20Hz frames, independent native30Hz clock."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .probe7_runtime import Sampler as NativeReadbackSampler


def group(phase):
    return 'grasp' if str(phase).startswith('grasp') else str(phase)


def select(phase,times,quotas,frames=24):
    phase=np.asarray([group(p) for p in phase]);times=np.asarray(times,float)
    if frames!=24 or sum(quotas.values())!=24 or times.shape!=phase.shape or not np.isfinite(times).all() or (np.diff(times)<=0).any():
        raise ValueError('New protocol needs24 distinct, ordered native observations')
    blocks=phase[np.r_[True,phase[1:]!=phase[:-1]]].tolist()
    if blocks!=list(quotas):
        raise ValueError('Incomplete/out-of-order new trial phases: '+repr(blocks))
    ids=[]
    for name,count in quotas.items():
        candidates=np.flatnonzero(phase==name)
        if len(candidates)<count:
            raise ValueError('Insufficient real frames for '+name)
        ids.extend(candidates[np.rint(np.linspace(0,len(candidates)-1,count)).astype(int)].tolist())
    if len(set(ids))!=24 or any(b<=a for a,b in zip(ids,ids[1:])):
        raise ValueError('Phase selector repeated or reordered an actual frame')
    return np.asarray(ids,dtype=int)


class Sampler(NativeReadbackSampler):
    def tick(self):
        state=self.backend.read();channels=list(self.task.reaction_bridge.last.values())
        from .probe7_runtime import jaw_loads
        private={};kind=self.task_name
        if kind=='inertia':
            private=dict(rotor_angle_rad=float(self.task.rotor_angle),rotor_speed_rad_s=float(self.task.rotor.data.joint_vel[0,0]),
                         contact_torque_Nm=float(self.task.pending_handle_torque[2]))
        else:
            body=getattr(self.task,dict(friction='slider',mass='striker',industrial='cargo',com='beam',payload='beam',inhand='beam')[kind])
            pose=body.get_pose();position=np.asarray(pose.p);rotation=np.asarray(pose.R)
            previous=getattr(self,'last_object_position',position)
            private=dict(object_position_m=position.tolist(),object_pitch_rad=float(np.arctan2(-rotation[2,0],rotation[0,0])),
                object_min_z_m=float(position[2]-.5*(np.abs(rotation[2])@np.asarray(self.public['size_m']))),
                object_speed_m_s=float(np.linalg.norm(position-previous)/self.backend.dt))
            self.last_object_position=position.copy()
        self.trace.write(json.dumps(dict(atom=self.atom,phase=self.controller.phase if self.controller else 'setup',
            step=state.control_step,time_s=state.time_s,tcp_wxyz=state.tcp_wxyz,aperture_m=state.gripper_width_m,
            normal_N=jaw_loads(self.backend).tolist(),force_norm_N=[r['contact_force_norm_N'] for r in channels],
            contact_force_world_N=[r['contact_force_world_N'] for r in channels],
            support_N=-sum(r['contact_force_world_N'][2] for r in channels),private_evaluator=private))+'\n')
        if kind=='inertia' and max(r['contact_force_norm_N'] for r in channels)>self.controller.config['validation']['inertia_max_actual_contact_n']:
            raise RuntimeError('Native-tick inertia contact protection exceeded')

    def begin(self,atom,controller):
        self.atom,self.controller,self.frames=atom,controller,[]
        self.origin=self.task.step_count
        self.capture()

    def capture(self,force=False):
        if self.atom is None:return
        step=self.task.step_count
        if self.frames and self.frames[-1]['step']==step:return
        if not force and self.frames and (step-self.origin)%6:return
        before=(step,int(self.task.uipc_sim.world.frame()))
        self.task.ensure_fresh_observation();raw=self.task._get_observations()
        def cpu(x):return x.detach().cpu().numpy().copy() if hasattr(x,'detach') else np.asarray(x).copy()
        def rgb(x):
            a=cpu(x)[...,:3]
            return a if a.dtype==np.uint8 else np.clip(a*(255 if a.max()<=1 else 1),0,255).astype(np.uint8)
        row=dict(step=step,time_s=(step-self.origin)*self.backend.dt,phase=canonical_phase(self.atom,self.controller.phase),
                 native_FEM_frame=int(self.task.uipc_sim.world.frame()))
        for name,v in raw['observation'].items():row['camera_'+name]=rgb(v['rgb'])
        for name,v in raw['tactile'].items():
            row['tactile_'+name+'_rgb']=rgb(v['rgb'])
            row['tactile_'+name+'_marker']=cpu(v['marker'])
            if 'depth' in v:row['tactile_'+name+'_depth']=cpu(v['depth'])
        if before!=(self.task.step_count,int(self.task.uipc_sim.world.frame())):
            raise RuntimeError('Sensor reading advanced native physics')
        self.frames.append(row)

    def seal(self,quotas,task_name):
        from PIL import Image
        self.capture(force=True)
        arrays={k:np.stack([r[k] for r in self.frames]) for k in self.frames[0]}
        ids=legacy_indices(arrays['phase'],arrays['time_s'],self.atom)
        folder=self.out/'probe-windows';folder.mkdir(exist_ok=True)
        raw_path=folder/(self.atom+'-raw.npz');path=folder/(self.atom+'-sensors.npz')
        if raw_path.exists() or path.exists():raise FileExistsError('Immutable new trial archive already exists')
        fast_npz(raw_path,**arrays)
        compact={k:v[ids] for k,v in arrays.items()}
        for k,v in list(compact.items()):
            if k.startswith('camera_') or k.endswith('_rgb'):
                compact[k]=np.stack([np.asarray(Image.fromarray(a).resize((128,128),Image.Resampling.BILINEAR)) for a in v])
        fast_npz(path,**compact)
        proof=dict(protocol='probe7-native-v2/'+task_name+'/'+self.atom,atom=self.atom,
            path=str(path),raw_path=str(raw_path),source_frame_count=len(self.frames),
            selected_raw_indices=ids.tolist(),frame_selection='original-legacy-probe-indices',
            sensor_sha256=file_sha256(path),raw_sha256=file_sha256(raw_path),
            spec=dict(protocol=task_name+'__'+self.atom,selected_indices=list(range(24)),
                      relative_times_s=(arrays['time_s'][ids]-arrays['time_s'][ids[0]]).tolist(),
                      selected_phases=arrays['phase'][ids].tolist()),
            independent_20Hz_capture=True,native_30Hz_clock_reset=False,
            interpolation=False,padding=False,labels_used=False)
        (folder/(self.atom+'-seal.json')).write_text(json.dumps(proof,indent=2))
        self.atom=None
        return proof
