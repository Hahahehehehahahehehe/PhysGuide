"""Numerical context from this executor's own authorized Cartesian chunk."""
from .native_cadence import QueuedPhysicalCadenceSample,QueuedPhysicalCadenceCandidate


class OwnCadenceQueue:
    def __init__(self,*,dt,contact_motion_speed_m_s):
        self.dt=dt
        self.provider=QueuedPhysicalCadenceCandidate(dt=dt,contact_motion_speed_m_s=contact_motion_speed_m_s)
        self.rows=[];self.index=0;self.start_time=None;self.position=None;self.force_goal=None

    def prepare(self,segments,*,now,initial_position,initial_force):
        self.rows=[];self.index=0;self.start_time=now
        position=self.position if self.position is not None else tuple(initial_position)
        force=initial_force
        for segment in segments:
            atom=segment.atom
            if 'gripper_force_per_jaw_n' in atom:force=atom['gripper_force_per_jaw_n']
            elif 'gripper_width_m' in atom:force=None
            if not segment.steps:continue
            start=segment.sample(0)[0];end=segment.sample(segment.steps)[0]
            mean=tuple((y-x)/(segment.steps*self.dt) for x,y in zip(start[:3],end[:3])) if atom['action']=='TRACK_TCP' else (0.,0.,0.)
            for tick in range(1,segment.steps+1):
                if atom['action']=='TRACK_TCP':position=tuple(segment.sample(tick)[0][:3])
                self.rows.append(dict(position=position,force_goal=force,mean=mean))

    def next(self,*,now,contact_force_n,contact_sample_time_s):
        if self.start_time is None:raise RuntimeError('No authorized Cartesian chunk')
        if abs(now-(self.start_time+self.index*self.dt))>1e-8:raise RuntimeError('Own numerical queue clock mismatch')
        if self.index<len(self.rows):
            row=self.rows[self.index];future=self.rows[self.index:self.index+13]
        else:
            # Explicit STOP/abort can require measured stopping intervals.
            # Continue only the already established stationary reference.
            if self.position is None:raise RuntimeError('No own stationary numerical reference')
            row=dict(position=self.position,force_goal=self.force_goal,mean=(0.,0.,0.));future=[row]
        self.position=row['position'];self.force_goal=row['force_goal']
        sample=QueuedPhysicalCadenceSample(time_s=now,target_position_m=self.position,
            contact_force_n=contact_force_n,contact_sample_time_s=contact_sample_time_s,
            force_goal_n=self.force_goal,queued_max_translation_speed_m_s=max(sum(v*v for v in r['mean'])**.5 for r in future),
            queued_max_downward_speed_m_s=max(max(0.,-r['mean'][2]) for r in future),
            queued_horizon_s=(len(future)-1)*self.dt)
        result=self.provider.observe(sample);self.index+=1
        return result
