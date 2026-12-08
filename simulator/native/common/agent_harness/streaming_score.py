"""Read-only incremental numerical scoring. No robot or scene control API."""
import math
from collections import deque


class InertiaQuietScore:
    """Exact original all-native quiet/stopped recurrence, visiting each row once."""
    def __init__(self, settings, *, first_native_step, control_dt, decimation=1):
        self.settings=settings;self.first=first_native_step;self.dt=control_dt
        if decimation<1 or control_dt<=0:raise ValueError('Invalid native scoring clock')
        self.decimation=decimation;self.count=0;self.stable=0
        self.quiet=False;self.stopped=False;self.pending=[];self.last=None

    def append(self,row):
        if row['step']!=self.first+self.count:raise ValueError('Native inertia scoring clock discontinuity')
        if len(row['contact']['fingers'])!=2:raise ValueError('Missing native finger contact measurement')
        def norm(v):return math.sqrt(sum(x*x for x in v))
        quiet=max(norm(row['contact']['handle_force_world_n']),
            *(norm(p['contact_force_world_N']) for p in row['contact']['fingers'].values()))<self.settings['release_force_threshold_n']
        self.pending.append((quiet,abs(row['omega_rad_s'])<=self.settings['settled_speed_rad_s']))
        self.last=row;self.count+=1
        if len(self.pending)==self.decimation:
            self.quiet=all(q for q,_ in self.pending);self.stopped=all(v for _,v in self.pending)
            self.stable=self.stable+1 if self.quiet and self.stopped else 0
            self.pending.clear()

    def result(self):
        if not self.count or self.pending:raise ValueError('Incomplete inertia free-stop window')
        angle=math.degrees(self.last['theta_rad']);s=self.settings
        complete=self.stable*self.dt>=s['settled_duration_s']
        return dict(full_flow_complete=complete,target_success=bool(complete and abs(angle-s['target_angle_deg'])<=s['target_half_width_deg']),
            final_angle_deg=angle,stopped_without_handle_contact=self.quiet and self.stopped,
            stable_control_intervals=self.stable,stable_duration_s=self.stable*self.dt,
            first_native_step=self.first,native_samples=self.count,original_predicates_unchanged=True)


class HandWindowScore:
    """Original score_trace predicates with an exact rolling final hold window.

    Input observations have already been transformed to the measured hand frame.
    Supplementary stationary-hand/world stability predicates restore arm_audit's
    original acceptance requirements; this class cannot choose an action.
    """
    def __init__(self,settings,*,first_step,dt):
        self.s=settings;self.first=first_step;self.dt=dt;self.count=0
        self.final=deque();self.bad=[0]*6;self.active=[True]*4;self.held=True
        self.last=None

    def append(self,step,sample):
        if step!=self.first+self.count:raise ValueError('Native hand scoring clock discontinuity')
        self.count+=1;t=self.count*self.dt;s=self.s;ob=sample['observation'];score=s['score']
        flags=(abs(math.degrees(ob['angle_rad'])-s['target_angle_deg'])<=score['angle_tolerance_deg'],
          abs(ob['angular_speed_rad_s'])<=score['angular_speed_rad_s'],
          ob['linear_speed_m_s']<=score['linear_speed_m_s'],
          sample['world_angular_speed_rad_s']<=score['angular_speed_rad_s'],
          sample['world_linear_speed_m_s']<=score['linear_speed_m_s'],
          True)
        self.final.append((t,flags))
        for i,f in enumerate(flags):self.bad[i]+=not f
        while self.final and self.final[0][0]<=t-score['hold_s']+1e-9:
            _,old=self.final.popleft()
            for i,f in enumerate(old):self.bad[i]-=not f
        if t>=s['rotate_start_s']:
            values=(ob['grip_migration_m']<=score['max_grip_migration_m'],ob['out_of_plane_deg']<=score['max_out_of_plane_deg'],
              min(sample['jaw_normal_contact_n'])>score['min_jaw_contact_n'],
              sample['external_contact_count']==0 and sample['support_gap_m']>score['minimum_support_gap_m'])
            self.active=[a and b for a,b in zip(self.active,values)]
        self.held=self.held and sample['hand_orientation_change_deg']<=1.
        self.last=sample

    def checks(self):
        return dict(target_angle=self.bad[0]==0,stable_rotation=self.bad[1]==0,stable_translation=self.bad[2]==0,
          grip_retained=self.active[0],planar=self.active[1],both_contacts=self.active[2],no_external_support=self.active[3],
          full_duration=self.count>0,world_rotation_stable=self.bad[3]==0,world_translation_stable=self.bad[4]==0,
          hand_orientation_held=self.held)

    def success(self):
        minimum=round((self.s['rotate_start_s']+self.s['score']['hold_s'])/self.dt)
        maximum=round(self.s['episode_s']/self.dt)
        return minimum<=self.count<=maximum and all(self.checks().values())
