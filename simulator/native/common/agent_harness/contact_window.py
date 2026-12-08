"""Summarize existing tactile samples; never choose or modify a command."""
import math


class ContactWindow:
    def __init__(self, dt):
        self.dt=dt;self.ticks=0;self.samples=0;self.unknown=0
        self.low=[math.inf]*2;self.high=[-math.inf]*2
        self.absent=[0,0];self.runs=[0,0];self.longest=[0,0]
        self.states={};self.max_age=0.;self.first_absent=[None,None]
        self.last=None

    def add(self, status, step, now):
        self.ticks+=1
        if not status or len(status.get('per_jaw_n',[]))!=2:
            self.unknown+=1;self.runs=[0,0];return
        forces=status['per_jaw_n']
        if not all(math.isfinite(v) for v in forces):
            self.unknown+=1;self.runs=[0,0];return
        self.samples+=1;self.last=dict(status)
        self.max_age=max(self.max_age,max(0.,now-status.get('sample_time_s',now)))
        state=status.get('state','unknown');self.states[state]=self.states.get(state,0)+1
        for i,key in enumerate(['contact_left','contact_right']):
            self.low[i]=min(self.low[i],forces[i]);self.high[i]=max(self.high[i],forces[i])
            if status.get(key) is False:
                self.absent[i]+=1;self.runs[i]+=1
                if self.first_absent[i] is None:self.first_absent[i]=step
                self.longest[i]=max(self.longest[i],self.runs[i])
            else:
                self.runs[i]=0
                if status.get(key) is not True:self.unknown+=1

    def result(self):
        return dict(available=bool(self.samples),native_ticks=self.ticks,
                    measured_samples=self.samples,unknown_sample_or_contact_flags=self.unknown,
                    minimum_per_jaw_n=self.low if self.samples else None,
                    maximum_per_jaw_n=self.high if self.samples else None,
                    contact_absent_duration_s=[x*self.dt for x in self.absent],
                    longest_contact_absent_duration_s=[x*self.dt for x in self.longest],
                    first_contact_absent_control_step=self.first_absent,
                    states_native_ticks=dict(self.states),maximum_sample_age_s=self.max_age,
                    last_force_status=self.last,
                    interpretation='Contact durations use existing sensor contact flags, including seeking and opening; no new threshold or automatic action. Inspect phase, extrema and sample age.',
                    physical_state_or_reference_changed=False)
