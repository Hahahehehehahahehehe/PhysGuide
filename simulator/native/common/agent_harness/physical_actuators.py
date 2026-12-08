"""Environment-owned physical device bindings, never user-resolved setters."""
import re
import copy


def splice_public_events(actions,events,*,dt,registered_devices):
    """Replace existing passive intervals with explicit physical device acts.

    This compiler consumes native device command events, never a task phase
    tape. It preserves the complete public clock and refuses simultaneous new
    robot/grip commands which the new verb cannot express.
    """
    events=sorted(events,key=lambda e:e['first_relative_tick'])
    if len({e['first_relative_tick'] for e in events})!=len(events):raise ValueError('Simultaneous device events need a separate protocol')
    for e in events:
        if e['actuator'] not in registered_devices or type(e['enabled']) is not bool or type(e['first_relative_tick']) is not int or e['first_relative_tick']<1:
            raise ValueError('Unregistered/invalid physical actuator event')
    result=[];offset=0;grip=None;used=0
    for original in actions:
        n=round(original['duration_s']/dt)
        if abs(n*dt-original['duration_s'])>1e-8:raise ValueError('Device splice requires the native clock')
        end=offset+n;local=[e for e in events if offset<e['first_relative_tick']<=end]
        new_grip={k:original[k] for k in ('gripper_width_m','gripper_force_per_jaw_n') if k in original}
        if local and (original['action'] not in {'HOLD','SET_GRIPPER'} or (new_grip and new_grip!=grip)):
            raise ValueError('Device event coincides with a new robot/gripper command')
        begin=offset+1
        for e in local:
            tick=e['first_relative_tick']
            if tick>begin:
                part=copy.deepcopy(original);part['duration_s']=(tick-begin)*dt;result.append(part)
            result.append(dict(action='SET_ACTUATOR',device_id=e['actuator'],enabled=e['enabled'],duration_s=dt))
            begin=tick+1;used+=1
        if begin<=end:
            part=copy.deepcopy(original);part['duration_s']=(end-begin+1)*dt;result.append(part)
        if new_grip:grip=new_grip
        offset=end
    if used!=len(events):raise ValueError('Device event outside complete public clock')
    if sum(round(a['duration_s']/dt) for a in result)!=offset:raise AssertionError('Device compiler changed the clock')
    return result,dict(physical_device_events=used,native_intervals=offset,
        no_added_physics_intervals=True,source='registered native device command events only',
        private_trajectory_or_phase_not_used=True)


class NativeSupportLatch:
    """The frozen platform's finite-effort spring latch, not object state."""
    device_id='support_latch'

    def __init__(self,task):
        if not hasattr(task,'platform') or type(task.latch_enabled) is not bool:
            raise ValueError('Native support latch unavailable')
        self.task=task;self.pending=None;self.effective=None

    def command(self,enabled,step):
        if type(enabled) is not bool:raise ValueError('Latch target must be boolean')
        # This is the exact existing physical actuator command. The native
        # task computes its torque through unchanged gains/caps next interval.
        self.task.latch_enabled=enabled
        self.pending=dict(enabled=enabled,issued_control_step=step)

    def after_step(self,step):
        if not self.pending:return
        rows=self.task.substep_rows
        if not rows or rows[-1]['control_step']!=step:return
        row=rows[-1]
        self.effective=dict(enabled=bool(row['latch_enabled']),effective_control_step=step,
            issued_control_step=self.pending['issued_control_step'],
            native_effort_nm=float(row['joint_effort_nm']),
            readback_source='native completed platform physics interval')

    def read(self):
        return dict(device_id=self.device_id,kind='finite_effort_support_latch',
            commanded_enabled=bool(self.task.latch_enabled),effective=self.effective,
            raw_state_write_supported=False)


class PhysicalActuators:
    def __init__(self,bindings):
        self.bindings={}
        for binding in bindings:
            name=binding.device_id
            if not re.fullmatch('[a-z][a-z0-9_]{0,47}',name) or name in self.bindings:
                raise ValueError('Invalid/duplicate registered physical device')
            self.bindings[name]=binding

    def catalog(self):return [binding.read() for binding in self.bindings.values()]

    def command(self,name,enabled,step):
        if name not in self.bindings:raise ValueError('Unregistered physical device')
        self.bindings[name].command(enabled,step)

    def after_step(self,step):
        for binding in self.bindings.values():binding.after_step(step)

    def status(self,name):
        if name not in self.bindings:raise ValueError('Unregistered physical device')
        return self.bindings[name].read()
