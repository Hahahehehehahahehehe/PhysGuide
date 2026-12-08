"""Observe teacher Cartesian/force intentions before IK, not motor tapes."""
import json
from pathlib import Path

from .geometry import norm
from .public_roundtrip import quaternion_delta
from .v2_contract import validate_intents


def expected_teacher_forces(directory):
    """Teacher-side scalar audit only; never consumed by an execution policy."""
    root=Path(directory);expected=set();audit=root/'damped-grasp-audit.jsonl'
    if audit.exists():expected.update(float(row['target_n']) for row in map(json.loads,audit.open()))
    audit=root/'grip-audits-private.json'
    if audit.exists():expected.update(float(row['target_per_finger_n']) for row in json.loads(audit.read_text()))
    return expected


def grip_intent(ctrl):
    state=getattr(ctrl,'_implicit_jaw',getattr(ctrl.rm,'_implicit_jaw',None))
    if not isinstance(state,dict) or 'active' not in state:
        raise RuntimeError('Teacher grip-intent port unavailable; measured aperture is not a substitute for a command')
    if state['active']:return {'gripper_force_per_jaw_n':float(state['target_n'])}
    if 'position_target' not in state:raise RuntimeError('Missing high-level aperture target')
    return {'gripper_width_m':float(state['position_target'].sum())}


def stationary_translation_events(rows,minimum_plateau_steps):
    """Sparse starts/stops of a sustained Cartesian reference plateau.

    Preserve physical timing at native boundaries without exporting a dense
    position tape. Sub-period quantization pauses are not semantic events.
    Neither task phases nor robot joints enter this compiler operation.
    """
    moving=[False]+[norm([b-a for a,b in zip(rows[i-1]['tcp_wxyz'][:3],rows[i]['tcp_wxyz'][:3])])>1e-12
                    for i in range(1,len(rows))]
    before=[];count=0
    for active in moving:
        count=0 if active else count+1;before.append(count)
    after=[0]*len(moving);count=0
    for i in range(len(moving)-1,-1,-1):
        count=0 if moving[i] else count+1;after[i]=count
    events=set()
    for i in range(1,len(moving)):
        if (moving[i] and not moving[i-1] and before[i-1]>=minimum_plateau_steps or
                not moving[i] and moving[i-1] and after[i]>=minimum_plateau_steps):
            events.update([i-1,i])
    return events


def compile_tcp_intents(rows, initial_robot, limits, *, rate_hz=30,allow_force_ramps=False,omit_pose_terminal_twist=False):
    stride=round(1/(rate_hz*limits.control_dt_s))
    if rate_hz>30 or stride<1 or abs(stride*rate_hz*limits.control_dt_s-1)>1e-9:
        raise ValueError('Teacher intent samples must use a declared <=30Hz public waypoint rate')
    allowed={'time_s','tcp_wxyz','linear_velocity_m_s','angular_velocity_rad_s','gripper_width_m','gripper_force_per_jaw_n','arm_reference_active','gripper_reference_active','velocity_goal'}
    for i,row in enumerate(rows):
        if set(row)-allowed or len(row['tcp_wxyz'])!=7:raise ValueError('Non-public teacher intent field')
        if i and abs(row['time_s']-rows[i-1]['time_s']-limits.control_dt_s)>1e-8:
            raise ValueError('Teacher intent clock discontinuity')
    anchors=set(range(0,len(rows),stride));anchors.add(len(rows)-1)
    # A30Hz interpolation must not start motion before a real stationary
    # plateau ends, or extend motion into a genuine hold. These sparse
    # Cartesian events are physical intentions, not expert phase labels.
    anchors.update(stationary_translation_events(rows,stride))
    # Preserve rare force/aperture mode transitions in ordered public chunks;
    # do not dump a native120Hz pose/reference sequence through another API.
    for i in range(1,len(rows)):
        if ('gripper_force_per_jaw_n' in rows[i])!=('gripper_force_per_jaw_n' in rows[i-1]) or rows[i].get('arm_reference_active',True)!=rows[i-1].get('arm_reference_active',True) or rows[i].get('velocity_goal',True)!=rows[i-1].get('velocity_goal',True):
            anchors.update([i-1,i])
        if all('gripper_force_per_jaw_n' in r for r in rows[i-1:i+1]):
            before,after=(r['gripper_force_per_jaw_n'] for r in rows[i-1:i+1])
            tolerance=max(limits.gripper_force_tolerance_n,min(before,after)*limits.gripper_force_relative_tolerance)
            # Preserve rare physical setpoint jumps at their native time.
            # Ordinary varying force remains <=30Hz; no native reference tape.
            if abs(after-before)>tolerance:anchors.update([i-1,i])
    for i in range(1,len(rows)-1):
        # A rare switch between two constant physical velocities (for
        # example stroke -> active stationary hold) has an exact native
        # event time. Do not smear it over a30Hz spline or retain every
        # sample of a continuously varying velocity prescription.
        if i>=2:
            channels=['linear_velocity_m_s','angular_velocity_rad_s']
            delta=lambda a,b,k:norm([x-y for x,y in zip(rows[a][k],rows[b][k])])
            if any(delta(i,i-1,k)>1e-6 and delta(i-1,i-2,k)<1e-10 and delta(i+1,i,k)<1e-10 for k in channels):
                anchors.update([i-1,i])
        if all('gripper_width_m' in r for r in rows[i-1:i+2]):
            v0=(rows[i]['gripper_width_m']-rows[i-1]['gripper_width_m'])/limits.control_dt_s
            v1=(rows[i+1]['gripper_width_m']-rows[i]['gripper_width_m'])/limits.control_dt_s
            # Rare ramp-start/clip/stop events must keep their physical time;
            # float32 aperture quantization must not create a120Hz pose tape.
            if abs(v1-v0)>1e-4:anchors.update([i-1,i,i+1])
    actions=[];previous_force=None
    for ai,bi in zip(sorted(anchors),sorted(anchors)[1:]):
        a,b=rows[ai],rows[bi]
        atom=dict(action='TRACK_TCP',delta_position_m=[y-x for x,y in zip(a['tcp_wxyz'][:3],b['tcp_wxyz'][:3])],
            delta_rotation_rad=list(quaternion_delta(a['tcp_wxyz'][3:],b['tcp_wxyz'][3:])),
            duration_s=(bi-ai)*limits.control_dt_s,end_linear_velocity_m_s=b['linear_velocity_m_s'],
            end_angular_velocity_rad_s=b['angular_velocity_rad_s'])
        mode=rows[ai+1]
        atom['_arm_reference_active']=mode.get('arm_reference_active',True)
        atom['_gripper_reference_active']=mode.get('gripper_reference_active',True)
        atom['_velocity_goal']=mode.get('velocity_goal',True)
        atom['_target_tcp_wxyz']=b['tcp_wxyz']
        atom['_constant_width_goal']=('gripper_width_m' in a and 'gripper_width_m' in b and abs(a['gripper_width_m']-b['gripper_width_m'])<1e-12)
        if 'gripper_force_per_jaw_n' in mode:
            atom['gripper_force_per_jaw_n']=mode['gripper_force_per_jaw_n']
            if allow_force_ramps and bi-ai>1 and previous_force is not None and 'gripper_force_per_jaw_n' in a and 'gripper_force_per_jaw_n' in b:
                first,last=a['gripper_force_per_jaw_n'],b['gripper_force_per_jaw_n']
                if abs(first-previous_force)<1e-10 and abs(last-first)>1e-10 and all('gripper_force_per_jaw_n' in rows[j] and
                    abs(rows[j]['gripper_force_per_jaw_n']-(first+(last-first)*(j-ai)/(bi-ai)))<1e-10 for j in range(ai+1,bi+1)):
                    atom['gripper_force_per_jaw_n']=last
                    atom['gripper_force_ramp_s']=atom['duration_s']
        else:atom['gripper_width_m']=b.get('gripper_width_m',a.get('gripper_width_m',initial_robot['gripper_width_m']))
        previous_force=atom.get('gripper_force_per_jaw_n')
        actions.append(atom)
    # A constant arm reference with a grip target is one encapsulated grip
    # action, not many zero-motion TCP actions. Coalescing preserves timing.
    compact=[];merge_flags=[]
    for atom in actions:
        active=atom.pop('_arm_reference_active')
        grip_active=atom.pop('_gripper_reference_active')
        velocity_goal=atom.pop('_velocity_goal')
        target=atom.pop('_target_tcp_wxyz')
        constant_width=atom.pop('_constant_width_goal')
        stationary=norm(atom['delta_position_m'])<1e-10 and norm(atom['delta_rotation_rad'])<1e-10 and norm(atom['end_linear_velocity_m_s'])<1e-10 and norm(atom['end_angular_velocity_rad_s'])<1e-10
        if stationary and not active and not grip_active:
            atom=dict(action='HOLD',duration_s=atom['duration_s'])
        elif stationary and not active:
            grip={k:atom[k] for k in ('gripper_width_m','gripper_force_per_jaw_n','gripper_force_ramp_s') if k in atom}
            atom=dict(action='SET_GRIPPER',duration_s=atom['duration_s'],**grip)
        elif velocity_goal:
            atom['target_linear_velocity_m_s']=atom.pop('end_linear_velocity_m_s')
            atom['target_angular_velocity_rad_s']=atom.pop('end_angular_velocity_rad_s')
        elif not velocity_goal:
            # The optional alternative is CPU diagnosis only. A live source
            # may reset pose references after passive drift: linearizing that
            # jump does not preserve its independently prescribed velocity.
            if omit_pose_terminal_twist:
                atom.pop('end_linear_velocity_m_s');atom.pop('end_angular_velocity_rad_s')
        if atom['action']=='TRACK_TCP':
            # One public Cartesian goal avoids accumulating delta errors when
            # a new Agent chunk starts from a lagging measured robot pose.
            atom.pop('delta_position_m');atom.pop('delta_rotation_rad')
            atom['target_tcp_wxyz']=target
        can_merge='gripper_force_per_jaw_n' in atom or constant_width
        if compact and 'gripper_force_ramp_s' not in atom and 'gripper_force_ramp_s' not in compact[-1] and can_merge and merge_flags[-1] and atom['action']=='SET_GRIPPER' and compact[-1]['action']=='SET_GRIPPER' and {k:v for k,v in atom.items() if k!='duration_s'}=={k:v for k,v in compact[-1].items() if k!='duration_s'} and atom['duration_s']+compact[-1]['duration_s']<=limits.max_atom_s:
            compact[-1]['duration_s']+=atom['duration_s']
        else:compact.append(atom);merge_flags.append(can_merge)
    actions=compact
    for atom in actions:validate_intents([atom],limits)
    import hashlib
    return dict(schema_version=2,input_kind='teacher_high_level_TCP_and_grip_intents_before_IK',
        public_actions_only=True,private_reference_stream=False,rate_hz=rate_hz,initial_robot=initial_robot,
        native_observations=len(rows),sampled_observations=len(anchors),lossless_native_command_reconstruction_claimed=False,
        actions=actions,public_payload_sha256=hashlib.sha256(json.dumps(actions,sort_keys=True,allow_nan=False).encode()).hexdigest())


def observe_friction_teacher(task,ctrl,directory,*,track_has_velocity_intent=False,
                             class_methods=False,grip_reader=None,extra_method_observers=None):
    """Passive tap at the controller's public-Cartesian and grip-intent layer."""
    from .isaac_backend import IsaacFrankaBackend
    backend=IsaacFrankaBackend.from_task(task)
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    command=(directory/'teacher-public-intents.jsonl').open('x')
    actual=(directory/'teacher-public-robot.jsonl').open('x')
    rows=[];actual_rows=[];initial=backend.read()
    read_grip=grip_reader or grip_intent
    desired={'tcp_wxyz':list(initial.tcp_wxyz),'linear_velocity_m_s':[0.,0.,0.],'angular_velocity_rad_s':[0.,0.,0.]}
    generation=0;consumed_generation=0
    def measured():
        s=backend.read()
        r=dict(control_step=s.control_step,time_s=s.time_s,tcp_wxyz=list(s.tcp_wxyz),gripper_width_m=s.gripper_width_m)
        actual.write(json.dumps(r)+'\n');actual.flush();actual_rows.append(r);return r
    first=measured()
    def intent():
        nonlocal consumed_generation
        pose=desired.get('tcp_wxyz',list(backend.read().tcp_wxyz))
        row=dict(time_s=len(rows)*ctrl.dt,tcp_wxyz=pose,
                 linear_velocity_m_s=desired.get('linear_velocity_m_s',[0.,0.,0.]),angular_velocity_rad_s=desired.get('angular_velocity_rad_s',[0.,0.,0.]),
                 arm_reference_active=generation>consumed_generation)
        row['velocity_goal']=bool(row['arm_reference_active'] and desired.get('velocity_goal',False))
        consumed_generation=generation
        row.update(read_grip(ctrl))
        rows.append(row);command.write(json.dumps(row)+'\n');command.flush()
    intent()
    observers=dict(extra_method_observers or {})
    for name in ['track','resolved_velocity']:
        if not hasattr(ctrl,name):continue
        def track(pose,velocity=None,angular_velocity=None,_velocity_goal=name=='resolved_velocity' or track_has_velocity_intent,**kw):
            nonlocal generation
            generation+=1
            desired.update(tcp_wxyz=pose.tolist(),linear_velocity_m_s=list(velocity) if velocity is not None else [0.,0.,0.],
                angular_velocity_rad_s=list(angular_velocity) if angular_velocity is not None else [0.,0.,0.],velocity_goal=_velocity_goal)
        observers[name]=track
    from .method_tap import observe_methods
    close_methods=observe_methods(ctrl,observers,class_level=class_methods)
    original_step=task._step
    def step(*args,**kwargs):
        # Record the intention actually selected for this native interval;
        # source force/width state is a high-level prescription, not q/effort.
        intent();value=original_step(*args,**kwargs);measured();return value
    task._step=step
    def close():
        task._step=original_step
        close_methods()
        command.close();actual.close()
        return rows,first,actual_rows
    return close
