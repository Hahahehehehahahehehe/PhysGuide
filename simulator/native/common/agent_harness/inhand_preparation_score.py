"""Independent grip preparation measurements, called only after public execution."""
import ast
import hashlib
import math
from pathlib import Path
from .inhand_score import jaw_forces


def windows(actions,dt):
    offset=0;force_start=None;lift_start=None;main_start=None
    for a in actions:
        if force_start is None and 'gripper_force_per_jaw_n' in a:force_start=offset
        if a['action']=='TRACK_TCP':
            if lift_start is None:lift_start=offset
            main_start=offset+round(a['duration_s']/dt)
        offset+=round(a['duration_s']/dt)
    if None in [force_start,lift_start,main_start] or not force_start<lift_start<=main_start:
        raise ValueError('Public preparation windows unavailable')
    return force_start,lift_start,main_start


def preparation_source(hashes):
    paths = [name for name in hashes
             if Path(name).parent == Path('deploy') and
             Path(name).match('main8_inhand_preparation*.py')]
    if len(paths) != 1:
        raise ValueError('Expected one registered grip preparation module')
    return paths[0]


def ready_checker(source,hashes):
    relative = preparation_source(hashes)
    raw = (Path(source) / relative).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=hashes[relative]:raise ValueError('Frozen preparation scorer source mismatch')
    tree=ast.parse(raw);cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PreparationGrip')
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='ready')
    calls={ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n,ast.Call)}
    if calls!={'self.state','min','max'}:raise ValueError('Readiness predicate is no longer pure measured state')
    code=ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]));scope={}
    exec(compile(code,'independent-native-preparation-ready','exec'),scope)
    return lambda measured:scope['ready'](type('ReadOnlyState',(),{'state':lambda self:measured})())


def evaluate(native,proprio,actions,*,initial_step,source,source_hashes,finger_ids=(7,8),dt=1/120):
    """Preserve original main score; report preparation protocol separately.

    No teacher phase, command bank or reference is read. Windows come from
    public physical verbs; object state is an independent evaluation input.
    """
    force_start,lift_start,main_start=windows(actions,dt)
    return _measured_windows(native,proprio,force_start=force_start,lift_start=lift_start,main_start=main_start,
        initial_step=initial_step,source=source,source_hashes=source_hashes,finger_ids=finger_ids)


def _measured_windows(native,proprio,*,force_start,lift_start,main_start,initial_step,source,source_hashes,finger_ids):
    first=initial_step+force_start+1;last=initial_step+main_start
    physics={r['control_step']:r for r in native if first<=r['control_step']<=last}
    robot={r['control_step']:r for r in proprio}
    full=set(physics)==set(range(first,last+1))
    ready=ready_checker(source,source_hashes);ready_values=[]
    for step in range(initial_step+lift_start-23,initial_step+lift_start+1):
        p=physics.get(step);r=robot.get(step)
        if p is None or r is None:ready_values.append(False);continue
        q=[r['joint_positions'][i] for i in finger_ids];v=[r['joint_velocities'][i] for i in finger_ids]
        measured=dict(forces=jaw_forces(p['finger_contacts']),max_abs_velocity=max(abs(x) for x in v),
                      synchronization_error=max(q)-min(q))
        ready_values.append(bool(ready(measured)))
    angles=[]
    for row in physics.values():
        w,x,y,z=row['cargo_quaternion_wxyz']
        angles.append(abs(math.degrees(math.atan2(2*(w*y-x*z),1-2*(y*y+z*z)))))
    final=physics.get(last)
    omega=math.sqrt(sum(x*x for x in final['cargo_angular_velocity_rad_s'])) if final else None
    checks=dict(full_preparation_native_clock=full,original24_sample_bilateral_velocity_sync_ready=all(ready_values),
        original5deg_preparation_guard=bool(angles) and max(angles)<=5.,
        original_final_angular_speed=omega is not None and omega<=.03)
    return dict(applicable=True,passed=all(checks.values()),checks=checks,
        maximum_preparation_abs_angle_deg=max(angles) if angles else None,final_preparation_angular_speed_rad_s=omega,
        preparation_force_start_tick=force_start,initial_grasp_end_tick=lift_start,main_start_tick=main_start,
        native_preparation_intervals=len(physics),ready_samples_checked=len(ready_values),ready_samples_passed=sum(ready_values),
        source='own measured native physics and robot feedback after execution; exact frozen ready predicate',
        private_teacher_phase_or_actions_read=False,original_main_goal_unchanged=True)


def evaluate_live(native,proprio,executions,transitions,*,initial_step,main_start_step,source,source_hashes,finger_ids=(7,8),dt=1/120):
    """Locate preparation from this live handoff's own public commands.

    Trial excitation precedes this window. A prepared lift must be commanded
    after prediction and after explicit grasp force; no teacher phase is used.
    Position evidence is actual robot proprioception, never an object target.
    """
    handoffs=[r for r in transitions if r['destination']=='handoff']
    if len(handoffs)!=1 or main_start_step is None:
        return dict(applicable=True,passed=False,reason='No unique prediction-to-physical-handoff and main window')
    robot={r['control_step']:r for r in proprio};force_start=None;lift_start=None
    for chunk in executions:
        if chunk['stage']!='handoff':continue
        step=chunk['first_control_step']
        for atom in chunk['actions']:
            ticks=round(atom.get('duration_s',0.)/dt)
            if 'gripper_force_per_jaw_n' in atom and force_start is None:force_start=step
            if atom['action']=='TRACK_TCP' and force_start is not None and lift_start is None:
                before=robot.get(step);after=robot.get(step+ticks)
                intended_up=(atom.get('frame','world')=='world' and atom.get('delta_position_m',[0.,0.,0.])[2]>0.)
                if 'target_tcp_wxyz' in atom and before:
                    intended_up=atom['target_tcp_wxyz'][2]>before['tcp_wxyz'][2]+1e-9
                if before and after and intended_up:
                    lift_start=step
            step+=ticks
    if force_start is None or lift_start is None or not force_start<lift_start<main_start_step:
        return dict(applicable=True,passed=False,reason='Explicit post-prediction grasp, prepared upward lift and main handoff not demonstrated')
    result=_measured_windows(native,proprio,force_start=force_start-initial_step,lift_start=lift_start-initial_step,
        main_start=main_start_step-initial_step,initial_step=initial_step,source=source,source_hashes=source_hashes,finger_ids=finger_ids)
    result['window_source']='own public post-prediction force and upward TCP commands through explicit begin_main'
    return result
