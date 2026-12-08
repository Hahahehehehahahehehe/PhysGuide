"""Semantic trials designed for the common finite-dynamic public executor.

Only own robot/tactile feedback and registered public fixture geometry enter
this program. Object state and property labels belong to the separate sampler
and evaluator. No legacy controller or native drive installer is loaded.
"""
import json
import math
from pathlib import Path
import numpy as np
from .geometry import multiply,rotation_vector,rotate,pose_error
from .probe7_runtime import Controller as PublicReferenceController


def ease(u):return 10*u**3-15*u**4+6*u**5
def ease_rate(u):return 30*u*u-60*u**3+30*u**4


def projected_width(axis,size,object_yaw=0.):
    c,s=math.cos(object_yaw),math.sin(object_yaw)
    columns=((c,s,0.),(-s,c,0.),(0.,0.,1.))
    return sum(abs(np.dot(axis,col))*v for col,v in zip(columns,size))


def fixture(task_name,settings,ground,initial_pose,*,contact_distance_m=0.):
    """Explicit public geometry whitelist; dynamic property values excluded."""
    size=(settings['handle_size_m'] if task_name=='inertia' else
          settings['beam_size_m'] if task_name in {'com','payload','inhand'} else
          settings['object_size_m'] if task_name=='industrial' else
          settings['striker_size_m'] if task_name=='mass' else settings['slider_size_m'])
    result=dict(task=task_name,size_m=list(size),ground_m=float(ground),initial_pose=list(initial_pose))
    if task_name=='inertia':
        result.update(shaft_center_m=list(settings['rotor_world_center_m']),
                      radius_m=float(settings['handle_radius_m']),handle_z_m=float(settings['handle_center_z_m']),
                      native_contact_distance_m=float(contact_distance_m))
    else:
        xy=settings.get('object_origin_xy_m',initial_pose[:2])
        height=settings.get('grasp_center_height_m',size[2]/2)
        result['grasp_center_m']=[*xy,float(ground)+float(height)]
    return result


def shaft_pose(public,theta):
    center=public['shaft_center_m'];r=public['radius_m']
    zero=public.get('shaft_grasp_zero_angle_rad',0.)
    q=multiply(rotation_vector((0.,0.,theta-zero)),public.get('shaft_grasp_quaternion_zero',(0.,math.sqrt(.5),math.sqrt(.5),0.)))
    return [center[0]+r*math.sin(theta),center[1]-r*math.cos(theta),center[2]+public['handle_z_m']+public.get('shaft_grasp_height_offset_m',0.),*q]


class Controller(PublicReferenceController):
    def __init__(self,*args,public,config,**kw):
        super().__init__(*args,**kw)
        self.public,self.config=public,config
        self.period=4*self.dt
        self.force=None
        self.guard_target=0.
        self.atom=None
        self.audit=[]
        self.centering=np.zeros(3)
        self.hold_pose=list(self.last_reference)
        self.shaft_TCP_correction_zero=np.zeros(3)

    def pose(self):return list(self.backend.read().tcp_wxyz)

    def status(self):return self.backend.gripper_force_status()

    def send(self,pose,*,width=None,force=None,linear=(0.,0.,0.),angular=(0.,0.,0.)):
        if force is None and width is None:force=self.force
        result=self.command(pose,self.period,width=width,force=force,linear=linear,angular=angular)
        if width is not None:self.force=None
        elif force is not None:self.force=force
        sample=self.status();loads=sample['per_jaw_n']
        cap=5. if self.atom=='inertia' else max(5.,2*self.guard_target)
        if self.public['task']=='inhand' and self.atom=='friction' and self.phase in {'loaded_baseline','forward','return','recovery'}:cap=min(cap,8.)
        if self.public['task']=='inhand' and self.atom=='friction' and self.phase in {'forward','return'} and min(loads)<=.05:raise RuntimeError('Friction measurement lost bilateral contact')
        if max(loads)>cap:
            raise RuntimeError('Trial contact protection exceeded: '+str(dict(loads=loads,limit=cap,phase=self.phase)))
        if self.public['task']=='inertia' and self.phase.startswith('setup') and hasattr(self,'theta_zero'):
            if abs(float(self.backend.task.rotor_angle)-self.theta_zero)>math.radians(.3):
                raise RuntimeError('Shaft encoder moved during the unloaded approach')
        return result

    def hold(self,seconds,*,pose=None,width=None,force=None):
        target=list(pose or self.last_reference)
        for _ in range(math.ceil(seconds/self.period)):
            self.send(target,width=width,force=force)

    def settle(self,target):
        c=self.config['common']
        for _ in range(math.ceil(c['endpoint_settle_limit_s']/self.period)):
            error=pose_error(self.pose(),target)
            if error[0]<=c['position_tolerance_m'] and error[1]<=c['rotation_tolerance_rad']:return
            self.send(target)
        p,r=pose_error(self.pose(),target)
        if p>c['position_tolerance_m'] or r>c['rotation_tolerance_rad']:
            raise RuntimeError('Trial EEF endpoint not reached: '+str(dict(position_m=p,rotation_rad=r,phase=self.phase)))

    def move(self,target,seconds,*,width=None,force=None,stop_when=None,force_profile=None):
        start=list(self.last_reference);target=list(target)
        n=max(1,math.ceil(seconds/self.period));duration=n*self.period
        # Quaternion shortest world rotation, entirely within the public
        # Cartesian boundary; no IK or joint target is produced here.
        q=multiply(target[3:],(start[3],-start[4],-start[5],-start[6]))
        if q[0]<0:q=tuple(-x for x in q)
        a=2*math.atan2(np.linalg.norm(q[1:]),max(0.,q[0]))
        rv=np.asarray(q[1:])*a/max(np.linalg.norm(q[1:]),1e-15)
        delta=np.asarray(target[:3])-start[:3]
        for i in range(1,n+1):
            u=i/n;f=ease(u);rate=ease_rate(u)/duration
            pose=[*(np.asarray(start[:3])+f*delta),*multiply(rotation_vector(rv*f),start[3:])]
            requested=force_profile(u) if force_profile is not None else force
            self.send(pose,width=width,force=requested,linear=delta*rate,angular=rv*rate)
            if stop_when is not None and stop_when():
                self.hold(.1)
                return False
        self.settle(target)
        return True

    def translate(self,delta,seconds):
        target=list(self.last_reference);target[:3]=(np.asarray(target[:3])+delta).tolist()
        self.move(target,seconds)

    def geometry(self):
        from .shared_grasp_geometry import observe
        geometry,_=observe(self.backend)
        if not geometry.get('available'):raise RuntimeError('Unloaded own-jaw geometry unavailable: '+str(geometry))
        return geometry

    def gel_vertical_extent(self):
        state=self.backend.read();self.geometry();bounds={}
        for name,pad in self.backend.task._tactile_manager.tactiles.items():
            vertices=np.asarray(pad.gelpad.geo_slot_list[0].geometry().positions().view()).reshape(-1,3)
            bounds[name]=[float(vertices[:,2].min()-state.tcp_wxyz[2]),float(vertices[:,2].max()-state.tcp_wxyz[2])]
        if self.backend.read()!=state:raise RuntimeError('Own unloaded geometry observation changed robot state')
        return dict(per_pad_z_from_TCP_m=bounds,source='Own unloaded robot gel vertices',object_state_used=False)

    def align_open(self):
        self.phase='setup_open'
        initial_width=self.backend.read().gripper_width_m
        self.open_width=max(initial_width,.052)
        self.hold(.2,width=self.open_width)
        g=self.geometry()
        if self.public['task']=='inertia':
            # The initial shaft encoder is observable fixture state, not J.
            self.theta_zero=float(self.backend.task.rotor_angle)
            if abs(self.theta_zero)>math.radians(.2):raise RuntimeError('Initial shaft zero is not settled')
            spec=self.config['atoms']['inertia']
            self.public['shaft_grasp_height_offset_m']=spec.get('grasp_height_offset_m',0.)
            if spec.get('grasp_quaternion_zero'):
                self.public.update(shaft_grasp_quaternion_zero=spec['grasp_quaternion_zero'],shaft_grasp_zero_angle_rad=self.theta_zero)
            if spec.get('preserve_initial_tool_orientation'):
                self.public.update(shaft_grasp_quaternion_zero=list(self.pose()[3:]),shaft_grasp_zero_angle_rad=self.theta_zero)
            else:
                turn=list(self.pose());turn[3:]=shaft_pose(self.public,self.theta_zero)[3:]
                self.phase='setup_turn';self.move(turn,spec.get('setup_rotate_s',12.),width=self.open_width)
                self.hold(.3,width=self.open_width)
            g=self.geometry();observed_width=self.backend.read().gripper_width_m
            far=projected_width(g['jaw_axis_world'],self.public['size_m'],self.theta_zero)+self.config['common']['grasp_far_clearance_m']-(g['sensing_gap_m']-observed_width)
            self.open_width=min(self.open_width,far+spec['approach_extra_aperture_m'])
            self.phase='setup_empty_preclose'
            start=self.backend.read().gripper_width_m;n=max(1,math.ceil(abs(start-self.open_width)/(.012*self.period)))
            for i in range(1,n+1):self.send(self.last_reference,width=start+(self.open_width-start)*ease(i/n))
            self.hold(.2,width=self.open_width)
            target=shaft_pose(self.public,self.theta_zero)
            hover=target.copy();hover[2]+=spec.get('setup_hover_m',.06)
            unchanged=list(self.pose());unchanged[:3]=hover[:3]
            seconds=max(spec.get('setup_translate_s',3.),np.linalg.norm(np.asarray(hover[:3])-self.pose()[:3])/.02)
            self.phase='setup_hover';self.move(unchanged,seconds,width=self.open_width)
            self.phase='setup_descend';self.move(target,spec.get('setup_descend_s',3.),width=self.open_width)
        else:
            target=list(self.pose());target[:3]=self.public['grasp_center_m']
            self.phase='setup_align';self.move(target,max(1.,np.linalg.norm(np.asarray(target[:3])-self.pose()[:3])/.025),width=self.open_width)
        self.hold(.2,width=self.open_width)
        g=self.geometry()
        target=list(self.last_reference)
        target[:3]=(np.asarray(target[:3])+g['target_TCP_correction_world_m']).tolist()
        if self.public['task']=='inertia':
            self.shaft_TCP_correction_zero=np.asarray(g['target_TCP_correction_world_m'])
        self.phase='setup_midplane';self.move(target,.5,width=self.open_width)
        if self.public['task']=='inhand':
            # Own unloaded robot geometry and the registered public support
            # plane only. No object pose, mass, COM or friction is observed.
            extent=self.gel_vertical_extent();ground=self.public['ground_m']
            lowest=min(v[0] for v in extent['per_pad_z_from_TCP_m'].values())
            required=.002+.002;before=self.pose()[2]+lowest-ground
            raise_m=max(.003,required-before)
            if raise_m and raise_m+.0001>.004:raise RuntimeError('Own pad floor clearance exceeds registered open-grasp adjustment bound')
            if raise_m:
                target=list(self.last_reference);target[2]+=raise_m+.0001
                self.phase='setup_own_floor_clearance';self.move(target,.8,width=self.open_width);self.hold(.2,width=self.open_width)
            after_extent=self.gel_vertical_extent()
            after=self.pose()[2]+min(v[0] for v in after_extent['per_pad_z_from_TCP_m'].values())-ground
            if after<required:raise RuntimeError('Own unloaded pad floor clearance not established')
            overlap={name:max(0.,min(self.pose()[2]+v[1],ground+self.public['size_m'][2])-max(self.pose()[2]+v[0],ground))
                     for name,v in after_extent['per_pad_z_from_TCP_m'].items()}
            if min(overlap.values())<.01:raise RuntimeError('Public geometry does not retain10mm vertical grasp overlap')
            (self.out/'own-pad-floor-clearance.json').write_text(json.dumps(dict(
                before_m=before,after_m=after,required_m=required,downstroke_m=.002,minimum_remaining_m=.002,
                required_raise_m=raise_m,public_reference_raise_m=raise_m+.0001 if raise_m else 0.,maximum_raise_m=.004,own_unloaded_geometry_only=True,
                public_ground_m=ground,object_or_property_GT_used=False,fixed_open_raise_min_m=.003,public_vertical_overlap_m=overlap)))
        self.hold_pose=list(self.last_reference)
        self.support_pose=list(self.hold_pose)

    def handle_pose(self,theta):
        target=shaft_pose(self.public,theta)
        # The measured own-tool residual is rigidly attached to the tool.
        # It rotates with the path; the shaft centre itself remains fixed.
        correction=np.asarray(rotate(rotation_vector((0.,0.,theta-self.theta_zero)),self.shaft_TCP_correction_zero+self.centering))
        target[:3]=(np.asarray(target[:3])+correction).tolist()
        return target,correction

    def balance_pose(self,pose,sample,target):
        loads=sample['per_jaw_n'];c=self.config['common']
        if abs(loads[0]-loads[1])<=max(.08,.05*target):return
        channels=sample.get('jaw_geometry',{}).get('channels',[])
        if not channels:
            from .jaw_observation_geometry import jaw_channel_geometry
            channels=jaw_channel_geometry(self.pose(),self.backend.task.reaction_bridge.last)['channels']
        side=next((r for r in channels if r['per_jaw_index']==int(np.argmax(loads)) and r.get('geometry_available')),None)
        if not side:return
        step=c['centering_step_m']*min(1.,target/4.)*(.1 if self.public['task']=='inhand' else 1.)
        proposed=np.clip(self.centering+np.asarray(side['outward_axis_world'])*step,-c['centering_total_bound_m'],c['centering_total_bound_m'])
        pose[:3]=(np.asarray(pose[:3])+proposed-self.centering).tolist();self.centering=proposed

    def condition_force(self,target):
        stable=0;c=self.config['common'];pose=list(self.last_reference)
        for _ in range(math.ceil(c['force_acquisition_limit_s']/self.period)):
            self.send(pose,force=target);sample=self.status();self.balance_pose(pose,sample,target)
            stable=stable+1 if sample.get('force_ready') else 0
            if stable*self.period>=c['bilateral_stable_s']:
                self.audit[-1].setdefault('conditioned_force_audits',[]).append(dict(target_per_jaw_n=target,actual=sample,
                    centering_world_m=self.centering.tolist()))
                return
        raise RuntimeError('Measurement force did not settle at both jaws')

    def condition_aperture(self,extra):
        low,high=extra['measurement_normal_band_n'];pose=list(self.last_reference)
        width=self.backend.read().gripper_width_m;recent=[];needed=math.ceil(.25/self.period)
        for _ in range(math.ceil(extra['aperture_condition_limit_s']/self.period)):
            self.send(pose,width=width);sample=self.status();loads=sample['per_jaw_n'];recent.append(loads)
            if len(recent)>=needed and all(low<=v<=high for row in recent[-needed:] for v in row):
                self.audit[-1]['measurement_aperture']=dict(mode='common public aperture',reference_width_m=width,
                    accepted_per_jaw_band_n=[low,high],actual=sample,band_ready=True)
                return
            delta=extra['aperture_condition_step_m'] if max(loads)>high else -extra['aperture_condition_step_m'] if min(loads)<low else 0.
            width=float(np.clip(width+delta,0.,self.open_width));self.balance_pose(pose,sample,extra['force_low_n'])
        raise RuntimeError('Measurement aperture did not establish the bilateral contact band')

    def inertia_grasp(self,spec):
        theta_reference=self.theta_zero;stable=0;soft=spec['soft_contact_per_jaw_n'];recoveries=0
        def aligned_pose():
            nonlocal theta_reference
            measured=float(self.backend.task.rotor_angle)
            if abs(measured-self.theta_zero)>math.radians(spec['grasp_travel_limit_deg']):
                raise RuntimeError('Shaft moved beyond the soft grasp preparation bound')
            if spec.get('preparation_encoder_follow',True):
                theta_reference+=float(np.clip(.8*(measured-theta_reference),-spec['grasp_follow_rate_rad_s']*self.period,spec['grasp_follow_rate_rad_s']*self.period))
            return self.handle_pose(theta_reference)[0]
        def preload(phase):
            previous=self.phase;self.phase=phase;stable=0
            start=self.backend.read().gripper_width_m;width=start
            for _ in range(math.ceil(spec['aperture_preload_limit_s']/self.period)):
                pose=aligned_pose();self.send(pose,width=width)
                sample=self.status();loads=sample['per_jaw_n'];self.balance_pose(pose,sample,soft)
                self.audit[-1]['aperture_preload_last']=dict(phase=phase,actual=sample,reference_width_m=width,start_width_m=start)
                stable=stable+1 if min(loads)>=spec['aperture_preload_min_n'] and max(loads)<=spec['aperture_preload_max_n'] else 0
                if stable*self.period>=.1:
                    self.audit[-1].setdefault('aperture_preloads',[]).append(self.audit[-1]['aperture_preload_last'])
                    self.phase=previous;return sample
                step=spec['aperture_preload_step_m']
                if max(loads)>spec['aperture_preload_max_n']:width=min(self.open_width,width+step)
                elif max(loads)<spec['aperture_preload_close_ceiling_n'] and min(loads)<spec['aperture_preload_min_n']:width-=step
                if start-width>spec['aperture_preload_travel_m']:
                    raise RuntimeError('Gentle aperture preload exhausted its registered travel')
            raise RuntimeError('Gentle aperture preload did not establish the bilateral light-load band')
        self.phase='grasp_aperture_preload'
        if spec.get('bilateral_aperture_preload'):preload(self.phase)
        self.phase='grasp_soft_contact'
        def follow(force):
            nonlocal recoveries
            pose=aligned_pose()
            self.send(pose,force=force)
            sample=self.status();self.balance_pose(pose,sample,force)
            self.audit[-1].update(actual=sample,preparation_phase=self.phase,
                centering_world_m=self.centering.tolist())
            if sample.get('state')=='contact_lost':
                if recoveries>=spec.get('maximum_force_contact_recoveries',0):
                    raise RuntimeError('Registered force-contact recovery limit exhausted')
                recoveries+=1
                self.audit[-1]['force_contact_recoveries']=recoveries
                # A public aperture intent resets the force intent lifecycle.
                # No private servo state, gains, or physical state is changed.
                sample=preload('grasp_contact_recover')
            return sample
        for _ in range(math.ceil(self.config['common']['force_acquisition_limit_s']/self.period)):
            sample=follow(soft);loads=sample['per_jaw_n']
            stable=stable+1 if min(loads)>=.2 and max(loads)<=1.8 else 0
            if stable*self.period>=.1:break
        else:raise RuntimeError('Gentle encoder-centred grasp did not acquire bilateral contact')
        self.phase='grasp_force_ramp';n=math.ceil(1./self.period)
        for i in range(1,n+1):follow(soft+(spec['force_per_jaw_n']-soft)*ease(i/n))
        self.phase='grasp_force_settle';stable=0
        for _ in range(math.ceil(4./self.period)):
            sample=follow(spec['force_per_jaw_n'])
            stable=stable+1 if sample.get('force_ready') else 0
            if stable*self.period>=.2:break
        else:raise RuntimeError('Centred shaft grasp did not settle at the registered force')
        self.audit[-1].update(force_ready=True,actual=sample,centering_world_m=self.centering.tolist(),
            soft_contact_per_jaw_n=soft,shaft_encoder_used_only_for_preparation=True)
        self.phase='grasp_return_reference';self.move(self.handle_pose(self.theta_zero)[0],1.)
        self.hold_pose=list(self.last_reference)

    def acquire_grasp(self,atom):
        spec=self.config['atoms'][atom];c=self.config['common'];self.atom=atom
        force=8. if self.public['task']=='inhand' and atom=='friction' else spec['force_per_jaw_n'];self.phase='grasp_preclose'
        self.guard_target=force
        geometry=self.geometry();actual=self.backend.read().gripper_width_m
        yaw=self.theta_zero if self.public['task']=='inertia' else 0.
        width=projected_width(geometry['jaw_axis_world'],self.public['size_m'],yaw)
        offset=geometry['sensing_gap_m']-actual
        contact_allowance=2*self.public.get('native_contact_distance_m',0.) if atom=='inertia' and spec.get('include_native_contact_clearance') else 0.
        near=width+c['grasp_near_clearance_m']+contact_allowance-offset
        far=width+c['grasp_far_clearance_m']-offset
        if near<0 or far>self.open_width:
            raise RuntimeError('Public grasp geometry outside common jaw travel: '+str(dict(near=near,far=far)))
        self.audit.append(dict(atom=atom,geometry=geometry,public_width_m=width,near_width_m=near,far_width_m=far,target_per_jaw_n=force,contact_clearance_allowance_m=contact_allowance))
        # Both aperture motion and force regulation go through public intents.
        current=actual
        for goal in ([far] if spec.get('force_first_from_clearance') else [far,near]):
            n=max(1,math.ceil(abs(goal-current)/((c['preclose_full_width_speed_m_s'] if goal==far else min(self.config['speed_profile'].get('near_speed',.012),c['preclose_full_width_speed_m_s']))*self.period)))
            start=current
            for i in range(1,n+1):
                if max(self.status()['per_jaw_n'])>.02:break
                current=start+(goal-start)*ease(i/n)
                self.send(self.hold_pose,width=current)
            if max(self.status()['per_jaw_n'])>.02:break
            self.hold(self.config['speed_profile'].get('preclose_dwell_s',self.period),width=current)
        if not spec.get('force_first_from_clearance') and not spec.get('bilateral_aperture_preload'):
            self.phase='grasp_contact_seek'
            for _ in range(math.ceil(c['contact_seek_limit_s']/self.period)):
                if max(self.status()['per_jaw_n'])>.02:break
                current=max(0.,current-c['contact_seek_full_width_step_m'])
                self.send(self.hold_pose,width=current)
            else:raise RuntimeError('Public aperture seek did not acquire contact')
        if atom=='inertia' and spec.get('encoder_centered_closure'):
            self.centering=np.zeros(3);return self.inertia_grasp(spec)
        self.phase='grasp_force_acquire';self.centering=np.zeros(3);stable=0
        for _ in range(math.ceil(c['force_acquisition_limit_s']/self.period)):
            self.send(self.hold_pose,force=force)
            f=self.status();loads=f['per_jaw_n']
            self.balance_pose(self.hold_pose,f,force)
            stable=stable+1 if f.get('force_ready') else 0
            if stable*self.period>=c['bilateral_stable_s']:
                self.audit[-1].update(force_ready=True,centering_world_m=self.centering.tolist(),actual=f)
                return
        self.audit[-1].update(force_ready=False,actual=self.status())
        raise RuntimeError('Common force intent did not reach a stable bilateral grasp')

    def run_atom(self,atom):
        spec=self.config['atoms'][atom];c=self.config['common'];self.atom=atom
        if self.public['task']=='inhand' and atom=='friction':spec=dict(spec,stroke_s=self.config['speed_profile']['hand_stroke_s'])
        self.acquire_grasp(atom)
        if self.public['task']=='inhand' and atom=='friction':
            self.phase='grasp_measurement_force_settle';previous_period=self.period;self.period=self.dt;stable=0
            try:
                for i in range(math.ceil(2./self.period)):
                    self.send(self.hold_pose,force=4.);sample=self.status()
                    stable=stable+1 if all(3.<=f<=5. for f in sample['per_jaw_n']) else 0
                    if (i+1)*self.period>=self.config['speed_profile']['hand_force_min_s'] and stable*self.period>=.2:break
                else:raise RuntimeError('4N measurement did not establish bilateral3..5N contact')
                self.audit[-1]['measurement_force']=dict(target_per_jaw_n=4.,actual=sample,
                    measured_bilateral_band_N=[3.,5.],band_stable_s=stable*self.period,
                    initial8N_grasp_force_ready_verified=True,common_force_ready_at4N_not_overwritten=True)
            finally:self.period=previous_period

        self.phase='loaded_baseline';self.hold(c['loaded_baseline_s'])
        if atom=='friction':
            extra=self.config.get('task_overrides',{}).get(self.public['task'],{}).get(atom,{})
            if extra.get('force_condition'):
                if extra.get('measurement_mode')=='aperture_band':self.condition_aperture(extra)
                else:self.condition_force(extra['force_low_n'])
                if extra.get('preload_down_m'):
                    self.translate(np.array([0.,0.,-extra['preload_down_m']]),.5)
                    self.hold(.25)
                for phase,sign in [('forward',1),('return',-1)]:
                    self.phase=phase;self.translate(np.array([sign*spec['stroke_m'],0.,-sign*extra.get('vertical_shear_m',0.)]),spec['stroke_s'])
                    self.hold(extra['endpoint_dwell_s'])
                self.phase='recovery'
                if extra.get('preload_down_m'):self.translate(np.array([0.,0.,extra['preload_down_m']]),.5)
                if extra.get('measurement_mode')!='aperture_band':self.condition_force(spec['force_per_jaw_n'])
            elif extra.get('force_ramp'):
                high,low=spec['force_per_jaw_n'],extra['force_low_n']
                for phase,sign,a,b in [('forward',1,high,low),('return',-1,low,high)]:
                    target=list(self.last_reference);target[0]+=sign*spec['stroke_m'];self.phase=phase
                    self.move(target,spec['stroke_s'],force_profile=lambda u,a=a,b=b:a+(b-a)*ease(u))
                    self.hold(extra['endpoint_dwell_s'])
            else:
                self.phase='forward';self.translate(np.array([spec['stroke_m'],0.,-extra.get('vertical_shear_m',0.)]),spec['stroke_s'])
                self.hold(extra.get('endpoint_dwell_s',0.))
                self.phase='return';self.translate(np.array([-spec['stroke_m'],0.,extra.get('vertical_shear_m',0.)]),spec['stroke_s'])
                self.hold(extra.get('endpoint_dwell_s',0.))
            self.phase='recovery';self.hold(c['recovery_s'])
        elif atom=='mass':
            self.phase='lift';self.translate(np.array([0.,0.,spec['lift_m']]),spec['lift_s'])
            self.phase='hold';self.hold(spec['hold_s'])
            self.phase='raise';self.translate(np.array([0.,0.,spec['excursion_m']]),spec['excursion_s'])
            self.phase='lower';self.translate(np.array([0.,0.,-spec['excursion_m']]),spec['excursion_s'])
            self.phase='recovery';self.hold(spec['hold_s'])
        elif atom=='com':
            self.phase='lift';self.translate(np.array([0.,0.,spec['lift_m']]),spec['lift_s'])
            origin=list(self.pose());angle=math.radians(spec['pitch_deg'])
            (self.out/'fast-COM-actual-EEF-origin.json').write_text(json.dumps(dict(actual_loaded_origin=origin,planned_origin=list(self.last_reference),own_EEF_only=True,object_state_used=False)))
            for phase,a,duration in [('pitch_positive',angle,spec['pitch_s']),('pitch_negative',-angle,2*spec['pitch_s']),('return_level',0.,spec['pitch_s'])]:
                target=[*origin[:3],*multiply(rotation_vector((0.,a,0.)),origin[3:])]
                self.phase=phase;self.move(target,duration);self.hold(spec['pitch_dwell_s'])
        elif atom=='inertia':
            stable=0
            for _ in range(math.ceil(spec.get('quiet_limit_s',2.)/self.period)):
                self.hold(self.period)
                stable=stable+1 if abs(float(self.backend.task.rotor.data.joint_vel[0,0]))<=spec.get('quiet_speed_rad_s',.03) else 0
                if stable*self.period>=.2:break
            else:raise RuntimeError('Shaft did not settle before inertia excitation')
            duration=spec['cycles']/spec['frequency_hz'];n=round(duration/self.period)
            amplitude=math.radians(spec['amplitude_deg']);w=2*math.pi*spec['frequency_hz']
            self.phase='excitation'
            for i in range(1,n+1):
                t=i*self.period;envelope=math.sin(math.pi*t/duration)**2
                theta=amplitude*envelope*math.sin(w*t)
                velocity=amplitude*(math.pi/duration*math.sin(2*math.pi*t/duration)*math.sin(w*t)+envelope*w*math.cos(w*t))
                target,correction=self.handle_pose(self.theta_zero+theta)
                linear=np.asarray([self.public['radius_m']*math.cos(self.theta_zero+theta)*velocity,self.public['radius_m']*math.sin(self.theta_zero+theta)*velocity,0.])+np.cross([0.,0.,velocity],correction)
                self.send(target,linear=linear,angular=[0.,0.,velocity])
                actual=float(self.backend.task.rotor_angle);speed=float(self.backend.task.rotor.data.joint_vel[0,0])
                if abs(actual-self.theta_zero)>math.radians(8.) or abs(speed)>self.config['validation']['inertia_max_actual_speed_rad_s']:
                    raise RuntimeError('Measured shaft travel/speed protection')
            self.phase='return_zero';self.move(self.handle_pose(self.theta_zero)[0],spec['return_s']);self.hold(.3)
            self.phase='recovery';self.hold(c['recovery_s'])
            if abs(float(self.backend.task.rotor_angle)-self.theta_zero)>math.radians(spec['return_tolerance_deg']):
                raise RuntimeError('Measured shaft did not return within2degrees')
        else:raise ValueError('Unknown new semantic atom')

    def transition(self):
        c=self.config['common'];target=list(self.last_reference)
        if self.atom=='mass':
            def support():return -sum(v['contact_force_world_N'][2] for v in self.backend.task.reaction_bridge.last.values())
            self.phase='transition_loaded_reference';values=[]
            for _ in range(4):self.send(target);values.append(support())
            reference=float(np.mean(values))
            if abs(reference)<.05:raise RuntimeError('No measured airborne load before supported replacement')
            readings=[];start_z=self.pose()[2]
            def touched():
                readings.append(support())
                return (len(readings)>=3 and start_z-self.pose()[2]>.005 and
                        max(v*np.sign(reference) for v in readings[-3:])<c['transition_support_fraction']*abs(reference))
            self.phase='transition_lower';target[:3]=self.support_pose[:3];target[2]+=c['transition_hover_clearance_m']
            seconds=max(self.config['speed_profile']['transition_min_s'],np.linalg.norm(np.asarray(target[:3])-self.pose()[:3])/c['transition_lower_speed_m_s'])
            completed=self.move(target,seconds,stop_when=touched)
            transferred=not completed
            if not transferred:
                self.phase='transition_touchdown';target=list(self.last_reference)
                target[2]=self.support_pose[2]-c['transition_extra_travel_bound_m']
                seconds=max(self.config['speed_profile']['transition_min_s'],abs(target[2]-self.pose()[2])/c['transition_touch_speed_m_s'])
                transferred=not self.move(target,seconds,stop_when=touched)
            record=dict(reference_support_N=reference,load_transferred=transferred,
                        measured_tail_support_N=readings[-6:],private_object_state_used=False)
            (self.out/'supported-replacement.json').write_text(json.dumps(record,indent=2))
            if not transferred:raise RuntimeError('Measured support transfer not reached within the public travel bound')
        target=list(self.last_reference)
        self.phase='transition_release';start=self.backend.read().gripper_width_m
        n=math.ceil(c['transition_release_s']/self.period)
        for i in range(1,n+1):self.send(target,width=start+(self.open_width-start)*ease(i/n))
        self.phase='transition_unloaded';self.hold(c['transition_settle_s'],width=self.open_width)
        if max(self.status()['per_jaw_n'])>c['unloaded_limit_n']:
            raise RuntimeError('Fresh unloaded baseline not established after physical release')
        self.hold_pose=list(self.last_reference)


def main():
    from . import v3_integration,gt_worker,live_session
    from .probe7_native2_worker import ProbeSession,probe_entry,serve
    v3_integration.install()
    from .probe7_scene_cleanup import install as install_probe_scene
    install_probe_scene()
    original=gt_worker.gt_entry_tree
    def entry(raw,kind):
        if kind=='youngs':raise ValueError('Retired task excluded')
        tree,proof=original(raw,kind)
        proof.update(probe_only=True,semantic_protocol='probe7-native-v2',legacy_recipes_executed=False)
        return probe_entry(tree),proof
    gt_worker.gt_entry_tree=entry;v3_integration.V3GroundTruthSession=ProbeSession;live_session.serve=serve
    gt_worker.main()


from .probe6_speed_profile import install as _install_speed_profile
_install_speed_profile(Controller)

if __name__=='__main__':main()
